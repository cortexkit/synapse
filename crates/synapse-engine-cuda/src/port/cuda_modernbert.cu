#include "cuda_family_common.cuh"

#include <cfloat>
#include <cstdio>

using namespace synapse_cuda_family;

extern "C" {
typedef struct ModernBertLayerParams {
    const void *qkv_weight;
    const void *attention_output_weight;
    const float *attention_norm_weight;
    const void *mlp_input_weight;
    const void *mlp_output_weight;
    const float *mlp_norm_weight;
    int32_t attention_type;
} ModernBertLayerParams;
}

namespace {

struct DeviceLayer {
    DeviceAllocation<unsigned char> qkv_weight;
    DeviceAllocation<unsigned char> attention_output_weight;
    DeviceAllocation<float> attention_norm_weight;
    DeviceAllocation<unsigned char> mlp_input_weight;
    DeviceAllocation<unsigned char> mlp_output_weight;
    DeviceAllocation<float> mlp_norm_weight;
    int attention_type = 0;
};

template <typename T>
__global__ void layer_norm_kernel(const T *input, const float *weight, T *output, int hidden, float epsilon) {
    int row = blockIdx.x;
    int base = row * hidden;
    float sum = 0.0f;
    float square = 0.0f;
    for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
        float value = load_value(input, base + column);
        sum += value;
        square += value * value;
    }
    sum = warp_sum(sum);
    square = warp_sum(square);
    __shared__ float sums[32];
    __shared__ float squares[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sums[warp] = sum;
        squares[warp] = square;
    }
    __syncthreads();
    sum = threadIdx.x < blockDim.x / 32 ? sums[lane] : 0.0f;
    square = threadIdx.x < blockDim.x / 32 ? squares[lane] : 0.0f;
    if (warp == 0) {
        sum = warp_sum(sum);
        square = warp_sum(square);
    }
    if (threadIdx.x == 0) {
        sums[0] = sum / hidden;
        squares[0] = square / hidden;
    }
    __syncthreads();
    float mean = sums[0];
    float variance = fmaxf(squares[0] - mean * mean, 0.0f);
    float inverse = rsqrtf(variance + epsilon);
    for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
        float value = (load_value(input, base + column) - mean) * inverse;
        store_value(output, base + column, value * weight[column]);
    }
}

template <typename T>
__global__ void copy_kernel(const T *input, T *output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = input[index];
}

template <typename T>
__global__ void add_kernel(const T *projected, const T *residual, T *output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) store_value(output, index, load_value(projected, index) + load_value(residual, index));
}

template <typename T>
__global__ void qkv_rope_transpose(
    const T *raw,
    T *q,
    T *k,
    T *v,
    const float *cosine,
    const float *sine,
    const int32_t *row_of,
    int batch,
    int seq,
    int heads,
    int head_dim
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * heads * seq * head_dim;
    if (index >= total) return;
    int dimension = index % head_dim;
    int remainder = index / head_dim;
    int position = remainder % seq;
    remainder /= seq;
    int head = remainder % heads;
    int batch_index = remainder / heads;
    int hidden = heads * head_dim;
    int half = head_dim / 2;
    int pair_dimension = dimension < half ? dimension + half : dimension - half;
    int hidden_index = head * head_dim + dimension;
    int pair_hidden_index = head * head_dim + pair_dimension;
    int row = row_of[batch_index * seq + position];
    if (row < 0) {
        store_value(q, index, 0.0f);
        store_value(k, index, 0.0f);
        store_value(v, index, 0.0f);
        return;
    }
    int q_offset = row * 3 * hidden;
    float q_value = load_value(raw, q_offset + hidden_index);
    float k_value = load_value(raw, q_offset + hidden + hidden_index);
    float q_pair = load_value(raw, q_offset + pair_hidden_index);
    float k_pair = load_value(raw, q_offset + hidden + pair_hidden_index);
    float cos_value = cosine[position * head_dim + dimension];
    float sin_value = sine[position * head_dim + dimension];
    float sign = dimension < half ? -1.0f : 1.0f;
    store_value(q, index, q_value * cos_value + sign * q_pair * sin_value);
    store_value(k, index, k_value * cos_value + sign * k_pair * sin_value);
    store_value(v, index, load_value(raw, q_offset + 2 * hidden + hidden_index));
}

// `half_window` is how far a position sees in both directions, 0 for everywhere.
template <int KEYS, typename T>
__global__ void mask_softmax(T *scores, const int32_t *row_of, const int32_t *place_of, int heads, int seq, int half_window, float scale) {
    int row = blockIdx.x;
    int batch_index = row / (heads * seq);
    int query = row % seq;
    const int32_t *rows = row_of + batch_index * seq;
    if (!is_read(row_of, place_of, batch_index * seq + query)) return;
    T *own = scores + row * seq;
    softmax_row<KEYS>(own, seq, [=](int key) {
        bool hidden = rows[key] < 0 || (half_window != 0 && abs(query - key) > half_window);
        float mask = hidden ? -10000.0f : 0.0f;
        return load_value(own, key) * scale + mask;
    });
}

template <typename T>
__global__ void transpose_context(const T *source, T *target, const int32_t *place_of, int rows, int seq, int heads, int head_dim) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * heads * head_dim;
    if (index >= total) return;
    int dimension = index % head_dim;
    int remainder = index / head_dim;
    int head = remainder % heads;
    int place = place_of[remainder / heads];
    if (place < 0) {
        store_value(target, index, 0.0f);
        return;
    }
    int position = place % seq;
    int batch_index = place / seq;
    int source_index = ((batch_index * heads + head) * seq + position) * head_dim + dimension;
    target[index] = source[source_index];
}

template <typename T>
__global__ void geglu_kernel(T *projected, T *activated, int rows, int intermediate) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * intermediate;
    if (index >= total) return;
    int row = index / intermediate;
    int column = index % intermediate;
    int base = row * intermediate * 2;
    float gate = load_value(projected, base + column);
    float value = 0.5f * gate * (1.0f + erff(gate * 0.7071067811865475f));
    value *= load_value(projected, base + intermediate + column);
    store_value(activated, index, value);
}

struct ModernContext;

struct PlanSizes {
    // `places` is what attention pads the sequences to.
    size_t hidden_values, hidden_places, scores_count, mlp_values, activated_values;
    size_t arena_bytes;
    // All device memory of a plan but the cuBLASLt workspace, whose size is
    // known only once the algorithms are chosen. It is at most 64 MiB.
    size_t device_bytes;

    PlanSizes(size_t rows, size_t batch, size_t seq, size_t hidden, size_t heads, size_t intermediate, size_t element_bytes) {
        hidden_values = rows * hidden;
        hidden_places = batch * seq * hidden;
        scores_count = batch * heads * seq * seq;
        mlp_values = rows * intermediate * 2;
        activated_values = rows * intermediate;
        size_t total_elements = hidden_values * 8 + hidden_places * 4 + scores_count + mlp_values + activated_values;
        arena_bytes = total_elements * element_bytes + 16 * 256;
        device_bytes = arena_bytes + DeviceLayout::bytes(rows, batch, seq) + batch * hidden * sizeof(float);
    }
};

struct ShapePlan {
    ModernContext *context;
    int rows, batch, seq, hidden, heads, head_dim, intermediate, layer_count, half_window;
    float epsilon;
    size_t arena_bytes = 0, device_bytes = 0;
    DeviceAllocation<unsigned char> arena;
    DeviceAllocation<unsigned char> workspace;
    DeviceLayout layout;
    DeviceAllocation<float> output;
    void *x0 = nullptr, *x1 = nullptr, *normed = nullptr, *qkv = nullptr;
    void *q = nullptr, *k = nullptr, *v = nullptr, *scores = nullptr, *attention = nullptr;
    void *context_rows = nullptr, *projected = nullptr, *mlp_projected = nullptr, *activated = nullptr;
    MatmulPlan h3h, hh, h2i, ih, qk_plan, pv_plan;
    // Set by capture_and_verify. A plan in the cache has them only after one
    // replay matched the uncaptured forward.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    ShapePlan(ModernContext *owner, int r, int b, int s);
    ~ShapePlan();
    template <typename T> void compute(StageProfile *profile = nullptr);
    void upload(const void *input, const SynapseCudaLayout &host);
    void first_run(const void *input, const SynapseCudaLayout &host, float *host_output);
    void capture_and_verify(const void *input, const SynapseCudaLayout &host, float *host_output);
    void run(const void *input, const SynapseCudaLayout &host, float *host_output, StageProfile *profile = nullptr);
};

struct ModernContext {
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    bool graphs_enabled;
    bool f16;
    int hidden = 0, heads = 0, intermediate = 0, layer_count = 0, half_window = 0;
    float epsilon = 0.0f;
    std::vector<DeviceLayer> layers;
    DeviceAllocation<float> final_norm;
    RotaryTables global_rotary, local_rotary;
    std::unordered_map<std::string, std::unique_ptr<ShapePlan>> plans;
    // Bounded shape-plan retention. Each plan owns an arena sized for its
    // exact (batch, seq) shape, including a heads x seq x seq score buffer
    // and a seq x seq band mask, so a long-lived lane serving many distinct
    // lengths would otherwise keep one such arena per length until VRAM runs
    // out. A miss therefore makes room before it allocates (see plan_room.h).
    std::list<std::string> plan_lru;

    size_t element_bytes() const { return f16 ? sizeof(half) : sizeof(float); }

    // Promotes the key of a cached plan to most-recently-used.
    void touch_plan(const std::string &key) {
        plan_lru.remove(key);
        plan_lru.push_front(key);
    }

    ModernContext(bool graphs, bool use_f16) : graphs_enabled(graphs), f16(use_f16) {
        FAMILY_CUDA_CHECK(cudaFree(nullptr));
        FAMILY_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        FAMILY_CUBLAS_CHECK(cublasLtCreate(&lt));
    }
    ~ModernContext() {
        plan_lru.clear();
        plans.clear();
        if (lt) cublasLtDestroy(lt);
        if (stream) cudaStreamDestroy(stream);
    }

    // The matrices come in this context's precision, the norms and `epsilon` in single.
    template <typename T>
    void load(int h, int nh, int inter, int count, float eps, float global_theta, float local_theta, int window, const ModernBertLayerParams *params, const float *host_final_norm) {
        hidden = h; heads = nh; intermediate = inter; layer_count = count; epsilon = eps; half_window = window;
        layers.resize(count);
        for (int index = 0; index < count; ++index) {
            DeviceLayer &target = layers[index];
            const ModernBertLayerParams &source = params[index];
            copy_weight<T>(target.qkv_weight, source.qkv_weight, 3ULL * h * h);
            copy_weight<T>(target.attention_output_weight, source.attention_output_weight, 1ULL * h * h);
            if (source.attention_norm_weight) copy_float(target.attention_norm_weight, source.attention_norm_weight, h);
            copy_weight<T>(target.mlp_input_weight, source.mlp_input_weight, 2ULL * inter * h);
            copy_weight<T>(target.mlp_output_weight, source.mlp_output_weight, 1ULL * h * inter);
            copy_float(target.mlp_norm_weight, source.mlp_norm_weight, h);
            target.attention_type = source.attention_type;
        }
        copy_float(final_norm, host_final_norm, h);
        // Load-bearing: the copies above are cudaMemcpy calls from pageable
        // memory on the legacy stream and may return before their DMA lands.
        // Forwards run on this context's non-blocking stream, which does not
        // wait for that stream, so wait for the whole device here. The caller
        // may also let go of the host's copies as soon as this returns.
        FAMILY_CUDA_CHECK(cudaDeviceSynchronize());
        local_rotary.make(local_theta, h / nh, stream);
        global_rotary.make(global_theta, h / nh, stream);
        std::fprintf(stderr, "CUDA ModernBERT persistent weights: layers=%d dtype=%s norm_params=fp32\n", count, f16 ? "f16" : "f32");
    }
};

ShapePlan::ShapePlan(ModernContext *owner, int r, int b, int s)
    : context(owner), rows(r), batch(b), seq(s), hidden(owner->hidden), heads(owner->heads), head_dim(owner->hidden / owner->heads), intermediate(owner->intermediate), layer_count(owner->layer_count), half_window(owner->half_window), epsilon(owner->epsilon) {
    const size_t element_bytes = context->element_bytes();
    const PlanSizes sizes(rows, batch, seq, hidden, heads, intermediate, element_bytes);
    const size_t hidden_values = sizes.hidden_values, scores_count = sizes.scores_count;
    const size_t mlp_values = sizes.mlp_values, activated_values = sizes.activated_values;
    arena_bytes = sizes.arena_bytes;
    device_bytes = sizes.device_bytes;
    arena.allocate(arena_bytes);
    layout.allocate(rows, batch, seq);
    output.allocate(static_cast<size_t>(batch) * hidden);
    unsigned char *cursor = arena.pointer;
    auto take = [&](size_t count) -> void * {
        uintptr_t aligned = (reinterpret_cast<uintptr_t>(cursor) + 255) & ~uintptr_t(255);
        cursor = reinterpret_cast<unsigned char *>(aligned);
        void *result = cursor;
        cursor += count * element_bytes;
        return result;
    };
    x0 = take(hidden_values); x1 = take(hidden_values); normed = take(hidden_values); qkv = take(hidden_values * 3);
    q = take(sizes.hidden_places); k = take(sizes.hidden_places); v = take(sizes.hidden_places); scores = take(scores_count);
    attention = take(sizes.hidden_places); context_rows = take(hidden_values); projected = take(hidden_values);
    mlp_projected = take(mlp_values); activated = take(activated_values);

    cudaDataType_t dtype = context->f16 ? CUDA_R_16F : CUDA_R_32F;
    h3h = select_matmul(owner->lt, "h3h", dtype, rows, 3LL * hidden, hidden, true);
    hh = select_matmul(owner->lt, "hh", dtype, rows, hidden, hidden, true);
    h2i = select_matmul(owner->lt, "h2i", dtype, rows, 2LL * intermediate, hidden, true);
    ih = select_matmul(owner->lt, "ih", dtype, rows, hidden, intermediate, true);
    int batch_heads = batch * heads;
    qk_plan = select_matmul(owner->lt, "qk", dtype, seq, seq, head_dim, true, batch_heads, seq * head_dim, seq * head_dim, seq * seq);
    pv_plan = select_matmul(owner->lt, "pv", dtype, seq, head_dim, seq, false, batch_heads, seq * seq, seq * head_dim, seq * head_dim);
    size_t max_workspace = std::max({h3h.workspace_bytes, hh.workspace_bytes, h2i.workspace_bytes, ih.workspace_bytes, qk_plan.workspace_bytes, pv_plan.workspace_bytes});
    workspace.allocate(max_workspace);
}

ShapePlan::~ShapePlan() {
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
}

template <typename T>
void ShapePlan::compute(StageProfile *profile) {
    int threads = 256;
    int hidden_count = rows * hidden;
    int blocks = (hidden_count + threads - 1) / threads;
    int head_blocks = (batch * heads * seq * head_dim + threads - 1) / threads;
    int activated_blocks = (rows * intermediate + threads - 1) / threads;
    auto begin = [&](const char *name) { if (profile) profile->begin(name, context->stream); };
    auto end = [&] { if (profile) profile->end(context->stream); };
    for (int index = 0; index < layer_count; ++index) {
        DeviceLayer &layer = context->layers[index];
        begin("pointwise_layout");
        if (layer.attention_norm_weight.pointer) {
            layer_norm_kernel<<<rows, threads, 0, context->stream>>>(static_cast<T *>(x0), layer.attention_norm_weight.pointer, static_cast<T *>(normed), hidden, epsilon);
        } else {
            copy_kernel<<<blocks, threads, 0, context->stream>>>(static_cast<T *>(x0), static_cast<T *>(normed), hidden_count);
        }
        end();
        begin("projection_mlp_gemm");
        launch_matmul(context->lt, h3h, normed, layer.qkv_weight.pointer, qkv, workspace.pointer, context->stream);
        end();
        const RotaryTables &rotary = layer.attention_type ? context->local_rotary : context->global_rotary;
        begin("pointwise_layout");
        qkv_rope_transpose<<<head_blocks, threads, 0, context->stream>>>(static_cast<T *>(qkv), static_cast<T *>(q), static_cast<T *>(k), static_cast<T *>(v), rotary.cosine.pointer, rotary.sine.pointer, layout.row_of.pointer, batch, seq, heads, head_dim);
        end();
        begin("attention_gemm");
        launch_matmul(context->lt, qk_plan, q, k, scores, workspace.pointer, context->stream);
        end();
        begin("score_softmax");
        with_softmax_keys(seq, [&](auto keys) {
            mask_softmax<decltype(keys)::value><<<batch * heads * seq, SOFTMAX_THREADS, 0, context->stream>>>(static_cast<T *>(scores), layout.row_of.pointer, layout.place_of.pointer, heads, seq, layer.attention_type != 0 ? half_window : 0, 1.0f / std::sqrt(static_cast<float>(head_dim)));
        });
        end();
        begin("attention_gemm");
        launch_matmul(context->lt, pv_plan, scores, v, attention, workspace.pointer, context->stream);
        end();
        begin("pointwise_layout");
        transpose_context<<<blocks, threads, 0, context->stream>>>(static_cast<T *>(attention), static_cast<T *>(context_rows), layout.place_of.pointer, rows, seq, heads, head_dim);
        end();
        begin("projection_mlp_gemm");
        launch_matmul(context->lt, hh, context_rows, layer.attention_output_weight.pointer, projected, workspace.pointer, context->stream);
        end();
        begin("pointwise_layout");
        add_kernel<<<blocks, threads, 0, context->stream>>>(static_cast<T *>(projected), static_cast<T *>(x0), static_cast<T *>(x1), hidden_count);
        layer_norm_kernel<<<rows, threads, 0, context->stream>>>(static_cast<T *>(x1), layer.mlp_norm_weight.pointer, static_cast<T *>(normed), hidden, epsilon);
        end();
        begin("projection_mlp_gemm");
        launch_matmul(context->lt, h2i, normed, layer.mlp_input_weight.pointer, mlp_projected, workspace.pointer, context->stream);
        end();
        begin("pointwise_layout");
        geglu_kernel<<<activated_blocks, threads, 0, context->stream>>>(static_cast<T *>(mlp_projected), static_cast<T *>(activated), rows, intermediate);
        end();
        begin("projection_mlp_gemm");
        launch_matmul(context->lt, ih, activated, layer.mlp_output_weight.pointer, projected, workspace.pointer, context->stream);
        end();
        begin("pointwise_layout");
        add_kernel<<<blocks, threads, 0, context->stream>>>(static_cast<T *>(projected), static_cast<T *>(x1), static_cast<T *>(x0), hidden_count);
        end();
    }
    begin("final_norm_output");
    layer_norm_kernel<<<rows, threads, 0, context->stream>>>(static_cast<T *>(x0), context->final_norm.pointer, static_cast<T *>(x1), hidden, epsilon);
    pool_rows<<<(batch * hidden + threads - 1) / threads, threads, 0, context->stream>>>(static_cast<T *>(x1), layout.spans.pointer, output.pointer, batch, hidden);
    end();
    FAMILY_CUDA_CHECK(cudaGetLastError());
}

// Serves the request that a new plan was built for, with `plan_log` also logs it. It
// doesn't capture a graph: many lengths come only once, and a capture with its
// check costs a second forward that only later requests of the shape repay.
void ShapePlan::first_run(const void *input, const SynapseCudaLayout &host, float *host_output) {
    if (!plan_log()) return run(input, host, host_output);
    StageProfile profile;
    run(input, host, host_output, &profile);
    std::unordered_map<std::string, double> stage_ms = profile.collect();
    std::fprintf(stderr, "CUDA ModernBERT shape %dx%d, %d rows: arena=%zu workspace=%zu captured_exact=not_captured launches=%d gqa=none stage_projection_mlp_gemm=%.3fms stage_attention_gemm=%.3fms stage_score_softmax=%.3fms stage_pointwise_layout=%.3fms stage_final_norm_output=%.3fms\n", batch, seq, rows, arena_bytes, workspace.count, layer_count * 15 + 2, stage_ms["projection_mlp_gemm"], stage_ms["attention_gemm"], stage_ms["score_softmax"], stage_ms["pointwise_layout"], stage_ms["final_norm_output"]);
    const MatmulPlan *plans[] = {&h3h, &hh, &h2i, &ih, &qk_plan, &pv_plan};
    for (const MatmulPlan *plan : plans) std::fprintf(stderr, "CUDA ModernBERT algo %dx%d %s: id=%d split_k=%d reduction=%u workspace=%zu\n", batch, seq, plan->name.c_str(), plan->algorithm_id, plan->split_k, plan->reduction_scheme, plan->workspace_bytes);
}

// Serves one request with an uncaptured forward, then captures the graph and
// requires one replay to match that forward's whole output bit for bit. If it
// throws, the plan holds an unverified graph and has to be destroyed.
void ShapePlan::capture_and_verify(const void *input, const SynapseCudaLayout &host, float *host_output) {
    upload(input, host);
    if (context->f16) compute<half>(); else compute<float>();
    FAMILY_CUDA_CHECK(cudaStreamSynchronize(context->stream));
    FAMILY_CUDA_CHECK(cudaStreamBeginCapture(context->stream, cudaStreamCaptureModeThreadLocal));
    if (context->f16) compute<half>(); else compute<float>();
    FAMILY_CUDA_CHECK(cudaStreamEndCapture(context->stream, &graph));
    FAMILY_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    FAMILY_CUDA_CHECK(cudaMemcpy(host_output, output.pointer, output.count * sizeof(float), cudaMemcpyDeviceToHost));
    upload(input, host);
    FAMILY_CUDA_CHECK(cudaGraphLaunch(graph_exec, context->stream));
    FAMILY_CUDA_CHECK(cudaStreamSynchronize(context->stream));
    std::vector<float> captured(output.count);
    FAMILY_CUDA_CHECK(cudaMemcpy(captured.data(), output.pointer, output.count * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(host_output, captured.data(), output.count * sizeof(float)) != 0) {
        float maximum = 0.0f;
        size_t maximum_index = 0;
        for (size_t index = 0; index < output.count; ++index) {
            float difference = std::abs(host_output[index] - captured[index]);
            if (difference > maximum) {
                maximum = difference;
                maximum_index = index;
            }
        }
        std::ostringstream message;
        message << "ModernBERT captured output differs from uncaptured output; max_abs=" << maximum << " index=" << maximum_index;
        throw std::runtime_error(message.str());
    }
    if (plan_log()) std::fprintf(stderr, "CUDA ModernBERT shape %dx%d: captured_exact=true\n", batch, seq);
}

void ShapePlan::upload(const void *input, const SynapseCudaLayout &host) {
    size_t input_bytes = static_cast<size_t>(rows) * hidden * (context->f16 ? sizeof(half) : sizeof(float));
    FAMILY_CUDA_CHECK(cudaMemcpyAsync(x0, input, input_bytes, cudaMemcpyHostToDevice, context->stream));
    layout.upload(host, context->stream);
}

// Serves one request, by graph replay once the plan has a verified graph.
void ShapePlan::run(const void *input, const SynapseCudaLayout &host, float *host_output, StageProfile *profile) {
    upload(input, host);
    if (graph_exec) FAMILY_CUDA_CHECK(cudaGraphLaunch(graph_exec, context->stream));
    else if (context->f16) compute<half>(profile);
    else compute<float>(profile);
    FAMILY_CUDA_CHECK(cudaMemcpyAsync(host_output, output.pointer, output.count * sizeof(float), cudaMemcpyDeviceToHost, context->stream));
    FAMILY_CUDA_CHECK(cudaStreamSynchronize(context->stream));
}

}  // namespace

extern "C" {

void *synapse_cuda_modernbert_context_new(int32_t graphs_enabled, int32_t precision) {
    try {
        return new ModernContext(graphs_enabled != 0, precision != 0);
    } catch (const std::exception &error) {
        synapse_cuda_set_last_error(error.what());
        return nullptr;
    }
}

void synapse_cuda_modernbert_context_free(void *raw_context) {
    delete static_cast<ModernContext *>(raw_context);
}

int32_t synapse_cuda_modernbert_load(
    void *raw_context,
    uint64_t hidden,
    uint64_t heads,
    uint64_t intermediate,
    uint64_t layer_count,
    float epsilon,
    float global_theta,
    float local_theta,
    uint64_t local_half_window,
    const ModernBertLayerParams *layers,
    const float *final_norm
) {
    try {
        if (!raw_context || !layers || !final_norm) throw std::runtime_error("ModernBERT CUDA received a null pointer");
        if (!hidden || !heads || hidden % heads || !intermediate || !layer_count) throw std::runtime_error("ModernBERT CUDA received invalid dimensions");
        ModernContext *context = static_cast<ModernContext *>(raw_context);
        if (context->f16) context->load<half>(hidden, heads, intermediate, layer_count, epsilon, global_theta, local_theta, local_half_window, layers, final_norm);
        else context->load<float>(hidden, heads, intermediate, layer_count, epsilon, global_theta, local_theta, local_half_window, layers, final_norm);
        return 0;
    } catch (const std::exception &error) {
        synapse_cuda_set_last_error(error.what());
        return -1;
    }
}

int32_t synapse_cuda_modernbert_forward(
    void *raw_context,
    const SynapseCudaLayout *layout,
    const void *input,
    float *output
) {
    try {
        if (!raw_context || !input || !layout || !layout->row_of || !layout->place_of || !layout->spans || !output) throw std::runtime_error("ModernBERT CUDA received a null pointer");
        const uint64_t rows = layout->rows, batch = layout->batch, seq = layout->seq;
        if (!rows || !batch || !seq) throw std::runtime_error("ModernBERT CUDA received an empty batch");
        if (seq > RotaryTables::POSITIONS) throw std::runtime_error("ModernBERT CUDA received a sequence that is too long");
        ModernContext *context = static_cast<ModernContext *>(raw_context);
        if (!context->global_rotary.cosine.pointer) throw std::runtime_error("ModernBERT CUDA forward called before the weights were loaded");
        std::string key = shape_key(rows, batch, seq);
        auto found = context->plans.find(key);
        if (found == context->plans.end()) {
            const PlanSizes sizes(rows, batch, seq, context->hidden, context->heads, context->intermediate, context->element_bytes());
            make_room_for_plan(sizes.device_bytes, context->plans, context->plan_lru, context->stream);
            auto plan = std::make_unique<ShapePlan>(context, rows, batch, seq);
            plan->first_run(input, *layout, output);
            context->plans.emplace(key, std::move(plan));
            context->touch_plan(key);
            return 0;
        }
        if (context->graphs_enabled && !found->second->graph_exec) {
            // Second use. The plan is out of the cache during the check, so a
            // graph that fails it is destroyed and can't serve a later request.
            std::unique_ptr<ShapePlan> plan = std::move(found->second);
            context->plans.erase(found);
            context->plan_lru.remove(key);
            plan->capture_and_verify(input, *layout, output);
            context->plans.emplace(key, std::move(plan));
        } else {
            found->second->run(input, *layout, output);
        }
        context->touch_plan(key);
        return 0;
    } catch (const std::exception &error) {
        synapse_cuda_set_last_error(error.what());
        return -1;
    }
}

}  // extern "C"
