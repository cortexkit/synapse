namespace synapse_cuda_asr {
struct DecodeLayer {
    DeviceAllocation<uint8_t> q, k, v, out, gate, up, down;
    DeviceAllocation<float> input_norm, post_norm, q_norm, k_norm;

    void load(Upload &q8, Upload &f16) {
        q8.copy(q, hidden * hidden / 32 * 34);
        q8.copy(k, kv_width * hidden / 32 * 34);
        q8.copy(v, kv_width * hidden / 32 * 34);
        q8.copy(out, hidden * hidden / 32 * 34);
        q8.copy(gate, ffn * hidden / 32 * 34);
        q8.copy(up, ffn * hidden / 32 * 34);
        q8.copy(down, hidden * ffn / 32 * 34);
        f16.norm(input_norm, hidden);
        f16.norm(post_norm, hidden);
        f16.norm(q_norm, dim);
        f16.norm(k_norm, dim);
    }
};

struct DecodeWeights {
    DeviceAllocation<uint8_t> head;
    DeviceAllocation<half> embedding;
    DeviceAllocation<float> final_norm;
    DecodeLayer layers[decoder_layers];

    void load(Upload &q8, Upload &f16) {
        f16.copy(embedding, static_cast<size_t>(vocab) * hidden);
        f16.norm(final_norm, hidden);
        for (auto &layer : layers) layer.load(q8, f16);
        q8.copy(head, static_cast<size_t>(vocab) * hidden / 32 * 34);
    }
};

// Reuse the text layer's RMS kernel before applying RoPE. The cache writes
// use absolute positions, whereas the query plane starts at row zero.
__global__ void asr_rope(const half *x, half *y, int rows, int pitch, int count, int groups,
                         int start, int cache_offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * count * dim) return;
    int d = i % dim, h = i / dim % count, r = i / (dim * count);
    int pair = (d + dim / 2) % dim;
    float angle = (start + r) * powf(1.0e6f, -float(d % (dim / 2)) / (dim / 2));
    float s, c;
    sincosf(angle, &s, &c);
    float value = __half2float(x[i]);
    float other = __half2float(x[i - d + pair]);
    int plane = (h % groups) * (count / groups) + h / groups;
    y[(plane * pitch + cache_offset + r) * dim + d] =
        __float2half(value * c + (d < dim / 2 ? -other : other) * s);
}

__global__ void swiglu_float(const half *gate, const half *up, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = __half2float(gate[i]);
        out[i] = x / (1.0f + expf(-x)) * __half2float(up[i]);
    }
}

struct Token { uint32_t id; float margin; };
struct Logit { float value; uint32_t id; };
struct TopTwo { Logit first, second; int invalid; };

__device__ void insert(TopTwo &top, Logit x) {
    if (x.value > top.first.value || (x.value == top.first.value && x.id < top.first.id)) {
        top.second = top.first;
        top.first = x;
    } else if (x.value > top.second.value || (x.value == top.second.value && x.id < top.second.id)) {
        top.second = x;
    }
}

constexpr int logit_tiles = 128;
__global__ void reduce_logits(const float *logits, TopTwo *tiles, Token *out) {
    TopTwo top{{-INFINITY, UINT32_MAX}, {-INFINITY, UINT32_MAX}, 0};
    if (logits) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x) {
            if (isfinite(logits[i])) insert(top, {logits[i], static_cast<uint32_t>(i)});
            else top.invalid = 1;
        }
    } else {
        top = tiles[threadIdx.x];
    }
    __shared__ TopTwo work[threads];
    work[threadIdx.x] = top;
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            const auto other = work[threadIdx.x + stride];
            insert(top, other.first);
            insert(top, other.second);
            top.invalid |= other.invalid;
            work[threadIdx.x] = top;
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        if (logits) tiles[blockIdx.x] = top;
        else *out = {top.invalid ? UINT32_MAX : top.first.id, top.first.value - top.second.value};
    }
}

// The keys and values of a prompt's first rows, without the room after them.
struct KeptRows {
    DeviceAllocation<half> keys, values;
    int rows;

    explicit KeptRows(int n)
        : keys(static_cast<size_t>(decoder_layers) * n * kv_width), values(keys.count), rows(n) {}
};

struct Decoder {
    DeviceAllocation<half> keys, values;
    DeviceAllocation<float> dense, input, sums, mixed, product, logits;
    DeviceAllocation<half> state, norm, q, k, v, q_head, gate, up, projected;
    DeviceAllocation<uint32_t> ids;
    DeviceAllocation<TopTwo> tiles;
    DeviceAllocation<Token> token;
    Attention<half, CUDA_R_16F> attention;
    int capacity;
    int position = 0;

    Decoder(int prompt, int cap) : Decoder(prompt, cap, std::min(prefill_chunk, prompt)) {}
    Decoder(int prompt, int cap, int batch)
        : keys(static_cast<size_t>(decoder_layers) * cap * kv_width), values(keys.count),
          dense(hidden * ffn), input(batch * hidden), sums(batch * ffn), mixed(input.count),
          product(sums.count), logits(vocab), state(input.count), norm(input.count), q(input.count),
          k(batch * kv_width), v(k.count), q_head(input.count), gate(sums.count), up(sums.count),
          projected(input.count), ids(batch), tiles(logit_tiles), token(1),
          attention(batch, prompt, heads, dim, cap), capacity(cap) {}

    void linear(const Gpu &g, const DeviceAllocation<uint8_t> &w, const float *x, float *y,
                int n, int in, int out) {
        if (n == 1) {
            // The common fused GEMV reads Q8 blocks directly, including the head.
            q8_0_matvec_2row<<<out / 2, 256, 0, g.stream>>>(w.pointer, x, y, out, in);
        } else {
            // Keep at most one exact dequantized projection in request scratch.
            // Every projection consumes the same allocation on the same stream.
            dequantize_q8_0<<<grid(in * out), threads, 0, g.stream>>>(w.pointer, dense.pointer, in * out);
            g.linear(x, dense.pointer, y, n, in, out, CUDA_R_32F);
        }
    }

    void linear_half(const Gpu &g, const DeviceAllocation<uint8_t> &w, const float *x, half *y,
                     int n, int in, int out) {
        linear(g, w, x, sums.pointer, n, in, out);
        asr_to_half<<<grid(n * out), threads, 0, g.stream>>>(sums.pointer, y, n * out);
    }

    // Each layer has one plane of rows per key head, so the planes are copied as the
    // lines of a picture, whose lines are longer in the cache than in `kept`.
    void copy_rows(const Gpu &g, half *to, int to_rows, const half *from, int from_rows, int rows) {
        const size_t row = dim * sizeof(half);
        FAMILY_CUDA_CHECK(cudaMemcpy2DAsync(to, to_rows * row, from, from_rows * row, rows * row,
                                           decoder_layers * kv_heads, cudaMemcpyDeviceToDevice, g.stream));
    }

    void keep(const Gpu &g, KeptRows &kept) {
        copy_rows(g, kept.keys.pointer, kept.rows, keys.pointer, capacity, kept.rows);
        copy_rows(g, kept.values.pointer, kept.rows, values.pointer, capacity, kept.rows);
        g.finish();
    }

    void begin_with(const Gpu &g, const KeptRows &kept) {
        if (position || kept.rows > capacity) throw std::runtime_error("kept ASR rows don't fit");
        copy_rows(g, keys.pointer, capacity, kept.keys.pointer, kept.rows, kept.rows);
        copy_rows(g, values.pointer, capacity, kept.values.pointer, kept.rows, kept.rows);
        position = kept.rows;
    }

    void step(const Gpu &g, const DecodeWeights &weights, const uint32_t *host_ids, int n,
              const half *audio, int span_start, int span_len, Token *out) {
        if (n > int(ids.count) || position + n > capacity) throw std::runtime_error("ASR KV capacity exceeded");
        const auto s = g.stream;
        g.write(ids.pointer, host_ids, n);
        embed_gather<<<n, threads, 0, s>>>(ids.pointer, weights.embedding.pointer, state.pointer, n, hidden);
        int first = std::max(span_start, position), last = std::min(span_start + span_len, position + n);
        if (first < last) {
            FAMILY_CUDA_CHECK(cudaMemcpyAsync(state.pointer + (first - position) * hidden,
                audio + (first - span_start) * hidden, (last - first) * hidden * sizeof(half),
                cudaMemcpyDeviceToDevice, s));
        }
        for (int layer = 0; layer < decoder_layers; ++layer) {
            const auto &w = weights.layers[layer];
            size_t cache_base = static_cast<size_t>(layer) * capacity * kv_width;
            half *kc = keys.pointer + cache_base, *vc = values.pointer + cache_base;
            rms_norm<<<n, threads, 0, s>>>(state.pointer, w.input_norm.pointer, norm.pointer, hidden, 1e-6f);
            to_float<<<grid(n * hidden), threads, 0, s>>>(norm.pointer, input.pointer, n * hidden);
            linear_half(g, w.q, input.pointer, q.pointer, n, hidden, hidden);
            linear_half(g, w.k, input.pointer, k.pointer, n, hidden, kv_width);
            linear_half(g, w.v, input.pointer, v.pointer, n, hidden, kv_width);
            rms_norm<<<n * heads, threads, 0, s>>>(q.pointer, w.q_norm.pointer, norm.pointer, dim, 1e-6f);
            asr_rope<<<grid(n * hidden), threads, 0, s>>>(norm.pointer, q_head.pointer, n, n, heads, 2, position, 0);
            rms_norm<<<n * kv_heads, threads, 0, s>>>(k.pointer, w.k_norm.pointer, norm.pointer, dim, 1e-6f);
            asr_rope<<<grid(n * kv_width), threads, 0, s>>>(norm.pointer, kc, n, capacity, kv_heads, 1, position, position);
            head_layout<half, false><<<grid(n * kv_width), threads, 0, s>>>(v.pointer,
                vc + position * dim, n, capacity, kv_heads, dim, 1);
            attention.run(g, q_head.pointer, kc, vc, mixed.pointer, n, position + n,
                          capacity, dim, kv_heads, 2, position);
            linear_half(g, w.out, mixed.pointer, projected.pointer, n, hidden, hidden);
            add_residual<<<grid(n * hidden), threads, 0, s>>>(projected.pointer, state.pointer, state.pointer, n * hidden);
            rms_norm<<<n, threads, 0, s>>>(state.pointer, w.post_norm.pointer, norm.pointer, hidden, 1e-6f);
            to_float<<<grid(n * hidden), threads, 0, s>>>(norm.pointer, input.pointer, n * hidden);
            linear_half(g, w.gate, input.pointer, gate.pointer, n, hidden, ffn);
            linear_half(g, w.up, input.pointer, up.pointer, n, hidden, ffn);
            swiglu_float<<<grid(n * ffn), threads, 0, s>>>(gate.pointer, up.pointer, product.pointer, n * ffn);
            linear_half(g, w.down, product.pointer, projected.pointer, n, ffn, hidden);
            add_residual<<<grid(n * hidden), threads, 0, s>>>(projected.pointer, state.pointer, state.pointer, n * hidden);
        }
        if (out) {
            rms_norm<<<1, threads, 0, s>>>(state.pointer + (n - 1) * hidden, weights.final_norm.pointer,
                                         norm.pointer, hidden, 1e-6f);
            to_float<<<grid(hidden), threads, 0, s>>>(norm.pointer, input.pointer, hidden);
            linear(g, weights.head, input.pointer, logits.pointer, 1, hidden, vocab);
            reduce_logits<<<logit_tiles, threads, 0, s>>>(logits.pointer, tiles.pointer, nullptr);
            reduce_logits<<<1, threads, 0, s>>>(nullptr, tiles.pointer, token.pointer);
            g.read(out, token.pointer, 1);
        }
        g.finish();
        position += n;
    }
};
} // namespace synapse_cuda_asr
