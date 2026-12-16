#include <cublas_v2.h>
#include "parakeet_allocation_meter.h"

namespace synapse_cuda_asr {
// Set only while one model serially creates weights or request scratch. A
// buffer remembers its owner so destruction works outside the allocation scope.
thread_local ParakeetAllocationMeter *active_meter = nullptr;
thread_local bool sizing_only = false;
struct CountAllocations {
    ParakeetAllocationMeter *previous;
    bool previous_sizing;
    explicit CountAllocations(ParakeetAllocationMeter &meter, bool sizing = false)
        : previous(active_meter), previous_sizing(sizing_only) {
        active_meter = &meter;
        sizing_only = sizing;
    }
    ~CountAllocations() { active_meter = previous; sizing_only = previous_sizing; }
};

template <class T>
struct DeviceAllocation : synapse_cuda_family::DeviceAllocation<T> {
    using Base = synapse_cuda_family::DeviceAllocation<T>;
    ParakeetAllocationMeter *owner = nullptr;
    DeviceAllocation() = default;
    explicit DeviceAllocation(size_t elements) { allocate(elements); }
    DeviceAllocation(DeviceAllocation &&) = delete;
    DeviceAllocation &operator=(DeviceAllocation &&) = delete;
    ~DeviceAllocation() { reset(); }
    void allocate(size_t elements) {
        reset();
        if (!active_meter) throw std::logic_error("CUDA ASR allocation outside the model scope");
        if (sizing_only) this->count = elements;
        else Base::allocate(elements);
        owner = active_meter;
        owner->allocate(elements * sizeof(T));
    }
    void reset() {
        if (owner) owner->release(this->count * sizeof(T));
        owner = nullptr;
        Base::reset();
    }
};

constexpr int threads = 128;
constexpr int hidden = 2048, vocab = 151936, ffn = 6144, dim = 128;
constexpr int heads = 16, kv_heads = 8, kv_width = kv_heads * dim, decoder_layers = 28;
constexpr int audio_width = 1024, audio_ffn = 4096, audio_dim = 64, audio_layers = 24;
constexpr int conv_channels = 480, conv_frames = 100, encoder_tile = 104;
constexpr int prefill_chunk = 512;

inline int grid(int n) { return (n + threads - 1) / threads; }
inline int ceil_div(int n, int d) { return (n + d - 1) / d; }

struct Gpu {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int device = 0;

    Gpu() {
        FAMILY_CUDA_CHECK(cudaGetDevice(&device));
        FAMILY_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try {
            FAMILY_CUBLAS_CHECK(cublasCreate(&blas));
            FAMILY_CUBLAS_CHECK(cublasSetStream(blas, stream));
            FAMILY_CUBLAS_CHECK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        } catch (...) {
            if (blas) cublasDestroy(blas);
            cudaStreamDestroy(stream);
            throw;
        }
    }
    ~Gpu() { cublasDestroy(blas); cudaStreamDestroy(stream); }
    void bind() const { FAMILY_CUDA_CHECK(cudaSetDevice(device)); }
    void finish() const {
        FAMILY_CUDA_CHECK(cudaGetLastError());
        FAMILY_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    template <class T>
    void write(T *dst, const void *src, size_t count) const {
        FAMILY_CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    template <class T>
    void read(T *dst, const T *src, size_t count) const {
        FAMILY_CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    // Row-major X * W^T via its column-major transpose. FP32 output lets bias
    // and softmax scaling happen before the next f16 rounding boundary.
    void linear(const void *x, const void *w, float *y, int n, int in, int out,
                cudaDataType_t dtype) const {
        const float one = 1.0f, zero = 0.0f;
        FAMILY_CUBLAS_CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in,
            &one, w, dtype, in, x, dtype, in, &zero, y, CUDA_R_32F, out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
};

__global__ void asr_to_half(const float *x, half *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// Transpose between frame-major and head-major matrices. For grouped-query
// attention, put heads sharing a KV head in separate strided-batched GEMMs.
template <class T, bool Restore>
__global__ void head_layout(const T *x, T *y, int rows, int pitch, int count, int width, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * count * width) return;
    int d = i % width, h = i / width % count, r = i / (width * count);
    int plane = (h % groups) * (count / groups) + h / groups;
    int j = (plane * pitch + r) * width + d;
    if (Restore) y[i] = x[j];
    else y[j] = x[i];
}

template <class T>
__global__ void attention_softmax(const float *x, T *y, int rows, int keys, int past, float scale) {
    int end = past < 0 ? keys : past + blockIdx.x % rows + 1;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float *row = x + static_cast<size_t>(blockIdx.x) * keys;
    T *output = y + static_cast<size_t>(blockIdx.x) * keys;
    __shared__ float maxima[threads / 32], sums[threads / 32];
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < end; i += threads) m = fmaxf(m, row[i] * scale);
    m = warp_max(m);
    if (!lane) maxima[warp] = m;
    __syncthreads();
    m = -FLT_MAX;
    for (int i = 0; i < threads / 32; ++i) m = fmaxf(m, maxima[i]);
    float s = 0.0f;
    for (int i = threadIdx.x; i < end; i += threads) s += expf(row[i] * scale - m);
    s = warp_sum(s);
    if (!lane) sums[warp] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < threads / 32; ++i) s += sums[i];
    for (int i = threadIdx.x; i < keys; i += threads) {
        store_value(output, i, i < end ? expf(row[i] * scale - m) / s : 0.0f);
    }
}

template <class T, cudaDataType_t dtype>
struct Attention {
    DeviceAllocation<float> scores, by_head;
    DeviceAllocation<T> probability;

    Attention(int q, int k, int count, int width, int single_row_keys = 0)
        : scores(std::max(static_cast<size_t>(q) * k, static_cast<size_t>(single_row_keys)) * count),
          by_head(q * count * width),
          probability(scores.count) {}

    void run(const Gpu &gpu, const T *q, const T *k, const T *v, float *y,
             int rows, int keys, int pitch, int width, int k_heads, int groups, int past) {
        const float one = 1.0f, zero = 0.0f;
        const int qstride = rows * width, kstride = pitch * width, sstride = rows * keys;
        for (int g = 0; g < groups; ++g) {
            const int h = g * k_heads;
            FAMILY_CUBLAS_CHECK(cublasGemmStridedBatchedEx(gpu.blas, CUBLAS_OP_T, CUBLAS_OP_N,
                keys, rows, width, &one, k, dtype, width, kstride,
                q + h * qstride, dtype, width, qstride, &zero,
                scores.pointer + h * sstride, CUDA_R_32F, keys, sstride, k_heads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        int q_heads = k_heads * groups;
        attention_softmax<T><<<rows * q_heads, threads, 0, gpu.stream>>>(
            scores.pointer, probability.pointer, rows, keys, past, 1.0f / std::sqrt(float(width)));
        for (int g = 0; g < groups; ++g) {
            const int h = g * k_heads;
            FAMILY_CUBLAS_CHECK(cublasGemmStridedBatchedEx(gpu.blas, CUBLAS_OP_N, CUBLAS_OP_N,
                width, rows, keys, &one, v, dtype, width, kstride,
                probability.pointer + h * sstride, dtype, keys, sstride, &zero,
                by_head.pointer + h * qstride, CUDA_R_32F, width, qstride, k_heads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        head_layout<float, true><<<grid(rows * q_heads * width), threads, 0, gpu.stream>>>(
            by_head.pointer, y, rows, rows, q_heads, width, groups);
    }
};

struct HostTensor { const uint8_t *data; size_t bytes; };

struct Upload {
    const Gpu &gpu;
    const HostTensor *next, *end;
    Upload(const Gpu &g, const HostTensor *tensors, size_t length) : gpu(g), next(tensors), end(tensors + length) {}

    const uint8_t *take(size_t bytes) {
        if (next == end || next->bytes != bytes) throw std::runtime_error("ASR tensor inventory mismatch");
        return (next++)->data;
    }
    template <class T>
    void copy(DeviceAllocation<T> &out, size_t count) {
        const uint8_t *src = take(count * sizeof(T));
        out.allocate(count);
        gpu.write(out.pointer, src, count);
    }
    void norm(DeviceAllocation<float> &out, int width) {
        const uint8_t *src = take(width * sizeof(half));
        std::vector<half> bits(width);
        std::memcpy(bits.data(), src, width * sizeof(half));
        std::vector<float> fp32(width);
        for (int i = 0; i < width; ++i) fp32[i] = __half2float(bits[i]);
        out.allocate(width);
        gpu.write(out.pointer, fp32.data(), width);
        gpu.finish();
    }
    void finish() const {
        gpu.finish();
        if (next != end) throw std::runtime_error("extra ASR tensors");
    }
};
} // namespace synapse_cuda_asr
