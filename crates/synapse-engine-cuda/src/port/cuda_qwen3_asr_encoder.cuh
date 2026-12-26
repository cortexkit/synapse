namespace synapse_cuda_asr {
struct AudioLinear {
    DeviceAllocation<half> weight, bias;
    void load(Upload &reader, int in, int out, bool has_bias = true) {
        reader.copy(weight, in * out);
        if (has_bias) reader.copy(bias, out);
    }
};

struct AudioNorm {
    DeviceAllocation<half> weight, bias;
    void load(Upload &reader) { reader.copy(weight, audio_width); reader.copy(bias, audio_width); }
};

struct AudioLayer {
    AudioNorm attention_norm, mlp_norm;
    AudioLinear q, k, v, out, up, down;
    void load(Upload &reader) {
        attention_norm.load(reader);
        mlp_norm.load(reader);
        for (auto *p : {&q, &k, &v, &out}) p->load(reader, audio_width, audio_width);
        up.load(reader, audio_width, audio_ffn);
        down.load(reader, audio_ffn, audio_width);
    }
};

struct AudioWeights {
    AudioLinear conv[3], conv_out, proj1, proj2;
    AudioLayer layers[audio_layers];
    AudioNorm last_norm;
    void load(Upload &reader) {
        conv[0].load(reader, 9, conv_channels);
        conv[1].load(reader, conv_channels * 9, conv_channels);
        conv[2].load(reader, conv_channels * 9, conv_channels);
        conv_out.load(reader, conv_channels * 16, audio_width, false);
        for (auto &layer : layers) layer.load(reader);
        last_norm.load(reader);
        proj1.load(reader, audio_width, audio_width);
        proj2.load(reader, audio_width, hidden);
    }
};

__device__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f)); }

__global__ void audio_bias(float *x, const half *bias, int n, int width, bool activate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float z = x[i] + (bias ? __half2float(bias[i % width]) : 0.0f);
    x[i] = activate ? gelu(z) : z;
}

void audio_linear(const Gpu &g, const AudioLinear &w, const float *x, float *y, int n,
                  int in, int out, DeviceAllocation<float> &expanded, bool activate = false) {
    int elements = in * out;
    if (static_cast<size_t>(elements) > expanded.count) throw std::runtime_error("ASR encoder weight scratch too small");
    to_float<<<grid(elements), threads, 0, g.stream>>>(w.weight.pointer, expanded.pointer, elements);
    g.linear(x, expanded.pointer, y, n, in, out, CUDA_R_32F);
    if (w.bias.pointer || activate) {
        audio_bias<<<grid(n * out), threads, 0, g.stream>>>(y, w.bias.pointer, n * out, out, activate);
    }
}

__global__ void audio_residual(const float *projected, float *state, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) state[i] += projected[i];
}

__global__ void audio_norm(const float *x, const half *weight, const half *bias, float *y) {
    int base = blockIdx.x * audio_width, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float mean_parts[threads / 32], variance_parts[threads / 32];
    float mean = 0.0f;
    for (int i = threadIdx.x; i < audio_width; i += threads) mean += x[base + i];
    mean = warp_sum(mean);
    if (!lane) mean_parts[warp] = mean;
    __syncthreads();
    mean = 0.0f;
    for (int i = 0; i < threads / 32; ++i) mean += mean_parts[i];
    mean /= audio_width;
    float variance = 0.0f;
    for (int i = threadIdx.x; i < audio_width; i += threads) {
        float delta = x[base + i] - mean;
        variance += delta * delta;
    }
    variance = warp_sum(variance);
    if (!lane) variance_parts[warp] = variance;
    __syncthreads();
    variance = 0.0f;
    for (int i = 0; i < threads / 32; ++i) variance += variance_parts[i];
    float inv = rsqrtf(variance / audio_width + 1e-5f);
    for (int i = threadIdx.x; i < audio_width; i += threads) {
        y[base + i] = (x[base + i] - mean) * inv * __half2float(weight[i]) + __half2float(bias[i]);
    }
}

__global__ void pad_mel(const float *x, float *y, int valid, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = i < valid ? x[i] : 0.0f;
}

// NHWC activations, but each im2col row follows the weight's [channel, freq,
// time] flattening. Padding is per convolution chunk, not per utterance.
__global__ void conv_columns(const float *x, float *y, int batch, int time, int freq, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int ot = (time + 1) / 2, of = (freq + 1) / 2;
    int inner = channels * 9, row = i / inner;
    if (row >= batch * ot * of) return;
    int dt = i % 3, df = i / 3 % 3, c = i / 9 % channels;
    int t = (row / of % ot) * 2 + dt - 1, f = (row % of) * 2 + df - 1;
    int b = row / (of * ot);
    y[i] = (t >= 0 && t < time && f >= 0 && f < freq)
        ? x[((b * time + t) * freq + f) * channels + c] : 0.0f;
}

__global__ void conv_flatten(const float *x, float *y, int valid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= valid * conv_channels * 16) return;
    int f = i % 16, c = i / 16 % conv_channels, t = i / (conv_channels * 16);
    // All but the last chunk contribute their complete set of rows.
    y[i] = x[(t * 16 + f) * conv_channels + c];
}

__global__ void audio_position(float *x, int count, int per_chunk) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int d = i % audio_width, pos = i / audio_width % per_chunk;
    const int half_width = audio_width / 2;
    const float theta = pos * expf(-logf(10000.0f) * (d % half_width) / (half_width - 1));
    const float pe = d < half_width ? sinf(theta) : cosf(theta);
    x[i] += pe;
}

constexpr int conv_batch = 8;
struct Convolution {
    DeviceAllocation<float> mel, patch, channel_a, channel_b;

    Convolution() : mel(conv_batch * conv_frames * 128),
        patch(conv_batch * 25 * 32 * conv_channels * 9),
        channel_a(conv_batch * 50 * 64 * conv_channels), channel_b(conv_batch * 25 * 32 * conv_channels) {}

    void run(const Gpu &gpu, const AudioWeights &w, const float *features, int frames, int padded,
             float *output, DeviceAllocation<float> &expanded) {
        int chunks = ceil_div(frames, conv_frames), full = ceil_div(padded, 8);
        int valid = (chunks - 1) * full + ceil_div(frames - (chunks - 1) * conv_frames, 8);
        gpu.write(mel.pointer, features, frames * 128);
        const auto s = gpu.stream;
        pad_mel<<<grid(chunks * padded * 128), threads, 0, s>>>(mel.pointer, channel_b.pointer,
            frames * 128, chunks * padded * 128);
        int freq = 128, time = padded, channels = 1;
        auto *src = channel_b.pointer;
        auto *dst = channel_a.pointer;
        for (const auto &conv : w.conv) {
            int rows = chunks * ceil_div(time, 2) * ceil_div(freq, 2), cols = channels * 9;
            conv_columns<<<grid(rows * cols), threads, 0, s>>>(src, patch.pointer, chunks, time, freq, channels);
            audio_linear(gpu, conv, patch.pointer, dst, rows, cols, conv_channels, expanded, true);
            std::swap(src, dst);
            time = ceil_div(time, 2);
            freq = ceil_div(freq, 2);
            channels = conv_channels;
        }
        int len = valid * conv_channels * 16;
        conv_flatten<<<grid(len), threads, 0, s>>>(src, patch.pointer, valid);
        audio_linear(gpu, w.conv_out, patch.pointer, output, valid, conv_channels * 16, audio_width, expanded);
        int n = valid * audio_width;
        audio_position<<<grid(n), threads, 0, s>>>(output, n, full);
        gpu.finish();
    }
};

// For frontend-over-30s, the CPU replay of full FP32 attention reached a
// minimum cosine of 0.99999999947 against the reference, versus 0.99903 with
// the f16 activation casts. Frame 178 was especially sensitive to cast points.
// Keep activations in FP32 through proj2. Weights stay f16 at rest; expand only
// the matrix being multiplied into shared request scratch.
struct Encoder {
    DeviceAllocation<float> state, norm, projection, qh, kh, vh, inner, mixed, expanded;
    Attention<float, CUDA_R_32F> attention;
    std::unique_ptr<Convolution> convolution;
    int tokens;

    explicit Encoder(int n) : state(n * audio_width), norm(encoder_tile * audio_width),
        projection(norm.count), qh(norm.count), kh(state.count), vh(state.count),
        inner(encoder_tile * audio_ffn), mixed(encoder_tile * hidden),
        expanded(audio_width * conv_channels * 16),
        attention(std::min(encoder_tile, n), std::min(encoder_tile, n), heads, audio_dim),
        convolution(new Convolution), tokens(n) {}

    void linear(const Gpu &g, const AudioLinear &w, const float *x, float *y, int n,
                int in, int out, bool activate = false) {
        audio_linear(g, w, x, y, n, in, out, expanded, activate);
    }

    void layer(const Gpu &g, const AudioLayer &w) {
        convolution.reset();
        // Build every key and value from the input to this layer, before any
        // tile overwrites its rows with the residual and FFN outputs.
        for (int start = 0; start < tokens; start += encoder_tile) {
            int n = std::min(encoder_tile, tokens - start), count = n * audio_width;
            const float *x = state.pointer + start * audio_width;
            audio_norm<<<n, threads, 0, g.stream>>>(x, w.attention_norm.weight.pointer, w.attention_norm.bias.pointer, norm.pointer);
            linear(g, w.k, norm.pointer, projection.pointer, n, audio_width, audio_width);
            head_layout<float, false><<<grid(count), threads, 0, g.stream>>>(projection.pointer,
                kh.pointer + start * audio_dim, n, tokens, heads, audio_dim, 1);
            linear(g, w.v, norm.pointer, projection.pointer, n, audio_width, audio_width);
            head_layout<float, false><<<grid(count), threads, 0, g.stream>>>(projection.pointer,
                vh.pointer + start * audio_dim, n, tokens, heads, audio_dim, 1);
        }
        for (int start = 0; start < tokens; start += encoder_tile) {
            int n = std::min(encoder_tile, tokens - start), count = n * audio_width;
            float *x = state.pointer + start * audio_width;
            audio_norm<<<n, threads, 0, g.stream>>>(x, w.attention_norm.weight.pointer, w.attention_norm.bias.pointer, norm.pointer);
            linear(g, w.q, norm.pointer, projection.pointer, n, audio_width, audio_width);
            head_layout<float, false><<<grid(count), threads, 0, g.stream>>>(projection.pointer, qh.pointer, n, n, heads, audio_dim, 1);
            // The model was trained with attention inside windows of eight
            // seconds, and a tile is one window. The `qwen-asr` package passes them
            // only to flash attention; its other paths drop them, and then long
            // recordings lose text or repeat themselves.
            attention.run(g, qh.pointer, kh.pointer + start * audio_dim, vh.pointer + start * audio_dim,
                mixed.pointer, n, n, tokens, audio_dim, heads, 1, -1);
            linear(g, w.out, mixed.pointer, projection.pointer, n, audio_width, audio_width);
            audio_residual<<<grid(count), threads, 0, g.stream>>>(projection.pointer, x, count);
            audio_norm<<<n, threads, 0, g.stream>>>(x, w.mlp_norm.weight.pointer, w.mlp_norm.bias.pointer, norm.pointer);
            linear(g, w.up, norm.pointer, inner.pointer, n, audio_width, audio_ffn, true);
            linear(g, w.down, inner.pointer, projection.pointer, n, audio_ffn, audio_width);
            audio_residual<<<grid(count), threads, 0, g.stream>>>(projection.pointer, x, count);
        }
        g.finish();
    }

    void finish(const Gpu &g, const AudioWeights &w, half *y, float *observe) {
        for (int start = 0; start < tokens; start += encoder_tile) {
            int n = std::min(encoder_tile, tokens - start);
            audio_norm<<<n, threads, 0, g.stream>>>(state.pointer + start * audio_width,
                w.last_norm.weight.pointer, w.last_norm.bias.pointer, norm.pointer);
            linear(g, w.proj1, norm.pointer, projection.pointer, n, audio_width, audio_width, true);
            linear(g, w.proj2, projection.pointer, mixed.pointer, n, audio_width, hidden);
            asr_to_half<<<grid(n * hidden), threads, 0, g.stream>>>(mixed.pointer, y + start * hidden, n * hidden);
            if (observe) {
                g.read(observe + start * hidden, mixed.pointer, n * hidden);
            }
        }
        g.finish();
    }
};
} // namespace synapse_cuda_asr
