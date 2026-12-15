#include <metal_stdlib>
using namespace metal;

constant uint Q8_BLOCK_BYTES = 34;
constant uint Q8_BLOCK_ELEMENTS = 32;
constant uint ASR_SIMD_WIDTH = 32;

struct ResidualNormConfig {
    uint width;
    float epsilon;
};

struct NormConfig {
    uint width;
    float epsilon;
};



struct QkConfig {
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    float epsilon;
    uint capacity;
    uint position;
};

struct AttentionConfig {
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    uint capacity;
    uint position;
};



inline float asr_pack_sum(float partial, uint group) {
    float value = 0.0f;
    for (uint target = 0; target < 4; ++target) {
        float summed = simd_sum(group == target ? partial : 0.0f);
        if (group == target) value = summed;
    }
    return value;
}



inline void rmsnorm_body_simd(
    const device half *input,
    device half *output,
    const device half *weight,
    constant NormConfig &config,
    uint lane
) {
    float partial = 0.0f;
    for (uint i = lane; i < config.width; i += ASR_SIMD_WIDTH) {
        float value = (float)input[i];
        partial += value * value;
    }
    float sum = simd_sum(partial);
    float inv = rsqrt(sum / (float)config.width + config.epsilon);
    for (uint i = lane; i < config.width; i += ASR_SIMD_WIDTH) {
        output[i] = (half)((float)input[i] * inv * (float)weight[i]);
    }
}

kernel void asr_rmsnorm(
    const device half *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    const device half *weight [[buffer(2)]],
    constant NormConfig &config [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tid >= ASR_SIMD_WIDTH) return;
    rmsnorm_body_simd(input, output, weight, config, lane);
}



kernel void asr_qk_norm_rope(
    device half *query [[buffer(0)]],
    device half *key [[buffer(1)]],
    const device half *query_weight [[buffer(2)]],
    const device half *key_weight [[buffer(3)]],
    const device half *rope_cos [[buffer(4)]],
    const device half *rope_sin [[buffer(5)]],
    device half *key_cache [[buffer(6)]],
    constant QkConfig &config [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint head = gid / ASR_SIMD_WIDTH;
    uint half_dim = config.head_dim / 2;
    if (head < config.query_heads) {
        uint start = head * config.head_dim;
        float inv = 0.0f;
        if (lane == 0) {
            float sum = 0.0f;
            for (uint i = 0; i < config.head_dim; i += 4) {
                half4 q4 = *reinterpret_cast<const device half4 *>(query + start + i);
                float v0 = (float)q4.x;
                float v1 = (float)q4.y;
                float v2 = (float)q4.z;
                float v3 = (float)q4.w;
                sum += v0 * v0;
                sum += v1 * v1;
                sum += v2 * v2;
                sum += v3 * v3;
            }
            inv = rsqrt(sum / (float)config.head_dim + config.epsilon);
        }
        inv = simd_broadcast(inv, 0);
        for (uint i = lane; i < half_dim; i += ASR_SIMD_WIDTH) {
            half first = (half)((float)query[start + i] * inv * (float)query_weight[i]);
            half second = (half)((float)query[start + half_dim + i] * inv * (float)query_weight[half_dim + i]);
            half cosine = rope_cos[i];
            half sine = rope_sin[i];
            query[start + i] = (half)((half)(first * cosine) - (half)(second * sine));
            query[start + half_dim + i] = (half)((half)(second * cosine) + (half)(first * sine));
        }
    }
    if (head < config.kv_heads) {
        uint start = head * config.head_dim;
        float inv = 0.0f;
        if (lane == 0) {
            float sum = 0.0f;
            for (uint i = 0; i < config.head_dim; i += 4) {
                half4 k4 = *reinterpret_cast<const device half4 *>(key + start + i);
                float v0 = (float)k4.x;
                float v1 = (float)k4.y;
                float v2 = (float)k4.z;
                float v3 = (float)k4.w;
                sum += v0 * v0;
                sum += v1 * v1;
                sum += v2 * v2;
                sum += v3 * v3;
            }
            inv = rsqrt(sum / (float)config.head_dim + config.epsilon);
        }
        inv = simd_broadcast(inv, 0);
        for (uint i = lane; i < half_dim; i += ASR_SIMD_WIDTH) {
            half first = (half)((float)key[start + i] * inv * (float)key_weight[i]);
            half second = (half)((float)key[start + half_dim + i] * inv * (float)key_weight[half_dim + i]);
            half cosine = rope_cos[i];
            half sine = rope_sin[i];
            half first_rotated = (half)((half)(first * cosine) - (half)(second * sine));
            half second_rotated = (half)((half)(second * cosine) + (half)(first * sine));
            key[start + i] = first_rotated;
            key[start + half_dim + i] = second_rotated;
            uint cache_start = (head * config.capacity + config.position) * config.head_dim;
            key_cache[cache_start + i] = first_rotated;
            key_cache[cache_start + half_dim + i] = second_rotated;
        }
    }
}

kernel void asr_attention(
    const device half *query [[buffer(0)]],
    const device half *key_cache [[buffer(1)]],
    const device half *value_cache [[buffer(2)]],
    device half *output [[buffer(3)]],
    device float *scores [[buffer(4)]],
    constant AttentionConfig &config [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint query_head = gid / ASR_SIMD_WIDTH;
    uint lane = gid % ASR_SIMD_WIDTH;
    if (query_head >= config.query_heads) return;
    uint head_dim = config.head_dim;
    uint group = config.query_heads / config.kv_heads;
    uint kv_head = query_head / group;
    uint q_start = query_head * head_dim;
    uint score_start = query_head * config.capacity;
    float scale = 1.0f / sqrt((float)head_dim);

    // Each lane owns independent KV positions and computes each QK dot in the
    // reference serial order. Parallelizing across positions cannot change a
    // dot product's accumulation order; only the cheap softmax reductions stay
    // serial on lane zero below.
    for (uint position = lane; position <= config.position; position += ASR_SIMD_WIDTH) {
        float score = 0.0f;
        uint key_start = (kv_head * config.capacity + position) * head_dim;
        if ((head_dim & 3u) == 0u) {
            // One wide half4 load per four elements; the f32 accumulation
            // still adds each product in the original ascending serial order,
            // so the dot result is bit-identical to the scalar loop.
            for (uint i = 0; i < head_dim; i += 4) {
                half4 q4 = *reinterpret_cast<const device half4 *>(query + q_start + i);
                half4 k4 = *reinterpret_cast<const device half4 *>(key_cache + key_start + i);
                score += (float)q4.x * (float)k4.x;
                score += (float)q4.y * (float)k4.y;
                score += (float)q4.z * (float)k4.z;
                score += (float)q4.w * (float)k4.w;
            }
        } else {
            for (uint i = 0; i < head_dim; ++i) {
                score += (float)query[q_start + i] * (float)key_cache[key_start + i];
            }
        }
        scores[score_start + position] = score * scale;
    }
    simdgroup_barrier(mem_flags::mem_device);

    float maximum = -3.402823466e+38f;
    float denominator = 0.0f;
    if (lane == 0) {
        for (uint position = 0; position <= config.position; ++position) {
            maximum = max(maximum, scores[score_start + position]);
        }
        for (uint position = 0; position <= config.position; ++position) {
            denominator += exp(scores[score_start + position] - maximum);
        }
    }
    maximum = simd_broadcast(maximum, 0);
    denominator = simd_broadcast(denominator, 0);
    if (head_dim == ASR_SIMD_WIDTH * 4) {
        float result0 = 0.0f;
        float result1 = 0.0f;
        float result2 = 0.0f;
        float result3 = 0.0f;
        for (uint position = 0; position <= config.position; ++position) {
            uint value_start = (kv_head * config.capacity + position) * head_dim + lane;
            half probability = (half)(exp(scores[score_start + position] - maximum) / denominator);
            result0 += (float)probability * (float)value_cache[value_start];
            result1 += (float)probability * (float)value_cache[value_start + ASR_SIMD_WIDTH];
            result2 += (float)probability * (float)value_cache[value_start + ASR_SIMD_WIDTH * 2];
            result3 += (float)probability * (float)value_cache[value_start + ASR_SIMD_WIDTH * 3];
        }
        output[q_start + lane] = (half)result0;
        output[q_start + lane + ASR_SIMD_WIDTH] = (half)result1;
        output[q_start + lane + ASR_SIMD_WIDTH * 2] = (half)result2;
        output[q_start + lane + ASR_SIMD_WIDTH * 3] = (half)result3;
    } else {
        for (uint i = lane; i < head_dim; i += ASR_SIMD_WIDTH) {
            float result = 0.0f;
            for (uint position = 0; position <= config.position; ++position) {
                uint value_index = (kv_head * config.capacity + position) * head_dim + i;
                half probability = (half)(exp(scores[score_start + position] - maximum) / denominator);
                result += (float)probability * (float)value_cache[value_index];
            }
            output[q_start + i] = (half)result;
        }
    }
}



kernel void asr_residual_rmsnorm(
    device half *projection [[buffer(0)]],
    const device half *residual [[buffer(1)]],
    device half *normalized [[buffer(2)]],
    const device half *weight [[buffer(3)]],
    constant ResidualNormConfig &config [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tid >= ASR_SIMD_WIDTH) return;
    // Lane zero keeps the residual-add sum-of-squares in the original
    // ascending element order; no single reduction is split. The independent
    // per-element residual store and normalize outputs are then divided across
    // the simdgroup, and every stored half is bit-identical to the one-thread
    // version because the same float expression produces it.
    float inv = 0.0f;
    if (lane == 0) {
        float sum = 0.0f;
        uint i = 0;
        for (; i + 4 <= config.width; i += 4) {
            half4 projection_values = *(const device half4 *)(projection + i);
            half4 residual_values = *(const device half4 *)(residual + i);
            float value0 = (float)projection_values[0] + (float)residual_values[0];
            float value1 = (float)projection_values[1] + (float)residual_values[1];
            float value2 = (float)projection_values[2] + (float)residual_values[2];
            float value3 = (float)projection_values[3] + (float)residual_values[3];
            sum += value0 * value0;
            sum += value1 * value1;
            sum += value2 * value2;
            sum += value3 * value3;
        }
        for (; i < config.width; ++i) {
            float value = (float)projection[i] + (float)residual[i];
            sum += value * value;
        }
        inv = rsqrt(sum / (float)config.width + config.epsilon);
    }
    // Lane zero's reads all retire before any lane republishes projection.
    threadgroup_barrier(mem_flags::mem_device);
    // Only lane zero holds a non-zero inverse norm, so the maximum is an exact
    // bit-preserving broadcast.
    inv = simd_max(inv);
    uint vector_width = config.width & ~3u;
    for (uint i = lane * 4; i + 4 <= config.width; i += ASR_SIMD_WIDTH * 4) {
        half4 projection_values = *(const device half4 *)(projection + i);
        half4 residual_values = *(const device half4 *)(residual + i);
        half4 weight_values = *(const device half4 *)(weight + i);
        half4 updated;
        updated[0] = (half)((float)projection_values[0] + (float)residual_values[0]);
        updated[1] = (half)((float)projection_values[1] + (float)residual_values[1]);
        updated[2] = (half)((float)projection_values[2] + (float)residual_values[2]);
        updated[3] = (half)((float)projection_values[3] + (float)residual_values[3]);
        *(device half4 *)(projection + i) = updated;
        half4 normalized_values;
        normalized_values[0] = (half)((float)updated[0] * inv * (float)weight_values[0]);
        normalized_values[1] = (half)((float)updated[1] * inv * (float)weight_values[1]);
        normalized_values[2] = (half)((float)updated[2] * inv * (float)weight_values[2]);
        normalized_values[3] = (half)((float)updated[3] * inv * (float)weight_values[3]);
        *(device half4 *)(normalized + i) = normalized_values;
    }
    for (uint i = vector_width + lane; i < config.width; i += ASR_SIMD_WIDTH) {
        half value = (half)((float)projection[i] + (float)residual[i]);
        projection[i] = value;
        normalized[i] = (half)((float)value * inv * (float)weight[i]);
    }
}

struct BatchQkvConfig {
    uint input_width;
    uint query_width;
    uint kv_width;
    uint head_dim;
    uint capacity;
    uint position;   // position of batch column 0
    uint batch;      // K columns
};

struct BatchMatvecConfig {
    uint input_width;
    uint output_width;
    uint add_residual;
    uint batch;
};


// Blocks start every 34 bytes, so their signed values are not all aligned to
// a four-byte vector boundary.
template <uint N>
inline void matrix_dot_q8_chunk_batch_n(
    const device half *inputs,
    uint input_width,
    uint col,
    const device uchar *block_q8,
    uint lane_start,
    thread float (&partials)[N]
) {
    const device half *scale = (const device half *)block_q8;
    const device char *values = (const device char *)((const device uchar *)scale + 2);
    char4 quant_values = *(const device packed_char4 *)(values + lane_start);
    float dequant_scale = (float)scale[0];
    float4 quant_float = float4(quant_values);
    for (uint k = 0; k < N; ++k) {
        half4 input_values = *(const device half4 *)(inputs + (uint64_t)k * input_width + col + lane_start);
        float4 products = float4(input_values) * quant_float * dequant_scale;
        partials[k] += (float)products[0] + (float)products[1] + (float)products[2] + (float)products[3];
    }
}

// Q8 mat-mat partial for one (row, sub-lane) across N columns: walk the row's
// blocks once, sharing each weight load across N positions. The compile-time
// column count lets the compiler keep the separate accumulators in registers.
template <uint N>
inline void matrix_dot_q8_partial_batch_n(
    const device half *inputs,
    uint input_width,
    const device uchar *q8,
    uint row,
    uint sub_lane,
    thread float (&partials)[N]
) {
    for (uint k = 0; k < N; ++k) partials[k] = 0.0f;
    uint lane_start = sub_lane * 4;
    uint block_count = input_width / Q8_BLOCK_ELEMENTS;
    const device uchar *row_q8 = q8 + row * block_count * Q8_BLOCK_BYTES;
    uint col = 0;
    uint block = 0;
    for (; block + 4 <= block_count; block += 4) {
        matrix_dot_q8_chunk_batch_n<N>(inputs, input_width, col, row_q8, lane_start, partials);
        matrix_dot_q8_chunk_batch_n<N>(inputs, input_width, col + Q8_BLOCK_ELEMENTS, row_q8 + Q8_BLOCK_BYTES, lane_start, partials);
        matrix_dot_q8_chunk_batch_n<N>(inputs, input_width, col + Q8_BLOCK_ELEMENTS * 2, row_q8 + Q8_BLOCK_BYTES * 2, lane_start, partials);
        matrix_dot_q8_chunk_batch_n<N>(inputs, input_width, col + Q8_BLOCK_ELEMENTS * 3, row_q8 + Q8_BLOCK_BYTES * 3, lane_start, partials);
        col += Q8_BLOCK_ELEMENTS * 4;
        row_q8 += Q8_BLOCK_BYTES * 4;
    }
    for (; block < block_count; ++block) {
        matrix_dot_q8_chunk_batch_n<N>(inputs, input_width, col, row_q8, lane_start, partials);
        col += Q8_BLOCK_ELEMENTS;
        row_q8 += Q8_BLOCK_BYTES;
    }
}


template <uint N>
inline void asr_qkv_matvec_batch_body(
    const device half *input,
    device half *query,
    device half *key,
    device half *value_cache,
    const device uchar *q_q8,
    const device uchar *k_q8,
    const device uchar *v_q8,
    constant BatchQkvConfig &config,
    uint gid
) {
    uint batch = config.batch;
    uint lane = gid % ASR_SIMD_WIDTH;
    uint row = gid / ASR_SIMD_WIDTH;
    uint group = lane / 8;
    uint sub_lane = lane % 8;
    uint total_rows = config.query_width + 2 * config.kv_width;
    if (row >= total_rows) return;
    if (row < config.query_width) {
        float partials[N];
        matrix_dot_q8_partial_batch_n<N>(input, config.input_width, q_q8, row, sub_lane, partials);
        for (uint k = 0; k < N; ++k) {
            float result = asr_pack_sum(partials[k], group);
            if (sub_lane == 0 && k < batch) query[(uint64_t)k * config.query_width + row] = (half)result;
        }
        return;
    }
    row -= config.query_width;
    if (row < config.kv_width) {
        float partials[N];
        matrix_dot_q8_partial_batch_n<N>(input, config.input_width, k_q8, row, sub_lane, partials);
        for (uint k = 0; k < N; ++k) {
            float result = asr_pack_sum(partials[k], group);
            if (sub_lane == 0 && k < batch) key[(uint64_t)k * config.kv_width + row] = (half)result;
        }
        return;
    }
    row -= config.kv_width;
    float partials[N];
    matrix_dot_q8_partial_batch_n<N>(input, config.input_width, v_q8, row, sub_lane, partials);
    uint head = row / config.head_dim;
    uint dimension = row % config.head_dim;
    for (uint k = 0; k < N; ++k) {
        float result = asr_pack_sum(partials[k], group);
        if (sub_lane == 0 && k < batch) {
            value_cache[(head * config.capacity + config.position + k) * config.head_dim + dimension] = (half)result;
        }
    }
}

kernel void asr_qkv_matvec_batch(
    const device half *input [[buffer(0)]],
    device half *query [[buffer(1)]],
    device half *key [[buffer(2)]],
    device half *value_cache [[buffer(3)]],
    const device uchar *q_q8 [[buffer(4)]],
    const device uchar *k_q8 [[buffer(5)]],
    const device uchar *v_q8 [[buffer(6)]],
    constant BatchQkvConfig &config [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    uint b = config.batch;
    if (b <= 1) {
        asr_qkv_matvec_batch_body<1>(input, query, key, value_cache, q_q8, k_q8, v_q8, config, gid);
    } else if (b <= 2) {
        asr_qkv_matvec_batch_body<2>(input, query, key, value_cache, q_q8, k_q8, v_q8, config, gid);
    } else if (b <= 4) {
        asr_qkv_matvec_batch_body<4>(input, query, key, value_cache, q_q8, k_q8, v_q8, config, gid);
    } else if (b <= 8) {
        asr_qkv_matvec_batch_body<8>(input, query, key, value_cache, q_q8, k_q8, v_q8, config, gid);
    } else {
        asr_qkv_matvec_batch_body<16>(input, query, key, value_cache, q_q8, k_q8, v_q8, config, gid);
    }
}

template <uint N>
inline void asr_matvec_residual_batch_body(
    const device half *input,
    const device half *residual,
    device half *output,
    const device uchar *q8,
    constant BatchMatvecConfig &config,
    uint gid
) {
    uint batch = config.batch;
    uint lane = gid % ASR_SIMD_WIDTH;
    uint group = lane / 8;
    uint sub_lane = lane % 8;
    uint row_base = (gid / ASR_SIMD_WIDTH) * 4;
    if (row_base >= config.output_width) return;
    uint row = row_base + group;
    float partials[N];
    if (row < config.output_width) {
        matrix_dot_q8_partial_batch_n<N>(input, config.input_width, q8, row, sub_lane, partials);
    } else {
        for (uint k = 0; k < N; ++k) partials[k] = 0.0f;
    }
    for (uint k = 0; k < N; ++k) {
        float value = asr_pack_sum(partials[k], group);
        if (sub_lane == 0 && row < config.output_width && k < batch) {
            float with_residual = value + (config.add_residual != 0 ? (float)residual[(uint64_t)k * config.output_width + row] : 0.0f);
            output[(uint64_t)k * config.output_width + row] = (half)with_residual;
        }
    }
}

kernel void asr_matvec_residual_batch(
    const device half *input [[buffer(0)]],
    const device half *residual [[buffer(1)]],
    device half *output [[buffer(2)]],
    const device uchar *q8 [[buffer(3)]],
    constant BatchMatvecConfig &config [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint b = config.batch;
    if (b <= 1) {
        asr_matvec_residual_batch_body<1>(input, residual, output, q8, config, gid);
    } else if (b <= 2) {
        asr_matvec_residual_batch_body<2>(input, residual, output, q8, config, gid);
    } else if (b <= 4) {
        asr_matvec_residual_batch_body<4>(input, residual, output, q8, config, gid);
    } else if (b <= 8) {
        asr_matvec_residual_batch_body<8>(input, residual, output, q8, config, gid);
    } else {
        asr_matvec_residual_batch_body<16>(input, residual, output, q8, config, gid);
    }
}

template <uint N>
inline void asr_gate_up_swiglu_batch_body(
    const device half *input,
    device half *output,
    const device uchar *gate_q8,
    const device uchar *up_q8,
    constant BatchMatvecConfig &config,
    uint gid
) {
    uint batch = config.batch;
    uint lane = gid % ASR_SIMD_WIDTH;
    uint group = lane / 8;
    uint sub_lane = lane % 8;
    uint row_base = (gid / ASR_SIMD_WIDTH) * 4;
    if (row_base >= config.output_width) return;
    uint row = row_base + group;
    float gate_partials[N];
    float up_partials[N];
    if (row < config.output_width) {
        matrix_dot_q8_partial_batch_n<N>(input, config.input_width, gate_q8, row, sub_lane, gate_partials);
        matrix_dot_q8_partial_batch_n<N>(input, config.input_width, up_q8, row, sub_lane, up_partials);
    } else {
        for (uint k = 0; k < N; ++k) {
            gate_partials[k] = 0.0f;
            up_partials[k] = 0.0f;
        }
    }
    for (uint k = 0; k < N; ++k) {
        float gate = asr_pack_sum(gate_partials[k], group);
        float up = asr_pack_sum(up_partials[k], group);
        if (sub_lane == 0 && row < config.output_width && k < batch) {
            output[(uint64_t)k * config.output_width + row] = (half)((gate / (1.0f + exp(-gate))) * up);
        }
    }
}

kernel void asr_gate_up_swiglu_batch(
    const device half *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    const device uchar *gate_q8 [[buffer(2)]],
    const device uchar *up_q8 [[buffer(3)]],
    constant BatchMatvecConfig &config [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint b = config.batch;
    if (b <= 1) {
        asr_gate_up_swiglu_batch_body<1>(input, output, gate_q8, up_q8, config, gid);
    } else if (b <= 2) {
        asr_gate_up_swiglu_batch_body<2>(input, output, gate_q8, up_q8, config, gid);
    } else if (b <= 4) {
        asr_gate_up_swiglu_batch_body<4>(input, output, gate_q8, up_q8, config, gid);
    } else if (b <= 8) {
        asr_gate_up_swiglu_batch_body<8>(input, output, gate_q8, up_q8, config, gid);
    } else {
        asr_gate_up_swiglu_batch_body<16>(input, output, gate_q8, up_q8, config, gid);
    }
}

// The head is needed only for the last position in the final prefill chunk,
// and for each single-token continuation step.
kernel void asr_lm_head(
    const device half *input [[buffer(0)]],
    device float *logits [[buffer(1)]],
    const device uchar *q8 [[buffer(2)]],
    constant uint2 &widths [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint lane = gid % ASR_SIMD_WIDTH;
    uint group = lane / 8;
    uint sub_lane = lane % 8;
    uint row_base = (gid / ASR_SIMD_WIDTH) * 4;
    if (row_base >= widths.y) return;
    uint row = row_base + group;
    float partial[1] = {0.0f};
    if (row < widths.y) matrix_dot_q8_partial_batch_n<1>(input, widths.x, q8, row, sub_lane, partial);
    float value = asr_pack_sum(partial[0], group);
    if (sub_lane == 0 && row < widths.y) logits[row] = value;
}


// Gather a row for each text position. Audio rows bypass this kernel.
kernel void asr_gather(
    const device half *embeddings [[buffer(0)]],
    const device uint *ids [[buffer(1)]],
    device half *rows [[buffer(2)]],
    constant uint &hidden [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    rows[gid] = embeddings[(uint64_t)ids[gid / hidden] * hidden + gid % hidden];
}
