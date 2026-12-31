#include <metal_stdlib>
using namespace metal;

constant uint Q8_BLOCK_BYTES = 34;
constant uint Q8_BLOCK_ELEMENTS = 32;
constant uint ASR_SIMD_WIDTH = 32;

#include "prefill.metal.h"
#include "attention.metal.h"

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

inline float asr_pack_sum(float partial, uint group) {
    float value = 0.0f;
    for (uint target = 0; target < 4; ++target) {
        float summed = simd_sum(group == target ? partial : 0.0f);
        if (group == target) value = summed;
    }
    return value;
}



// A row has a threadgroup of eight simdgroups to itself: every thread takes
// four neighbouring values at a time. Match ASR_NORM_THREADS in driver.m.
constant uint NORM_SIMDGROUPS = 8;
constant uint NORM_THREADS = NORM_SIMDGROUPS * ASR_SIMD_WIDTH;

// The factor of a row, from each thread's part of the sum of its squares.
inline float norm_scale(float partial, uint width, float epsilon, threadgroup float *sums, uint sg, uint lane) {
    float sum = simd_sum(partial);
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt(simd_sum(lane < NORM_SIMDGROUPS ? sums[lane] : 0.0f) / float(width) + epsilon);
}

kernel void asr_rmsnorm(
    const device half4 *input [[buffer(0)]],
    device half4 *output [[buffer(1)]],
    const device half4 *weight [[buffer(2)]],
    constant NormConfig &config [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[NORM_SIMDGROUPS];
    uint count = config.width / 4;
    input += row * count;
    output += row * count;
    float partial = 0.0f;
    for (uint i = tid; i < count; i += NORM_THREADS) {
        float4 value = float4(input[i]);
        partial += dot(value, value);
    }
    float scale = norm_scale(partial, config.width, config.epsilon, sums, sg, lane);
    for (uint i = tid; i < count; i += NORM_THREADS) output[i] = half4(float4(input[i]) * scale * float4(weight[i]));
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
    uint row = gid / ASR_SIMD_WIDTH / config.query_heads;
    uint head = gid / ASR_SIMD_WIDTH % config.query_heads;
    uint half_dim = config.head_dim / 2;
    query += row * config.query_heads * config.head_dim;
    key += row * config.kv_heads * config.head_dim;
    rope_cos += row * config.head_dim;
    rope_sin += row * config.head_dim;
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
            uint cache_start = (head * config.capacity + config.position + row) * config.head_dim;
            key_cache[cache_start + i] = first_rotated;
            key_cache[cache_start + half_dim + i] = second_rotated;
        }
    }
}

// Adds the residual in place, then writes the normalized row.
kernel void asr_residual_rmsnorm(
    device half4 *projection [[buffer(0)]],
    const device half4 *residual [[buffer(1)]],
    device half4 *normalized [[buffer(2)]],
    const device half4 *weight [[buffer(3)]],
    constant NormConfig &config [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[NORM_SIMDGROUPS];
    uint count = config.width / 4;
    projection += row * count;
    residual += row * count;
    normalized += row * count;
    float partial = 0.0f;
    for (uint i = tid; i < count; i += NORM_THREADS) {
        float4 value = float4(projection[i]) + float4(residual[i]);
        projection[i] = half4(value);
        partial += dot(value, value);
    }
    float scale = norm_scale(partial, config.width, config.epsilon, sums, sg, lane);
    for (uint i = tid; i < count; i += NORM_THREADS) normalized[i] = half4(float4(projection[i]) * scale * float4(weight[i]));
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
    uint group = lane / 8;
    uint sub_lane = lane % 8;
    // Head widths are multiples of four, so every simdgroup reaches the
    // same Q, K, or V branch while its four packs write distinct outputs.
    uint row = (gid / ASR_SIMD_WIDTH) * 4 + group;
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
