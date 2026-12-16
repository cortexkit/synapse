#include <metal_simdgroup_matrix>

constant uint PREFILL_OUTPUT_TILE = 16;
constant uint PREFILL_ROW_TILE = 64;
constant uint PREFILL_MAX_ROWS = 512;

enum PrefillOutput : uint { StoreHalf, StoreValue, AddResidual, StoreGate, ApplySwiGLU };

struct PrefillConfig {
    uint input_width, output_width, batch, mode;
    uint head_dim, capacity, position;
};

template <uint TILES>
inline void prefill_project(
    const device half *input,
    const device uchar *q8,
    device half *output,
    const device half *residual,
    device float *gate,
    constant PrefillConfig &c,
    threadgroup float *a,
    threadgroup float *w,
    threadgroup float *products,
    uint first_col,
    uint tid,
    uint sg,
    uint lane
) {
    simdgroup_float8x8 sum0[TILES], sum1[TILES];
    #pragma unroll
    for (uint tile = 0; tile < TILES; ++tile) {
        sum0[tile] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        sum1[tile] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // One threadgroup owns these output channels for the entire chunk. Each
    // Q8 block is loaded once and kept in threadgroup memory while all rows
    // use it. Dequantization into float preserves the original half scale and
    // signed byte product without rounding it to half before the multiply.
    uint blocks = c.input_width / Q8_BLOCK_ELEMENTS;
    for (uint block = 0; block < blocks; ++block) {
        if (tid < PREFILL_OUTPUT_TILE * 8) {
            uint col = tid / 8;
            uint k4 = tid % 8 * 4;
            char4 quant = char4(0);
            float scale = 0.0f;
            if (first_col + col < c.output_width) {
                const device uchar *packed = q8 + ((first_col + col) * blocks + block) * Q8_BLOCK_BYTES;
                quant = *reinterpret_cast<const device packed_char4 *>(packed + 2 + k4);
                if (k4 == 0) scale = float(*reinterpret_cast<const device half *>(packed));
            }
            float4 weight = float4(quant) * simd_shuffle(scale, ushort(lane & ~7u));
            for (uint j = 0; j < 4; ++j) w[(k4 + j) * PREFILL_OUTPUT_TILE + col] = weight[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < Q8_BLOCK_ELEMENTS; k += 8) {
            for (uint i = tid; i < TILES * PREFILL_ROW_TILE * 8; i += 256) {
                uint row = i / 8;
                a[i] = row < c.batch ? float(input[row * c.input_width + block * 32 + k + i % 8]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 b0, b1;
            simdgroup_load(b0, w + k * PREFILL_OUTPUT_TILE, PREFILL_OUTPUT_TILE);
            simdgroup_load(b1, w + k * PREFILL_OUTPUT_TILE + 8, PREFILL_OUTPUT_TILE);
            #pragma unroll
            for (uint tile = 0; tile < TILES; ++tile) {
                simdgroup_float8x8 activation;
                simdgroup_load(activation, a + (tile * PREFILL_ROW_TILE + sg * 8) * 8, 8);
                simdgroup_multiply_accumulate(sum0[tile], activation, b0, sum0[tile]);
                simdgroup_multiply_accumulate(sum1[tile], activation, b1, sum1[tile]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *tile_out = products + sg * 8 * PREFILL_OUTPUT_TILE;
    #pragma unroll
    for (uint tile = 0; tile < TILES; ++tile) {
        simdgroup_store(sum0[tile], tile_out, PREFILL_OUTPUT_TILE);
        simdgroup_store(sum1[tile], tile_out + 8, PREFILL_OUTPUT_TILE);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 8 * PREFILL_OUTPUT_TILE; i += ASR_SIMD_WIDTH) {
            uint col = first_col + i % PREFILL_OUTPUT_TILE;
            uint row = tile * PREFILL_ROW_TILE + sg * 8 + i / PREFILL_OUTPUT_TILE;
            if (row >= c.batch || col >= c.output_width) continue;
            uint index = row * c.output_width + col;
            float value = tile_out[i];
            switch (c.mode) {
                case StoreValue: {
                    uint head = col / c.head_dim;
                    uint dim = col % c.head_dim;
                    output[(head * c.capacity + c.position + row) * c.head_dim + dim] = half(value);
                    break;
                }
                case AddResidual: output[index] = half(value + float(residual[index])); break;
                case StoreGate: gate[index] = value; break;
                case ApplySwiGLU: {
                    float g = gate[index];
                    output[index] = half((g / (1.0f + exp(-g))) * value);
                    break;
                }
                default: output[index] = half(value); break;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void asr_prefill_project(
    const device half *input [[buffer(0)]],
    const device uchar *q8 [[buffer(1)]],
    device half *output [[buffer(2)]],
    const device half *residual [[buffer(3)]],
    device float *gate [[buffer(4)]],
    constant PrefillConfig &c [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float activations[PREFILL_MAX_ROWS * 8];
    threadgroup float weights[Q8_BLOCK_ELEMENTS * PREFILL_OUTPUT_TILE];
    threadgroup float products[PREFILL_ROW_TILE * PREFILL_OUTPUT_TILE];
    uint col = group * PREFILL_OUTPUT_TILE;
    if (c.batch <= 64) prefill_project<1>(input, q8, output, residual, gate, c, activations, weights, products, col, tid, sg, lane);
    else if (c.batch <= 128) prefill_project<2>(input, q8, output, residual, gate, c, activations, weights, products, col, tid, sg, lane);
    else if (c.batch <= 256) prefill_project<4>(input, q8, output, residual, gate, c, activations, weights, products, col, tid, sg, lane);
    else prefill_project<8>(input, q8, output, residual, gate, c, activations, weights, products, col, tid, sg, lane);
}
