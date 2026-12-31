#include <metal_simdgroup_matrix>

// One threadgroup calculates 32 rows (positions) by 64 output columns. Its four
// simdgroups each hold a quarter of that as eight 8x8 sums. Every threadgroup
// reads its rows and its weights again, so a much smaller tile spends the time
// on reading; sixteen sums a simdgroup no longer fit into the registers.
// Match ASR_PROJECTION_ROWS, _COLS and _THREADS in driver.m.
constant uint PREFILL_ROW_TILES = 2;
constant uint PREFILL_COL_TILES = 4;
constant uint PREFILL_ROWS = 2 * PREFILL_ROW_TILES * 8;
constant uint PREFILL_COLS = 2 * PREFILL_COL_TILES * 8;
constant uint PREFILL_THREADS = 4 * ASR_SIMD_WIDTH;

enum PrefillOutput : uint { StoreHalf, StoreValue, AddResidual, StoreGate, ApplySwiGLU };

struct PrefillConfig {
    uint input_width, output_width, batch, mode;
    uint head_dim, capacity, position;
};

// Rows of an input and of a Q8_0 matrix are multiplied block by block. A block
// lies in threadgroup memory as 8x8 matrices, one after the other: first those
// of eight rows (or columns) along the block, then those of the next eight.
// Dequantization into float preserves the original half scale and signed byte
// product without rounding it to half before the multiply.
kernel void asr_prefill_project(
    const device half *input [[buffer(0)]],
    const device uchar *q8 [[buffer(1)]],
    device half *output [[buffer(2)]],
    const device half *residual [[buffer(3)]],
    device float *gate [[buffer(4)]],
    constant PrefillConfig &c [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float activations[PREFILL_ROWS * Q8_BLOCK_ELEMENTS];
    threadgroup float weights[PREFILL_COLS * Q8_BLOCK_ELEMENTS];
    threadgroup float products[4 * 64];
    const uint first_col = group.x * PREFILL_COLS;
    const uint first_row = group.y * PREFILL_ROWS;
    const uint sg_row = sg / 2 * PREFILL_ROW_TILES;
    const uint sg_col = sg % 2 * PREFILL_COL_TILES;
    const uint blocks = c.input_width / Q8_BLOCK_ELEMENTS;

    simdgroup_float8x8 sums[PREFILL_ROW_TILES * PREFILL_COL_TILES];
    #pragma unroll
    for (uint i = 0; i < PREFILL_ROW_TILES * PREFILL_COL_TILES; ++i) {
        sums[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint block = 0; block < blocks; ++block) {
        // Each step of these two loops moves eight neighbouring values.
        for (uint i = tid; i < PREFILL_COLS * 4; i += PREFILL_THREADS) {
            uint col = i / 4, part = i % 4;
            float4 low = float4(0.0f), high = float4(0.0f);
            if (first_col + col < c.output_width) {
                const device uchar *packed = q8 + ((first_col + col) * blocks + block) * Q8_BLOCK_BYTES;
                const device packed_char4 *quant = reinterpret_cast<const device packed_char4 *>(packed + 2 + part * 8);
                float scale = float(*reinterpret_cast<const device half *>(packed));
                low = float4(char4(quant[0])) * scale;
                high = float4(char4(quant[1])) * scale;
            }
            threadgroup float *column = weights + (col / 8 * 4 + part) * 64 + col % 8;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                column[j * 8] = low[j];
                column[(j + 4) * 8] = high[j];
            }
        }
        for (uint i = tid; i < PREFILL_ROWS * 4; i += PREFILL_THREADS) {
            uint row = i / 4, part = i % 4;
            half4 low = half4(0.0h), high = half4(0.0h);
            if (first_row + row < c.batch) {
                const device half4 *source = reinterpret_cast<const device half4 *>(
                    input + (first_row + row) * c.input_width + block * Q8_BLOCK_ELEMENTS + part * 8);
                low = source[0];
                high = source[1];
            }
            threadgroup float4 *target = reinterpret_cast<threadgroup float4 *>(
                activations + (row / 8 * 4 + part) * 64 + row % 8 * 8);
            target[0] = float4(low);
            target[1] = float4(high);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint part = 0; part < 4; ++part) {
            simdgroup_float8x8 a[PREFILL_ROW_TILES], w[PREFILL_COL_TILES];
            #pragma unroll
            for (uint r = 0; r < PREFILL_ROW_TILES; ++r) {
                simdgroup_load(a[r], activations + ((sg_row + r) * 4 + part) * 64, 8);
            }
            #pragma unroll
            for (uint k = 0; k < PREFILL_COL_TILES; ++k) {
                simdgroup_load(w[k], weights + ((sg_col + k) * 4 + part) * 64, 8);
            }
            #pragma unroll
            for (uint r = 0; r < PREFILL_ROW_TILES; ++r) {
                #pragma unroll
                for (uint k = 0; k < PREFILL_COL_TILES; ++k) {
                    thread simdgroup_float8x8 &sum = sums[r * PREFILL_COL_TILES + k];
                    simdgroup_multiply_accumulate(sum, a[r], w[k], sum);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *tile = products + sg * 64;
    #pragma unroll
    for (uint t = 0; t < PREFILL_ROW_TILES * PREFILL_COL_TILES; ++t) {
        simdgroup_store(sums[t], tile, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64; i += ASR_SIMD_WIDTH) {
            uint row = first_row + (sg_row + t / PREFILL_COL_TILES) * 8 + i / 8;
            uint col = first_col + (sg_col + t % PREFILL_COL_TILES) * 8 + i % 8;
            if (row >= c.batch || col >= c.output_width) continue;
            uint index = row * c.output_width + col;
            float value = tile[i];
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
