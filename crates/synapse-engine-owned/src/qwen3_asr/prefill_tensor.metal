// The prompt's matrix products on the matrix units that Apple's GPUs have
// since the M5 (family Apple10). Needs Metal 4, so it is a library of its own,
// and driver.m uses it in place of the kernel of the same name in
// prefill.metal.h. Bindings and results' places are the same; the additions
// run in another order, so results differ from that kernel in the last digits.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint Q8_BLOCK_BYTES = 34;
constant uint Q8_BLOCK_ELEMENTS = 32;
constant uint SIMDGROUPS = 4;
constant uint THREADS = SIMDGROUPS * 32;
// Match ASR_TENSOR_ROWS and ASR_PROJECTION_COLS in driver.m.
constant uint ROWS = 64;
constant uint COLS = 64;

enum PrefillOutput : uint { StoreHalf, StoreValue, AddResidual, StoreGate, ApplySwiGLU };

struct PrefillConfig {
    uint input_width, output_width, batch, mode;
    uint head_dim, capacity, position;
};

inline uint next_power_of_two(uint value) { return value <= 1 ? 1 : 1u << (32 - clz(value - 1)); }

kernel void asr_prefill_project(
    device half *input [[buffer(0)]],
    const device uchar *q8 [[buffer(1)]],
    device half *output [[buffer(2)]],
    const device half *residual [[buffer(3)]],
    device float *gate [[buffer(4)]],
    constant PrefillConfig &c [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t weights[COLS * Q8_BLOCK_ELEMENTS];
    threadgroup float scales[COLS];
    const uint first_col = group.x * COLS;
    const uint first_row = group.y * ROWS;
    const uint blocks = c.input_width / Q8_BLOCK_ELEMENTS;
    // A tile with fewer rows takes longer than a full one. The buffers hold a
    // power of two of rows, so rows past the batch can be read; their results
    // are dropped below.
    const int rows = min(ROWS, next_power_of_two(c.batch) - first_row);
    const array<int, 2> row_strides = {1, int(c.input_width)};
    const auto activations = [&](uint block) {
        return tensor(input + first_row * c.input_width + block * Q8_BLOCK_ELEMENTS,
                      dextents<int32_t, 2>(Q8_BLOCK_ELEMENTS, rows), row_strides);
    };
    auto columns = tensor(weights, dextents<int32_t, 2>(Q8_BLOCK_ELEMENTS, COLS), array<int, 2>({1, int(Q8_BLOCK_ELEMENTS)}));

    constexpr auto shape = matmul2d_descriptor(ROWS, COLS, Q8_BLOCK_ELEMENTS, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<SIMDGROUPS>> multiply;
    using Activations = decltype(activations(0));
    auto product = multiply.template get_destination_cooperative_tensor<Activations, decltype(columns), float>();
    auto sum = multiply.template get_destination_cooperative_tensor<Activations, decltype(columns), float>();
    const ushort count = sum.get_capacity();
    for (ushort i = 0; i < count; ++i) sum[i] = 0.0f;

    for (uint block = 0; block < blocks; ++block) {
        for (uint i = tid; i < COLS * 4; i += THREADS) {
            uint col = i / 4, part = i % 4;
            uint2 quant = uint2(0);
            float scale = 0.0f;
            if (first_col + col < c.output_width) {
                const device uchar *packed = q8 + ((first_col + col) * blocks + block) * Q8_BLOCK_BYTES;
                const device packed_uchar4 *source = reinterpret_cast<const device packed_uchar4 *>(packed + 2 + part * 8);
                quant = uint2(as_type<uint>(uchar4(source[0])), as_type<uint>(uchar4(source[1])));
                scale = float(*reinterpret_cast<const device half *>(packed));
            }
            *reinterpret_cast<threadgroup uint2 *>(weights + col * Q8_BLOCK_ELEMENTS + part * 8) = quant;
            if (part == 0) scales[col] = scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto rows_of_block = activations(block);
        multiply.run(rows_of_block, columns, product);
        for (ushort i = 0; i < count; ++i) sum[i] += product[i] * scales[sum.get_multidimensional_index(i)[0]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort i = 0; i < count; ++i) {
        const auto place = sum.get_multidimensional_index(i);
        const uint row = first_row + place[1], col = first_col + place[0];
        if (row >= c.batch || col >= c.output_width) continue;
        const uint index = row * c.output_width + col;
        const float value = sum[i];
        switch (c.mode) {
            case StoreValue:
                output[(col / c.head_dim * c.capacity + c.position + row) * c.head_dim + col % c.head_dim] = half(value);
                break;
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
}
