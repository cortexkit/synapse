// Decoder projections: f16 or f32 inputs times Q8_0 weights. A Q8_0 block is
// 34 bytes, an f16 scale and then 32 signed bytes, so blocks are read as
// 16-bit words: 32-bit words would straddle every second block.
layout(std430, binding=0) readonly buffer Input { f16vec4 xs[]; };
layout(std430, binding=1) readonly buffer WideInput { vec4 wide[]; };
layout(std430, binding=2) readonly buffer Q8 { uint16_t q8[]; };

const uint BLOCK = 8; // vec4s per block

// Flags in p.op; compute.rs sets the same bits.
const uint F32_INPUT = 1;
const uint LOGITS = 2;

vec4 inputAt(uint row, uint at) {
    uint i = (p.src + row * p.inner) / 4 + at;
    return (p.op & F32_INPUT) != 0 ? wide[i] : vec4(xs[i]);
}

// Four consecutive weights of one output column. An f16 scale times a signed
// byte is exact in f32.
vec4 weightAt(uint col, uint at) {
    uint block = (col * (p.inner / 32) + at / BLOCK) * 17;
    uint word = block + 1 + at % BLOCK * 2;
    ivec2 pairs = ivec2(uint(q8[word]), uint(q8[word + 1]));
    ivec2 low = bitfieldExtract(pairs, 0, 8), high = bitfieldExtract(pairs, 8, 8);
    return unpackHalf2x16(uint(q8[block])).x * vec4(low.x, high.x, low.y, high.y);
}
