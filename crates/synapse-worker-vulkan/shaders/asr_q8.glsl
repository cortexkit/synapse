// Decoder projections: f16 or f32 inputs times weights in 8 bits. A weight buffer
// holds all values, one output column after the other, and then the f16 scale of
// every 32 of them (see memory.rs), so that one load takes many values.
layout(std430, binding=0) readonly buffer Input { f16vec4 xs[]; };
layout(std430, binding=1) readonly buffer WideInput { vec4 wide[]; };
layout(std430, binding=2) readonly buffer Q8 { uint q8[]; };
layout(std430, binding=2) readonly buffer Q8Pairs { uvec2 q8p[]; };
layout(std430, binding=2) readonly buffer Q8Vectors { uvec4 q8v[]; };
layout(std430, binding=2) readonly buffer Q8Scales { float16_t scales[]; };

const uint BLOCK = 8; // vec4s per scale

// Flags in p.op; compute.rs sets the same bits.
const uint F32_INPUT = 1;
const uint LOGITS = 2;

vec4 inputAt(uint row, uint at) {
    uint i = (p.src + row * p.inner) / 4 + at;
    return (p.op & F32_INPUT) != 0 ? wide[i] : vec4(xs[i]);
}

// The four weights in one word. A f16 scale times a signed byte is exact in f32.
vec4 weights(uint word, float scale) {
    int w = int(word);
    return scale * vec4(bitfieldExtract(w, 0, 8), bitfieldExtract(w, 8, 8),
                        bitfieldExtract(w, 16, 8), bitfieldExtract(w, 24, 8));
}

// The scale of the weights that start at the vec4 `i` of the whole buffer.
float scaleAt(uint i) {
    return float(scales[p.cols * p.inner / 2 + i / BLOCK]);
}

// Four consecutive weights of one output column.
vec4 weightAt(uint col, uint at) {
    uint i = col * (p.inner / 4) + at;
    return weights(q8[i], scaleAt(i));
}
