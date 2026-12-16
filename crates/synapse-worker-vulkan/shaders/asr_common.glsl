#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require

layout(push_constant) uniform Params {
    uint op, rows, cols, inner;
    uint src, dst, a, b;
    uint c, d, e, f;
    uint g, h, i, j;
} p;

// Encoder activations stay f32; this flag does not change weight storage.
const uint ENCODER_F32 = 1u << 8;

float gelu(float x) {
    // Abramowitz-Stegun 7.1.26 (erf); absolute error below 1.5e-7.
    float z = abs(x) * 0.7071067811865475;
    float t = 1.0 / (1.0 + 0.3275911 * z);
    float e = 1.0 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t
                       - 0.284496736)*t + 0.254829592)*t*exp(-z*z);
    return 0.5 * x * (1.0 + sign(x) * e);
}
