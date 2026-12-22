// Decoder self-attention in two passes. The keys are split over workgroups, so
// a single query row can fill the GPU. Each split leaves a partial result per
// query head, and the second pass combines them, all in f32.
//
// p.rows = query rows, p.src = the first of them in the query buffer,
// p.c = its position, p.cols = p.c + p.rows = number of keys.
const uint HEADS = 16;
const uint KV_HEADS = 8;
const uint HEAD = 32; // vec4s in a head
const uint SPLIT = 128; // keys per workgroup; SPLIT_KEYS in decoder.rs
// HEAD vec4s of weighted values, and then the largest score and the sum of the
// weights. The weights are relative to that score, which differs per split.
const uint PARTIAL = HEAD + 1; // PARTIAL_VEC4S in decoder.rs
const float LOWEST = -3.402823466e38;

uint partialAt(uint row, uint head, uint split) {
    uint splits = (p.cols + SPLIT - 1) / SPLIT;
    return ((row * HEADS + head) * splits + split) * PARTIAL;
}
