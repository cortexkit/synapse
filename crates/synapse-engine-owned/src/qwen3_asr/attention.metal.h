// Match ASR_ATTENTION_KEYS and the pinned decoder's head width in driver.m.
constant uint ATTENTION_KEYS = 256;
constant uint ATTENTION_HEAD = 128;
constant uint ATTENTION_SIMDGROUPS = ATTENTION_KEYS / ASR_SIMD_WIDTH;
constant uint ATTENTION_PARTIAL = ATTENTION_HEAD + 2;

struct AttentionConfig {
    uint query_heads, kv_heads, capacity, position, row_offset, rows, splits;
};

kernel void asr_attention_partial(
    const device half *query [[buffer(0)]],
    const device half *key_cache [[buffer(1)]],
    const device half *value_cache [[buffer(2)]],
    device float *partials [[buffer(3)]],
    constant AttentionConfig &c [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = c.row_offset + group.x;
    const uint head = group.y;
    const uint prefix = c.position + row + 1;
    const uint start = group.z * ATTENTION_KEYS;
    // Later rows in a chunk have written K and V too. Neither pass reads those
    // positions, or an unwritten partial for a split beyond this row's prefix.
    if (start >= prefix) return;
    const uint count = min(prefix - start, ATTENTION_KEYS);
    const uint kv_head = head / (c.query_heads / c.kv_heads);
    const uint kv_start = (kv_head * c.capacity + start) * ATTENTION_HEAD;
    const uint q_start = (row * c.query_heads + head) * ATTENTION_HEAD;
    threadgroup float weights[ATTENTION_KEYS];
    threadgroup float4 sums[ATTENTION_SIMDGROUPS * ASR_SIMD_WIDTH];
    float4 q = float4(*reinterpret_cast<const device half4 *>(query + q_start + lane * 4));
    for (uint key = sg; key < count; key += ATTENTION_SIMDGROUPS) {
        float4 k = float4(*reinterpret_cast<const device half4 *>(key_cache + kv_start + key * ATTENTION_HEAD + lane * 4));
        float score = simd_sum(dot(q, k)) * rsqrt(float(ATTENTION_HEAD));
        if (lane == 0) weights[key] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -INFINITY;
    for (uint key = lane; key < count; key += ASR_SIMD_WIDTH) maximum = max(maximum, weights[key]);
    maximum = simd_max(maximum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < count) weights[tid] = exp(weights[tid] - maximum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 weighted = float4(0.0f);
    for (uint key = sg; key < count; key += ATTENTION_SIMDGROUPS) {
        float4 v = float4(*reinterpret_cast<const device half4 *>(value_cache + kv_start + key * ATTENTION_HEAD + lane * 4));
        weighted += weights[key] * v;
    }
    sums[tid] = weighted;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float denominator = 0.0f;
        for (uint key = lane; key < count; key += ASR_SIMD_WIDTH) denominator += weights[key];
        denominator = simd_sum(denominator);
        float4 sum = float4(0.0f);
        for (uint s = 0; s < ATTENTION_SIMDGROUPS; ++s) sum += sums[s * ASR_SIMD_WIDTH + lane];
        uint index = ((head * c.rows + group.x) * c.splits + group.z) * ATTENTION_PARTIAL;
        for (uint dim = 0; dim < 4; ++dim) partials[index + lane * 4 + dim] = sum[dim];
        if (lane == 0) {
            partials[index + ATTENTION_HEAD] = maximum;
            partials[index + ATTENTION_HEAD + 1] = denominator;
        }
    }
}

kernel void asr_attention_combine(
    const device float *partials [[buffer(0)]],
    device half *context [[buffer(1)]],
    constant AttentionConfig &c [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = c.row_offset + group.x;
    const uint head = group.y;
    const uint count = (c.position + row + ATTENTION_KEYS) / ATTENTION_KEYS;
    partials += (head * c.rows + group.x) * c.splits * ATTENTION_PARTIAL;

    float maximum = -INFINITY;
    for (uint split = lane; split < count; split += ASR_SIMD_WIDTH) {
        maximum = max(maximum, partials[split * ATTENTION_PARTIAL + ATTENTION_HEAD]);
    }
    maximum = simd_max(maximum);
    // Each partial is a numerator and denominator relative to a different
    // maximum. Rescale both by the same factor before the final division.
    float denominator = 0.0f;
    float4 numerator = float4(0.0f);
    for (uint split = 0; split < count; ++split) {
        const device float *p = partials + split * ATTENTION_PARTIAL;
        float scale = exp(p[ATTENTION_HEAD] - maximum);
        denominator += scale * p[ATTENTION_HEAD + 1];
        for (uint dim = 0; dim < 4; ++dim) numerator[dim] += scale * p[lane * 4 + dim];
    }
    uint dst = (row * c.query_heads + head) * ATTENTION_HEAD + lane * 4;
    *reinterpret_cast<device half4 *>(context + dst) = half4(numerator / denominator);
}
