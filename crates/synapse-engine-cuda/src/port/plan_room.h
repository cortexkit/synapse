#ifndef SYNAPSE_CUDA_PLAN_ROOM_H
#define SYNAPSE_CUDA_PLAN_ROOM_H
#include <cstddef>
#include <vector>

// Each family keeps the plans of its last shapes ready. A plan for 8,192 tokens
// takes more than 2 GB, so counting plans alone doesn't protect a small card.
constexpr std::size_t MAX_PLANS = 2;
constexpr std::size_t MAX_PLAN_BYTES = std::size_t(1536) << 20;

// How many of the resting plans, given by size from the longest unused one on,
// have to go before a new plan of `fresh` bytes gets its memory. The new plan
// itself is never refused.
inline std::size_t plans_to_free(const std::vector<std::size_t> &resting, std::size_t fresh) {
    std::size_t total = fresh;
    for (std::size_t bytes : resting) total += bytes;
    std::size_t leaving = 0;
    while (leaving < resting.size() && (resting.size() - leaving >= MAX_PLANS || total > MAX_PLAN_BYTES)) {
        total -= resting[leaving];
        ++leaving;
    }
    return leaving;
}
#endif
