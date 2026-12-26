#include "../src/port/plan_room.h"
#undef NDEBUG
#include <cassert>

int main() {
    constexpr std::size_t MIB = std::size_t(1) << 20;
    // Two long queries whose plans don't fit a small card together.
    assert(plans_to_free({2400 * MIB}, 2400 * MIB) == 1);
    assert(plans_to_free({}, 2400 * MIB) == 0);
    // The oldest goes first, and no more than needed.
    assert(plans_to_free({100 * MIB}, 1436 * MIB) == 0);
    assert(plans_to_free({100 * MIB}, 1437 * MIB) == 1);
    assert(plans_to_free({100 * MIB, 200 * MIB}, 300 * MIB) == 1);
    assert(plans_to_free({100 * MIB, 1400 * MIB}, 300 * MIB) == 2);
}
