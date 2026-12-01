// Exact isolated exchange under a common batch-retention policy.
// Every following cache differs from the common replay by at most one pair.
#include <array>
#include <cstdint>

namespace {

bool demanded(const uint64_t* uses, int id, int step) {
    return (uses[id] >> step) & 1;
}

std::array<int32_t, 5> exchange(int start, int nsteps, int nrows,
    const int32_t* ordinals, const uint64_t* uses, const int32_t* boundary,
    const int32_t* alternative, int add, int drop) {
    std::array<int32_t, 5> stats{};
    for (int t = start + 1; t < nsteps; ++t) {
        const bool add_used = add >= 0 && demanded(uses, add, t);
        const bool drop_used = demanded(uses, drop, t);
        const int saved = static_cast<int>(add_used) - static_cast<int>(drop_used);
        const int h = t - start;
        stats[0] += (h == 1) ? saved : 0;
        stats[1] += (h <= 4) ? saved : 0;
        stats[2] += (h <= 16) ? saved : 0;
        stats[3] += saved;
        stats[4] = h;
        const int32_t* rank = ordinals + static_cast<int64_t>(nrows) * t;
        const int kept_coldest = boundary[t];
        const bool removes_winner = !drop_used && rank[drop] >= rank[kept_coldest];
        if (removes_winner) {
            // Ranked demand and all common residents are unchanged. Fill the
            // vacancy from the base replay's best loser or the novel row.
            const int loser = alternative[t];
            if (add < 0 || add_used || (loser >= 0 && rank[loser] > rank[add])) add = loser;
        } else if (add >= 0 && !add_used && rank[add] > rank[kept_coldest]) {
            drop = kept_coldest;
        } else {
            break;
        }
    }
    return stats;
}

}  // namespace

extern "C" int victim_exchange(int32_t steps, int32_t nrows,
    const int32_t* ordinals, const uint64_t* uses, const int32_t* boundary,
    const int32_t* next_rejected, const int32_t* additions,
    const int32_t* add_offsets, int32_t* score) {
    if (steps <= 0 || steps > 64 || nrows <= 0) return 1;
    for (int t = 0; t < steps; ++t) {
        for (int i = add_offsets[t]; i < add_offsets[t + 1]; ++i) {
            const auto stats = exchange(t, steps, nrows, ordinals, uses, boundary,
                                        next_rejected, additions[i], boundary[t]);
            for (int x : stats) *score++ = x;
        }
    }
    return 0;
}
