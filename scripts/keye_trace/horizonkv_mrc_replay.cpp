// Post-attention retention with a separate current-step scratch budget.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

enum Policy {
    Lru, Incumbent, Rank, Score, ScoreBridge, Lfu4, Lfu16,
    HashOrder, EarlyRow, RankIncumbent,
    NativeAge1, NativeAge2, NativeAge4, NativeAge8, RecentTwo, IncumbentRank,
};

struct Decision {
    float priority;
    int last;
    int row;
};
static bool retain_first(const Decision& a, const Decision& b) {
    return std::tie(a.priority, a.last, a.row) > std::tie(b.priority, b.last, b.row);
}

extern "C" void replay_mrc(
    int capacity, int rows, int steps, int policy,
    const int64_t* demand_offsets, const int32_t* demand, const uint16_t* rank,
    const int64_t* prefetch_offsets, const int32_t* prefetch,
    const int64_t* write_offsets, const int32_t* writes, int64_t* stats
) {
    std::vector<int> last(rows, -1);
    std::vector<uint8_t> resident(rows), prefetched(rows), seen(rows), evicted(rows);
    std::vector<uint16_t> signal(rows);
    std::vector<float> heat(rows), decay(steps + 1);
    const bool native_age = policy >= NativeAge1 && policy <= NativeAge8;
    const int age_credit = native_age ? 1 << (policy - NativeAge1) : 0;
    const bool lfu = policy == Lfu4 || policy == Lfu16;
    if (lfu) {
        const float half_life = policy == Lfu4 ? 4 : 16;
        for (int dt = 0; dt <= steps; ++dt) decay[dt] = std::exp2(-dt / half_life);
    }

    std::vector<int> held;
    std::vector<Decision> order;
    for (int tick = 0; tick < steps; ++tick) {
        auto* metric = stats + 8 * tick;
        for (auto i = write_offsets[tick]; i < write_offsets[tick + 1]; ++i) {
            const int r = writes[i];
            resident[r] = prefetched[r] = seen[r] = evicted[r] = 0;
            last[r] = -1;
            signal[r] = 0;
            heat[r] = 0;
        }
        held.erase(std::remove_if(held.begin(), held.end(),
                                   [&](int r) { return !resident[r]; }), held.end());
        const auto record_copy = [&](int r) {
            metric[5] += seen[r];
            metric[6] += evicted[r];
            seen[r] = 1;
            evicted[r] = 0;
        };
        for (auto i = prefetch_offsets[tick]; i < prefetch_offsets[tick + 1]; ++i) {
            const int r = prefetch[i];
            if (resident[r]) continue;
            ++metric[2];
            prefetched[r] = 1;
            record_copy(r);
        }
        for (auto i = demand_offsets[tick]; i < demand_offsets[tick + 1]; ++i) {
            const int r = demand[i];
            ++metric[0];
            const bool hit = resident[r];
            if (hit) {
                ++metric[1];
            } else if (prefetched[r]) {
                ++metric[3];
            } else {
                ++metric[4];
                record_copy(r);
            }
            if (lfu) heat[r] = 1 + heat[r] * decay[tick - last[r]];
            if (policy == Incumbent) signal[r] = hit;
            if (policy == RecentTwo) {
                signal[r] = last[r] == tick - 1 && tick != 0;
            }
            if (native_age || policy == Rank || policy == Score || policy == ScoreBridge ||
                policy == HashOrder || policy == EarlyRow) {
                signal[r] = rank[i];
            } else if (policy == RankIncumbent) {
                signal[r] = 2 * (rank[i] / 32) + hit;
            } else if (policy == IncumbentRank) {
                signal[r] = 64 * hit + (rank[i] - 1) / 32;
            }
            last[r] = tick;
            if (!hit) {
                held.push_back(r);
                resident[r] = 1;
            }
        }
        for (auto i = prefetch_offsets[tick]; i < prefetch_offsets[tick + 1]; ++i)
            prefetched[prefetch[i]] = 0;
        if (static_cast<int>(held.size()) <= capacity) continue;

        order.clear();
        for (int r : held) {
            float priority = last[r];
            if (lfu) {
                priority = heat[r] * decay[tick - last[r]];
            } else if (native_age) {
                // Work in fractions of a step. A late Top-k entry gets
                // zero credit, and the first entry gets age_credit steps.
                priority += age_credit * (signal[r] - 1) / 2047.0f;
            } else if (policy == RecentTwo) {
                priority += signal[r] * 2;
            } else if (policy != Lru && policy != ScoreBridge) {
                const float tie = last[r] == tick ? signal[r] / 8193.0f : 0;
                priority += tie;
            } else if (policy == ScoreBridge) {
                priority += signal[r] / 4096.0f;
            }
            order.push_back({priority, last[r], r});
        }
        std::nth_element(order.begin(), order.begin() + capacity, order.end(), retain_first);
        held.clear();
        for (int i = 0; i < capacity; ++i) held.push_back(order[i].row);
        for (size_t i = capacity; i < order.size(); ++i) {
            const int r = order[i].row;
            resident[r] = 0;
            evicted[r] = 1;
            ++metric[7];
        }
    }
}
