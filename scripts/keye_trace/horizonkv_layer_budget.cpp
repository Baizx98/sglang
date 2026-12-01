// Fixed-input, layer-local HBM replacement. Time-scaled LFU keeps untouched
// entries in order. Only changed hint/streak/guard entries need reindexing.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <tuple>
#include <vector>

namespace {

enum Policy { LRU, HIT_LRU, LFU4, LFU16, GUARD, STEP, SPACE };
enum Admission { EAGER, BATCH, DEFER, UNION };
enum Priority { STANDARD, ADJACENT, UNCOVERED };
enum Count { DEMAND, MISS, H2D_PREFETCH, REPEAT, RELOAD, EARLY_HIT, DISPLACED,
             EVICTIONS, PREFETCH_USED, UNUSED_EVICTED, UNUSED_END, RANK_UPDATES,
             DENSE_BYTES, SHORTCUT, WIDTH };
using Counts = std::array<int64_t, WIDTH>;
using Key = std::tuple<int, double, int, int>;

struct Slices {
    const int32_t* values;
    const int32_t* offsets;
    const int32_t* begin(int t) const { return values + offsets[t]; }
    const int32_t* end(int t) const { return values + offsets[t + 1]; }
    int size(int t) const { return offsets[t + 1] - offsets[t]; }
};

struct Row {
    double heat = 0;
    double hint = 0;
    Key key{};
    int link_prev = -1, link_next = -1, last_step = -1, last_use = -1, arrival = -1;
    int streak = 0, step_hint = 0, mark = -1;
    int issued_step = -1;
    bool resident = false, pending = false, transferred = false, evicted = false, repeated = false;
};

struct Schedule {
    int32_t* fetched;
    int32_t* after_issue;
    int32_t* after_commit;
    const int32_t* rank_rows = nullptr;
    int32_t rank_count = 0;
    int32_t* ordinals = nullptr;
};

class Cache {
    std::vector<Row> rows;
    std::set<Key> order;
    std::vector<double> scale;
    std::vector<int> affected;
    const int capacity;
    const Policy policy;
    const Priority priority;
    const bool use_list;
    int size = 0, clock = 0, t = 0, head = -1, tail = -1;
    Counts counts{};

    bool recency() const { return policy == LRU || policy == HIT_LRU; }
    bool streak() const { return policy == STEP || policy == SPACE; }

    Key rank(int id) const {
        const auto& row = rows[id];
        // Speculative admission never changes time of last true consumption.
        const int rank_time = row.last_use < 0 ? row.arrival : row.last_use;
        if (recency()) return {0, row.last_use, rank_time, id};
        bool protected_use = policy == GUARD && row.repeated && t - row.last_step <= 2
                             && row.heat >= 1.5 * scale[t];
        // The extra priority is chosen only at the commit point after exact
        // demand. The matched control protects the same adjacent recurrence
        // regardless of whether it was already in the fixed issued prefix.
        const bool adjacent = row.last_step == t && row.streak >= 2;
        const bool urgent = adjacent && (priority == ADJACENT ||
                                        (priority == UNCOVERED && row.issued_step != t));
        return {2 * protected_use + urgent, row.heat + (row.hint + 0.125 * row.step_hint) * scale[t],
                rank_time, id};
    }

    void erase(int id) {
        auto& row = rows[id];
        if (!use_list) {
            order.erase(row.key);
        } else {
            if (row.link_prev < 0) head = row.link_next;
            else rows[row.link_prev].link_next = row.link_next;
            if (row.link_next < 0) tail = row.link_prev;
            else rows[row.link_next].link_prev = row.link_prev;
        }
        --size;
        row.resident = false;
    }

    void append(int id) {
        auto& row = rows[id];
        if (!use_list) {
            row.key = rank(id);
            order.insert(row.key);
        } else {
            row.link_prev = tail;
            row.link_next = -1;
            if (tail < 0) head = id;
            else rows[tail].link_next = id;
            tail = id;
        }
        ++counts[RANK_UPDATES];
        ++size;
        row.resident = true;
    }

    void evict() {
        int id = use_list ? head : std::get<3>(*order.begin());
        auto& row = rows[id];
        ++counts[EVICTIONS];
        counts[UNUSED_EVICTED] += row.pending;
        row.pending = false;
        row.evicted = true;
        erase(id);
    }

    void transfer(int id, bool prefetch) {
        auto& row = rows[id];
        ++counts[prefetch ? H2D_PREFETCH : MISS];
        counts[REPEAT] += row.transferred;
        counts[RELOAD] += row.evicted;
        row.transferred = true;
    }

    void admit(int id, bool prefetch) {
        if (size == capacity) evict();
        auto& row = rows[id];
        row.pending = prefetch;
        row.arrival = clock++;
        append(id);
    }

    void consume(int id, bool batch = false) {
        auto& row = rows[id];
        const bool resident = row.resident;
        if (resident) erase(id);
        if (!recency()) {
            row.repeated = row.last_step >= 0;
            row.streak = row.last_step == t - 1 && row.repeated ? row.streak + 1 : 1;
            row.last_step = t;
            row.heat += scale[t];
        }
        row.last_use = clock++;
        if (!resident && !batch) admit(id, false);
        else append(id);
    }

    void dirty(int id) {
        if (rows[id].mark == t) return;
        rows[id].mark = t;
        affected.push_back(id);
    }

    void update_hints(const Slices& demands, const Slices& ranked, const Slices& spatial,
                      const int32_t* votes, int sources) {
        if (policy != GUARD && !streak()) return;
        affected.clear();
        const int lookback = policy == GUARD ? 3 : 2;
        for (int s = std::max(0, t - lookback); s < t; ++s)
            for (auto it = demands.begin(s); it != demands.end(s); ++it) dirty(*it);

        if (policy == GUARD || policy == SPACE) {
            const auto& active = policy == GUARD ? ranked : spatial;
            if (t > 0)
                for (auto it = active.begin(t - 1); it != active.end(t - 1); ++it) {
                    rows[*it].hint = 0;
                    dirty(*it);
                }
            for (auto it = active.begin(t); it != active.end(t); ++it) {
                rows[*it].hint = policy == GUARD
                    ? 2.0 - static_cast<double>(it - active.begin(t)) / active.size(t)
                    : 0.5 * votes[it - spatial.values] / sources;
                dirty(*it);
            }
        }

        for (int id : affected) {
            auto& row = rows[id];
            if (streak()) row.step_hint = row.last_step == t - 1 ? std::min(row.streak, 4) : 0;
            if (!row.resident) continue;
            const Key new_rank = rank(id);
            if (new_rank == row.key) continue;
            order.erase(row.key);
            order.insert(new_rank);
            row.key = new_rank;
            ++counts[RANK_UPDATES];
        }
    }

    void save_residents(int32_t* dest) const {
        if (use_list) {
            for (int id = head; id >= 0; id = rows[id].link_next) *dest++ = id;
        } else {
            for (const auto& key : order) *dest++ = std::get<3>(key);
        }
    }

    void save_ordinals(const Schedule& tape, std::vector<std::pair<Key, int>>& ordered) const {
        ordered.clear();
        for (int i = 0; i < tape.rank_count; ++i) ordered.emplace_back(rank(tape.rank_rows[i]), i);
        std::sort(ordered.begin(), ordered.end());
        auto* output = tape.ordinals + static_cast<int64_t>(t) * tape.rank_count;
        for (int i = 0; i < tape.rank_count; ++i) output[ordered[i].second] = i;
    }

public:
    Cache(int universe, int steps, int cap, Policy mode, int issue, Priority p = STANDARD)
        : rows(universe), scale(steps), capacity(cap), policy(mode), priority(p),
          use_list((mode == LRU || mode == HIT_LRU) && !issue) {
        const double half_life = mode == LFU4 ? 4.0 : 16.0;
        for (int i = 0; i < steps; ++i) scale[i] = std::exp2(i / half_life);
        counts[DENSE_BYTES] = rows.size() * sizeof(Row);
    }

    Counts run(int steps, int issue, const Slices& demands, const Slices& ranked,
               const Slices& spatial, const int32_t* votes, int sources,
               Admission admission = EAGER, int64_t* step_miss = nullptr,
               const Schedule* schedule = nullptr) {
        std::vector<uint8_t> before;
        std::vector<int> hits, misses;
        std::vector<std::pair<Key, int>> ordered;
        if (schedule) ordered.reserve(schedule->rank_count);
        const bool stage_prefetch = admission == DEFER || admission == UNION;
        for (; t < steps; ++t) {
            update_hints(demands, ranked, spatial, votes, sources);
            before.clear();
            hits.clear();
            misses.clear();
            // Snapshot instrumentation observes demand only to score outcomes.
            // Prefetch priority does not read that snapshot.
            for (auto it = demands.begin(t); it != demands.end(t); ++it) {
                before.push_back(rows[*it].resident);
                counts[EARLY_HIT] += rows[*it].resident;
            }
            auto last = ranked.begin(t) + std::min(issue, ranked.size(t));
            int issued = 0;
            for (auto it = ranked.begin(t); it != last; ++it) {
                if (priority == UNCOVERED) rows[*it].issued_step = t;
                if (rows[*it].resident) continue;
                transfer(*it, true);
                if (schedule) schedule->fetched[static_cast<int64_t>(t) * issue + issued++] = *it;
                if (stage_prefetch) rows[*it].pending = true;
                else admit(*it, true);
            }
            if (schedule) save_residents(schedule->after_issue + static_cast<int64_t>(t) * capacity);
            const auto misses_before = counts[MISS];
            for (auto it = demands.begin(t); it != demands.end(t); ++it) {
                auto& row = rows[*it];
                const bool available = row.resident || (stage_prefetch && row.pending);
                ++counts[DEMAND];
                if (!available) transfer(*it, false);
                if (before[it - demands.begin(t)] && !available) ++counts[DISPLACED];
                if (row.pending) {
                    ++counts[PREFETCH_USED];
                    row.pending = false;
                }
                if (policy == HIT_LRU) (row.resident ? hits : misses).push_back(*it);
            }
            if (policy == HIT_LRU) {
                for (int id : hits) consume(id);
                for (int id : misses) consume(id);
                for (int id : hits) if (rows[id].resident) {
                    erase(id);
                    rows[id].last_use = clock++;
                    append(id);
                }
            } else {
                // All requested rows have been staged. Update genuine consumption
                // for the complete batch before determining post-step residency.
                for (auto it = demands.begin(t); it != demands.end(t); ++it)
                    consume(*it, admission != EAGER);
            }
            if (admission == UNION) {
                // Compare unused staging rows and incumbents only after all
                // exact demand has been served. Admit by the same rank.
                for (auto it = ranked.begin(t); it != last; ++it) {
                    auto& row = rows[*it];
                    if (!row.pending || row.resident) continue;
                    row.arrival = clock++;
                    append(*it);
                }
            }
            while (size > capacity) evict();
            if (admission == DEFER) {
                for (auto it = ranked.begin(t); it != last; ++it) {
                    if (!rows[*it].pending) continue;
                    ++counts[UNUSED_EVICTED];  // discard transient speculative data
                    rows[*it].pending = false;
                }
            }
            if (step_miss) step_miss[t] = counts[MISS] - misses_before;
            if (schedule) {
                save_residents(schedule->after_commit + static_cast<int64_t>(t) * capacity);
                if (schedule->ordinals) save_ordinals(*schedule, ordered);
            }
        }
        for (const auto& row : rows) counts[UNUSED_END] += row.pending;
        return counts;
    }
};

std::pair<int, Counts> no_pressure(int universe, int steps, int issue,
                                    Slices demands, Slices ranked) {
    // 0: absent, 1: pending, 2: has already been consumed.
    std::vector<uint8_t> seen(universe);
    int unique = 0;
    Counts c{};
    c[SHORTCUT] = 1;
    c[DENSE_BYTES] = static_cast<int64_t>(universe) * sizeof(Row);
    for (int t = 0; t < steps; ++t) {
        for (auto it = demands.begin(t); it != demands.end(t); ++it) c[EARLY_HIT] += seen[*it] != 0;
        for (auto it = ranked.begin(t); it != ranked.begin(t) + std::min(issue, ranked.size(t)); ++it) {
            if (seen[*it]) continue;
            seen[*it] = 1;
            ++unique;
            ++c[H2D_PREFETCH];
            ++c[UNUSED_END];
        }
        for (auto it = demands.begin(t); it != demands.end(t); ++it) {
            ++c[DEMAND];
            if (seen[*it] == 1) { ++c[PREFETCH_USED]; --c[UNUSED_END]; }
            if (!seen[*it]) { ++c[MISS]; ++unique; }
            seen[*it] = 2;
        }
    }
    return {unique, c};
}

}  // namespace

extern "C" int layer_budget_replay(int32_t universe, int32_t steps, int32_t sources,
    const int32_t* demand, const int32_t* d_offset, const int32_t* ranked,
    const int32_t* r_offset, const int32_t* spatial, const int32_t* s_offset, const int32_t* votes,
    const int32_t* capacity, int32_t n_capacity, int32_t issue, int64_t* results) {
    if (universe <= 0 || steps <= 0 || issue < 0 || (sources == 0 && s_offset[steps])) return 1;
    const Slices d{demand, d_offset}, p{ranked, r_offset}, s{spatial, s_offset};
    const auto [unique, no_evictions] = no_pressure(universe, steps, issue, d, p);
    for (int i = 0; i < n_capacity; ++i) {
        if (capacity[i] <= 0) return 2;
        for (int j = LRU; j <= SPACE; ++j) {
            const auto mode = static_cast<Policy>(j);
            Counts counts = capacity[i] >= unique ? no_evictions
                : Cache(universe, steps, capacity[i], mode, issue).run(steps, issue, d, p, s, votes, sources);
            if (counts[H2D_PREFETCH] != counts[PREFETCH_USED] + counts[UNUSED_EVICTED] + counts[UNUSED_END]) return 3;
            std::copy(counts.begin(), counts.end(), results);
            results += WIDTH;
        }
    }
    return 0;
}

extern "C" int layer_batch_admission(int32_t universe, int32_t steps,
    const int32_t* demand, const int32_t* d_offset, const int32_t* ranked,
    const int32_t* r_offset, int32_t capacity, int32_t issue,
    int64_t* results, int64_t* step_miss) {
    if (universe <= 0 || steps <= 0 || capacity <= 0 || issue < 0) return 1;
    const Slices d{demand, d_offset}, p{ranked, r_offset};
    for (const Policy mode : {GUARD, LFU4}) {
        for (const Admission admission : {EAGER, BATCH, DEFER, UNION}) {
            const auto c = Cache(universe, steps, capacity, mode, issue).run(
                steps, issue, d, p, {}, nullptr, 0, admission, step_miss);
            if (c[H2D_PREFETCH] != c[PREFETCH_USED] + c[UNUSED_EVICTED] + c[UNUSED_END]) return 2;
            if (admission == DEFER && (c[DISPLACED] || c[UNUSED_END])) return 3;
            if (admission == UNION && c[DISPLACED]) return 3;
            std::copy(c.begin(), c.end(), results);
            results += WIDTH;
            step_miss += steps;
        }
    }
    for (const Priority priority : {ADJACENT, UNCOVERED}) {
        const auto c = Cache(universe, steps, capacity, GUARD, issue, priority).run(
            steps, issue, d, p, {}, nullptr, 0, UNION, step_miss);
        if (c[DISPLACED] ||
            c[H2D_PREFETCH] != c[PREFETCH_USED] + c[UNUSED_EVICTED] + c[UNUSED_END]) return 4;
        std::copy(c.begin(), c.end(), results);
        results += WIDTH;
        step_miss += steps;
    }
    return 0;
}

extern "C" int layer_admission_schedule(int32_t universe, int32_t steps,
    const int32_t* demand, const int32_t* d_offset, const int32_t* ranked,
    const int32_t* r_offset, int32_t capacity, int32_t issue, int32_t mode,
    int32_t delayed, int32_t* fetched, int32_t* after_issue, int32_t* after_commit,
    int64_t* results, int64_t* step_miss) {
    if (universe <= 0 || steps <= 0 || capacity <= 0 || issue < 0 ||
        (mode != GUARD && mode != LFU4 && mode != HIT_LRU) || (delayed && mode == HIT_LRU)) return 1;
    const Slices d{demand, d_offset}, p{ranked, r_offset};
    const Schedule plan{fetched, after_issue, after_commit};
    const auto c = Cache(universe, steps, capacity, static_cast<Policy>(mode), issue).run(
        steps, issue, d, p, {}, nullptr, 0, delayed ? UNION : EAGER, step_miss, &plan);
    std::copy(c.begin(), c.end(), results);
    return 0;
}

extern "C" int layer_exchange_tape(int32_t universe, int32_t steps,
    const int32_t* demand, const int32_t* d_offset, const int32_t* ranked,
    const int32_t* r_offset, int32_t capacity, const int32_t* rank_rows,
    int32_t rank_count, int32_t* after_issue, int32_t* after_commit,
    int32_t* ordinals, int64_t* step_miss) {
    if (universe <= 0 || steps <= 0 || capacity <= 0 || rank_count <= 0) return 1;
    const Slices d{demand, d_offset}, p{ranked, r_offset};
    const Schedule tape{nullptr, after_issue, after_commit, rank_rows, rank_count, ordinals};
    // At P=0 and with batch admission, clock and reuse features are functions
    // of native demand alone. The rank tape is valid under every single swap.
    Cache(universe, steps, capacity, GUARD, 0).run(
        steps, 0, d, p, {}, nullptr, 0, UNION, step_miss, &tape);
    return 0;
}
