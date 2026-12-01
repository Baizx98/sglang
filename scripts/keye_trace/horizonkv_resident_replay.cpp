// Resident risk-set and victim replay over a frozen stream of causal events.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using Ids = std::vector<int32_t>;
constexpr int absent = std::numeric_limits<int>::max();
constexpr std::array<int, 4> horizons{1, 4, 8, 16};
constexpr int kinds = 8, x_max = 80, y_max = 10;
constexpr std::array<const char*, kinds> condition_names{
    "run", "cool", "joint", "prev", "freq_layer", "freq_run", "topm", "step"
};

struct Step {
    Ids prediction, demand, current, used, layers, previous_layers;
};

struct Input {
    int slots, members, layer_count, previous_count;
    std::vector<Step> steps;
};

enum class Policy {
    lru, lru_hit, lfu4, lfu16, lfu64, guard, guard_pred,
    step, layer, joint, previous, joint_pred, guard_pred_layer
};
constexpr std::array<const char*, 13> names{
    "lru", "lru-hit", "lfu4", "lfu16", "lfu64", "guard", "guard-pred",
    "step", "layer", "joint", "prev", "joint-topm", "guard-pred-layer"
};
constexpr std::array<Policy, 6> matched{
    Policy::lfu16, Policy::step, Policy::layer, Policy::joint, Policy::previous, Policy::joint_pred
};
constexpr std::array<const char*, 2> phases{"prefetch", "demand"};

struct Outcomes {
    int64_t seen = 0, known = 0, distance = 0;
    std::array<int64_t, 4> eligible{}, reused{}, demand_reload{}, prefetch_reload{};
    std::array<int64_t, 18> next_hist{};

    void add(int start, int end, int next) {
        ++seen;
        if (start == end) return;
        if (next != absent) {
            ++known;
            distance += next - start + 1;
            ++next_hist[std::min(next - start + 1, 17)];
        }
        for (size_t i = 0; i < horizons.size(); ++i) {
            if (end - start < horizons[i]) break;
            ++eligible[i];
            reused[i] += next < start + horizons[i];
        }
    }

    void reload(int start, int end, int now, bool prefetch) {
        auto& target = prefetch ? prefetch_reload : demand_reload;
        for (size_t i = 0; i < horizons.size(); ++i) {
            if (end - start < horizons[i]) break;
            target[i] += now < start + horizons[i];
        }
    }

    void print() const {
        std::cout << ' ' << seen << ' ' << known << ' ' << distance;
        for (size_t i = 0; i < horizons.size(); ++i) {
            std::cout << ' ' << eligible[i] << ' ' << reused[i] << ' '
                      << demand_reload[i] << ' ' << prefetch_reload[i];
        }
        for (size_t i = 1; i < next_hist.size(); ++i) std::cout << ' ' << next_hist[i];
        std::cout << '\n';
    }
};

struct Counts {
    int64_t demand = 0, demand_loads = 0, prefetch_loads = 0, evictions = 0;
    int64_t repeat = 0, reload = 0, pf_consumed = 0, pf_unused_evict = 0, pf_unused_end = 0;
    int64_t skipped_pinned_admissions = 0, pressure_prefetch = 0, pressure_demand = 0;
};

struct Row {
    float heat = 0;
    int arrival = -1, last_stamp = -1, last = -1, run = 0, next = absent;
    uint32_t history = 0;
    uint16_t layer_hits = 0, prev_hits = 0;
    float hint = 0;
    int evicted_start = -1, evicted_phase = -1;
    bool resident = false, pending = false, loaded = false;
};

class Replay {
    using Key = std::tuple<double, int, int>;
    const Input& input;
    const int capacity, width, end;
    const Policy policy;
    const bool diagnose;
    std::vector<Row> rows;
    std::set<Key> order;
    std::vector<std::vector<int>> next_after;
    std::vector<std::vector<int>> next_after_current;
    std::vector<float> decay;
    Counts totals;
    std::vector<Outcomes> conditions;
    std::array<std::array<Outcomes, matched.size()>, 2> common_victims;
    std::array<Outcomes, 2> actual_victims;
    int occupied = 0, now = 0, stamp = 0;
    std::array<bool, 2> observed{};

    float heat(const Row& row, const std::vector<float>& factors) const {
        return row.last < 0 ? 0 : row.heat * factors[now - row.last];
    }

    double step_bonus(const Row& row) const {
        return row.last >= 0 && now - row.last <= 1 ? 0.125 * std::min(row.run, 4) : 0;
    }

    double score(const Row& row, Policy mode) const {
        if (mode == Policy::lru || mode == Policy::lru_hit) return row.last_stamp;
        double score = heat(row, decay);
        if (mode == Policy::guard || mode == Policy::guard_pred || mode == Policy::guard_pred_layer) {
            if (row.last >= 0 && now - row.last <= 2 && score >= 1.5) score += 1e9;
            if (mode != Policy::guard) score += 2 * row.hint;
        }
        if (mode == Policy::step || mode == Policy::joint || mode == Policy::previous ||
            mode == Policy::joint_pred) {
            score += step_bonus(row);
        }
        if (mode == Policy::layer || mode == Policy::joint || mode == Policy::joint_pred ||
            mode == Policy::guard_pred_layer) {
            if (input.layer_count) score += 0.5 * row.layer_hits / input.layer_count;
        }
        if (mode == Policy::previous && input.previous_count) {
            score += 0.5 * row.prev_hits / input.previous_count;
        }
        if (mode == Policy::joint_pred) score += 0.5 * row.hint;
        return score;
    }

    Key key(int id, Policy mode) const {
        const auto& row = rows[id];
        return {score(row, mode), row.last_stamp < 0 ? row.arrival : row.last_stamp, id};
    }

    Outcomes& record(int p, int kind, int x, int y) {
        return conditions[((p * kinds + kind) * x_max + x) * y_max + y];
    }

    void observe(int phase) {
        if (!diagnose || observed[phase]) return;
        observed[phase] = true;
        const int start = now + phase;
        std::array<Key, matched.size()> lowest;
        lowest.fill({std::numeric_limits<double>::infinity(), 0, 0});
        for (const auto& entry : order) {
            int id = std::get<2>(entry);
            const auto& row = rows[id];
            const bool has_use = row.last >= 0;
            const int age = has_use ? now - row.last : absent;
            const int cool = !has_use ? 17 : std::clamp(age - 1, 0, 16);
            const int run = age == 1 ? std::min(8, row.run) : 0;
            const auto mask = age > 4 ? 0u : (row.history << std::max(0, age - 1)) & 15;
            const int step_hits = __builtin_popcount(mask);
            const int h = heat(row, decay);
            const int h_bin = h <= 2 ? h : h <= 4 ? 3 : h <= 8 ? 4 : h <= 16 ? 5 : 6;
            const int a_bin = age <= 4 ? age : age <= 8 ? 5 : age <= 16 ? 6 : has_use ? 7 : 8;
            const int control = 8 * a_bin + h_bin;
            record(phase, 0, run, 0).add(start, end, row.next);
            record(phase, 1, cool, 0).add(start, end, row.next);
            record(phase, 2, step_hits, row.layer_hits).add(start, end, row.next);
            record(phase, 3, step_hits, row.prev_hits).add(start, end, row.next);
            record(phase, 4, control, row.layer_hits).add(start, end, row.next);
            record(phase, 5, control, run).add(start, end, row.next);
            record(phase, 6, step_hits, row.hint > 0).add(start, end, row.next);
            record(phase, 7, step_hits, 0).add(start, end, row.next);
            for (size_t i = 0; i < matched.size(); ++i) {
                lowest[i] = std::min(lowest[i], key(id, matched[i]));
            }
        }
        for (size_t i = 0; i < matched.size(); ++i) {
            const int id = std::get<2>(lowest[i]);
            common_victims[phase][i].add(start, end, rows[id].next);
        }
    }

    void evict(int phase) {
        observe(phase);
        const int id = std::get<2>(*order.begin());
        auto& row = rows[id];
        actual_victims[phase].add(now + phase, end, row.next);
        row.evicted_start = now + phase;
        row.evicted_phase = phase;
        totals.pf_unused_evict += row.pending;
        row.pending = false;
        row.resident = false;
        order.erase(order.begin());
        --occupied;
        ++totals.evictions;
    }

    void insert(int id, bool prefetch, int phase) {
        if (occupied == capacity) {
            if (order.empty()) {
                ++totals.skipped_pinned_admissions;
                return;
            }
            evict(phase);
        }
        auto& row = rows[id];
        row.arrival = stamp++;
        row.pending = prefetch;
        row.resident = true;
        order.insert(key(id, policy));
        ++occupied;
    }

    void transfer(int id, bool prefetch) {
        auto& row = rows[id];
        if (prefetch) ++totals.prefetch_loads;
        else ++totals.demand_loads;
        totals.repeat += row.loaded;
        row.loaded = true;
        if (row.evicted_phase >= 0) {
            ++totals.reload;
            actual_victims[row.evicted_phase].reload(row.evicted_start, end, now, prefetch);
            row.evicted_phase = -1;
        }
    }

    void consume(int id) {
        auto& row = rows[id];
        if (row.pending) {
            ++totals.pf_consumed;
            row.pending = false;
        }
        if (row.last != now) {
            const int age = row.last < 0 ? 32 : now - row.last;
            row.history = age >= 32 ? 1 : (row.history << age) | 1;
            row.run = age == 1 ? row.run + 1 : 1;
            row.heat = heat(row, decay) + 1;
            row.last = now;
        }
        row.last_stamp = stamp++;
    }

    void features(const Step& step, const Step* old) {
        if (old) {
            for (int id : old->layers) rows[id].layer_hits = 0;
            for (int id : old->previous_layers) rows[id].prev_hits = 0;
            for (int id : old->prediction) rows[id].hint = 0;
        }
        for (int id : step.layers) ++rows[id].layer_hits;
        for (int id : step.previous_layers) ++rows[id].prev_hits;
        for (size_t i = 0; i < step.prediction.size(); ++i) {
            rows[step.prediction[i]].hint = 1 - 0.5 * i / step.prediction.size();
        }
        if (policy != Policy::lru && policy != Policy::lru_hit) {
            Ids ids;
            ids.reserve(order.size());
            for (const auto& entry : order) ids.push_back(std::get<2>(entry));
            order.clear();
            for (int id : ids) order.insert(key(id, policy));
        }
    }

public:
    Replay(const Input& data, int cap, int budget, Policy mode, bool diagnostics)
        : input(data), capacity(cap), width(budget * data.members), end(data.steps.size()),
          policy(mode), diagnose(diagnostics), rows(data.slots), next_after(end),
          next_after_current(end), decay(end + 1),
          conditions(diagnostics ? 2 * kinds * x_max * y_max : 0) {
        const double half_life = mode == Policy::lfu4 ? 4 : mode == Policy::lfu64 ? 64 : 16;
        for (int i = 0; i <= end; ++i) decay[i] = std::exp2(-i / half_life);
        for (int t = end - 1; t >= 0; --t) {
            for (int id : input.steps[t].demand) {
                next_after[t].push_back(rows[id].next);
                rows[id].next = t;
            }
            for (int id : input.steps[t].used) {
                next_after_current[t].push_back(rows[id].next);
                rows[id].next = t;
            }
        }
    }

    void run() {
        for (now = 0; now < end; ++now) {
            const auto& step = input.steps[now];
            features(step, now ? &input.steps[now - 1] : nullptr);
            observed = {false, false};
            const int prefetched = std::min(width, static_cast<int>(step.prediction.size()));
            for (int i = 0; i < prefetched; ++i) {
                const int id = step.prediction[i];
                if (rows[id].resident) continue;
                totals.pressure_prefetch += (occupied == capacity);
                transfer(id, true);
                insert(id, true, 0);
            }

            // All demand sees the same post-prefetch snapshot. True hits remain
            // pinned during demand admission; staged misses use transient space.
            Ids hits, misses, admitted;
            for (size_t i = 0; i < step.demand.size(); ++i) {
                const int id = step.demand[i];
                auto& row = rows[id];
                ++totals.demand;
                if (row.resident) {
                    if (order.erase(key(id, policy)) != 1) throw std::logic_error("missing pin key");
                    hits.push_back(id);
                    if (policy != Policy::lru_hit) consume(id);
                } else {
                    transfer(id, false);
                    misses.push_back(id);
                }
                row.next = next_after[now][i];
            }
            for (size_t i = 0; i < step.used.size(); ++i) {
                rows[step.used[i]].next = next_after_current[now][i];
            }
            for (int id : misses) {
                totals.pressure_demand += occupied == capacity && !order.empty();
                consume(id);
                insert(id, false, 1);
                if (rows[id].resident) {
                    order.erase(key(id, policy));
                    admitted.push_back(id);
                }
            }
            for (int id : step.current) {
                // Account for local writes in the same capacity. No H2D.
                const auto& row = rows[id];
                if (row.resident) throw std::logic_error("current token resident ahead of local write");
                totals.pressure_demand += occupied == capacity && !order.empty();
                insert(id, false, 1);
                if (rows[id].resident) {
                    order.erase(key(id, policy));
                    admitted.push_back(id);
                }
            }
            for (int id : step.used) consume(id);
            for (int id : admitted) order.insert(key(id, policy));
            for (int id : hits) {
                if (policy == Policy::lru_hit) consume(id);
                order.insert(key(id, policy));
            }
            if (static_cast<int>(order.size()) != occupied) throw std::logic_error("resident accounting");
        }
        for (const auto& item : order) totals.pf_unused_end += rows[std::get<2>(item)].pending;
        if (totals.prefetch_loads != totals.pf_consumed + totals.pf_unused_evict + totals.pf_unused_end) {
            throw std::logic_error("prefetch accounting");
        }
    }

    void print() {
        std::cout << "C " << totals.demand << ' ' << totals.demand_loads << ' ' << totals.prefetch_loads
                  << ' ' << totals.evictions << ' ' << totals.repeat << ' ' << totals.reload << ' '
                  << totals.pf_consumed << ' ' << totals.pf_unused_evict << ' ' << totals.pf_unused_end
                  << ' ' << totals.skipped_pinned_admissions << ' ' << totals.pressure_prefetch << ' '
                  << totals.pressure_demand << '\n';
        for (int p = 0; p < 2; ++p) {
            std::cout << "V " << phases[p] << " executed " << names[static_cast<int>(policy)];
            actual_victims[p].print();
            if (!diagnose) continue;
            for (size_t i = 0; i < matched.size(); ++i) {
                std::cout << "V " << phases[p] << " matched " << names[static_cast<int>(matched[i])];
                common_victims[p][i].print();
            }
            for (int type = 0; type < kinds; ++type) {
                for (int x = 0; x < x_max; ++x) {
                    for (int y = 0; y < y_max; ++y) {
                        const auto& item = record(p, type, x, y);
                        if (!item.seen) continue;
                        std::cout << "D " << phases[p] << ' ' << condition_names[type] << ' ' << x << ' ' << y;
                        item.print();
                    }
                }
            }
        }
    }
};

int32_t number() {
    int32_t result;
    if (!std::cin.read(reinterpret_cast<char*>(&result), sizeof(result))) {
        throw std::runtime_error("truncated binary header");
    }
    return result;
}

Ids ids(int max_id) {
    const int size = number();
    if (size < 0 || size > 500000) throw std::runtime_error("invalid list size");
    Ids result(size);
    if (!std::cin.read(reinterpret_cast<char*>(result.data()), size * sizeof(int32_t))) {
        throw std::runtime_error("truncated binary list");
    }
    if (std::any_of(result.begin(), result.end(), [max_id](int v) { return v < 0 || v >= max_id; })) {
        throw std::runtime_error("invalid row id");
    }
    return result;
}

int main() {
    std::ios::sync_with_stdio(false);
    try {
        Input input{number(), number(), number(), number(), {}};
        const int count = number();
        if (input.slots <= 0 || input.members <= 0 || count <= 0) throw std::runtime_error("bad shape");
        input.steps.reserve(count);
        for (int i = 0; i < count; ++i) {
            input.steps.push_back({ids(input.slots), ids(input.slots), ids(input.slots),
                                   ids(input.slots), ids(input.slots), ids(input.slots)});
        }
        int capacity, prefetch, index, diag;
        while (std::cin >> capacity >> prefetch >> index >> diag) {
            if (index < 0 || index >= static_cast<int>(names.size()) || capacity <= 0 ||
                prefetch < 0 || (diag && index != static_cast<int>(Policy::lfu16))) {
                throw std::runtime_error("bad replay config");
            }
            std::cout << "R " << capacity << ' ' << prefetch << ' ' << names[index] << ' ' << diag << '\n';
            Replay replay(input, capacity, prefetch, static_cast<Policy>(index), diag);
            replay.run();
            replay.print();
        }
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
