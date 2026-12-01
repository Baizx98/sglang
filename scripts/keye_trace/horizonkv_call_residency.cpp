#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

// A demand-only snapshot LRU. Each batch is read before insertion, and its
// pre-existing hits finish younger than its misses. The historical Top-k fits.
extern "C" int replay_call(int32_t capacity, int32_t universe, int32_t steps,
    int32_t width, const int32_t* demand, int32_t initial_size,
    const int32_t* initial, int32_t* misses, int32_t* terminal) {
    const int sentinel = universe;
    std::vector<int> left(universe + 1), right(universe + 1), hits(universe, -1);
    int size = 0;
    left[sentinel] = right[sentinel] = sentinel;
    auto contains = [&](int p) { return right[p] >= 0; };
    std::fill(right.begin(), right.begin() + universe, -1);
    auto unlink = [&](int p) {
        right[left[p]] = right[p];
        left[right[p]] = left[p];
        right[p] = -1;
        --size;
    };
    auto append = [&](int p) {
        left[p] = left[sentinel];
        right[p] = sentinel;
        right[left[p]] = p;
        left[sentinel] = p;
        ++size;
    };
    for (int i = 0; i < initial_size; ++i) append(initial[i]);
    for (int t = 0; t < steps; ++t) {
        const int32_t* row = demand + static_cast<int64_t>(t) * width;
        int loss = 0;
        for (int j = 0; j < width; ++j) {
            const int p = row[j];
            if (p >= 0 && contains(p)) {
                hits[p] = t;
                unlink(p);
                append(p);
            }
        }
        for (int j = 0; j < width; ++j) {
            const int p = row[j];
            if (p < 0 || hits[p] == t) continue;
            if (size == capacity) unlink(right[sentinel]);
            append(p);
            ++loss;
        }
        for (int j = 0; j < width; ++j) {
            const int p = row[j];
            if (p >= 0 && hits[p] == t) {
                unlink(p);
                append(p);
            }
        }
        misses[t] = loss;
    }
    int i = 0;
    for (int p = right[sentinel]; p != sentinel; p = right[p]) terminal[i++] = p;
    return i;
}
