#pragma once

// Keep the pinned Strata sampler and its RNG. Optimize only candidate ordering
// on Dory's large, unfiltered vocabulary, where sorting dominates CPU sampling.
#include "vendor/nc_sampling.hpp"
#include <cstdint>
#include <cstring>
#include <limits>

namespace pandora_dory {

struct Candidate {
    std::uint32_t key;
    int id;
};

struct Workspace {
    std::vector<Candidate> entries, scratch;
};

// Unsigned ascending keys put larger IEEE-754 logits first. ds_sample rejects
// NaNs and +infinity before sampling. Equal retained logits are handled below.
inline std::uint32_t descending_key(float value) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

inline void order(std::vector<Candidate>& entries, size_t count, std::vector<Candidate>& scratch) {
    if (count <= entries.size() / 8) {
        // Include the first excluded candidate for the cutoff tie check.
        const auto less = [](Candidate a, Candidate b) { return a.key < b.key; };
        auto end = entries.begin() + count;
        std::nth_element(entries.begin(), end, entries.end(), less);
        std::sort(entries.begin(), end, less);
        return;
    }

    // Three stable radix passes replace the full comparison sort. Sorting
    // *all* weights preserves the reference softmax accumulation order.
    scratch.resize(entries.size());
    for (unsigned shift : {0u, 11u, 22u}) {
        size_t offsets[2048] = {};
        for (auto item : entries) ++offsets[(item.key >> shift) & 2047u];
        size_t first = 0;
        for (auto& offset : offsets) {
            const size_t n = offset;
            offset = first;
            first += n;
        }
        for (auto item : entries) scratch[offsets[(item.key >> shift) & 2047u]++] = item;
        entries.swap(scratch);
    }
}

inline void distribution(const float* logits, int size, const strata::nemochonk::NcSamplingParams& p,
                         strata::nemochonk::NcSamplingDist& d, Workspace& work) {
    if (p.temp <= 0 || p.min_p > 0 || size < 4096)
        return nc_sampling_dist(logits, size, p, d);

    auto& entries = work.entries;
    entries.clear();
    entries.reserve(size);
    for (int i = 0; i < size; ++i) {
        if (logits[i] >= -1e30f) entries.push_back({descending_key(logits[i]), i});
    }
    if (entries.empty()) return nc_sampling_dist(logits, size, p, d);
    size_t count = entries.size();
    if (p.top_k > 0 && size_t(p.top_k) < count) count = size_t(p.top_k);
    order(entries, count, work.scratch);

    const float largest = logits[entries.front().id];
    const float inv_t = 1.0f / p.temp;
    d.w.resize(count);
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        d.w[i] = std::exp(double((logits[entries[i].id] - largest) * inv_t));
        sum += d.w[i];
    }
    const double normalize = 1.0 / sum;
    d.ids.clear();
    d.total = 0.0;
    d.greedy = false;
    for (size_t i = 0; i < count; ++i) {
        const int id = entries[i].id;
        // std::sort's order for ties is implementation-specific. Preserve the
        // original token order even for ties straddling a top-k/top-p cutoff.
        if (i + 1 < entries.size() && logits[id] == logits[entries[i + 1].id])
            return nc_sampling_dist(logits, size, p, d);
        d.ids.push_back(id);
        d.w[i] *= normalize;
        d.total += d.w[i];
        if (p.top_p > 0.0f && p.top_p < 1.0f && d.total >= p.top_p) break;
    }
    d.w.resize(d.ids.size());
}

} // namespace pandora_dory
