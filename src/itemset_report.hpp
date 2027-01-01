// Copyright (c) 2027 Tenindra Abeywickrama
// Copyright (c) 2008-2022 Christian Borgelt (derived from tract/src/report.c, MIT)
// SPDX-License-Identifier: MIT

// Itemset reporter shared by the frequent itemset baselines (`fpgrowth` and
// `eclat`). Maintains the current item prefix with a support per level, the
// perfect extensions collected along that prefix, the size bounds [zmin, zmax],
// and the shared support floor.
//
// Sharing this reporter keeps the top-k floor mechanism identical across both
// baselines so that comparisons isolate the search strategy. The
// floor starts at 1 and is raised to the k-th largest support found so far via
// a size-k min-heap; subsequent projections read the updated floor directly.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "common.hpp"

namespace sling::itemsets {

using Supp = std::uint32_t;
using Item = std::int32_t;

struct Found {
    std::vector<Item> items;  // recoded item indices
    Supp supp;
};

class Reporter {
public:
    Reporter(Item n_items, unsigned zmin, unsigned zmax, Supp* floor, std::size_t k)
        : zmin_(zmin),
          zmax_(static_cast<unsigned>(
              std::min<std::size_t>(zmax, n_items > 0 ? static_cast<std::size_t>(n_items) : 0))),
          floor_(floor),
          k_(k),
          used_(n_items > 0 ? static_cast<std::size_t>(n_items) : 0, 0) {
        const std::size_t cap = static_cast<std::size_t>(zmax_);
        items_.reserve(cap + 1);
        supps_.reserve(cap + 2);
        pexcnt_.reserve(cap + 2);
        supps_.push_back(0);  // empty set support, filled by caller via set_total()
        pexcnt_.push_back(0);
    }

    void set_total(Supp total) { supps_[0] = total; }

    // True when `n` additional items still fit within `zmax_`.
    bool xable(unsigned n) const { return items_.size() + n <= zmax_; }
    Supp supp() const { return supps_.back(); }

    void add(Item item, Supp supp) {
        used_[static_cast<std::size_t>(item)] = 1;
        items_.push_back(item);
        supps_.push_back(supp);
        pexcnt_.push_back(0);
    }

    void addpex(Item item) {
        const std::size_t idx = static_cast<std::size_t>(item);
        if (used_[idx]) return;  // already in the prefix or its perfect extensions
        used_[idx] = 1;
        pexs_.push_back(item);
        ++pexcnt_.back();
    }

    void remove() {
        for (unsigned i = pexcnt_.back(); i-- > 0;) {
            used_[static_cast<std::size_t>(pexs_.back())] = 0;
            pexs_.pop_back();
        }
        pexcnt_.pop_back();
        used_[static_cast<std::size_t>(items_.back())] = 0;
        items_.pop_back();
        supps_.pop_back();
    }

    // Checks support and size bounds, then emits the current prefix combined
    // with every subset of its collected perfect extensions.
    void report() {
        const Supp s = supps_.back();
        const std::size_t n = pexs_.size();
        if (s < *floor_) return;
        if (items_.size() > zmax_ || items_.size() + n < zmin_) return;
        hypercube(n, s);
    }

    std::size_t reported() const { return reported_; }
    // Kept itemsets, in arbitrary order; at most k of them.
    std::vector<Found>& found() { return found_; }

private:
    void hypercube(std::size_t n, Supp s) {
        while (n > 0) {
            items_.push_back(pexs_[pexs_.size() - n]);
            --n;
            if (items_.size() + n >= zmin_ && items_.size() <= zmax_) hypercube(n, s);
            items_.pop_back();
        }
        if (items_.size() >= zmin_) emit(s);
    }

    void emit(Supp s) {
        ++reported_;
        if (k_ == 0) return;
        if (heap_.size() < k_) {
            heap_.push_back({s, found_.size()});
            std::push_heap(heap_.begin(), heap_.end(), WorstOnTop{});
            found_.push_back({items_, s});
        } else {
            if (s <= heap_.front().first) return;
            // The new itemset takes over the evicted one's slot in found_.
            const std::size_t slot = heap_.front().second;
            found_[slot].items.assign(items_.begin(), items_.end());
            found_[slot].supp = s;
            replace_heap_root(heap_, {s, slot}, WorstOnTop{});
        }
        if (heap_.size() >= k_ && heap_.front().first > *floor_) *floor_ = heap_.front().first;
    }

    struct WorstOnTop {
        bool operator()(const std::pair<Supp, std::size_t>& a,
                        const std::pair<Supp, std::size_t>& b) const {
            return a.first > b.first;
        }
    };

    unsigned zmin_;
    unsigned zmax_;
    Supp* floor_;
    std::size_t k_;
    std::vector<char> used_;
    std::vector<Item> items_;
    std::vector<Supp> supps_;
    std::vector<Item> pexs_;
    std::vector<unsigned> pexcnt_;  // perfect extensions added at each level
    std::vector<Found> found_;
    // (support, index into found_) of the k best itemsets, the worst at the root.
    std::vector<std::pair<Supp, std::size_t>> heap_;
    std::size_t reported_ = 0;
};

}  // namespace sling::itemsets
