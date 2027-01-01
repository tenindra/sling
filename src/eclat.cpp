// Copyright (c) 2027 Tenindra Abeywickrama
// Copyright (c) 2002-2022 Christian Borgelt (derived from eclat.c v5.24, MIT)
// SPDX-License-Identifier: MIT

// Eclat baseline for w = 0: item enumeration over vertical bit vectors with
// compacting bit-vector intersections. Uses Borgelt's portable 256x256 byte
// lookup table for projection compaction (no architecture-specific intrinsics).
//
// Algorithm:
//   M.J. Zaki. Scalable Algorithms for Association Mining. IEEE TKDE 12(3),
//   372-390, 2000.
// Bit-vector compaction and perfect-extension pruning derived from Christian
// Borgelt's Eclat v5.24 (2022-11-22, MIT license), bit-vector variant (-Ab).
//
// Why bit vectors rather than diffsets: on cohorts with a few hundred to around
// a thousand tumour samples, each vertical bit vector occupies only a handful
// of 64-bit words regardless of density, whereas diffsets pay per-element work
// without saving word width.
//
// Options (--param KEY=VALUE):
//   - perfect=0|1 (default 1): perfect-extension pruning;
//   - item_order=size_sum_asc|size_sum_desc|support_asc|support_desc: initial
//     item ordering (default: support_desc, so frequent prefixes raise the
//     floor early);
//   - reorder=0|1|desc: re-sort each projected level by conditional support
//     (1 ascending, desc descending, 0 off; default: 0, because level 0 starts
//     sorted descending and re-sorting every projection adds sort overhead with
//     little pruning gain).
//
// Scope differences from upstream Eclat:
//   - finds the k best itemsets and raises its support floor as it goes, instead
//     of taking a minimum support;
//   - reads this repository's cohort format with loading timed outside the
//     query window;
//   - implements only the bit-vector variant and frequent itemset target
//     (omitting tid-lists, diffsets, closed/maximal targets, and rules).
//
// Supports --fp-weight 0 only, without --min-score, and returns only
// combinations that some tumour sample carries. Normal-sample false positives
// are counted only for the returned top-k results after timing, to satisfy the
// shared output format.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "itemset_report.hpp"

using namespace sling;

namespace {

using sling::itemsets::Found;
using sling::itemsets::Item;
using sling::itemsets::Reporter;
using sling::itemsets::Supp;

struct Config {
    bool perfect = true;
    bool reorder = false;
    bool reorder_desc = false;
    std::string item_order = "support_desc";
};

Config parse_config(const Query& query, const Params& params) {
    if (query.fp_weight != 0.0) {
        param_error("eclat supports --fp-weight 0 only (score must be antimonotone)");
    }
    if (std::isfinite(query.min_score)) {
        param_error("eclat does not support --min-score");
    }
    check_param_keys(params, {"perfect", "item_order", "reorder"});
    Config cfg;
    cfg.perfect = param_switch(params, "perfect", true);
    cfg.item_order = param_choice(params, "item_order", "support_desc",
                                  {"size_sum_asc", "size_sum_desc", "support_asc", "support_desc"});
    const std::string mode = param_choice(params, "reorder", "0", {"0", "1", "desc"});
    cfg.reorder = mode != "0";
    cfg.reorder_desc = mode == "desc";
    return cfg;
}

// Borgelt's 256x256 byte lookup table for compacting intersections: for mask
// byte `m` and source byte `s`, `bitmap[m][s]` packs the bits of `s` at the
// positions where `m` is set into the lowest `bitcnt[m]` bits, low to high.
struct BitTable {
    std::uint8_t bitcnt[256]{};
    std::uint8_t bitmap[256][256]{};

    BitTable() {
        for (unsigned m = 1; m < 256; ++m) {
            bitcnt[m] = static_cast<std::uint8_t>(__builtin_popcount(m));
        }
        for (unsigned m = 1; m < 255; ++m) {
            for (unsigned b = 8; b-- > 0;) {
                if (((m >> b) & 1u) == 0) continue;
                for (unsigned s = 0; s < 256; ++s) {
                    bitmap[m][s] =
                        static_cast<std::uint8_t>((bitmap[m][s] << 1) | ((s >> b) & 1u));
                }
            }
        }
        for (unsigned s = 0; s < 256; ++s) {
            bitmap[255][s] = static_cast<std::uint8_t>(s);
        }
    }
};

const BitTable& bit_table() {
    static const BitTable table;
    return table;
}

// Extracts the bits of `src` at the positions where `mask` is set, packed
// contiguously into `dst`, and returns how many extracted bits are 1. Compacting
// on the fly shrinks projected vectors to ceil(supp / 64) 64-bit words.
Supp compact_intersect(const Word* src, const Word* mask, std::size_t words, Word* dst,
                       const BitTable& tbl) {
    Word out = 0;
    unsigned bits = 0;
    Supp count = 0;
    for (std::size_t i = 0; i < words; ++i) {
        Word m = mask[i];
        if (m == 0) continue;
        Word s = src[i];
        for (; m != 0; m >>= 8, s >>= 8) {
            const unsigned mb = static_cast<unsigned>(m & 0xffu);
            if (mb == 0) continue;
            const std::uint8_t x = tbl.bitmap[mb][s & 0xffu];
            const unsigned c = tbl.bitcnt[mb];
            count += tbl.bitcnt[x];
            out |= static_cast<Word>(x) << bits;
            bits += c;
            if (bits < 64) continue;
            bits -= 64;
            *dst++ = out;
            // Before adding c in [1, 8], bits lay in [56, 63], so c - bits equals
            // 64 - old_bits, strictly in [1, 8] (never 0 or 64).
            out = static_cast<Word>(x) >> (c - bits);
        }
    }
    if (bits > 0) *dst = out;
    return count;
}

class Eclat {
public:
    Eclat(const Dataset& data, const Query& query, Config cfg)
        : data_(data), query_(query), cfg_(std::move(cfg)) {
        if (data_.tumour.rows() > std::numeric_limits<Supp>::max()) {
            std::fprintf(stderr, "error: tumour sample count exceeds 32-bit support limit\n");
            std::exit(1);
        }
        if (data_.genes.size() > static_cast<std::size_t>(std::numeric_limits<Item>::max())) {
            std::fprintf(stderr, "error: gene count exceeds 32-bit item index limit\n");
            std::exit(1);
        }
        zmin_ = query.min_hits;
        zmax_ = query.max_hits;
    }

    std::vector<Result> run() {
        const Timer prep_timer;
        tbl_ = &bit_table();
        build_vectors();
        prep_s_ = prep_timer.seconds();

        const Timer search_timer;
        rep_ = std::make_unique<Reporter>(static_cast<Item>(genes_.size()), zmin_, zmax_, &floor_,
                                          query_.k);
        rep_->set_total(static_cast<Supp>(rows_));
        if (!level_.empty()) recurse(0, level_.size(), words_);
        search_s_ = search_timer.seconds();

        const Timer report_timer;
        std::vector<Result> results = take_top_k();
        report_s_ = report_timer.seconds();
        return results;
    }

    std::string stats() const {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "nodes=%zu projections=%zu isects=%zu stale=%zu reported=%zu items=%zu "
                      "floor=%u prep_s=%.9f search_s=%.9f report_s=%.9f arena_bytes=%.0f",
                      nodes_, projections_, isects_, stale_, rep_ ? rep_->reported() : 0,
                      genes_.size(), floor_, prep_s_, search_s_, report_s_,
                      static_cast<double>(arena_.capacity() * sizeof(Word)));
        return buf;
    }

private:
    struct Vec {
        Item item;
        Supp supp;
        std::size_t at;  // word offset into arena_
    };

    void build_vectors() {
        const std::size_t n_genes = data_.genes.size();
        rows_ = data_.tumour.rows();
        words_ = (rows_ + 63) / 64;

        std::vector<Supp> support(n_genes, 0);
        for (std::size_t g = 0; g < n_genes; ++g) {
            const Word* col = data_.tumour.column(g);
            Supp count = 0;
            for (std::size_t w = 0; w < data_.tumour.words(); ++w) {
                count += static_cast<Supp>(__builtin_popcountll(col[w]));
            }
            support[g] = count;
            if (count >= floor_) genes_.push_back(static_cast<GeneId>(g));
        }

        zmax_ = static_cast<unsigned>(std::min<std::size_t>(query_.max_hits, genes_.size()));

        const bool by_support = cfg_.item_order.rfind("support", 0) == 0;
        std::vector<std::uint64_t> row_len;
        std::vector<std::uint64_t> size_sum;
        if (!by_support) {
            row_len.assign(rows_, 0);
            size_sum.assign(n_genes, 0);
            for (const GeneId g : genes_) {
                for (std::size_t t = 0; t < rows_; ++t) {
                    if (data_.tumour.get(t, g)) ++row_len[t];
                }
            }
            for (const GeneId g : genes_) {
                std::uint64_t sum = 0;
                for (std::size_t t = 0; t < rows_; ++t) {
                    if (data_.tumour.get(t, g)) sum += row_len[t];
                }
                size_sum[g] = sum;
            }
        }
        const bool descending =
            cfg_.item_order.size() > 4 &&
            cfg_.item_order.compare(cfg_.item_order.size() - 4, 4, "desc") == 0;
        std::sort(genes_.begin(), genes_.end(), [&](GeneId a, GeneId b) {
            const std::uint64_t ka = by_support ? support[a] : size_sum[a];
            const std::uint64_t kb = by_support ? support[b] : size_sum[b];
            if (ka != kb) return descending ? ka > kb : ka < kb;
            return a < b;
        });

        // Reserve what all levels down to depth zmax_ can need, so that an early
        // projection does not copy level 0 by growing the vector. The cap keeps
        // a very large max_hits from reserving memory it will not use.
        constexpr std::size_t kMaxPreReserveBytes = std::size_t{256} << 20;
        const std::size_t headroom = 2 + static_cast<std::size_t>(zmax_);
        const std::size_t base_words = genes_.size() * words_;
        if (base_words > 0) {
            const std::size_t max_words = kMaxPreReserveBytes / sizeof(Word);
            const std::size_t want_words =
                headroom <= max_words / base_words ? base_words * headroom
                                                   : std::max(base_words, max_words);
            arena_.reserve(want_words);
        }
        arena_.assign(base_words, 0);
        if (!genes_.empty()) {
            const std::size_t max_vecs = kMaxPreReserveBytes / sizeof(Vec);
            const std::size_t want_vecs =
                headroom <= max_vecs / genes_.size() ? genes_.size() * headroom
                                                     : std::max(genes_.size(), max_vecs);
            level_.reserve(want_vecs);
        }
        for (std::size_t i = 0; i < genes_.size(); ++i) {
            const std::size_t at = i * words_;
            const Word* col = data_.tumour.column(genes_[i]);
            std::copy(col, col + words_, arena_.begin() + static_cast<std::ptrdiff_t>(at));
            level_.push_back({static_cast<Item>(i), support[genes_[i]], at});
        }
    }

    // Processes level_[first .. first + count), each vector having `words`
    // 64-bit words. Item k is extended against every earlier item i < k.
    void recurse(std::size_t first, std::size_t count, std::size_t words) {
        ++nodes_;
        const bool projectable = count > 1 && rep_->xable(2);
        if (cfg_.reorder && count > 4) {
            const bool desc = cfg_.reorder_desc;
            std::sort(level_.begin() + static_cast<std::ptrdiff_t>(first),
                      level_.begin() + static_cast<std::ptrdiff_t>(first + count),
                      [desc](const Vec& a, const Vec& b) {
                          if (a.supp != b.supp) return desc ? a.supp > b.supp : a.supp < b.supp;
                          return a.item < b.item;
                      });
        }
        for (std::size_t k = 0; k < count; ++k) {
            const Vec v = level_[first + k];
            // The floor may have risen since this level was built, and an item
            // below it can be neither reported nor extended. Later items must
            // still be tried, because a level need not be in decreasing order
            // of support: reorder=0 keeps the parent's order, reorder=1 sorts
            // ascending, and levels of at most 4 items are never sorted.
            if (v.supp < floor_) {
                ++stale_;
                continue;
            }
            rep_->add(v.item, v.supp);
            if (projectable && k > 0) {
                const std::size_t len = (static_cast<std::size_t>(v.supp) + 63) / 64;
                const Supp pex = cfg_.perfect ? v.supp : std::numeric_limits<Supp>::max();
                const std::size_t arena_mark = arena_.size();
                const std::size_t level_mark = level_.size();
                arena_.resize(arena_mark + k * len, 0);
                std::size_t at = arena_mark;
                std::size_t m = 0;
                for (std::size_t i = 0; i < k; ++i) {
                    // Copy by value so level_.push_back cannot invalidate `u`.
                    const Vec u = level_[first + i];
                    if (u.supp < floor_) {  // later items may still qualify, as above
                        ++stale_;
                        continue;
                    }
                    ++isects_;
                    const Supp supp = compact_intersect(&arena_[u.at], &arena_[v.at], words,
                                                        &arena_[at], *tbl_);
                    if (supp < floor_) continue;
                    if (supp >= pex) {
                        rep_->addpex(u.item);
                        continue;
                    }
                    level_.push_back({u.item, supp, at});
                    ++m;
                    at += len;
                }
                if (m > 0) {
                    ++projections_;
                    recurse(level_mark, m, len);
                }
                level_.resize(level_mark);
                arena_.resize(arena_mark);
            }
            rep_->report();
            rep_->remove();
        }
    }

    std::vector<Result> take_top_k() {
        std::vector<Found>& found = rep_->found();
        std::vector<Result> results;
        results.reserve(std::min(found.size(), query_.k));
        std::vector<std::pair<Supp, std::size_t>> order;
        order.reserve(found.size());
        for (std::size_t i = 0; i < found.size(); ++i) order.push_back({found[i].supp, i});
        const std::size_t want = std::min(order.size(), query_.k);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(want),
                          order.end(), [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (std::size_t i = 0; i < want; ++i) {
            const Found& f = found[order[i].second];
            Result r;
            r.genes.reserve(f.items.size());
            for (const Item item : f.items) {
                r.genes.push_back(genes_[static_cast<std::size_t>(item)]);
            }
            std::sort(r.genes.begin(), r.genes.end());
            r.tp = f.supp;
            r.fp = 0;
            r.score = query_.score(f.supp, 0);
            results.push_back(std::move(r));
        }
        return results;
    }

    const Dataset& data_;
    const Query& query_;
    Config cfg_;
    const BitTable* tbl_ = nullptr;
    unsigned zmin_ = 1;
    unsigned zmax_ = 1;
    Supp floor_ = 1;
    std::size_t rows_ = 0;
    std::size_t words_ = 0;
    std::vector<GeneId> genes_;
    std::vector<Word> arena_;
    std::vector<Vec> level_;
    std::unique_ptr<Reporter> rep_;
    std::size_t nodes_ = 0;
    std::size_t projections_ = 0;
    std::size_t isects_ = 0;
    std::size_t stale_ = 0;
    double prep_s_ = 0.0;
    double search_s_ = 0.0;
    double report_s_ = 0.0;
};

std::size_t count_fp(const BinaryMatrix& normal, const std::vector<GeneId>& genes) {
    const std::size_t words = normal.words();
    std::size_t count = 0;
    for (std::size_t w = 0; w < words; ++w) {
        Word bits = ~Word{0};
        for (const GeneId g : genes) bits &= normal.column(g)[w];
        count += static_cast<std::size_t>(__builtin_popcountll(bits));
    }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    Config cfg = parse_config(options.query, options.params);

    const Timer load_timer;
    const Dataset data = load_dataset(options.data_dir);
    const double load_s = load_timer.seconds();

    const Timer query_timer;
    Eclat search(data, options.query, std::move(cfg));
    std::vector<Result> results = search.run();
    const double query_s = query_timer.seconds();

    for (Result& r : results) r.fp = count_fp(data.normal, r.genes);
    print_output(load_s, query_s, std::move(results), search.stats());
}
