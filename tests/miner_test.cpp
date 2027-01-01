// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// In-process checks of Miner:
//   - removing tumour samples, across word widths and boundary cases;
//   - counting and intersecting across SIMD register boundaries (0 to 18 words);
//   - the order among genes of equal support after removals and rebuilds;
//   - one index answering any sequence of queries as a fresh index per query
//     does;
//   - the width of a derived first phase;
//   - the FP floors a child inherits, and the test of a whole node at the normal
//     samples its candidates share.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "miner.hpp"

using namespace sling;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAILED line %d: %s\n", line, what);
        ++failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<double> sorted_scores(const std::vector<Result>& results) {
    std::vector<double> scores;
    scores.reserve(results.size());
    for (const Result& r : results) scores.push_back(r.score);
    std::sort(scores.begin(), scores.end(), std::greater<double>());
    return scores;
}

Dataset build_subset(const Dataset& full, const std::vector<bool>& alive) {
    std::size_t n_live = 0;
    for (const bool keep : alive) n_live += keep ? 1 : 0;
    Dataset sub;
    sub.genes = full.genes;
    sub.tumour = BinaryMatrix(n_live, full.genes.size());
    sub.normal = full.normal;
    std::size_t dst = 0;
    for (std::size_t r = 0; r < full.tumour.rows(); ++r) {
        if (!alive[r]) continue;
        for (std::size_t g = 0; g < full.genes.size(); ++g) {
            if (full.tumour.get(r, g)) sub.tumour.set(dst, g);
        }
        ++dst;
    }
    return sub;
}

// Every counter that is not a time: the search's work and widths, and the
// index's size and update counts.
std::vector<std::pair<std::string, double>> work_counters(const Miner& miner) {
    std::vector<std::pair<std::string, double>> out;
    for (const auto& [name, value] : miner.counters()) {
        if (name.size() < 2 || name.compare(name.size() - 2, 2, "_s") != 0) out.emplace_back(name, value);
    }
    return out;
}

bool same_results(const std::vector<Result>& a, const std::vector<Result>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].genes != b[i].genes || a[i].tp != b[i].tp || a[i].fp != b[i].fp || a[i].score != b[i].score) {
            return false;
        }
    }
    return true;
}

double counter_value(const Miner& miner, const std::string& name) {
    for (const auto& [k, v] : miner.counters()) {
        if (k == name) return v;
    }
    return -1.0;
}

// Exhaustive 1..3-gene reference over a small dataset to test word-width
// boundaries (0, 1, 7, 8, 9, 15, 16, 17, 18 words) on both SIMD and portable paths.
void check_word_widths() {
    constexpr std::size_t kGenes = 6;
    const std::vector<std::pair<std::size_t, std::size_t>> shapes = {
        {0, 0},     {1, 1},      {448, 64},   {512, 512},  {513, 513},
        {960, 331}, {1024, 1024}, {1025, 1025}, {1152, 600},
    };
    Query query;
    query.k = 10;
    query.min_hits = 1;
    query.max_hits = 3;
    query.fp_weight = 1.5;

    for (const auto& [nt, nn] : shapes) {
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(nt, kGenes);
        ds.normal = BinaryMatrix(nn, kGenes);
        for (std::size_t r = 0; r < nt; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 5) + g * 13 + 1) % 17) < 7) ds.tumour.set(r, g);
            }
        }
        for (std::size_t r = 0; r < nn; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 3) + g * 7) % 13) < 4) ds.normal.set(r, g);
            }
        }

        const auto count_combo = [&](const std::vector<GeneId>& combo) {
            std::size_t tp = 0;
            std::size_t fp = 0;
            for (std::size_t r = 0; r < nt; ++r) {
                bool ok = true;
                for (const GeneId g : combo) ok = ok && ds.tumour.get(r, g);
                if (ok) ++tp;
            }
            for (std::size_t r = 0; r < nn; ++r) {
                bool ok = true;
                for (const GeneId g : combo) ok = ok && ds.normal.get(r, g);
                if (ok) ++fp;
            }
            return std::pair<std::size_t, std::size_t>{tp, fp};
        };

        std::vector<double> all_scores;
        for (GeneId a = 0; a < kGenes; ++a) {
            auto [tp1, fp1] = count_combo({a});
            all_scores.push_back(query.score(tp1, fp1));
            for (GeneId b = a + 1; b < kGenes; ++b) {
                auto [tp2, fp2] = count_combo({a, b});
                all_scores.push_back(query.score(tp2, fp2));
                for (GeneId c = b + 1; c < kGenes; ++c) {
                    auto [tp3, fp3] = count_combo({a, b, c});
                    all_scores.push_back(query.score(tp3, fp3));
                }
            }
        }
        std::sort(all_scores.begin(), all_scores.end(), std::greater<double>());
        all_scores.resize(query.k);

        Miner miner(ds, {{"prefix_genes", "3"}});
        const auto got = miner.run(query);
        CHECK(got.size() == query.k);
        CHECK(sorted_scores(got) == all_scores);
        for (const Result& r : got) {
            auto [tp, fp] = count_combo(r.genes);
            CHECK(r.tp == tp && r.fp == fp && r.score == query.score(tp, fp));
        }

        // Also test removing samples across the 16-word SIMD boundary (18 words:
        // 1152 -> 950 -> 500 live rows).
        if (nt == 1152) {
            std::vector<bool> alive(nt, true);
            for (const std::size_t drop_to : {std::size_t{950}, std::size_t{500}}) {
                std::vector<std::size_t> batch;
                std::size_t live = 0;
                for (std::size_t r = 0; r < nt; ++r) {
                    if (!alive[r]) continue;
                    if (live >= drop_to) {
                        alive[r] = false;
                        batch.push_back(r);
                    } else {
                        ++live;
                    }
                }
                miner.remove_tumour_samples(batch);
                const Dataset sub = build_subset(ds, alive);
                Miner fresh(sub, {{"prefix_genes", "0"}});
                CHECK(sorted_scores(miner.run(query)) == sorted_scores(fresh.run(query)));
            }
        }
    }
}

// Genes 0 and 1 tie on tumour support only after samples 3 and 4 are removed;
// gene 1 has more support in the whole cohort, gene 0 the lower id. Genes of
// equal tumour support are ordered by normal support, then gene id, which no
// removal changes, so the in-place miner and one built on the remaining samples
// order them alike. With neither gene in a normal sample, both return gene 0.
// With gene 0 in one and gene 1 in none, both put gene 1 first, where the
// skyline ends.
void check_tie_order() {
    for (const bool normal : {false, true}) {
        Dataset full;
        full.genes = {"g0", "g1"};
        full.tumour = BinaryMatrix(6, 2);
        full.normal = BinaryMatrix(2, 2);
        for (std::size_t r = 0; r < 3; ++r) full.tumour.set(r, 0);
        for (std::size_t r = 0; r < 5; ++r) full.tumour.set(r, 1);
        if (normal) full.normal.set(0, 0);

        Query query;
        query.k = 1;
        query.min_hits = 1;
        query.max_hits = 2;
        query.fp_weight = 10.0;

        Miner in_place(full, {});
        in_place.remove_tumour_samples({3, 4});
        std::vector<bool> alive(6, true);
        alive[3] = alive[4] = false;
        const Dataset residual = build_subset(full, alive);
        Miner rebuilt(residual, {});

        const auto kept = in_place.run(query);
        const auto fresh = rebuilt.run(query);
        CHECK(kept.size() == 1 && fresh.size() == 1);
        if (kept.size() != 1 || fresh.size() != 1) return;
        CHECK(kept[0].score == 3.0 && fresh[0].score == 3.0);
        CHECK(kept[0].genes == fresh[0].genes);
        if (!normal) CHECK(kept[0].genes == std::vector<GeneId>{0});
        // The skyline ends at the first gene of least normal support.
        CHECK(counter_value(in_place, "skyline_end") == 1.0);
        CHECK(counter_value(rebuilt, "skyline_end") == 1.0);
    }
}

// Every rank of the support order, for an even and an odd number of genes, at
// construction and after a removal: genes by decreasing tumour support, equal
// ones by increasing normal support. A first phase over the first m genes at
// one hit and k = m ends with the lowest score among them as its threshold.
void check_support_order_ranks() {
    struct Gene {
        std::size_t tp;  // before two samples that every gene carries are removed
        std::size_t fp;
    };
    const std::vector<Gene> all = {{7, 9}, {8, 5}, {7, 4}, {7, 12}, {8, 2}, {7, 6},
                                   {8, 7}, {7, 11}, {7, 8}, {8, 3}, {7, 10}};
    for (const std::size_t n : {all.size() - 1, all.size()}) {
        Dataset data;
        data.tumour = BinaryMatrix(8, n);
        data.normal = BinaryMatrix(12, n);
        for (std::size_t g = 0; g < n; ++g) {
            data.genes.push_back("g" + std::to_string(g));
            for (std::size_t r = 8 - all[g].tp; r < 8; ++r) data.tumour.set(r, g);
            for (std::size_t r = 0; r < all[g].fp; ++r) data.normal.set(r, g);
        }
        std::vector<Gene> order(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n));
        std::sort(order.begin(), order.end(), [](const Gene& a, const Gene& b) {
            return a.tp != b.tp ? a.tp > b.tp : a.fp < b.fp;
        });
        for (const std::size_t removed : {std::size_t{0}, std::size_t{2}}) {
            double lowest = 8.0;
            for (std::size_t m = 1; m < n; ++m) {
                const double tp = static_cast<double>(order[m - 1].tp - removed);
                lowest = std::min(lowest, tp - static_cast<double>(order[m - 1].fp));
                Miner miner(data, {{"prefix_genes", std::to_string(m)}});
                if (removed > 0) miner.remove_tumour_samples({6, 7});
                Query query;
                query.k = m;
                query.min_hits = 1;
                query.max_hits = 1;
                query.fp_weight = 1.0;
                CHECK(miner.run(query).size() == m);
                CHECK(counter_value(miner, "prefix_theta") == lowest);
            }
        }
    }
}

// One index answers any sequence of queries, of any hit range, k, and w, as an
// index built for each query alone does: the same combinations in the same
// order and the same work counters, whichever queries came before. A query
// that widens grows only its own buffers, so it cannot change a later query.
void check_one_index_many_queries() {
    constexpr std::size_t kGenes = 40;
    constexpr std::size_t kTumour = 150;  // 3 words
    constexpr std::size_t kNormal = 90;   // 2 words
    Dataset ds;
    for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
    ds.tumour = BinaryMatrix(kTumour, kGenes);
    ds.normal = BinaryMatrix(kNormal, kGenes);
    // A fixed linear congruential sequence, with per-gene densities from 1/16
    // to 1/2 so that the genes' supports differ and searches widen.
    std::uint64_t state = 12345;
    const auto next = [&state] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 33;
    };
    for (std::size_t g = 0; g < kGenes; ++g) {
        const std::uint64_t per_16 = 1 + g % 8;
        for (std::size_t r = 0; r < kTumour; ++r) {
            if (next() % 16 < per_16) ds.tumour.set(r, g);
        }
        for (std::size_t r = 0; r < kNormal; ++r) {
            if (next() % 32 < per_16) ds.normal.set(r, g);
        }
    }

    std::vector<Query> queries;
    for (const auto [lo, hi] : {std::pair{1u, 1u}, std::pair{2u, 3u}, std::pair{3u, 5u}, std::pair{6u, 7u}}) {
        for (const std::size_t k : {std::size_t{1}, std::size_t{10}, std::size_t{100}}) {
            for (const double w : {0.0, 0.5, 10.0}) {
                Query q;
                q.min_hits = lo;
                q.max_hits = hi;
                q.k = k;
                q.fp_weight = w;
                queries.push_back(q);
            }
        }
    }

    for (const Params& params : {Params{}, Params{{"prefix_genes", "3"}}}) {
        std::vector<std::vector<Result>> want;
        std::vector<std::vector<std::pair<std::string, double>>> want_counters;
        bool widened = false;
        for (const Query& q : queries) {
            Miner fresh(ds, params);
            want.push_back(fresh.run(q));
            want_counters.push_back(work_counters(fresh));
            widened = widened || counter_value(fresh, "phases") == 2.0;
        }
        CHECK(widened);

        Miner shared(ds, params);
        const double index_bytes = shared.index_bytes();
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t j = 0; j < queries.size(); ++j) {
                const std::size_t i = pass == 0 ? j : queries.size() - 1 - j;
                CHECK(same_results(shared.run(queries[i]), want[i]));
                CHECK(work_counters(shared) == want_counters[i]);
            }
        }
        CHECK(shared.index_bytes() == index_bytes);
    }
}

// What ends a derived first phase: the best singleton score, the end of the
// skyline, or the cap at support w. Then strict support cutoffs across ties and
// gaps, and the end of the skyline moving as tumour samples are removed, both by
// the removal that leaves one word of live samples and by one after it.
void check_width_lookup() {
    using Supports = std::vector<std::pair<std::size_t, std::size_t>>;
    const auto make_dataset = [](std::size_t nt, std::size_t nn, const Supports& supports) {
        Dataset ds;
        ds.tumour = BinaryMatrix(nt, supports.size());
        ds.normal = BinaryMatrix(nn, supports.size());
        for (std::size_t g = 0; g < supports.size(); ++g) {
            ds.genes.push_back("g" + std::to_string(g));
            for (std::size_t r = 0; r < supports[g].first; ++r) ds.tumour.set(r, g);
            for (std::size_t r = 0; r < supports[g].second; ++r) ds.normal.set(r, g);
        }
        return ds;
    };
    {
        const Dataset ds = make_dataset(6, 3, {{6, 3}, {5, 2}, {4, 1}, {3, 1}, {2, 1}});
        Miner miner(ds, {});
        // The hit range must not affect the width.
        for (unsigned hits = 1; hits <= 3; ++hits) {
            const auto width = [&](double w) {
                miner.run(Query{1, hits, 3, w});
                CHECK(counter_value(miner, "skyline_end") == 3);
                return counter_value(miner, "first_width");
            };
            CHECK(width(0.25) == 1);  // rank 1 scores 5.25, rank 2 has support 5
            CHECK(width(0.5) == 2);   // rank 1 scores 4.5, rank 3 has support 4
            CHECK(width(1) == 3);     // ranks 1 to 3 score 3, the support of rank 4
            CHECK(width(1.25) == 3);  // rank 3 scores 2.75, below rank 4: the skyline ends
            CHECK(width(4) == 2);     // rank 3 has support w: the cap
        }
    }
    {
        // The first three singleton scores are 4, 7 and 2. Only rank 2's
        // score reaches rank 4's support of 7, so the scan must remember it.
        const Dataset ds = make_dataset(10, 6, {{10, 6}, {9, 2}, {8, 6}, {7, 1}, {6, 0}});
        Miner miner(ds, {});
        miner.run(Query{1, 3, 3, 1});
        CHECK(counter_value(miner, "skyline_end") == 5);
        CHECK(counter_value(miner, "first_width") == 3);
    }

    Dataset ds;
    ds.genes = {"A", "B", "C", "D"};
    ds.tumour = BinaryMatrix(65, 4);
    ds.normal = BinaryMatrix(1, 4);
    for (std::size_t r = 0; r < 5; ++r) ds.tumour.set(r, 0);
    for (std::size_t r = 0; r < 3; ++r) {
        ds.tumour.set(r, 1);
        ds.tumour.set(r, 2);
        ds.normal.set(0, r);
    }
    ds.tumour.set(2, 3);
    ds.tumour.set(64, 3);

    Miner miner(ds, {});
    const auto check_width = [&](double w, double end, double width) {
        miner.run(Query{1, 1, 1, w});
        CHECK(counter_value(miner, "skyline_end") == end);
        CHECK(counter_value(miner, "first_width") == width);
    };
    // Supports 5, 3, 3, 2. Only D has no normal support.
    check_width(1.5, 4, 1);
    check_width(2, 4, 1);  // first score 3, the next support
    CHECK(counter_value(miner, "widened") == 0);
    check_width(3, 4, 1);
    CHECK(counter_value(miner, "widened") == 3);  // first score 2
    check_width(3.5, 4, 1);
    CHECK(counter_value(miner, "widened") == 4);  // first score 1.5
    check_width(5, 4, 0);
    check_width(65, 4, 0);
    check_width(0, 0, 0);

    miner.remove_tumour_samples({0});  // 64 live rows, supports 4, 2, 2, 2
    check_width(1.5, 2, 1);
    check_width(2, 2, 1);
    miner.remove_tumour_samples({1, 3});  // same word, supports 2, 1, 1, 2
    check_width(1.5, 1, 1);
    check_width(2, 1, 0);
}

// Extreme queries: scores of negative infinity still enter a result list that is
// not full, the skyline can end far past the largest combination size, and it can
// end before the smallest.
void check_extreme_queries() {
    {
        constexpr std::size_t kGenes = 6;
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(4, kGenes);
        ds.normal = BinaryMatrix(2, kGenes);
        for (std::size_t g = 0; g < kGenes; ++g) {
            for (std::size_t r = 0; r < 4; ++r) ds.tumour.set(r, g);
            for (std::size_t r = 0; r < 2; ++r) ds.normal.set(r, g);
        }

        Query query;
        query.k = 50;
        query.min_hits = 2;
        query.max_hits = 3;
        query.fp_weight = 1e308;

        // C(6, 2) + C(6, 3) = 15 + 20 = 35 eligible combinations, all scoring -inf.
        constexpr std::size_t kExpected = 35;
        for (const Params& params : {Params{{"prefix_genes", "0"}}, Params{}}) {
            Miner miner(ds, params);
            const auto got = miner.run(query);
            CHECK(got.size() == kExpected);
            for (const Result& r : got) {
                CHECK(r.tp == 4 && r.fp == 2 && std::isinf(r.score) && r.score < 0.0);
            }
        }
    }

    {
        // 1,050 genes at (TP = 2, FP = 1) followed by 50 genes at (TP = 1, FP = 0):
        // the skyline ends at rank 1,051, and the first phase one gene earlier,
        // where the next gene has less support than the best singleton score.
        constexpr std::size_t kGenes = 1100;
        constexpr std::size_t kEnd = 1051;
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(2, kGenes);
        ds.normal = BinaryMatrix(1, kGenes);
        for (std::size_t g = 0; g < kEnd - 1; ++g) {
            ds.tumour.set(0, g);
            ds.tumour.set(1, g);
            ds.normal.set(0, g);
        }
        for (std::size_t g = kEnd - 1; g < kGenes; ++g) ds.tumour.set(0, g);

        Query query;
        query.k = 100;
        query.min_hits = 1;
        query.max_hits = 500;
        query.fp_weight = 0.5;
        query.min_score = 2.0;  // prunes every gene immediately so the check is instant

        Miner miner(ds, {});
        const auto got = miner.run(query);
        CHECK(got.empty());
        CHECK(counter_value(miner, "skyline_end") == static_cast<double>(kEnd));
        CHECK(counter_value(miner, "first_width") == static_cast<double>(kEnd - 1));
    }

    {
        // The first width ignores the smallest combination size (min_hits): at
        // w = 0 it is 0, and at w > 0 a skyline that ends before min_hits genes
        // still sets it, while widening finds every eligible combination.
        constexpr std::size_t kGenes = 5;
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(6, kGenes);
        ds.normal = BinaryMatrix(2, kGenes);
        // Gene 0 has the highest tumour support (5) and no normal samples, so
        // skyline_end = 1 < min_hits = 3.
        for (std::size_t r = 0; r < 5; ++r) ds.tumour.set(r, 0);
        for (std::size_t g = 1; g < kGenes; ++g) {
            for (std::size_t r = 0; r < 4; ++r) ds.tumour.set(r, g);
            ds.normal.set(0, g);
        }

        Query q_pos;
        q_pos.k = 5;
        q_pos.min_hits = 3;
        q_pos.max_hits = 4;
        q_pos.fp_weight = 1.0;
        Miner m_pos(ds, {});
        Miner m_pos_all(ds, {{"prefix_genes", "0"}});
        const auto got_pos = m_pos.run(q_pos);
        CHECK(sorted_scores(got_pos) == sorted_scores(m_pos_all.run(q_pos)));
        CHECK(counter_value(m_pos, "skyline_end") == 1.0);
        CHECK(counter_value(m_pos, "first_width") == 1.0);

        Query q_zero = q_pos;
        q_zero.fp_weight = 0.0;
        Miner m_zero(ds, {});
        Miner m_zero_all(ds, {{"prefix_genes", "0"}});
        const auto got_zero = m_zero.run(q_zero);
        CHECK(sorted_scores(got_zero) == sorted_scores(m_zero_all.run(q_zero)));
        CHECK(counter_value(m_zero, "skyline_end") == 0.0);
        CHECK(counter_value(m_zero, "first_width") == 0.0);
    }
}

// Sample counts at both ends of each word width up to 17, the first beyond the
// 16-word SIMD limit, plus partially filled final words of varying lengths.
std::vector<std::size_t> simd_row_counts() {
    std::vector<std::size_t> rows = {130, 200, 248, 300, 400, 460, 550, 700};
    for (std::size_t words = 1; words <= 17; ++words) {
        rows.push_back((words - 1) * 64 + 1);
        rows.push_back(words * 64);
    }
    return rows;
}

// Exercises SIMD counting, intersection, and filtering across word widths 1..17,
// plus multi-step sample removal across intact words, empty words, and 64-row
// boundaries. With 37 genes, both the 16-wide tumour support filter and the
// four-table support histogram have genes left over for their tails.
void check_simd_edges() {
    // 1. Word widths 1..17 with 37 genes (37 = 2*16 + 5 and 9*4 + 1) at hits 1-4.
    for (const std::size_t nt : simd_row_counts()) {
        const std::size_t nn = nt;
        constexpr std::size_t kGenes = 37;
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(nt, kGenes);
        ds.normal = BinaryMatrix(nn, kGenes);
        for (std::size_t r = 0; r < nt; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 3) + g * 11 + 5) % 19) < 8) ds.tumour.set(r, g);
                if (((r * (g + 5) + g * 7 + 2) % 23) < 6) ds.normal.set(r, g);
            }
        }
        Query q;
        q.k = 20;
        q.min_hits = 1;
        q.max_hits = 4;
        q.fp_weight = 1.5;
        Miner miner(ds, {{"prefix_genes", "0"}});
        const auto got = miner.run(q);
        CHECK(got.size() == 20);
        for (const Result& r : got) {
            std::size_t tp = 0;
            std::size_t fp = 0;
            for (std::size_t s = 0; s < nt; ++s) {
                bool ok = true;
                for (const GeneId g : r.genes) ok = ok && ds.tumour.get(s, g);
                if (ok) ++tp;
            }
            for (std::size_t s = 0; s < nn; ++s) {
                bool ok = true;
                for (const GeneId g : r.genes) ok = ok && ds.normal.get(s, g);
                if (ok) ++fp;
            }
            CHECK(r.tp == tp && r.fp == fp && r.score == q.score(tp, fp));
        }
    }

    // 2. Multi-step sample removal across 43 genes: clearing an entire word,
    //    leaving intact words, crossing 64-row thresholds, and dropping to 1
    //    and 0 live rows while checking every gene's recounted support.
    constexpr std::size_t kGenes = 43;
    constexpr std::size_t kRows = 577;  // 10 words
    Dataset full;
    for (std::size_t g = 0; g < kGenes; ++g) full.genes.push_back("g" + std::to_string(g));
    full.tumour = BinaryMatrix(kRows, kGenes);
    full.normal = BinaryMatrix(248, kGenes);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t g = 0; g < kGenes; ++g) {
            if (((r * (g + 7) + g * 13 + 3) % 17) < 7) full.tumour.set(r, g);
        }
    }
    for (std::size_t r = 0; r < 248; ++r) {
        for (std::size_t g = 0; g < kGenes; ++g) {
            if (((r * (g + 2) + g * 5) % 13) < 3) full.normal.set(r, g);
        }
    }
    Query q;
    q.k = 20;
    q.min_hits = 1;
    q.max_hits = 2;
    q.fp_weight = 10.0;
    Query q1;
    q1.k = kGenes;
    q1.min_hits = 1;
    q1.max_hits = 1;
    q1.fp_weight = 0.0;
    // One index answers both queries.
    Miner miner(full, {{"prefix_genes", "0"}});
    std::vector<bool> alive(kRows, true);
    auto verify_step = [&](const std::vector<std::size_t>& drop) {
        miner.remove_tumour_samples(drop);
        const Dataset sub = build_subset(full, alive);
        Miner fresh(sub, {{"prefix_genes", "0"}});
        const auto got = miner.run(q);
        const auto want = fresh.run(q);
        CHECK(sorted_scores(got) == sorted_scores(want));
        for (const Result& r : got) {
            std::size_t tp = 0;
            for (std::size_t s = 0; s < sub.tumour.rows(); ++s) {
                bool ok = true;
                for (const GeneId g : r.genes) ok = ok && sub.tumour.get(s, g);
                if (ok) ++tp;
            }
            CHECK(r.tp == tp);
        }
        // Verify every single gene's updated support directly.
        const auto all_got = miner.run(q1);
        CHECK(all_got.size() == kGenes);
        for (const Result& r : all_got) {
            std::size_t tp = 0;
            for (std::size_t s = 0; s < sub.tumour.rows(); ++s) {
                if (sub.tumour.get(s, r.genes[0])) ++tp;
            }
            CHECK(r.tp == tp);
        }
    };
    std::size_t live = kRows;
    // Drop entire word 2 ([128..191]) + 1 row in word 5 so words 0, 1, 3, and 4
    // stay intact while leaving 512 live rows.
    {
        std::vector<std::size_t> drop;
        for (std::size_t s = 128; s < 192; ++s) {
            alive[s] = false;
            drop.push_back(s);
            --live;
        }
        alive[325] = false;
        drop.push_back(325);
        --live;
        verify_step(drop);  // 512 live rows in the original 10 words.
    }
    // Subsequent scattered drops down to 320, 255, 192, 128, 64, 37, 1, and 0 live rows.
    const std::vector<std::size_t> targets = {320, 255, 192, 128, 64, 37, 1, 0};
    for (const std::size_t target : targets) {
        std::vector<std::size_t> drop;
        for (std::size_t s = 0; s < kRows && live > target; ++s) {
            const std::size_t idx = (s * 73 + 19) % kRows;
            if (alive[idx]) {
                alive[idx] = false;
                drop.push_back(idx);
                --live;
            }
        }
        verify_step(drop);
    }
}

// Exercises remove_tumour_samples across every word width 1..17 (each vector
// width of count_columns, plus the word loop beyond 16 words), with single-word
// and multi-word removals, duplicate and out-of-range ids, and removal of every
// row.
void check_removal_word_widths() {
    constexpr std::size_t kGenes = 37;
    Query q1;
    q1.k = kGenes;
    q1.min_hits = 1;
    q1.max_hits = 1;
    q1.fp_weight = 0.0;
    Query q2;
    q2.k = 15;
    q2.min_hits = 1;
    q2.max_hits = 2;
    q2.fp_weight = 5.0;

    for (const std::size_t nt : simd_row_counts()) {
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(nt, kGenes);
        ds.normal = BinaryMatrix(32, kGenes);
        for (std::size_t r = 0; r < nt; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 5) + g * 11 + 1) % 17) < 6) ds.tumour.set(r, g);
            }
        }
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 3) + g * 7) % 19) < 3) ds.normal.set(r, g);
            }
        }

        Miner miner(ds, {{"prefix_genes", "0"}});
        std::vector<bool> alive(nt, true);
        auto check_step = [&](const std::vector<std::size_t>& batch) {
            for (const std::size_t s : batch) {
                if (s < nt) alive[s] = false;
            }
            miner.remove_tumour_samples(batch);
            const Dataset sub = build_subset(ds, alive);
            Miner fresh(sub, {{"prefix_genes", "0"}});
            CHECK(sorted_scores(miner.run(q1)) == sorted_scores(fresh.run(q1)));
            CHECK(sorted_scores(miner.run(q2)) == sorted_scores(fresh.run(q2)));
        };

        // First drop a single row, given twice and with an out-of-range id.
        check_step({0, 0, nt + 5});
        // Then drop every second surviving row across all words.
        std::vector<std::size_t> half;
        for (std::size_t r = 1; r < nt; r += 2) half.push_back(r);
        check_step(half);
        // Finally drop every remaining row (live_count == 0).
        std::vector<std::size_t> rest;
        for (std::size_t r = 0; r < nt; ++r) {
            if (alive[r]) rest.push_back(r);
        }
        check_step(rest);
    }
}

// Exhaustive 1..4-gene reference across normal word-width boundaries (1, 4, 5,
// 6, 8, 9, 16, 17, 18 words), so that the normal counts and floors of a whole
// search run on full and partial vectors and on the portable word chunks.
void check_normal_word_widths() {
    constexpr std::size_t kGenes = 7;
    constexpr std::size_t kTumour = 40;
    const std::vector<std::size_t> normal_counts = {
        1, 64, 248, 256, 257, 331, 512, 513, 1024, 1025, 1100,
    };
    Query query;
    query.k = 5;
    query.min_hits = 1;
    query.max_hits = 4;
    query.fp_weight = 2.0;

    for (const std::size_t nn : normal_counts) {
        for (const bool plant_shared_tail : {false, true}) {
            Dataset ds;
            for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
            ds.tumour = BinaryMatrix(kTumour, kGenes);
            ds.normal = BinaryMatrix(nn, kGenes);
            for (std::size_t r = 0; r < kTumour; ++r) {
                for (std::size_t g = 0; g < kGenes; ++g) {
                    if (((r * (g + 3) + g * 5 + 1) % 13) < 7) ds.tumour.set(r, g);
                }
            }
            for (std::size_t r = 0; r < nn; ++r) {
                for (std::size_t g = plant_shared_tail ? 1 : 0; g < kGenes; ++g) {
                    if (((r * (g + 2) + g * 7) % 17) < 3) ds.normal.set(r, g);
                }
            }
            if (plant_shared_tail) {
                // Plant shared normal rows at the start and end of the bitset so
                // the floor stays non-zero across the final word/chunk boundary,
                // while keeping gene 0 normal-free so a positive threshold forms early.
                for (std::size_t g = 1; g < kGenes; ++g) {
                    ds.normal.set(0, g);
                    ds.normal.set(nn - 1, g);
                }
                for (std::size_t r = 0; r < 25; ++r) ds.tumour.set(r, 0);
            }

            const auto count_combo = [&](const std::vector<GeneId>& combo) {
                std::size_t tp = 0;
                std::size_t fp = 0;
                for (std::size_t r = 0; r < kTumour; ++r) {
                    bool ok = true;
                    for (const GeneId g : combo) ok = ok && ds.tumour.get(r, g);
                    if (ok) ++tp;
                }
                for (std::size_t r = 0; r < nn; ++r) {
                    bool ok = true;
                    for (const GeneId g : combo) ok = ok && ds.normal.get(r, g);
                    if (ok) ++fp;
                }
                return std::pair<std::size_t, std::size_t>{tp, fp};
            };

            std::vector<double> all_scores;
            for (GeneId a = 0; a < kGenes; ++a) {
                auto [tp1, fp1] = count_combo({a});
                all_scores.push_back(query.score(tp1, fp1));
                for (GeneId b = a + 1; b < kGenes; ++b) {
                    auto [tp2, fp2] = count_combo({a, b});
                    all_scores.push_back(query.score(tp2, fp2));
                    for (GeneId c = b + 1; c < kGenes; ++c) {
                        auto [tp3, fp3] = count_combo({a, b, c});
                        all_scores.push_back(query.score(tp3, fp3));
                        for (GeneId d = c + 1; d < kGenes; ++d) {
                            auto [tp4, fp4] = count_combo({a, b, c, d});
                            all_scores.push_back(query.score(tp4, fp4));
                        }
                    }
                }
            }
            std::sort(all_scores.begin(), all_scores.end(), std::greater<double>());
            all_scores.resize(query.k);

            Miner miner(ds, {{"prefix_genes", "0"}});
            const auto got = miner.run(query);
            CHECK(got.size() == query.k);
            CHECK(sorted_scores(got) == all_scores);
            for (const Result& r : got) {
                const auto [tp, fp] = count_combo(r.genes);
                CHECK(r.tp == tp && r.fp == fp && r.score == query.score(tp, fp));
            }
        }
    }
}

// The node bound at new widened roots, with the one normal sample that decides
// it in each word of a column in turn, across the word widths of
// check_normal_word_widths. A new widened root has no parent that counted the
// normal samples its candidates share, so it must count them even when its
// filter drops nothing. A skipped count or a missed sample would change no
// answer, only the counter checked here; a sample counted in error loses the
// best answer.
void check_widened_root_floor() {
    constexpr std::size_t kGenes = 4;
    Query query;
    query.k = 1;
    query.min_hits = 1;
    query.max_hits = 4;
    query.fp_weight = 1.5;

    for (const std::size_t nn : {2, 64, 248, 256, 257, 331, 512, 513, 1024, 1025, 1100}) {
        for (std::size_t word = 0; word * 64 < nn; ++word) {
            for (const bool shared : {true, false}) {
                // Gene 0 has TP 30 and two normal samples, `row` and `other`, and
                // scores 27. The others have TP 28 and every normal sample but
                // those two, of which all have `row` if `shared`; otherwise gene
                // 1 has `row` and the rest have `other`.
                const std::size_t row = std::min(word * 64 + 63, nn - 1);
                const std::size_t other = (row + 1) % nn;
                Dataset ds;
                for (std::size_t g = 0; g < kGenes; ++g) {
                    ds.genes.push_back("g" + std::to_string(g));
                }
                ds.tumour = BinaryMatrix(30, kGenes);
                ds.normal = BinaryMatrix(nn, kGenes);
                for (std::size_t g = 0; g < kGenes; ++g) {
                    for (std::size_t r = 0; r < (g == 0 ? 30u : 28u); ++r) ds.tumour.set(r, g);
                    for (std::size_t r = 0; r < nn; ++r) {
                        const bool planted = r == row || r == other;
                        const bool carried = r == (shared || g == 1 ? row : other);
                        if (g == 0 ? planted : (!planted || carried)) ds.normal.set(r, g);
                    }
                }

                // The first phase searches gene 0 alone, which makes the others
                // widened roots. Every combination of two or more genes has TP
                // 28, above the threshold of 27, so the filter keeps every
                // partner. If `row` is shared, roots 2 and 3 return with two and
                // three partners, as 28 - 1.5 does not beat 27. Otherwise root 2
                // shares no normal sample with its partners and must go on to
                // find that all three together score 28.
                Miner miner(ds, {{"prefix_genes", "1"}});
                const auto got = miner.run(query);
                CHECK(got.size() == 1 && got[0].score == (shared ? 27.0 : 28.0));
                CHECK(counter_value(miner, "node_floor_prunes") == (shared ? 5.0 : 0.0));
            }
        }
    }
}

// Compares small random cohorts, searched to depth 6, with exhaustive
// enumeration. Most normal samples carry most genes, so children inherit FP
// floors above zero. Weights with no exact binary form, and minimum scores
// equal to a combination's score or one rounding step below it, put the
// threshold where the integer TP cutoff at a floor depends on how the score
// rounds.
void check_inherited_floor() {
    constexpr unsigned kGenes = 8;
    constexpr unsigned kCombos = 1u << kGenes;
    const double weights[] = {0.1, 0.3, 0.7, 1.0, 2.75, 10.0};
    std::mt19937 rng(1);
    const auto pick = [&](unsigned n) { return static_cast<unsigned>(rng() % n); };

    for (int cohort = 0; cohort < 300; ++cohort) {
        Dataset ds;
        for (unsigned g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        const std::size_t nt = 1 + pick(40);
        const std::size_t nn = 1 + pick(70);
        ds.tumour = BinaryMatrix(nt, kGenes);
        ds.normal = BinaryMatrix(nn, kGenes);
        // Counts of every combination, indexed by the bit mask of its genes.
        std::vector<std::size_t> tp(kCombos, 0);
        std::vector<std::size_t> fp(kCombos, 0);
        const auto fill = [&](BinaryMatrix& side, std::size_t rows, unsigned percent,
                              std::vector<std::size_t>& count) {
            for (std::size_t r = 0; r < rows; ++r) {
                unsigned carried = 0;
                for (unsigned g = 0; g < kGenes; ++g) {
                    if (pick(100) >= percent) continue;
                    side.set(r, g);
                    carried |= 1u << g;
                }
                for (unsigned c = 1; c < kCombos; ++c) count[c] += (c & carried) == c ? 1 : 0;
            }
        };
        fill(ds.tumour, nt, 40 + pick(55), tp);
        fill(ds.normal, nn, 40 + pick(55), fp);

        for (const double weight : weights) {
            Query query;
            query.k = std::size_t{1} << pick(6);
            query.min_hits = 1 + pick(4);
            query.max_hits = query.min_hits + pick(7 - query.min_hits);
            query.fp_weight = weight;
            const unsigned near = 1 + pick(kCombos - 1);
            const double score = query.score(tp[near], fp[near]);
            switch (pick(3)) {
                case 0: query.min_score = score; break;
                case 1: query.min_score = std::nextafter(score, -HUGE_VAL); break;
                default: break;
            }

            std::vector<double> expected;
            for (unsigned c = 1; c < kCombos; ++c) {
                unsigned hits = 0;
                for (unsigned g = 0; g < kGenes; ++g) hits += (c >> g) & 1u;
                if (hits < query.min_hits || hits > query.max_hits) continue;
                const double s = query.score(tp[c], fp[c]);
                if (s > query.min_score) expected.push_back(s);
            }
            std::sort(expected.begin(), expected.end(), std::greater<double>());
            if (expected.size() > query.k) expected.resize(query.k);

            for (const Params& params : {Params{}, Params{{"prefix_genes", "0"}}}) {
                Miner miner(ds, params);
                const auto got = miner.run(query);
                CHECK(sorted_scores(got) == expected);
                for (const Result& r : got) {
                    unsigned c = 0;
                    for (const GeneId g : r.genes) c |= 1u << g;
                    CHECK(r.tp == tp[c] && r.fp == fp[c] && r.score == query.score(tp[c], fp[c]));
                }
            }
        }
    }
}

// Boundary cases of the one-time projection of the live rows into one 64-bit
// word, which portable builds must answer alike without projecting: exactly 64
// live rows, filling bits 0 and 63; duplicate and already removed ids before and
// after the projection; going from more than 64 live rows to none; and projecting
// more than 16 words into one.
void check_one_word_projection_edges() {
    constexpr std::size_t kGenes = 19;
    Query q1;
    q1.k = kGenes;
    q1.min_hits = 1;
    q1.max_hits = 1;
    q1.fp_weight = 0.0;
    Query q2;
    q2.k = 12;
    q2.min_hits = 1;
    q2.max_hits = 3;
    q2.fp_weight = 2.5;

    const auto make_ds = [&](std::size_t nt) {
        Dataset ds;
        for (std::size_t g = 0; g < kGenes; ++g) ds.genes.push_back("g" + std::to_string(g));
        ds.tumour = BinaryMatrix(nt, kGenes);
        ds.normal = BinaryMatrix(16, kGenes);
        for (std::size_t r = 0; r < nt; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 5) + g * 13 + 3) % 19) < 7) ds.tumour.set(r, g);
            }
        }
        for (std::size_t r = 0; r < 16; ++r) {
            for (std::size_t g = 0; g < kGenes; ++g) {
                if (((r * (g + 2) + g * 7) % 17) < 3) ds.normal.set(r, g);
            }
        }
        return ds;
    };

    // 1. 192 rows (3 words) to exactly 64 live rows across all 3 words, keeping
    //    rows 0 and 191 so that projected bits 0 and 63 are both set. Then ids
    //    removed before the projection, removals after it with duplicate and
    //    out-of-range ids, and finally every remaining row.
    {
        const Dataset ds = make_ds(192);
        Miner miner(ds, {{"prefix_genes", "0"}});
        std::vector<bool> alive(192, true);
        auto check_step = [&](const std::vector<std::size_t>& batch) {
            for (const std::size_t s : batch) {
                if (s < 192) alive[s] = false;
            }
            miner.remove_tumour_samples(batch);
            const Dataset sub = build_subset(ds, alive);
            Miner fresh(sub, {{"prefix_genes", "0"}});
            CHECK(sorted_scores(miner.run(q1)) == sorted_scores(fresh.run(q1)));
            CHECK(sorted_scores(miner.run(q2)) == sorted_scores(fresh.run(q2)));
        };
        // Keep 64 rows: 0, 191, and 62 others spread across words 0, 1, 2.
        std::vector<bool> keep(192, false);
        keep[0] = true;
        keep[191] = true;
        std::size_t kept = 2;
        for (std::size_t r = 2; r < 191 && kept < 64; r += 3) {
            keep[r] = true;
            ++kept;
        }
        CHECK(kept == 64);
        std::vector<std::size_t> to_64;
        for (std::size_t r = 0; r < 192; ++r) {
            if (!keep[r]) to_64.push_back(r);
        }
        check_step(to_64);                              // exactly 64 live: projects
        check_step({1, 3, 190, 999});                   // removed before or out of range: no change
        check_step({0, 191, 0, 191, 1, 500});           // bits 0 and 63, with ids to ignore
        check_step({0, 191});                           // removed since the projection: no change
        std::vector<std::size_t> rest;
        for (std::size_t r = 0; r < 192; ++r) {
            if (alive[r]) rest.push_back(r);
        }
        check_step(rest);                               // none live
    }

    // 2. Drop directly from 130 rows (>64) to 0 live rows in one call.
    {
        const Dataset ds = make_ds(130);
        Miner miner(ds, {{"prefix_genes", "0"}});
        std::vector<std::size_t> all(130);
        for (std::size_t r = 0; r < 130; ++r) all[r] = r;
        miner.remove_tumour_samples(all);
        const Dataset empty = build_subset(ds, std::vector<bool>(130, false));
        Miner fresh(empty, {{"prefix_genes", "0"}});
        CHECK(sorted_scores(miner.run(q1)) == sorted_scores(fresh.run(q1)));
        CHECK(sorted_scores(miner.run(q2)) == sorted_scores(fresh.run(q2)));
    }

    // 3. 1,152 rows (18 words, past the 16-word SIMD limit) to 36 live rows, 2
    //    in each word, then further removals after the projection.
    {
        const Dataset ds = make_ds(1152);
        Miner miner(ds, {{"prefix_genes", "0"}});
        std::vector<bool> alive(1152, true);
        auto check_step = [&](const std::vector<std::size_t>& batch) {
            for (const std::size_t s : batch) {
                if (s < 1152) alive[s] = false;
            }
            miner.remove_tumour_samples(batch);
            const Dataset sub = build_subset(ds, alive);
            Miner fresh(sub, {{"prefix_genes", "0"}});
            CHECK(sorted_scores(miner.run(q1)) == sorted_scores(fresh.run(q1)));
            CHECK(sorted_scores(miner.run(q2)) == sorted_scores(fresh.run(q2)));
        };
        std::vector<std::size_t> drop;
        for (std::size_t r = 0; r < 1152; ++r) {
            if (r % 64 != 0 && r % 64 != 63) drop.push_back(r);
        }
        check_step(drop);  // 36 live across all 18 words: projects to one
        std::vector<std::size_t> drop_more;
        for (std::size_t w = 0; w < 18; ++w) drop_more.push_back(w * 64);
        check_step(drop_more);  // 18 live remaining
        std::vector<std::size_t> drop_last;
        for (std::size_t w = 0; w < 18; ++w) drop_last.push_back(w * 64 + 63);
        check_step(drop_last);  // 0 live remaining
    }
}

}  // namespace

int main() {
    // 132 tumour samples (3 words) so removals span multiple 64-bit words and
    // cross word-count boundaries (132 -> 130 -> 125 -> 113 -> 30 -> 0 live).
    constexpr std::size_t kGenes = 8;
    constexpr std::size_t kTumour = 132;
    constexpr std::size_t kNormal = 15;

    Dataset full;
    for (std::size_t g = 0; g < kGenes; ++g) full.genes.push_back("g" + std::to_string(g));
    full.tumour = BinaryMatrix(kTumour, kGenes);
    full.normal = BinaryMatrix(kNormal, kGenes);
    for (std::size_t r = 0; r < kTumour; ++r) {
        for (std::size_t g = 0; g < kGenes; ++g) {
            if (((r * (g + 3) + g * 7) % 11) < 5) full.tumour.set(r, g);
        }
    }
    for (std::size_t r = 0; r < kNormal; ++r) {
        for (std::size_t g = 0; g < kGenes; ++g) {
            if (((r * (g + 2) + g) % 9) < 2) full.normal.set(r, g);
        }
    }

    Query query;
    query.k = 10;
    query.min_hits = 1;
    query.max_hits = 3;
    query.fp_weight = 2.5;

    Params params{{"prefix_genes", "4"}};
    Miner miner(full, params);
    std::vector<bool> alive(kTumour, true);

    const std::vector<std::vector<std::size_t>> batches = {
        {0, 63},                                          // single word (130 live)
        {1, 2, 64, 127, 131, 0, 999},                     // three words (125 live), with a repeated and an out-of-range id
        {3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90},    // scattered (113 live)
        {},                                               // nothing to remove
    };
    auto apply_and_check = [&](const std::vector<std::size_t>& remove) {
        for (const std::size_t s : remove) {
            if (s < kTumour) alive[s] = false;
        }
        miner.remove_tumour_samples(remove);
        const Dataset expected_data = build_subset(full, alive);
        Miner fresh(expected_data, {{"prefix_genes", "0"}});
        const auto got = miner.run(query);
        const auto want = fresh.run(query);
        CHECK(got.size() == want.size());
        CHECK(sorted_scores(got) == sorted_scores(want));
        for (const Result& r : got) {
            std::size_t tp = 0;
            std::size_t fp = 0;
            for (std::size_t s = 0; s < expected_data.tumour.rows(); ++s) {
                bool all = true;
                for (const GeneId g : r.genes) all = all && expected_data.tumour.get(s, g);
                if (all) ++tp;
            }
            for (std::size_t s = 0; s < expected_data.normal.rows(); ++s) {
                bool all = true;
                for (const GeneId g : r.genes) all = all && expected_data.normal.get(s, g);
                if (all) ++fp;
            }
            CHECK(r.tp == tp && r.fp == fp && r.score == query.score(tp, fp));
        }
    };

    for (const auto& batch : batches) apply_and_check(batch);

    // Drop every remaining row of the first 100 (30 live).
    std::vector<std::size_t> drop_many;
    for (std::size_t s = 0; s < 100; ++s) {
        if (alive[s]) drop_many.push_back(s);
    }
    apply_and_check(drop_many);

    // Drop every remaining tumour sample (0 live samples).
    std::vector<std::size_t> drop_rest;
    for (std::size_t s = 0; s < kTumour; ++s) {
        if (alive[s]) drop_rest.push_back(s);
    }
    apply_and_check(drop_rest);

    check_word_widths();
    check_one_index_many_queries();
    check_tie_order();
    check_support_order_ranks();
    check_width_lookup();
    check_extreme_queries();
    check_simd_edges();
    check_removal_word_widths();
    check_one_word_projection_edges();
    check_normal_word_widths();
    check_widened_root_floor();
    check_inherited_floor();

    if (failures == 0) std::printf("all miner checks passed\n");
    return failures == 0 ? 0 : 1;
}
