// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Exact top-k search over binary tumour/normal mutation matrices via vertical
// bitsets, a support-ordered prefix, and branch-and-bound pruning.
//
// Genes keep input ids and dataset bitsets are read in place (AVX-512 builds
// project <= 64 live tumour rows into one word per gene once). Construction
// computes supports, orders, cumulative counts, and skyline_end (computed per
// query in SLING_EXCLUDE); removing tumour samples updates tumour-dependent
// state.
//
// Phase 1 searches the highest-TP prefix. Since any combination scores <= the
// TP of each constituent gene, the search finishes if no remaining gene has
// TP > theta, the k-th best score so far; otherwise phase 2 widens once down the
// remaining genes in decreasing TP order (each with earlier genes as partners),
// stopping at TP <= theta. One-sided extension plus phase-2 roots outside the
// prefix ensure each combination is visited at most once. Top-1 and top-k share
// the same search code; per-query buffers are freed before run() returns.
//
// Options (--param key=value):
//   prefix_genes=N  fixed prefix width (0 = all genes); omitted derives width
//                   per query (first_width). Affects speed only.
//   cover_words=0|1 report per-depth live cover-word stats (default 0; stats builds only).
// Ablation builds (SLING_ABLATION) also read runtime switches (default 1; 0 disables):
//   prefix=0|1      phase 1 (0 skips it; phase 2 roots every gene directly)
//   cslb=0|1        common-support FP lower bound (branch and node floors)
//   melb=0|1        maximum-extension FP lower bound (slot floor)
//   root_order=0|1  support order of phase-2 roots (0 uses gene id, disabling early stop)
// With cslb=0 and melb=0, all FP floors are 0 until single-gene extensions yield exact scores.
//
// Summary fields:
//   setup_s             index build time (dataset-only)
//   prefix_s, search_s  query time: phase 1 if widened (else 0), and the rest of the query
//   index_bytes         index size at construction (excludes the dataset and any buffers
//                       that queries or removals allocate later)
//   prefix_theta        k-th score on widening (-inf if < k results; 0 if not widened)
//   phases              1, or 2 if widened
//   certified           1 if tumour support alone excluded >= 1 gene
//   first_width         genes in the prefix
//   skyline_end         last rank a derived prefix can reach: the first gene of minimum
//                       normal support (0 if the prefix is not derived, or at w = 0)
//   widened             genes with TP > prefix_theta (max widening reach; 0 if not widened)
//   walk_s, sort_s      support-update time on removals; support-sort time (build + removals)
// Deterministic work counters (prefix_* for phase 1 if widened; unprefixed for final phase):
//   nodes, offers                 visited nodes (incl. root); top-k comparisons
//   branch_bound_prunes           children pruned by subtree score bound
//   node_floor_prunes             subset pruned together with their whole node
//   tp_drops                      candidates dropped by tumour support
//   extensions_counted, fp_counted  extensions whose tumour / normal supports were counted

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common.hpp"

// Build-time selection of the hand-written AVX-512 paths. Defining
// SLING_NO_SIMD selects the portable ones even when the compiler targets
// AVX-512. The first processors with every extension tested here were Intel's
// Ice Lake and AMD's Zen 4.
#if !defined(SLING_NO_SIMD) && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VPOPCNTDQ__) && defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
#define SLING_USE_AVX512 1
#else
#define SLING_USE_AVX512 0
#endif

namespace sling {

constexpr double kNoThreshold = -std::numeric_limits<double>::infinity();

class Miner {
public:
    using Count = std::uint32_t;

    // Validates `params` before loading; exits 2 on invalid or unknown keys.
    static void validate_params(const Params& params);
    static bool is_ablation_switch(std::string_view key);

    // Builds index over `data`, which must outlive Miner (bitsets are borrowed).
    Miner(const Dataset& data, const Params& params);

    struct RoundSummary {
        double prefix_s = 0.0;
        double search_s = 0.0;
        double phases = 0.0;
        double certified = 0.0;
        double walk_s = 0.0;
        double sort_s = 0.0;
        double widened = 0.0;
    };

#ifdef SLING_EXCLUDE
    // Answers one query; `excluded` holds original dataset gene ids.
    std::vector<Result> run(const Query& query, const std::vector<GeneId>& excluded = {});
#else
    std::vector<Result> run(const Query& query);
#endif
    RoundSummary round_summary() const;
    std::vector<std::pair<std::string, double>> counters() const;
    // Bytes owned at construction (excludes buffers that queries or removals allocate).
    double index_bytes() const { return index_bytes_; }

    // Drops tumour samples (original row indices) in place, updating supports
    // (projecting <= 64 live rows into one word on AVX-512) and re-sorting
    // without moving per-gene bitsets. Already-removed samples are ignored.
    void remove_tumour_samples(const std::vector<std::size_t>& samples);

private:
    struct Entry {
        double score = 0.0;
        Count tp = 0;
        Count fp = 0;
        std::vector<GeneId> genes;
    };

    // Keeps the lowest score of the current top k on top.
    struct WorstOnTop {
        bool operator()(const Entry& a, const Entry& b) const { return a.score > b.score; }
    };

    // Largest `tp` in `[0, n_tumour_]` with `double(tp) <= th`, or -1.
    std::int64_t tp_cutoff(double th) const {
        if (th < 0.0) return -1;
        if (th >= static_cast<double>(n_tumour_)) return static_cast<std::int64_t>(n_tumour_);
        return static_cast<std::int64_t>(th);
    }

    // Largest `tp` in `[0, n_tumour_]` with `score_of(tp, floor) <= theta()`, or -1
    // if none/unbounded. Corrects float estimate with monotonic `score_of`; ignores
    // `floor` at w = 0.
    std::int64_t tp_cutoff_at(Count floor) const {
        if (floor == 0 || query_.fp_weight == 0.0) return tp_cutoff(theta());
        if (!has_threshold()) return -1;
        const auto last = static_cast<std::int64_t>(n_tumour_);
        const auto fails = [&](std::int64_t tp) {
            return score_of(static_cast<Count>(tp), floor) <= theta();
        };
        const double estimate = theta() + query_.fp_weight * static_cast<double>(floor);
        std::int64_t cut = -1;
        if (estimate >= static_cast<double>(n_tumour_)) {
            cut = last;
        } else if (estimate >= 0.0) {
            cut = static_cast<std::int64_t>(estimate);
        }
        while (cut < last && fails(cut + 1)) ++cut;
        while (cut >= 0 && !fails(cut)) --cut;
        return cut;
    }

    double score_of(Count tp, Count fp) const { return query_.score(tp, fp); }

    bool has_threshold() const { return has_threshold_; }

    double theta() const { return cur_theta_; }

    void sift_down_root();

    void offer(Count tp, Count fp);
    void start_widened(std::size_t old_limit);
#ifdef SLING_ABLATION
    void start_unordered(std::size_t old_limit);
#endif
    // Keeps the compiler from cloning expand() for depths 0 and 1, so that the
    // first query of a process loads the code of one copy only.
#if defined(__GNUC__) && !defined(__clang__)
    [[gnu::noinline, gnu::noclone]]
#else
    [[gnu::noinline]]
#endif
    // Visits the node at `depth`, whose combination X has counts `tp` = TP(X)
    // and `fp` = FP(X), with `n` incoming candidates. At w > 0, `floor` is a
    // lower bound on the FP of every combination in the node's subtree. Comments
    // write C for the node's candidates, `X + C[i]` for its child i, and
    // `C[i..]` for the candidates from i onward.
    void expand(unsigned depth, const GeneId* in_cands, std::size_t n, Count tp, Count fp,
                Count floor);
    [[gnu::noinline]] void expand_zero_fp(unsigned depth, std::size_t n, std::size_t min_cands);
    void order_by_fp(GeneId* cands, Count* tp_of, Count* fp_of, std::size_t n);
    [[gnu::noinline]] Count shared_normals(unsigned depth, const GeneId* cands,
                                           std::size_t n) const;
    [[gnu::noinline]] void compute_floors(unsigned depth, std::size_t n, Count fp);

    // True when shared FP floor runs at `depth`: w > 0 and >= 3 additions remain
    // (or >= 2 when melb=0; with melb=1 and 1 child extension left, slot_floor is
    // cheaper and child extensions already yield exact scores).
    bool floor_at(unsigned depth) const {
        const std::size_t extensions = use_melb_ ? 3 : 2;
        return use_cslb_ && query_.fp_weight > 0.0 &&
               static_cast<std::size_t>(max_depth_) >= static_cast<std::size_t>(depth) + extensions;
    }

    // Slot FP floor for a child with `child_fp` of parent's `fp` and `child_max`
    // further additions (each removing <= fp - child_fp normals); 0 if melb=0.
    Count slot_floor(Count fp, Count child_fp, std::size_t child_max) const {
        if (!use_melb_) return 0;
        const std::uint64_t removable =
            static_cast<std::uint64_t>(child_max + 1) * static_cast<std::uint64_t>(fp - child_fp);
        return removable >= fp ? Count{0} : static_cast<Count>(fp - removable);
    }

    double owned_bytes() const;
    // Releases per-query buffer capacity so later queries do not reuse grown capacity.
    void free_query_buffers();
    void count_side(unsigned depth, const GeneId* cands, std::size_t n, bool tumour);
#if !SLING_USE_AVX512
    std::size_t count_and_filter_tp(unsigned depth, const GeneId* in_cands, GeneId* cands,
                                    Count* tp_of, std::size_t n, Count cutoff);
#endif
#ifdef SLING_COVER_WORDS
    [[gnu::noinline]] void record_cover(unsigned depth, Count tp, Count fp);
#endif
    static Count sum_bits(const Word* mask, std::size_t words);
    static Count popcount_and(const Word* a, const Word* b, std::size_t words);
    static Count intersect(const Word* a, const Word* b, Word* out, std::size_t words);

    Query query_;  // the query being answered, set by run()
    std::size_t n_genes_ = 0;
    std::size_t n_tumour_ = 0;
    std::size_t n_normal_ = 0;
    std::size_t words_t_ = 0;
    std::size_t words_n_ = 0;
    unsigned max_depth_ = 0;  // min(query_.max_hits, n_genes_), set by run()

    // Switches: fields read at run time in ablation builds, compile-time
    // constants in every other.
#ifdef SLING_ABLATION
#define SLING_SWITCH(type, name, value) type name = value
#else
#define SLING_SWITCH(type, name, value) static constexpr type name = value
#endif
    SLING_SWITCH(bool, use_prefix_, true);
    SLING_SWITCH(bool, use_cslb_, true);
    SLING_SWITCH(bool, use_melb_, true);
#undef SLING_SWITCH
#ifdef SLING_ABLATION
    bool use_root_order_ = true;
#endif

    bool derive_prefix_ = true;
    std::size_t prefix_genes_ = 0;
#ifdef SLING_COVER_WORDS
    bool count_cover_words_ = false;
#endif
    double phases_ = 0.0;
    double certified_ = 0.0;
    double first_width_ = 0.0;
    double skyline_end_ = 0.0;
    double widened_ = 0.0;

    // Genes by increasing normal support, then gene id (preserved on tumour-support ties).
    // Normals are never removed, so in-place and rebuilt miners break ties identically.
    std::vector<GeneId> tie_order_;
    void build_tie_order();
    std::vector<GeneId> order_;  // every gene id by decreasing current tumour support
    // Histogram before sort_order(); afterwards, count of genes with tumour support >= v.
    std::vector<Count> support_count_;
#ifndef SLING_EXCLUDE
    std::size_t skyline_rank_ = 0;  // first rank of minimum normal support, from 1
#endif

    // Support order seen by the query. Exclusion builds keep fixed n_genes_ scratch
    // buffers (marking/clearing excluded_ per query) to materialize eligible genes without gaps.
#ifdef SLING_EXCLUDE
    std::vector<unsigned char> excluded_;
    std::vector<GeneId> excluded_ids_;
    std::size_t n_excluded_ = 0;
    std::vector<GeneId> eligible_;
    std::size_t n_eligible_ = 0;
    std::size_t next_rank_ = 0;
    std::size_t gene_count() const { return n_genes_ - n_excluded_; }
    GeneId gene_at(std::size_t rank);
    const GeneId* prefix_data() const { return eligible_.data(); }
#else
    const std::size_t& gene_count() const { return n_genes_; }
    const GeneId& gene_at(std::size_t rank) const { return order_[rank]; }
    const GeneId* prefix_data() const { return order_.data(); }
#endif

    [[gnu::noinline]] void sort_by_normal_support(const GeneId* src, GeneId* cands, Count* tp_of,
                                                  Count* fp_of, std::size_t n);
    void sort_order();
    std::vector<Count> bucket_;  // counting-sort offsets for the two normal-support sorts

    // Column-major bitsets indexed by gene id, borrowed from the Dataset (until
    // a one-time projection packs <= 64 live tumour rows into t_own_).
    const Word* t_base_ = nullptr;
    const Word* n_base_ = nullptr;
    const Word* tcol(GeneId g) const { return t_base_ + static_cast<std::size_t>(g) * words_t_; }
    const Word* ncol(GeneId g) const { return n_base_ + static_cast<std::size_t>(g) * words_n_; }
    std::vector<Count> supp_t_;
    std::vector<Count> supp_n_;
    std::vector<Word> live_t_;
    std::size_t live_count_ = 0;
#if SLING_USE_AVX512
    std::vector<Word> t_own_;
    bool projected_ = false;
    std::vector<Word> proj_mask_;
    std::vector<unsigned> proj_shift_;
    void project_to_one_word();
    void count_genes(const Word* mask, const Word* genes, std::size_t words,
                     std::vector<Count>& supports, std::vector<Count>& hist);
#endif
    std::vector<Word> gone_;
    std::vector<std::pair<std::size_t, Word>> touched_;

    // Per-query search buffers (grown on widening, freed on return). Always use
    // `data() + offset`, never `&v[offset]`, since empty vectors (0 tumours or
    // normals) have undefined `v[0]`.
    std::vector<Word> cover_t_;
    std::vector<Word> cover_n_;
    std::vector<GeneId> cands_;
    std::vector<Count> ext_tp_;
    std::vector<Count> ext_fp_;
    struct FirstWidth {
        std::size_t width = 0;
        std::size_t skyline_end = 0;
    };
    std::size_t stride_ = 0;
    void ensure_stride(std::size_t width);
#ifdef SLING_EXCLUDE
    // Computing the width also fills the eligible prefix in query scratch.
    FirstWidth first_width();
    std::size_t skyline_end();
#else
    FirstWidth first_width() const;
    std::size_t skyline_end() const;
#endif
    std::size_t covering_more_than(double threshold) const;

    // Shared single-row sort scratch for expand_zero_fp and order_by_fp.
    std::vector<std::uint64_t> packed_partners_;
#if SLING_USE_AVX512
    std::vector<Count> packed_fp_;  // FP values paired with packed_partners_ in order_by_fp
#endif

    std::vector<GeneId> path_;

    // Per-query min-heap of top k (worst score at heap_[0]).
    std::vector<Entry> heap_;
    bool has_threshold_ = false;
    double cur_theta_ = kNoThreshold;

#ifdef SLING_COVER_WORDS
    // Per-depth live cover-word diagnostics (stats preset only, via cover_words=1).
    static constexpr unsigned kCoverDepths = 16;
#endif

    struct Stats {
        std::uint64_t nodes = 0;
        std::uint64_t offers = 0;
        std::uint64_t branch_bound_prunes = 0;
        std::uint64_t tp_drops = 0;
        std::uint64_t extensions_counted = 0;
        std::uint64_t fp_counted = 0;
        std::uint64_t node_floor_prunes = 0;
#ifdef SLING_COVER_WORDS
        double cover_nodes[kCoverDepths] = {};
        double cover_words[kCoverDepths] = {};
        double cover_empty[kCoverDepths] = {};
        double cover_fp[kCoverDepths] = {};
        double cover_words_t[kCoverDepths] = {};
        double cover_empty_t[kCoverDepths] = {};
        double cover_scanned[kCoverDepths] = {};
        double cover_scanned_t[kCoverDepths] = {};
        double cover_tp[kCoverDepths] = {};
        double cover_fp_at_empty = 0.0;
#endif
    };
    Stats stats_[2];  // [0] the first phase if the search widened, [1] the final phase
    Stats& stat() { return stats_[1]; }
    double setup_s_ = 0.0;
    double index_bytes_ = 0.0;
    double prefix_s_ = 0.0;
    double search_s_ = 0.0;
    double prefix_theta_ = 0.0;
    double walk_s_ = 0.0;
    double sort_s_ = 0.0;

    // Build/removal-only scratch: dual-end bucket cursors (sort_order) and add_histogram tables.
    std::vector<Count> front_;
    std::vector<Count> back_;
#if SLING_USE_AVX512
    std::vector<Count> hist_tables_;
#endif
};

}  // namespace sling
