// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

#include "miner.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <type_traits>

#include "miner_bits.hpp"

namespace sling {
namespace {

using namespace detail;

constexpr const char* kAblationSwitches[] = {
    "prefix", "cslb", "melb", "root_order",
};

struct ParsedParams {
    bool derive_prefix = true;
    std::size_t prefix_genes = 0;
#ifdef SLING_COVER_WORDS
    bool count_cover_words = false;
#endif
#ifdef SLING_ABLATION
    bool use_prefix = true;
    bool use_cslb = true;
    bool use_melb = true;
    bool use_root_order = true;
#endif
};

ParsedParams parse_miner_params(const Params& params) {
    ParsedParams out;
    if (params.empty()) return out;
#ifndef SLING_COVER_WORDS
    if (params.count("cover_words") != 0) {
        param_error("--param cover_words needs the stats build (cmake --preset stats); "
                    "this executable does not carry the cover-word counters");
    }
#endif
#ifndef SLING_ABLATION
    for (const char* key : kAblationSwitches) {
        if (params.count(key) != 0) {
            param_error(std::string("--param ") + key +
                        " is an ablation switch, which this executable fixes at compile time; "
                        "sling_ablation reads it");
        }
    }
#endif
#if defined(SLING_ABLATION) && defined(SLING_COVER_WORDS)
    check_param_keys(params, {"prefix_genes", "cover_words", "prefix", "cslb", "melb", "root_order"});
#elif defined(SLING_ABLATION)
    check_param_keys(params, {"prefix_genes", "prefix", "cslb", "melb", "root_order"});
#elif defined(SLING_COVER_WORDS)
    check_param_keys(params, {"prefix_genes", "cover_words"});
#else
    check_param_keys(params, {"prefix_genes"});
#endif
    out.derive_prefix = params.count("prefix_genes") == 0;
    out.prefix_genes =
        static_cast<std::size_t>(param_count(params, "prefix_genes", 0, 0, SIZE_MAX));
#ifdef SLING_COVER_WORDS
    out.count_cover_words = param_switch(params, "cover_words", false);
#endif
#ifdef SLING_ABLATION
    out.use_prefix = param_switch(params, "prefix", true);
    out.use_cslb = param_switch(params, "cslb", true);
    out.use_melb = param_switch(params, "melb", true);
    out.use_root_order = param_switch(params, "root_order", true);
    if (!out.use_prefix && !out.derive_prefix) {
        param_error("--param prefix=0 searches no first prefix, so it takes no prefix_genes");
    }
#endif
    return out;
}

[[noreturn]] void fail_limit(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

}  // namespace

void Miner::validate_params(const Params& params) {
    (void)parse_miner_params(params);
}

bool Miner::is_ablation_switch(std::string_view key) {
    for (const char* sw : kAblationSwitches) {
        if (key == sw) return true;
    }
    return false;
}

Miner::Count Miner::sum_bits(const Word* mask, std::size_t words) {
    Count total = 0;
    for (std::size_t w = 0; w < words; ++w) {
        total += static_cast<Count>(__builtin_popcountll(mask[w]));
    }
    return total;
}

Miner::Count Miner::popcount_and(const Word* a, const Word* b, std::size_t words) {
    Count total = 0;
    for (std::size_t w = 0; w < words; ++w) {
        total += static_cast<Count>(__builtin_popcountll(a[w] & b[w]));
    }
    return total;
}

Miner::Count Miner::intersect(const Word* a, const Word* b, Word* out, std::size_t words) {
#if SLING_USE_AVX512
    if (words <= kVectorWords) return intersect_count(a, b, out, words);
#endif
    Count total = 0;
    for (std::size_t w = 0; w < words; ++w) {
        out[w] = a[w] & b[w];
        total += static_cast<Count>(__builtin_popcountll(out[w]));
    }
    return total;
}

#if SLING_USE_AVX512
// Counts the samples of `mask` that carry each gene into `supports`, and adds
// the histogram of those counts to `hist`. The histogram is a second pass,
// because moving each count out of a vector register to update it would stall
// the counting. `genes` holds one column of `words <= kVectorWords` words per
// gene.
[[gnu::noinline]] void Miner::count_genes(const Word* mask, const Word* genes, std::size_t words,
                                          std::vector<Count>& supports,
                                          std::vector<Count>& hist) {
    const auto column = [=](std::size_t g) { return genes + g * words; };
    count_columns(mask, words, column, n_genes_, supports.data());
    hist_tables_.resize(3 * (std::max(n_tumour_, n_normal_) + 1));
    add_histogram(supports.data(), n_genes_, hist.data(), hist.size(), hist_tables_.data());
}
#endif

Miner::Miner(const Dataset& data, const Params& params) {
    const ParsedParams parsed = parse_miner_params(params);
    const Timer setup_timer;
    n_genes_ = data.genes.size();
    n_tumour_ = data.tumour.rows();
    n_normal_ = data.normal.rows();
    words_t_ = data.tumour.words();
    words_n_ = data.normal.words();

    constexpr std::size_t kMaxSamples = std::numeric_limits<Count>::max();
    if (n_tumour_ > kMaxSamples || n_normal_ > kMaxSamples || n_genes_ > kMaxSamples) {
        fail_limit("sample or gene count exceeds supported maximum of " +
                   std::to_string(kMaxSamples));
    }

    derive_prefix_ = parsed.derive_prefix;
    prefix_genes_ = parsed.prefix_genes;
#ifdef SLING_COVER_WORDS
    count_cover_words_ = parsed.count_cover_words;
#endif
#ifdef SLING_ABLATION
    use_prefix_ = parsed.use_prefix;
    use_cslb_ = parsed.use_cslb;
    use_melb_ = parsed.use_melb;
    use_root_order_ = parsed.use_root_order;
#endif

    t_base_ = data.tumour.column(0);
    n_base_ = data.normal.column(0);
    // Counts per-gene supports into `out` and their histogram into `hist`.
    const auto count_supports = [&](const Word* base, std::size_t words, std::size_t samples,
                                    std::vector<Count>& out, std::vector<Count>& hist) {
        out.resize(n_genes_);
        hist.assign(samples + 1, 0);
#if SLING_USE_AVX512
        if (words <= kVectorWords) {
            Word every_sample[kVectorWords];
            std::fill_n(every_sample, kVectorWords, ~Word{0});
            count_genes(every_sample, base, words, out, hist);
            return;
        }
#endif
        for (std::size_t g = 0; g < n_genes_; ++g) {
            const Count s = sum_bits(base + g * words, words);
            out[g] = s;
            ++hist[s];
        }
    };
    count_supports(t_base_, words_t_, n_tumour_, supp_t_, support_count_);
    count_supports(n_base_, words_n_, n_normal_, supp_n_, bucket_);

    build_tie_order();
    sort_order();

    live_t_.resize(words_t_);
    fill_ones(live_t_.data(), n_tumour_, words_t_);
    live_count_ = n_tumour_;

#ifdef SLING_EXCLUDE
    // Every gene starts eligible.
    excluded_.resize(n_genes_);
    excluded_ids_.resize(n_genes_);
    eligible_.resize(n_genes_);
#endif
    setup_s_ = setup_timer.seconds();
    index_bytes_ = owned_bytes();
}

#ifdef SLING_EXCLUDE
// Append only the eligible ids needed to reach this rank. Both the initial
// search and widening see the same ranks, even when a buffer grows and the
// reversed partner list must be rebuilt.
GeneId Miner::gene_at(std::size_t rank) {
    assert(rank < gene_count());
    while (n_eligible_ <= rank) {
        const GeneId g = order_[next_rank_++];
        if (!excluded_[g]) eligible_[n_eligible_++] = g;
    }
    return eligible_[rank];
}
#endif

// Returns {first_width, skyline_end} (skyline_end = 0 unless derived at w > 0).
// --param prefix_genes fixes the width. A derived width is 0 at w = 0 or prefix=0
// (widening handles all genes directly). Otherwise, scans down the support order
// until TP <= best singleton score or skyline_end, capped at genes with TP > w (a
// combination with any other gene needs FP = 0 to score > 0).
#ifdef SLING_EXCLUDE
Miner::FirstWidth Miner::first_width() {
#else
Miner::FirstWidth Miner::first_width() const {
#endif
    if (!derive_prefix_) {
        const std::size_t width = prefix_genes_ > 0 ? std::min(prefix_genes_, gene_count()) : gene_count();
        return {width, 0};
    }
    if (!use_prefix_ || query_.fp_weight == 0.0) return {0, 0};
#ifdef SLING_EXCLUDE
    // Exclusions can change the skyline. Only count excluded genes above
    // the cutoff when the cap actually shortens the eligible prefix.
    const std::size_t end = skyline_end();
    std::size_t width = end;
    if (end > 0 && supp_t_[gene_at(end - 1)] <= query_.fp_weight) {
        width = covering_more_than(query_.fp_weight);
    }
#else
    const std::size_t end = skyline_rank_;
    std::size_t width = std::min(end, covering_more_than(query_.fp_weight));
#endif
    double best = kNoThreshold;
    for (std::size_t i = 1; i < width; ++i) {
        const GeneId g = gene_at(i - 1);
        best = std::max(best, score_of(supp_t_[g], supp_n_[g]));
        if (static_cast<double>(supp_t_[gene_at(i)]) <= best) width = i;
    }
    return {width, end};
}

// 1-based rank in the support order of the first eligible gene with minimum normal
// support. tie_order_'s first eligible entry gives that minimum, not the gene. The
// (TP, -FP) Pareto skyline ends at this rank: later genes have no more TP and no less
// FP, so the best singleton for every w >= 0 lies at or before it.
#ifdef SLING_EXCLUDE
std::size_t Miner::skyline_end() {
    if (gene_count() == 0) return 0;
#else
std::size_t Miner::skyline_end() const {
    if (n_genes_ == 0) return 0;
#endif
    std::size_t first = 0;
#ifdef SLING_EXCLUDE
    while (excluded_[tie_order_[first]]) ++first;
#endif
    const Count least = supp_n_[tie_order_[first]];
    std::size_t rank = 0;
    while (supp_n_[gene_at(rank)] != least) ++rank;
    return rank + 1;
}

// Stable counting sort by increasing normal support (ties by gene id);
// expects `bucket_` to hold the normal-support histogram.
void Miner::build_tie_order() {
    tie_order_.resize(n_genes_);
    Count running = 0;
    for (std::size_t f = 0; f <= n_normal_; ++f) {
        const Count count = bucket_[f];
        bucket_[f] = running;
        running += count;
    }
    for (std::size_t g = 0; g < n_genes_; ++g)
        tie_order_[bucket_[supp_n_[g]]++] = static_cast<GeneId>(g);
}

// Number of genes covering strictly more than `threshold` tumour samples.
std::size_t Miner::covering_more_than(double threshold) const {
    const auto cut = tp_cutoff(threshold);
    if (cut < 0) return gene_count();
    if (static_cast<std::size_t>(cut) >= n_tumour_) return 0;
    std::size_t count = support_count_[static_cast<std::size_t>(cut) + 1];
#ifdef SLING_EXCLUDE
    // The cumulative count includes excluded genes.
    for (std::size_t i = 0; i < n_excluded_; ++i) {
        if (supp_t_[excluded_ids_[i]] > threshold) --count;
    }
#endif
    return count;
}

// Stable descending counting sort over `tie_order_` (preserving tie order),
// converting `support_count_` from histogram to cumulative counts. Fills each
// bucket from both ends to avoid store-forwarding stalls when many genes share
// a few support values after removals.
void Miner::sort_order() {
    const Timer timer;
    front_.resize(n_tumour_ + 1);
    back_.resize(n_tumour_ + 1);
    Count running = 0;
    for (std::size_t v = n_tumour_ + 1; v-- > 0;) {
        front_[v] = running;
        running += support_count_[v];
        support_count_[v] = running;
        back_[v] = running;
    }
    order_.resize(n_genes_);
    const GeneId* tie = tie_order_.data();
    const Count* supp = supp_t_.data();
    Count* front = front_.data();
    Count* back = back_.data();
    GeneId* order = order_.data();
    std::size_t i = 0;
    std::size_t j = n_genes_;
    for (; j - i >= 2; ++i) {
        const GeneId first = tie[i];
        const GeneId last = tie[--j];
        order[front[supp[first]]++] = first;
        order[--back[supp[last]]] = last;
    }
    if (i < j) order[front[supp[tie[i]]]] = tie[i];
#ifndef SLING_EXCLUDE
    skyline_rank_ = skyline_end();
#endif
    sort_s_ += timer.seconds();
}

#if SLING_USE_AVX512
// Packs the <= 64 remaining live tumour rows into a single 64-bit word per gene
// in `t_own_`, in row order. The caller then recounts the supports. Saves
// `proj_mask_` and `proj_shift_` so later removals translate original sample
// ids without an O(|T|) row map.
//
// Result bit b is some bit of one byte of the column. For each vector of eight
// column words that holds a live row, a byte permute moves the byte needed for
// result bit b to byte b. One bit select then picks a bit from each byte.
void Miner::project_to_one_word() {
    struct SrcVector {
        std::size_t word;  // first column word
        __mmask8 lanes;    // column words present
        __mmask64 taken;   // result bits whose rows it holds
    };
    const std::size_t old_words = words_t_;
    proj_mask_ = live_t_;
    proj_shift_.resize(old_words);
    SrcVector vectors[64];
    std::size_t n_vectors = 0;
    alignas(64) unsigned char byte_of[64] = {};  // within its source vector
    alignas(64) unsigned char bit_of[64] = {};   // within its 64-bit result lane
    unsigned b = 0;
    for (std::size_t w = 0; w < old_words; ++w) {
        proj_shift_[w] = b;
        const std::size_t first = w / 8 * 8;
        for (Word m = live_t_[w]; m != 0; m &= m - 1, ++b) {
            if (n_vectors == 0 || vectors[n_vectors - 1].word != first) {
                vectors[n_vectors++] = {
                    first, low_lanes(std::min<std::size_t>(8, old_words - first)), 0};
            }
            const unsigned row = static_cast<unsigned>((w - first) * 64) +
                                 static_cast<unsigned>(__builtin_ctzll(m));
            byte_of[b] = static_cast<unsigned char>(row / 8);
            bit_of[b] = static_cast<unsigned char>(8 * (b % 8) + row % 8);
            vectors[n_vectors - 1].taken |= Word{1} << b;
        }
    }
    assert(b == live_count_ && b >= 1 && b <= 64);

    t_own_.resize(n_genes_);
    const std::size_t n_genes = n_genes_;
    const Word* genes = t_base_;
    Word* own = t_own_.data();
    const Word live = ~Word{0} >> (64 - b);
    const __m512i bytes = _mm512_load_si512(byte_of);
    const __m512i bits = _mm512_load_si512(bit_of);
    for (std::size_t g = 0; g < n_genes; ++g) {
        const Word* col = genes + g * old_words;
        __m512i moved = _mm512_setzero_si512();
        for (std::size_t k = 0; k < n_vectors; ++k) {
            const __m512i src = _mm512_maskz_loadu_epi64(vectors[k].lanes, col + vectors[k].word);
            moved = _mm512_mask_permutexvar_epi8(moved, vectors[k].taken, bytes, src);
        }
        own[g] = _cvtmask64_u64(_mm512_mask_bitshuffle_epi64_mask(live, moved, bits));
    }
    t_base_ = own;
    words_t_ = 1;
    live_t_.assign(1, live);
    projected_ = true;
}
#endif

void Miner::remove_tumour_samples(const std::vector<std::size_t>& samples) {
    const Timer walk_timer;
    if (samples.empty()) {
        walk_s_ += walk_timer.seconds();
        return;
    }
    // Only the subtractive update needs a record of the newly cleared bits. A
    // projected index has one word, so it always recounts.
#if SLING_USE_AVX512
    const bool recount = words_t_ <= kVectorWords;
#else
    constexpr bool recount = false;
#endif
    if (!recount) gone_.assign(words_t_, 0);
    std::size_t removed = 0;
#if SLING_USE_AVX512
    if (projected_) {
        Word live0 = live_t_[0];
        for (const std::size_t sample : samples) {
            if (sample >= n_tumour_) continue;
            const std::size_t w = sample / 64;
            const Word bit = Word{1} << (sample % 64);
            const Word m = proj_mask_[w];
            if ((m & bit) == 0) continue;
            const unsigned pos =
                proj_shift_[w] + static_cast<unsigned>(__builtin_popcountll(m & (bit - 1)));
            const Word pbit = Word{1} << pos;
            if ((live0 & pbit) == 0) continue;
            live0 &= ~pbit;
            ++removed;
        }
        if (removed == 0) {
            walk_s_ += walk_timer.seconds();
            return;
        }
        live_t_[0] = live0;
    } else
#endif
    {
        for (const std::size_t sample : samples) {
            if (sample >= n_tumour_) continue;
            const std::size_t w = sample / 64;
            const Word bit = Word{1} << (sample % 64);
            if ((live_t_[w] & bit) == 0) continue;
            live_t_[w] &= ~bit;
            if (!recount) gone_[w] |= bit;
            ++removed;
        }
        if (removed == 0) {
            walk_s_ += walk_timer.seconds();
            return;
        }
    }
    live_count_ -= removed;
#if SLING_USE_AVX512
    if (!projected_ && words_t_ > 1 && live_count_ > 0 && live_count_ <= 64) {
        project_to_one_word();
    }
#endif
    support_count_.assign(n_tumour_ + 1, 0);
    if (live_count_ == 0) {
        std::fill(supp_t_.begin(), supp_t_.end(), Count{0});
        support_count_[0] = static_cast<Count>(n_genes_);
#if SLING_USE_AVX512
    } else if (words_t_ <= kVectorWords) {
        count_genes(live_t_.data(), t_base_, words_t_, supp_t_, support_count_);
#endif
    } else {
        // Subtract removed rows from gene supports across only the touched
        // words and rebuild the support histogram in the same branchless pass.
        touched_.clear();
        for (std::size_t w = 0; w < words_t_; ++w) {
            if (gone_[w]) touched_.emplace_back(w, gone_[w]);
        }
        if (touched_.size() == 1) {
            const std::size_t w0 = touched_[0].first;
            const Word m0 = touched_[0].second;
            for (std::size_t g = 0; g < n_genes_; ++g) {
                const Word bits = t_base_[g * words_t_ + w0] & m0;
                const Count s = supp_t_[g] - static_cast<Count>(__builtin_popcountll(bits));
                supp_t_[g] = s;
                ++support_count_[s];
            }
        } else {
            const std::size_t nt = touched_.size();
            const auto* tp = touched_.data();
            for (std::size_t g = 0; g < n_genes_; ++g) {
                const Word* bits = t_base_ + g * words_t_;
                Count lost = 0;
                for (std::size_t k = 0; k < nt; ++k) {
                    lost += static_cast<Count>(
                        __builtin_popcountll(bits[tp[k].first] & tp[k].second));
                }
                const Count s = supp_t_[g] - lost;
                supp_t_[g] = s;
                ++support_count_[s];
            }
        }
    }
    walk_s_ += walk_timer.seconds();
    sort_order();
}

void Miner::sift_down_root() {
    const std::size_t n = heap_.size();
    if (n <= 1) return;
    Entry moved = std::move(heap_[0]);
    std::size_t idx = 0;
    while (true) {
        std::size_t child = 2 * idx + 1;
        if (child >= n) break;
        if (child + 1 < n && heap_[child + 1].score < heap_[child].score) ++child;
        if (!(heap_[child].score < moved.score)) break;
        heap_[idx] = std::move(heap_[child]);
        idx = child;
    }
    heap_[idx] = std::move(moved);
}

void Miner::offer(Count tp, Count fp) {
    const double score = score_of(tp, fp);
    ++stat().offers;
    if (has_threshold_ && score <= cur_theta_) return;
    if (heap_.size() < query_.k) {
        heap_.push_back({score, tp, fp, path_});
        std::push_heap(heap_.begin(), heap_.end(), WorstOnTop{});
        if (heap_.size() == query_.k) {
            has_threshold_ = true;
            cur_theta_ = heap_[0].score;
        }
        return;
    }
    heap_[0].score = score;
    heap_[0].tp = tp;
    heap_[0].fp = fp;
    heap_[0].genes.assign(path_.begin(), path_.end());
    sift_down_root();
    cur_theta_ = heap_[0].score;
}

// Counts one side (tumour or normal) for every candidate extension at `depth`.
// Separate calls allow the exact-TP filter to discard dead candidates before
// scanning their normal bitsets.
void Miner::count_side(unsigned depth, const GeneId* cands, std::size_t n, bool tumour) {
    const Word* cover = tumour ? cover_t_.data() + depth * words_t_ : cover_n_.data() + depth * words_n_;
    const Word* genes = tumour ? t_base_ : n_base_;
    const std::size_t words = tumour ? words_t_ : words_n_;
    Count* out = tumour ? ext_tp_.data() + depth * stride_ : ext_fp_.data() + depth * stride_;
    if (depth == 0) {
        const Count* supp = tumour ? supp_t_.data() : supp_n_.data();
        for (std::size_t i = 0; i < n; ++i) out[i] = supp[cands[i]];
        return;
    }
    if (tumour) {
        stat().extensions_counted += n;
    } else {
        stat().fp_counted += n;
#ifdef SLING_COVER_WORDS
        if (count_cover_words_) {
            bool empty = true;
            for (std::size_t w = 0; w < words && empty; ++w) empty = (cover[w] == 0);
            if (empty) stat().cover_fp_at_empty += static_cast<double>(n);
        }
#endif
    }
#if SLING_USE_AVX512
    if (words <= kVectorWords) {
        const auto column = [=](std::size_t i) {
            return genes + static_cast<std::size_t>(cands[i]) * words;
        };
        count_columns(cover, words, column, n, out);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = popcount_and(cover, genes + static_cast<std::size_t>(cands[i]) * words, words);
    }
}

#if !SLING_USE_AVX512
// Single-pass TP count and >cutoff compaction into `(cands, tp_of)` (safe in
// place since kept <= i). Stores unconditionally and advances `kept` branchlessly
// so mispredicted drops do not stall subsequent counts. Out of line to keep expand() compact.
[[gnu::noinline]] std::size_t Miner::count_and_filter_tp(unsigned depth, const GeneId* in_cands,
                                                         GeneId* cands, Count* tp_of,
                                                         std::size_t n, Count cutoff) {
    std::size_t kept = 0;
    if (depth == 0) {
        const Count* supp = supp_t_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const GeneId g = in_cands[i];
            const Count t = supp[g];
            cands[kept] = g;
            tp_of[kept] = t;
            kept += static_cast<std::size_t>(t > cutoff);
        }
        return kept;
    }
    stat().extensions_counted += n;
    const Word* cover = cover_t_.data() + depth * words_t_;
    for (std::size_t i = 0; i < n; ++i) {
        const GeneId g = in_cands[i];
        const Count t =
            popcount_and(cover, t_base_ + static_cast<std::size_t>(g) * words_t_, words_t_);
        cands[kept] = g;
        tp_of[kept] = t;
        kept += static_cast<std::size_t>(t > cutoff);
    }
    return kept;
}
#endif

#ifdef SLING_COVER_WORDS
[[gnu::noinline]] void Miner::record_cover(unsigned depth, Count tp, Count fp) {
    if (depth >= kCoverDepths) return;
    std::size_t live_n = 0;
    if (fp > 0) {
        const Word* cover_n = cover_n_.data() + depth * words_n_;
        for (std::size_t w = 0; w < words_n_; ++w) live_n += cover_n[w] != 0 ? 1u : 0u;
    }
    const Word* cover_t = cover_t_.data() + depth * words_t_;
    std::size_t live_t = 0;
    for (std::size_t w = 0; w < words_t_; ++w) live_t += cover_t[w] != 0 ? 1u : 0u;
    Stats& s = stat();
    s.cover_nodes[depth] += 1.0;
    s.cover_words[depth] += static_cast<double>(live_n);
    s.cover_empty[depth] += live_n == 0 ? 1.0 : 0.0;
    s.cover_fp[depth] += static_cast<double>(fp);
    s.cover_words_t[depth] += static_cast<double>(live_t);
    s.cover_empty_t[depth] += live_t == 0 ? 1.0 : 0.0;
    s.cover_scanned[depth] += static_cast<double>(words_n_);
    s.cover_scanned_t[depth] += static_cast<double>(words_t_);
    s.cover_tp[depth] += static_cast<double>(tp);
}
#endif

// Stable sort by increasing conditional FP so each partner's normal loss upper-bounds
// later partners' losses (validating slot_floor). Portable builds use insertion sort
// (children arrive nearly sorted); AVX-512 uses branchless rank-sort unless already
// ordered. Out of line to keep expand() compact.
[[gnu::noinline]] void Miner::order_by_fp(GeneId* cands, Count* tp_of, Count* fp_of,
                                          std::size_t n) {
#if SLING_USE_AVX512
    if (in_fp_order(fp_of, n)) return;
    sort_by_fp_rank(cands, tp_of, fp_of, n, packed_partners_.data(), packed_fp_.data());
#else
    for (std::size_t j = 1; j < n; ++j) {
        const Count fp_j = fp_of[j];
        if (fp_of[j - 1] <= fp_j) continue;
        const GeneId gene = cands[j];
        const Count tp_j = tp_of[j];
        std::size_t to = j;
        do {
            cands[to] = cands[to - 1];
            tp_of[to] = tp_of[to - 1];
            fp_of[to] = fp_of[to - 1];
            --to;
        } while (to > 0 && fp_of[to - 1] > fp_j);
        cands[to] = gene;
        tp_of[to] = tp_j;
        fp_of[to] = fp_j;
    }
#endif
}

// Counts the normal samples of the node at `depth` that carry every one of
// `cands[0..n)`: `cover_n_[depth]` intersected with all their columns. Adding
// any of these candidates to the node keeps at least these samples, so the
// count is a lower bound on the FP of every combination they can form with it.
[[gnu::noinline]] Miner::Count Miner::shared_normals(unsigned depth, const GeneId* cands,
                                                     std::size_t n) const {
    const Word* cover = cover_n_.data() + depth * words_n_;
    Count floor = 0;
#if SLING_USE_AVX512
    for (std::size_t base = 0; base < words_n_; base += 8) {
        const __mmask8 lanes = low_lanes(std::min<std::size_t>(8, words_n_ - base));
        __m512i acc = _mm512_maskz_loadu_epi64(lanes, cover + base);
        for (std::size_t j = 0; j < n && _mm512_test_epi64_mask(acc, acc) != 0; ++j) {
            acc = _mm512_and_si512(acc, _mm512_maskz_loadu_epi64(lanes, ncol(cands[j]) + base));
        }
        floor += sum_lanes(_mm512_popcnt_epi64(acc));
    }
#else
    Word acc[16];
    for (std::size_t base = 0; base < words_n_; base += 16) {
        const std::size_t chunk = std::min<std::size_t>(16, words_n_ - base);
        std::copy_n(cover + base, chunk, acc);
        bool alive = true;
        for (std::size_t j = 0; j < n; ++j) {
            const Word* col = ncol(cands[j]) + base;
            Word any = 0;
            for (std::size_t w = 0; w < chunk; ++w) {
                acc[w] &= col[w];
                any |= acc[w];
            }
            if (any == 0) {
                alive = false;
                break;
            }
        }
        if (alive) floor += sum_bits(acc, chunk);
    }
#endif
    return floor;
}

void Miner::expand(unsigned depth, const GeneId* in_cands, std::size_t n, Count tp, Count fp,
                   Count floor) {
    ++stat().nodes;
#ifdef SLING_COVER_WORDS
    if (count_cover_words_) record_cover(depth, tp, fp);
#endif
    if (depth >= query_.min_hits) offer(tp, fp);
    if (depth == max_depth_) return;

    const std::size_t min_cands =
        query_.min_hits > depth ? static_cast<std::size_t>(query_.min_hits - depth) : 1;
    if (n < min_cands) return;

    GeneId* cands = cands_.data() + depth * stride_;
    Count* tp_of = ext_tp_.data() + depth * stride_;
    Count* fp_of = ext_fp_.data() + depth * stride_;

    // Drop each candidate q with score_of(TP(X + q), floor) <= theta(). Every
    // combination of this subtree has FP of at least `floor`, so none that
    // holds q can beat the threshold.
    const std::int64_t entry_cut = tp_cutoff_at(floor);
    const std::size_t incoming = n;
    const bool root_fp_sort = depth == 0 && fp > 0 && query_.fp_weight > 0.0;
    if (entry_cut >= 0) {
#if SLING_USE_AVX512
        count_side(depth, in_cands, n, true);
        const std::size_t kept =
            filter_tp_above(in_cands, cands, tp_of, n, static_cast<Count>(entry_cut));
#else
        const std::size_t kept =
            count_and_filter_tp(depth, in_cands, cands, tp_of, n, static_cast<Count>(entry_cut));
#endif
        stat().tp_drops += n - kept;
        n = kept;
        if (n < min_cands) return;
    } else if (!root_fp_sort) {
        count_side(depth, in_cands, n, true);
        assert(in_cands != cands);
        std::copy_n(in_cands, n, cands);
    }

    if (fp == 0) {
        expand_zero_fp(depth, n, min_cands);
        return;
    }

    const unsigned child_depth = depth + 1;
    // Genes each child can still add.
    const std::size_t child_max = max_depth_ - child_depth;

    // Order candidates by increasing conditional FP wherever normal samples
    // remain and count (w > 0). At depth 0, conditional FP equals normal
    // support and `in_cands` is sorted by decreasing `supp_t_`, so any
    // TP-filtered prefix equals `in_cands[0..n)` and a counting sort populates
    // `cands`, `tp_of`, and `fp_of` in one pass.
    if (root_fp_sort) {
        assert(in_cands == prefix_data());
        if (n > 1) {
            sort_by_normal_support(in_cands, cands, tp_of, fp_of, n);
        } else {
            cands[0] = in_cands[0];
            tp_of[0] = supp_t_[cands[0]];
            fp_of[0] = supp_n_[cands[0]];
        }
    } else {
        // Bound the whole node again before counting normals: fewer candidates
        // may share more normal samples. If the filter dropped nothing, `floor`
        // already covers this list, and the node has passed at it. A new
        // widened root arrives with a floor of 0 and no count of its
        // candidates, so it is always tested.
        const bool counted = floor > 0 && n == incoming;
        if (!counted && floor_at(depth) && depth > 0 && n >= 2 && fp > 0 && has_threshold() &&
            score_of(tp, shared_normals(depth, cands, n)) <= theta()) {
            stat().node_floor_prunes += n;
            stat().branch_bound_prunes += n;
            return;
        }
        count_side(depth, cands, n, false);
        if (fp > 0 && query_.fp_weight > 0.0 && n > 1) order_by_fp(cands, tp_of, fp_of, n);
    }

    // Overwrite `fp_of` with each child's branch FP floor, the larger of:
    //   - the slot floor: child i's branch adds at most child_max + 1 genes to X,
    //     each removing at most fp - FP(X + C[i]) normals under conditional-FP order;
    //   - the shared floor F(X, C[i..]), only where floor_at(depth) holds: the
    //     normals of X carried by every candidate from i onward.
    // At child_max == 0, `fp_of[i]` is already exact FP; at w = 0 floors are unused.
    // Only the path without a shared floor clamps against inherited `floor`:
    // compute_floors() cannot fall below it because fewer slots and candidates remain
    // than the parent allowed.
    if (query_.fp_weight > 0.0 && fp > 0 && child_max > 0) {
        if (floor_at(depth)) {
            if (n > 1) compute_floors(depth, n, fp);
        } else {
            const std::size_t last = n - min_cands + 1;
            for (std::size_t i = 0; i < last; ++i) {
                fp_of[i] = std::max(floor, slot_floor(fp, fp_of[i], child_max));
            }
        }
    }

    // Indices past `n - min_cands` cannot reach min_hits; children re-filter if theta() rises.
    const std::size_t last = n - min_cands + 1;
    for (std::size_t i = 0; i < last; ++i) {
        if (has_threshold() && score_of(tp_of[i], fp_of[i]) <= theta()) {
            ++stat().branch_bound_prunes;
            continue;
        }
        const GeneId p = cands[i];
        const Count child_tp = intersect(cover_t_.data() + depth * words_t_, tcol(p),
                                         cover_t_.data() + child_depth * words_t_, words_t_);
        const Count child_fp = intersect(cover_n_.data() + depth * words_n_, ncol(p),
                                         cover_n_.data() + child_depth * words_n_, words_n_);
        path_.push_back(p);
        // The child inherits its branch floor.
        expand(child_depth, cands + i + 1, n - i - 1, child_tp, child_fp, fp_of[i]);
        path_.pop_back();
    }
}

// Visits children when fp == 0 (all descendants have FP = 0, score = TP).
// Candidates are already TP-filtered into cands_[depth] / ext_tp_[depth]. Sorts
// by decreasing TP (ties ascending gene id); each child takes earlier candidates
// as partners, so the first TP <= theta() stops the loop.
[[gnu::noinline]] void Miner::expand_zero_fp(unsigned depth, std::size_t n,
                                             std::size_t min_cands) {
    GeneId* cands = cands_.data() + depth * stride_;
    Count* tp_of = ext_tp_.data() + depth * stride_;

    if (n > 1) {
        // Pack `(tp, ~gene)` into one key per candidate for an allocation-free
        // descending sort that breaks ties by ascending gene id.
        std::uint64_t* packed = packed_partners_.data();
        for (std::size_t i = 0; i < n; ++i) {
            packed[i] = (static_cast<std::uint64_t>(tp_of[i]) << 32) |
                        static_cast<std::uint64_t>(~cands[i]);
        }
        std::sort(packed, packed + n, std::greater<std::uint64_t>());
        for (std::size_t i = 0; i < n; ++i) {
            tp_of[i] = static_cast<Count>(packed[i] >> 32);
            cands[i] = ~static_cast<GeneId>(packed[i]);
        }
    }

    // Child i takes the i candidates before it as partners, so the first
    // child that can reach the hit range is at position min_cands - 1.
    const unsigned child_depth = depth + 1;
    for (std::size_t i = min_cands - 1; i < n; ++i) {
        if (static_cast<std::int64_t>(tp_of[i]) <= tp_cutoff(theta())) {
            stat().branch_bound_prunes += n - i;
            break;
        }
        const GeneId p = cands[i];
        const Count child_tp = intersect(cover_t_.data() + depth * words_t_, tcol(p),
                                         cover_t_.data() + child_depth * words_t_, words_t_);
        path_.push_back(p);
        expand(child_depth, cands, i, child_tp, 0, 0);
        path_.pop_back();
    }
}

// Overwrites `ext_fp_[depth]` with each child's branch FP floor (see `expand`),
// in one backward pass that keeps the intersection of the suffix so far. Kept
// out of line so `expand` stays compact.
[[gnu::noinline]] void Miner::compute_floors(unsigned depth, std::size_t n, Count fp) {
    const GeneId* cands = cands_.data() + depth * stride_;
    Count* fp_of = ext_fp_.data() + depth * stride_;
    const std::size_t child_max = max_depth_ - (depth + 1);
    const Word* cover = cover_n_.data() + depth * words_n_;

    // Position n - 1 has no partners, so its shared floor F(X, C[n-1..]) is
    // its own FP, fp_of[n - 1], which is also its branch floor.
    Count shared = fp_of[n - 1];

    // The larger of a candidate's slot floor and the shared floor of the
    // suffix that starts at it.
    const auto branch_floor = [&](Count self_fp, Count suffix_fp) {
        return std::max(slot_floor(fp, self_fp, child_max), suffix_fp);
    };

    // A candidate carried by every normal sample of the node (`self_fp == fp`)
    // leaves the running intersection unchanged, and once `shared == 0` every
    // earlier suffix has an empty intersection as well.
#if SLING_USE_AVX512
    // Each step needs the previous step's intersection, so up to 8 words it
    // stays in a register instead of being stored and reloaded every step.
    if (words_n_ <= 8) {
        const __mmask8 m = low_lanes(words_n_);
        __m512i acc = _mm512_and_si512(_mm512_maskz_loadu_epi64(m, cover),
                                       _mm512_maskz_loadu_epi64(m, ncol(cands[n - 1])));
        for (std::size_t i = n - 1; i-- > 0;) {
            const Count self_fp = fp_of[i];
            if (shared > 0 && self_fp < fp) {
                acc = _mm512_and_si512(acc, _mm512_maskz_loadu_epi64(m, ncol(cands[i])));
                shared = sum_lanes(_mm512_popcnt_epi64(acc));
            }
            fp_of[i] = branch_floor(self_fp, shared);
        }
        return;
    }
#endif
    // The child's cover row is unused until the search descends, so it holds
    // the running intersection here.
    Word* run = cover_n_.data() + (depth + 1) * words_n_;
    if (shared > 0) {
        if (shared == fp) {
            std::copy_n(cover, words_n_, run);
        } else {
            const Word* col = ncol(cands[n - 1]);
            for (std::size_t w = 0; w < words_n_; ++w) run[w] = cover[w] & col[w];
        }
    }
    for (std::size_t i = n - 1; i-- > 0;) {
        const Count self_fp = fp_of[i];
        if (shared > 0 && self_fp < fp) {
            shared = intersect(run, ncol(cands[i]), run, words_n_);
        }
        fp_of[i] = branch_floor(self_fp, shared);
    }
}

void Miner::ensure_stride(std::size_t width) {
    if (width <= stride_) return;
    const std::size_t cand_levels = static_cast<std::size_t>(max_depth_);
    stride_ = width;
    cands_.resize(cand_levels * stride_);
    ext_tp_.resize(cand_levels * stride_);
    ext_fp_.resize(cand_levels * stride_);
    packed_partners_.resize(stride_);
#if SLING_USE_AVX512
    packed_fp_.resize(stride_);
#endif
}

// Stable counting sort of `src[0..n)` by increasing normal support into
// `cands`, `tp_of`, and `fp_of`, keeping the incoming support order on ties.
[[gnu::noinline]] void Miner::sort_by_normal_support(const GeneId* src, GeneId* cands, Count* tp_of,
                                                     Count* fp_of, std::size_t n) {
    std::fill_n(bucket_.data(), n_normal_ + 1, Count{0});
    for (std::size_t i = 0; i < n; ++i) ++bucket_[supp_n_[src[i]]];
    for (std::size_t f = 1; f <= n_normal_; ++f) bucket_[f] += bucket_[f - 1];
    for (std::size_t i = n; i-- > 0;) {
        const GeneId g = src[i];
        const Count f = supp_n_[g];
        const Count pos = --bucket_[f];
        cands[pos] = g;
        tp_of[pos] = supp_t_[g];
        fp_of[pos] = f;
    }
}

// Searches only combinations with at least one NEW gene, one outside the first
// `old_limit` genes of the support order (the OLD ones, already searched). Each
// is rooted at its last gene in that order, so it is visited exactly once and
// nothing has to be remembered between the phases.
void Miner::start_widened(std::size_t old_limit) {
    ++stat().nodes;
#ifdef SLING_COVER_WORDS
    if (count_cover_words_) record_cover(0, static_cast<Count>(live_count_), static_cast<Count>(n_normal_));
#endif
    if (max_depth_ == 0) return;

    const unsigned child_max = max_depth_ - 1;
    // NEW roots run in decreasing TP order, taking all earlier-ranked genes (OLD or
    // NEW) as partners laid out in reverse rank order at the end of row 0 (each root
    // prepends itself after descending). Starts at rank >= min_hits - 1, stops at
    // first root with TP <= theta(), and grows stride geometrically on demand so
    // buffers size only for reached ranks.
    assert(stride_ == old_limit);
    const std::size_t first =
        std::max<std::size_t>(old_limit, query_.min_hits > 1 ? query_.min_hits - 1 : 0);
    GeneId* partners = nullptr;
    for (std::size_t r = first; r < gene_count(); ++r) {
        const GeneId g = gene_at(r);
        const std::int64_t cut = tp_cutoff(theta());
        if (cut >= 0 && supp_t_[g] <= static_cast<Count>(cut)) {
            stat().tp_drops += gene_count() - r;
            break;
        }
        if (r >= stride_) {
            // Row zero must hold the r partners and the root prepended after
            // descent, so the new width exceeds r.
            ensure_stride(std::min(gene_count(), std::max(r + 1, 2 * stride_)));
            partners = cands_.data() + stride_;
            for (std::size_t i = 0; i < r; ++i) *--partners = gene_at(i);
        }
        // The root normal cover is all ones, so the child normal cover is
        // `ncol(g)` itself with known popcount `supp_n_[g]`; zero-FP roots
        // enter `expand_zero_fp` without reading it.
        const Count tp = intersect(cover_t_.data(), tcol(g), cover_t_.data() + words_t_, words_t_);
        const Count raw_fp = supp_n_[g];
        if (raw_fp > 0) {
            std::copy_n(ncol(g), words_n_, cover_n_.data() + words_n_);
        }
        path_.push_back(g);
        expand(1, partners, child_max > 0 ? r : 0, tp, raw_fp, 0);
        path_.pop_back();
        *--partners = g;
    }
}

#ifdef SLING_ABLATION
// start_widened with root_order=0: NEW roots visit in gene-id order (no early
// stop; each tests TP > theta() individually), taking OLD genes and prior
// surviving roots as partners so every combination roots at its last NEW gene.
void Miner::start_unordered(std::size_t old_limit) {
    ++stat().nodes;
#ifdef SLING_COVER_WORDS
    if (count_cover_words_) record_cover(0, static_cast<Count>(live_count_), static_cast<Count>(n_normal_));
#endif
    if (max_depth_ == 0) return;

    const unsigned child_max = max_depth_ - 1;
    assert(stride_ == old_limit);
    // Every gene that is a partner of the next root, in the order it joined.
    // Row zero holds them in reverse, as in start_widened, and is laid out from
    // this list again whenever the rows grow.
    std::vector<GeneId> joined;
    std::vector<unsigned char> is_old(gene_count(), 0);
    for (std::size_t r = 0; r < old_limit; ++r) {
        joined.push_back(gene_at(r));
        is_old[gene_at(r)] = 1;
    }
    GeneId* partners = nullptr;
    for (std::size_t id = 0; id < gene_count(); ++id) {
        if (is_old[id]) continue;
        const GeneId g = static_cast<GeneId>(id);
        const std::int64_t cut = tp_cutoff(theta());
        if (cut >= 0 && supp_t_[g] <= static_cast<Count>(cut)) {
            ++stat().tp_drops;
            continue;
        }
        const std::size_t n = joined.size();
        if (n >= stride_) {
            ensure_stride(std::min(gene_count(), std::max(n + 1, 2 * stride_)));
            partners = cands_.data() + stride_;
            for (const GeneId partner : joined) *--partners = partner;
        }
        if (n + 1 >= query_.min_hits) {
            const Count tp = intersect(cover_t_.data(), tcol(g), cover_t_.data() + words_t_, words_t_);
            const Count raw_fp = supp_n_[g];
            if (raw_fp > 0) {
                std::copy_n(ncol(g), words_n_, cover_n_.data() + words_n_);
            }
            path_.push_back(g);
            expand(1, partners, child_max > 0 ? n : 0, tp, raw_fp, 0);
            path_.pop_back();
        }
        *--partners = g;
        joined.push_back(g);
    }
}
#endif

// prefix_s_ + search_s_ time the query from entry through the completed result list.
#ifdef SLING_EXCLUDE
std::vector<Result> Miner::run(const Query& query, const std::vector<GeneId>& excluded) {
    const Timer timer;
    n_eligible_ = 0;
    next_rank_ = 0;
    n_excluded_ = 0;
    for (GeneId g : excluded) {
        if (g >= n_genes_) param_error("excluded gene id outside the dataset");
        if (!excluded_[g]) {
            excluded_[g] = 1;
            excluded_ids_[n_excluded_++] = g;
        }
    }
    const auto clear_mask = [&] {
        for (std::size_t i = 0; i < n_excluded_; ++i) excluded_[excluded_ids_[i]] = 0;
    };
#else
std::vector<Result> Miner::run(const Query& query) {
    const Timer timer;
#endif
    query_ = query;
    // A combination holds at most n_genes_ distinct genes, so the per-depth
    // buffers are bounded by min(max_hits, n_genes_) rather than raw max_hits.
    max_depth_ = static_cast<unsigned>(std::min<std::size_t>(query_.max_hits, n_genes_));
    double phase_start = 0.0;
    stats_[0] = Stats{};
    stats_[1] = Stats{};
    prefix_s_ = 0.0;
    search_s_ = 0.0;
    phases_ = 0.0;
    certified_ = 0.0;
    prefix_theta_ = 0.0;
    first_width_ = 0.0;
    skyline_end_ = 0.0;
    widened_ = 0.0;
    has_threshold_ = std::isfinite(query_.min_score);
    cur_theta_ = has_threshold_ ? query_.min_score : kNoThreshold;
    if (query_.k == 0 || query_.min_hits > gene_count()) {
#ifdef SLING_EXCLUDE
        clear_mask();
#endif
        search_s_ = timer.seconds();
        return {};
    }

    const FirstWidth fw = first_width();
    const std::size_t m = fw.width;
    skyline_end_ = static_cast<double>(fw.skyline_end);
    first_width_ = static_cast<double>(m);

    // Per-query working space: cover rows (root = live tumours / all normals) and candidate rows.
    const std::size_t levels = static_cast<std::size_t>(max_depth_) + 1;
    cover_t_.resize(levels * words_t_);
    cover_n_.resize(levels * words_n_);
    path_.reserve(max_depth_);
    std::copy(live_t_.begin(), live_t_.end(), cover_t_.begin());
    fill_ones(cover_n_.data(), n_normal_, words_n_);

    ensure_stride(m);
    if (m >= query_.min_hits) {
#ifdef SLING_EXCLUDE
        // A fixed width can bypass the skyline scan entirely.
        gene_at(m - 1);
#endif
        expand(0, prefix_data(), max_depth_ > 0 ? m : 0, static_cast<Count>(live_count_),
               static_cast<Count>(n_normal_), 0);
    }
    phases_ = 1.0;

    if (m < gene_count()) {
        if (static_cast<double>(supp_t_[gene_at(m)]) <= theta()) {
            certified_ = 1.0;
        } else {
            prefix_theta_ = theta();
            stats_[0] = stats_[1];
            stats_[1] = Stats{};
            const double now = timer.seconds();
            prefix_s_ = now;
            phase_start = now;

#ifdef SLING_ABLATION
            if (use_root_order_) {
                start_widened(m);
            } else {
                start_unordered(m);
            }
#else
            start_widened(m);
#endif
            phases_ = 2.0;
        }
    }

    std::vector<Result> results;
    results.reserve(heap_.size());
    for (Entry& entry : heap_) {
        std::sort(entry.genes.begin(), entry.genes.end());
        results.push_back(Result{std::move(entry.genes), entry.tp, entry.fp, entry.score});
    }
    free_query_buffers();
#ifdef SLING_EXCLUDE
    clear_mask();
#endif
    search_s_ = timer.seconds() - phase_start;
    if (phases_ == 2.0) {
        // Reported after the timed window: the width the first threshold
        // certified. `theta()` never decreases, so widening stays within it.
        const std::size_t lo = covering_more_than(prefix_theta_);
        assert(lo > m && lo <= gene_count());
        widened_ = static_cast<double>(lo);
        if (lo < gene_count()) certified_ = 1.0;
    }
    return results;
}

double Miner::owned_bytes() const {
    const auto bytes = [](const auto& vector) {
        return static_cast<double>(
            vector.size() * sizeof(typename std::decay_t<decltype(vector)>::value_type));
    };
    return
#ifdef SLING_EXCLUDE
           bytes(excluded_) + bytes(eligible_) + bytes(excluded_ids_) +
#endif
#if SLING_USE_AVX512
           bytes(packed_fp_) + bytes(hist_tables_) +
           bytes(t_own_) + bytes(proj_mask_) + bytes(proj_shift_) +
#endif
           bytes(tie_order_) + bytes(order_) + bytes(front_) + bytes(back_) +
           bytes(supp_t_) + bytes(supp_n_) + bytes(live_t_) +
           bytes(gone_) + bytes(touched_) +
           bytes(cover_t_) + bytes(cover_n_) + bytes(cands_) + bytes(ext_tp_) +
           bytes(ext_fp_) + bytes(packed_partners_) +
           bytes(path_) +
           bytes(bucket_) + bytes(support_count_);
}

void Miner::free_query_buffers() {
    // Swapping with an empty vector releases the capacity, which clear() keeps.
    const auto release = [](auto& vector) { std::decay_t<decltype(vector)>().swap(vector); };
    release(cover_t_);
    release(cover_n_);
    release(cands_);
    release(ext_tp_);
    release(ext_fp_);
    release(packed_partners_);
#if SLING_USE_AVX512
    release(packed_fp_);
#endif
    release(path_);
    release(heap_);
    stride_ = 0;
}

Miner::RoundSummary Miner::round_summary() const {
    return {prefix_s_, search_s_, phases_, certified_, walk_s_, sort_s_, widened_};
}

std::vector<std::pair<std::string, double>> Miner::counters() const {
    std::vector<std::pair<std::string, double>> out = {
        {"setup_s", setup_s_},
        {"prefix_s", prefix_s_},
        {"search_s", search_s_},
        {"index_bytes", index_bytes()},
        {"prefix_theta", prefix_theta_},
        {"phases", phases_},
        {"certified", certified_},
        {"first_width", first_width_},
        {"skyline_end", skyline_end_},
#ifdef SLING_EXCLUDE
        {"excluded_genes", static_cast<double>(n_excluded_)},
#endif
        {"widened", widened_},
        {"walk_s", walk_s_},
        {"sort_s", sort_s_},
    };
    const auto add = [&out](const std::string& prefix, const Stats& s) {
        out.push_back({prefix + "nodes", static_cast<double>(s.nodes)});
        out.push_back({prefix + "offers", static_cast<double>(s.offers)});
        out.push_back({prefix + "branch_bound_prunes", static_cast<double>(s.branch_bound_prunes)});
        out.push_back({prefix + "tp_drops", static_cast<double>(s.tp_drops)});
        out.push_back({prefix + "node_floor_prunes", static_cast<double>(s.node_floor_prunes)});
        out.push_back({prefix + "extensions_counted", static_cast<double>(s.extensions_counted)});
        out.push_back({prefix + "fp_counted", static_cast<double>(s.fp_counted)});
    };
    add("prefix_", stats_[0]);
    add("", stats_[1]);
#ifdef SLING_COVER_WORDS
    const auto add_cover = [&out, this](const std::string& prefix, const Stats& s) {
        if (!count_cover_words_) return;
        out.push_back({prefix + "cover_total_words", static_cast<double>(words_n_)});
        out.push_back({prefix + "cover_total_words_t", static_cast<double>(words_t_)});
        out.push_back({prefix + "cover_fp_at_empty", s.cover_fp_at_empty});
        for (unsigned d = 0; d < kCoverDepths; ++d) {
            if (s.cover_nodes[d] == 0.0) continue;
            const std::string at = prefix + "cover_d" + std::to_string(d);
            out.push_back({at + "_nodes", s.cover_nodes[d]});
            out.push_back({at + "_words", s.cover_words[d]});
            out.push_back({at + "_empty", s.cover_empty[d]});
            out.push_back({at + "_fp", s.cover_fp[d]});
            out.push_back({at + "_wordst", s.cover_words_t[d]});
            out.push_back({at + "_emptyt", s.cover_empty_t[d]});
            out.push_back({at + "_scanned", s.cover_scanned[d]});
            out.push_back({at + "_scannedt", s.cover_scanned_t[d]});
            out.push_back({at + "_tp", s.cover_tp[d]});
        }
    };
    add_cover("prefix_", stats_[0]);
    add_cover("", stats_[1]);
#endif
    return out;
}

}  // namespace sling
