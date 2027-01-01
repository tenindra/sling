// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Internal AVX-512 counting, filtering and sorting kernels used by Miner
// (src/miner.cpp). Defining SLING_NO_SIMD disables them, and Miner then runs
// its portable C++ code.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "miner.hpp"

// SLING_USE_AVX512 is defined in miner.hpp.
#if SLING_USE_AVX512
#include <immintrin.h>
#endif

namespace sling::detail {

#if SLING_USE_AVX512
// Bitsets of up to 16 64-bit words (1,024 samples per side) are counted in one
// or two vector registers with VPOPCNTDQ. Wider ones use the portable word loop.
constexpr std::size_t kVectorWords = 16;

static inline __mmask8 low_lanes(std::size_t lanes) {  // lanes in [0, 8]
    return static_cast<__mmask8>((1u << lanes) - 1u);
}

// Sum of eight 64-bit lanes that each hold at most 255, so each fits a byte.
static inline Miner::Count sum_lanes(__m512i v) {
    return static_cast<Miner::Count>(
        _mm_cvtsi128_si32(_mm_sad_epu8(_mm512_cvtepi64_epi8(v), _mm_setzero_si128())));
}

// Sets `out[i]` to the number of bits set in both `mask` and `column(i)`, for
// `i` in [0, n). The last vector load of a column is masked to the words left,
// so nothing past the column is read. One-word columns stay scalar, which the
// compiler vectorizes across columns when they are contiguous. Takes at most
// kVectorWords words.
template <typename Column>
[[gnu::always_inline]] static inline void count_columns(const Word* mask, std::size_t words,
                                                        Column column, std::size_t n,
                                                        Miner::Count* out) {
    if (words == 1) {
        const Word m = *mask;
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = static_cast<Miner::Count>(__builtin_popcountll(m & *column(i)));
        }
    } else if (words <= 8) {
        const __mmask8 lanes = low_lanes(words);
        const __m512i m = _mm512_maskz_loadu_epi64(lanes, mask);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = sum_lanes(_mm512_popcnt_epi64(
                _mm512_and_si512(m, _mm512_maskz_loadu_epi64(lanes, column(i)))));
        }
    } else {
        const __mmask8 lanes = low_lanes(words - 8);
        const __m512i m0 = _mm512_loadu_si512(mask);
        const __m512i m1 = _mm512_maskz_loadu_epi64(lanes, mask + 8);
        for (std::size_t i = 0; i < n; ++i) {
            const Word* c = column(i);
            const __m512i x0 = _mm512_and_si512(m0, _mm512_loadu_si512(c));
            const __m512i x1 = _mm512_and_si512(m1, _mm512_maskz_loadu_epi64(lanes, c + 8));
            out[i] = sum_lanes(_mm512_add_epi64(_mm512_popcnt_epi64(x0), _mm512_popcnt_epi64(x1)));
        }
    }
}

// Writes `a & b` into `out`, which may be `a`, and returns its popcount. Takes
// at most kVectorWords words.
static inline Miner::Count intersect_count(const Word* a, const Word* b, Word* out,
                                           std::size_t words) {
    if (words == 1) {
        *out = *a & *b;
        return static_cast<Miner::Count>(__builtin_popcountll(*out));
    }
    __m512i sum = _mm512_setzero_si512();
    if (words > 8) {
        const __m512i x = _mm512_and_si512(_mm512_loadu_si512(a), _mm512_loadu_si512(b));
        _mm512_storeu_si512(out, x);
        sum = _mm512_popcnt_epi64(x);
        a += 8;
        b += 8;
        out += 8;
        words -= 8;
    }
    const __mmask8 lanes = low_lanes(words);
    const __m512i x =
        _mm512_and_si512(_mm512_maskz_loadu_epi64(lanes, a), _mm512_maskz_loadu_epi64(lanes, b));
    _mm512_mask_storeu_epi64(out, lanes, x);
    return sum_lanes(_mm512_add_epi64(sum, _mm512_popcnt_epi64(x)));
}

// Adds the histogram of `values[0..n)` to `hist[0..size)`. Consecutive values
// go to four tables in turn (`hist` and three in `tables`, scratch of
// `3 * size` entries), because in a run of equal values every increment of a
// single table would wait for the previous one's store. One, two and four
// tables were tried on set covers of the TCGA BRCA and PRAD training splits,
// and four was the fastest in every round. It affects speed only.
static inline void add_histogram(const Miner::Count* values, std::size_t n, Miner::Count* hist,
                                 std::size_t size, Miner::Count* tables) {
    std::fill_n(tables, 3 * size, Miner::Count{0});
    Miner::Count* const h1 = tables;
    Miner::Count* const h2 = h1 + size;
    Miner::Count* const h3 = h2 + size;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++hist[values[i]];
        ++h1[values[i + 1]];
        ++h2[values[i + 2]];
        ++h3[values[i + 3]];
    }
    for (; i < n; ++i) ++hist[values[i]];
    for (std::size_t v = 0; v < size; ++v) hist[v] += h1[v] + h2[v] + h3[v];
}

static_assert(sizeof(GeneId) == 4 && sizeof(Miner::Count) == 4,
              "32-bit AVX-512 filtering assumes 32-bit GeneId and Count");

// Compacts `(src[0..n), tp_of[0..n))` into `(cands, tp_of)` keeping entries
// with `tp_of[i] > ucut`. Safe in place (`src == cands`) because loads precede
// stores and `kept <= i`. Portable builds fuse this filter into the count
// instead (Miner::count_and_filter_tp).
static inline std::size_t filter_tp_above(const GeneId* src, GeneId* cands, Miner::Count* tp_of,
                                          std::size_t n, Miner::Count ucut) {
    std::size_t kept = 0;
    const __m512i vcut = _mm512_set1_epi32(static_cast<int>(ucut));
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i vtp = _mm512_loadu_si512(tp_of + i);
        const __m512i vid = _mm512_loadu_si512(src + i);
        const __mmask16 keep = _mm512_cmpgt_epu32_mask(vtp, vcut);
        _mm512_mask_compressstoreu_epi32(cands + kept, keep, vid);
        _mm512_mask_compressstoreu_epi32(tp_of + kept, keep, vtp);
        kept += static_cast<std::size_t>(__builtin_popcount(keep));
    }
    const std::size_t rem = n - i;
    if (rem > 0) {
        const __mmask16 tail = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512i vtp = _mm512_maskz_loadu_epi32(tail, tp_of + i);
        const __m512i vid = _mm512_maskz_loadu_epi32(tail, src + i);
        const __mmask16 keep = _mm512_mask_cmpgt_epu32_mask(tail, vtp, vcut);
        _mm512_mask_compressstoreu_epi32(cands + kept, keep, vid);
        _mm512_mask_compressstoreu_epi32(tp_of + kept, keep, vtp);
        kept += static_cast<std::size_t>(__builtin_popcount(keep));
    }
    return kept;
}

// Whether `fp_of[0..n)`, with `n >= 1`, never decreases.
static inline bool in_fp_order(const Miner::Count* fp_of, std::size_t n) {
    std::size_t j = 0;
    for (; j + 16 < n; j += 16) {
        if (_mm512_cmpgt_epu32_mask(_mm512_loadu_si512(fp_of + j),
                                    _mm512_loadu_si512(fp_of + j + 1)) != 0) {
            return false;
        }
    }
    const __mmask16 tail = static_cast<__mmask16>((1u << (n - 1 - j)) - 1u);
    return _mm512_mask_cmpgt_epu32_mask(tail, _mm512_maskz_loadu_epi32(tail, fp_of + j),
                                        _mm512_maskz_loadu_epi32(tail, fp_of + j + 1)) == 0;
}

// Stable sort of `(cands, tp_of, fp_of)[0..n)`, with `n >= 1`, by increasing
// FP. Each candidate goes straight to its rank: the number of candidates with
// less FP, plus the earlier ones with equal FP. For integers,
// `fp_of[j] < fp_of[i] + (j < i)` covers both cases in one test, made for 16
// candidates `j` per compare, so no branch depends on a count. `packed` and
// `packed_fp` are scratch rows of at least `n` entries.
static inline void sort_by_fp_rank(GeneId* cands, Miner::Count* tp_of, Miner::Count* fp_of,
                                   std::size_t n, std::uint64_t* packed,
                                   Miner::Count* packed_fp) {
    const std::size_t last = (n - 1) / 16 * 16;
    const __mmask16 tail = static_cast<__mmask16>((1u << (n - last)) - 1u);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i sixteen = _mm512_set1_epi32(16);
    const __m512i first =
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (std::size_t i = 0; i < n; ++i) {
        const __m512i fp_i = _mm512_set1_epi32(static_cast<int>(fp_of[i]));
        const __m512i vi = _mm512_set1_epi32(static_cast<int>(i));
        __m512i vj = first;
        const auto limit = [&] {
            return _mm512_mask_add_epi32(fp_i, _mm512_cmplt_epu32_mask(vj, vi), fp_i, one);
        };
        std::size_t rank = 0;
        for (std::size_t j = 0; j < last; j += 16) {
            rank += static_cast<std::size_t>(__builtin_popcount(
                _mm512_cmplt_epu32_mask(_mm512_loadu_si512(fp_of + j), limit())));
            vj = _mm512_add_epi32(vj, sixteen);
        }
        rank += static_cast<std::size_t>(__builtin_popcount(_mm512_mask_cmplt_epu32_mask(
            tail, _mm512_maskz_loadu_epi32(tail, fp_of + last), limit())));
        packed[rank] = (static_cast<std::uint64_t>(tp_of[i]) << 32) | cands[i];
        packed_fp[rank] = fp_of[i];
    }
    for (std::size_t r = 0; r < n; ++r) {
        cands[r] = static_cast<GeneId>(packed[r]);
        tp_of[r] = static_cast<Miner::Count>(packed[r] >> 32);
    }
    std::copy_n(packed_fp, n, fp_of);
}
#endif

}  // namespace sling::detail
