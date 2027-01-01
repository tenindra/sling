// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Shared by every method executable: the dataset in memory, the query and its
// score, command-line parsing, and the output format.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sling {

using Word = std::uint64_t;
using GeneId = std::uint32_t;

// Fills `dst[0..words)` with `bits` low ones and zeros in unused trailing bits.
inline void fill_ones(Word* dst, std::size_t bits, std::size_t words) {
    if (words == 0) return;
    std::fill_n(dst, words, ~Word{0});
    const std::size_t rem = bits % 64;
    if (rem != 0) dst[words - 1] = (Word{1} << rem) - 1;
}

// Column-major 0/1 matrix (samples x genes): column(g) is a bitset over samples
// with unused trailing bits kept zero.
class BinaryMatrix {
public:
    BinaryMatrix(std::size_t rows = 0, std::size_t cols = 0)
        : rows_(rows), cols_(cols), words_((rows + 63) / 64), bits_(cols * words_, 0) {}

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t words() const { return words_; }  // words per column

    const Word* column(std::size_t col) const { return bits_.data() + col * words_; }
    bool get(std::size_t row, std::size_t col) const {
        return (column(col)[row / 64] >> (row % 64)) & 1;
    }
    void set(std::size_t row, std::size_t col) {
        bits_[col * words_ + row / 64] |= Word{1} << (row % 64);
    }

private:
    std::size_t rows_;
    std::size_t cols_;
    std::size_t words_;
    std::vector<Word> bits_;
};

struct Dataset {
    std::vector<std::string> genes;
    BinaryMatrix tumour;
    BinaryMatrix normal;
    // Distinct mutated genes per sample recorded during file load (empty when
    // built in memory rather than loaded).
    std::vector<std::uint32_t> tumour_row_len;
    std::vector<std::uint32_t> normal_row_len;
};

// CSR 0/1 matrix: row(r) lists sample r's distinct mutated gene ids in input
// order (used by horizontal baselines such as FP-growth and LCM).
class RowMatrix {
public:
    class Row {
    public:
        Row(const GeneId* data = nullptr, std::size_t size = 0) : data_(data), size_(size) {}

        const GeneId* begin() const { return data_; }
        const GeneId* end() const { return data_ + size_; }
        std::size_t size() const { return size_; }

    private:
        const GeneId* data_;
        std::size_t size_;
    };

    explicit RowMatrix(std::size_t cols = 0) : cols_(cols), offsets_(1, 0) {}

    std::size_t rows() const { return offsets_.size() - 1; }
    std::size_t cols() const { return cols_; }
    std::size_t nnz() const { return items_.size(); }

    Row row(std::size_t r) const {
        const std::size_t start = offsets_[r];
        return Row(items_.data() + start, offsets_[r + 1] - start);
    }

    void reserve_rows(std::size_t n_rows) { offsets_.reserve(n_rows + 1); }
    void push_item(GeneId gene) { items_.push_back(gene); }
    void finish_row() { offsets_.push_back(items_.size()); }

private:
    std::size_t cols_;
    std::vector<std::size_t> offsets_;
    std::vector<GeneId> items_;
};

// Horizontal-tumour dataset for w = 0 baselines (normals stay column-major for FP recount).
struct RowDataset {
    std::vector<std::string> genes;
    RowMatrix tumour;
    BinaryMatrix normal;
};

// Horizontal dataset (both sides as per-sample gene lists) for w > 0 baselines.
struct DualRowDataset {
    std::vector<std::string> genes;
    RowMatrix tumour;
    RowMatrix normal;
};

// Loads a dataset directory (exits with file:line on malformed input):
//   genes.txt              one non-empty distinct gene name per line (0-based id)
//   tumour.txt, normal.txt space/tab-separated gene ids per sample (empty line =
//                          no mutations; duplicate ids on a line count once)
Dataset load_dataset(const std::string& dir);
// Same validation/dedup, storing tumour (or both sides) as RowMatrix.
RowDataset load_row_dataset(const std::string& dir);
DualRowDataset load_dual_row_dataset(const std::string& dir);

// Top-k query over combinations of min_hits..max_hits genes (inclusive).
struct Query {
    std::size_t k = 1;
    unsigned min_hits = 2;
    unsigned max_hits = 2;
    double fp_weight = 10.0;
    // Strict lower score bound; methods not supporting it reject finite values.
    double min_score = -std::numeric_limits<double>::infinity();

    // Shared score function (-ffp-contract=off ensures bit-identical results across methods).
    double score(std::size_t tp, std::size_t fp) const {
        return static_cast<double>(tp) - fp_weight * static_cast<double>(fp);
    }
};

struct Result {
    std::vector<GeneId> genes;
    std::size_t tp = 0;
    std::size_t fp = 0;
    double score = 0.0;
};

// Method-specific options, given as --param key=value.
using Params = std::map<std::string, std::string>;

struct Options {
    std::string data_dir;
    Query query;
    Params params;
#ifdef SLING_EXCLUDE
    std::string exclude_genes;
#endif
};

#ifdef SLING_EXCLUDE
// Reads gene names (one per line; skips blanks, preserves repeats, empty path -> {}),
// exiting with file:line on any unknown name.
std::vector<GeneId> read_exclusions(const Dataset& data, const std::string& path);
#endif

// Parses: --data DIR --k K --hits H|H1-H2 [--fp-weight W] [--min-score S]
//         [--exclude-genes FILE (SLING_EXCLUDE only)] [--param KEY=VALUE]...
// Enforces plain-decimal counts, K >= 1, 1 <= H1 <= H2, finite W >= 0, finite S,
// and no duplicate flags/keys. Exits 2 on error, 0 on --help.
Options parse_options(int argc, char** argv);

// Prints "error: <message>" to stderr and exits with status 2.
[[noreturn]] void param_error(const std::string& message);

// Strict --param helpers (return fallback if absent; exit 2 on invalid/unknown).
void check_param_keys(const Params& params, std::initializer_list<std::string_view> allowed);
// Plain-decimal integer in [min, max].
std::uint64_t param_count(const Params& params, const std::string& key, std::uint64_t fallback,
                          std::uint64_t min, std::uint64_t max);
// Finite decimal real in [min, max] (-0 normalized to +0).
double param_real(const Params& params, const std::string& key, double fallback, double min,
                  double max);
// "0" (false) or "1" (true).
bool param_switch(const Params& params, const std::string& key, bool fallback);
// Exact match against `allowed`.
std::string param_choice(const Params& params, const std::string& key, std::string_view fallback,
                         std::initializer_list<std::string_view> allowed);

// Prints "load_s=X query_s=Y results=N [stats]" then "score tp fp gene..." sorted
// by descending score, descending tp, lexicographic gene ids (scores to 17 sig figs).
void print_output(double load_s, double query_s, std::vector<Result> results,
                  const std::string& stats = "");

// Formats "name=value": `*_s` timers to 1 ns (%.9f), others to 9 sig figs (%.9g).
std::string format_stat(const std::string& name, double value);

// Monotonic elapsed-time stopwatch (seconds).
class Timer {
public:
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

// Overwrites the root of a binary heap laid out as std::push_heap does under
// `comp`, then sifts it down: one pass instead of a pop and a push.
template <typename T, typename Compare>
void replace_heap_root(std::vector<T>& heap, T value, Compare comp) {
    const std::size_t n = heap.size();
    std::size_t hole = 0;
    for (std::size_t child = 1; child < n; child = 2 * hole + 1) {
        if (child + 1 < n && comp(heap[child], heap[child + 1])) ++child;
        if (!comp(value, heap[child])) break;
        heap[hole] = std::move(heap[child]);
        hole = child;
    }
    heap[hole] = std::move(value);
}

}  // namespace sling
