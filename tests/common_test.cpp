// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Tests of the shared code in src/common.{hpp,cpp}, driven by
// tests/CMakeLists.txt:
//   common_test unit         in-process checks with hand-computed answers
//   common_test print        prints a fixed result list through print_output
//   common_test cli ARGS...  parses ARGS as a method executable would, loads
//                            the dataset, and prints both; an argument
//                            written {empty} is passed as an empty string
//   common_test param KIND [VALUE]
//                            exercises check_param_keys, param_count,
//                            param_real, param_switch, or param_choice

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "common.hpp"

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

void test_matrix() {
    // Rows on both sides of each 64-bit word boundary.
    BinaryMatrix m(130, 3);
    CHECK(m.rows() == 130 && m.cols() == 3 && m.words() == 3);
    const std::size_t rows[] = {0, 63, 64, 127, 128, 129};
    for (const std::size_t r : rows) m.set(r, 1);
    for (std::size_t r = 0; r < 130; ++r) {
        const bool expected = r == 0 || r == 63 || r == 64 || r == 127 || r == 128 || r == 129;
        CHECK(m.get(r, 1) == expected);
        CHECK(!m.get(r, 0) && !m.get(r, 2));
    }
    const Word* column = m.column(1);
    CHECK(column[0] == ((Word{1} << 63) | Word{1}));
    CHECK(column[1] == ((Word{1} << 63) | Word{1}));
    CHECK(column[2] == Word{3});  // rows 128 and 129; the bits past row 129 stay zero

    const BinaryMatrix empty(0, 4);
    CHECK(empty.words() == 0);
}

void test_score() {
    Query q;
    q.fp_weight = 10.0;
    CHECK(q.score(5, 2) == -15.0);
    CHECK(q.score(0, 0) == 0.0);
    q.fp_weight = 0.0;
    CHECK(q.score(5, 2) == 5.0);
    q.fp_weight = 0.5;
    CHECK(q.score(5, 3) == 3.5);

    // An inexact product: 368 - w * 254 rounded after the multiply and again
    // after the subtraction is 283.33333333333337; a fused multiply-add,
    // rounded once, would give 283.33333333333331. The weight is read through
    // a volatile so the compiler cannot evaluate the score at compile time.
    volatile double w = 0.3333333333333333;
    q.fp_weight = w;
    CHECK(q.score(368, 254) == 283.33333333333337);
    CHECK(q.score(368, 254) != 283.33333333333331);
}

// Streaming values through a bounded heap must keep the k largest, with the
// smallest of them at the root and a valid heap after every replacement.
void test_replace_heap_root() {
    const auto worse = [](int a, int b) { return a > b; };
    for (std::size_t k = 1; k <= 17; ++k) {
        std::vector<int> heap;
        std::vector<int> seen;
        std::uint32_t state = 1;
        for (int i = 0; i < 300; ++i) {
            state = state * 1103515245u + 12345u;
            const int value = static_cast<int>((state >> 16) % 40);  // few values, so many ties
            seen.push_back(value);
            if (heap.size() < k) {
                heap.push_back(value);
                std::push_heap(heap.begin(), heap.end(), worse);
            } else if (value > heap.front()) {
                replace_heap_root(heap, value, worse);
            }
            CHECK(std::is_heap(heap.begin(), heap.end(), worse));
            std::vector<int> best = seen;
            std::sort(best.begin(), best.end(), worse);
            best.resize(heap.size());
            std::vector<int> kept = heap;
            std::sort(kept.begin(), kept.end(), worse);
            CHECK(kept == best);
        }
    }
}

void test_format_stat() {
    CHECK(format_stat("nodes", 12.0) == "nodes=12");
    CHECK(format_stat("nodes", 1234567891.0) == "nodes=1.23456789e+09");
    CHECK(format_stat("search_s", 0.000000001) == "search_s=0.000000001");
    CHECK(format_stat("search_s", 1.5) == "search_s=1.500000000");
    // Longer than any fixed buffer a short timer would need.
    CHECK(format_stat("t_s", 1e40) == "t_s=10000000000000000303786028427003666890752.000000000");
    CHECK(format_stat("_s", 2.0) == "_s=2");  // "_s" alone is not a timer name
}

int run_unit() {
    test_matrix();
    test_score();
    test_replace_heap_root();
    test_format_stat();
    if (failures == 0) std::printf("all unit checks passed\n");
    return failures == 0 ? 0 : 1;
}

int run_print() {
    // Four results arriving out of order: one with the top score, then three
    // tied on score, of which two also tie on tp and differ in genes. The
    // lower-tp result has the smallest gene ids, so ordering by genes alone
    // would put it first among the ties.
    std::vector<Result> results(4);
    results[0] = {{0}, 6, 1, 5.0};
    results[1] = {{1, 3}, 7, 2, 5.0};
    results[2] = {{0, 1}, 7, 2, 5.0};
    results[3] = {{4}, 9, 0, 9.0};
    print_output(0.000000001, 1.5, results, format_stat("nodes", 12) + " " + format_stat("x_s", 0.25));
    return 0;
}

int run_cli(int argc, char** argv) {
    // CTest drops empty arguments under the CMake versions this project
    // supports, so tests write an empty argument as {empty}.
    std::vector<std::string> args(argv, argv + argc);
    std::vector<char*> arg_ptrs;
    for (std::string& arg : args) {
        if (arg == "{empty}") arg.clear();
        arg_ptrs.push_back(arg.data());
    }
    arg_ptrs.push_back(nullptr);
    const Options options = parse_options(argc, arg_ptrs.data());
    const Query& q = options.query;
    std::printf("k=%zu hits=%u-%u fp_weight=%.17g min_score=%.17g params=", q.k, q.min_hits, q.max_hits,
                q.fp_weight, q.min_score);
    for (const auto& [key, value] : options.params) std::printf("[%s=%s]", key.c_str(), value.c_str());
    std::printf("\n");

    const Dataset data = load_dataset(options.data_dir);
    const RowDataset row_data = load_row_dataset(options.data_dir);
    if (row_data.genes != data.genes || row_data.tumour.rows() != data.tumour.rows() ||
        row_data.tumour.cols() != data.tumour.cols() ||
        row_data.normal.rows() != data.normal.rows() ||
        row_data.normal.cols() != data.normal.cols()) {
        std::fprintf(stderr, "error: load_row_dataset shape mismatch\n");
        return 1;
    }
    std::size_t total_nnz = 0;
    for (std::size_t r = 0; r < data.tumour.rows(); ++r) {
        const RowMatrix::Row row = row_data.tumour.row(r);
        if (row.size() != data.tumour_row_len[r]) {
            std::fprintf(stderr, "error: load_row_dataset row %zu length mismatch\n", r);
            return 1;
        }
        total_nnz += row.size();
        std::vector<GeneId> got(row.begin(), row.end());
        std::sort(got.begin(), got.end());
        if (std::adjacent_find(got.begin(), got.end()) != got.end()) {
            std::fprintf(stderr, "error: load_row_dataset row %zu contains duplicate gene\n", r);
            return 1;
        }
        std::vector<GeneId> want;
        for (std::size_t g = 0; g < data.tumour.cols(); ++g) {
            if (data.tumour.get(r, g)) want.push_back(static_cast<GeneId>(g));
        }
        if (got != want) {
            std::fprintf(stderr, "error: load_row_dataset row %zu genes mismatch\n", r);
            return 1;
        }
    }
    if (row_data.tumour.nnz() != total_nnz) {
        std::fprintf(stderr, "error: load_row_dataset nnz mismatch\n");
        return 1;
    }
    for (std::size_t r = 0; r < data.normal.rows(); ++r) {
        for (std::size_t g = 0; g < data.normal.cols(); ++g) {
            if (row_data.normal.get(r, g) != data.normal.get(r, g)) {
                std::fprintf(stderr, "error: load_row_dataset normal mismatch\n");
                return 1;
            }
        }
    }
    const DualRowDataset dual_data = load_dual_row_dataset(options.data_dir);
    if (dual_data.genes != data.genes || dual_data.tumour.rows() != data.tumour.rows() ||
        dual_data.normal.rows() != data.normal.rows() ||
        dual_data.tumour.nnz() != row_data.tumour.nnz()) {
        std::fprintf(stderr, "error: load_dual_row_dataset shape mismatch\n");
        return 1;
    }
    for (std::size_t r = 0; r < data.normal.rows(); ++r) {
        const RowMatrix::Row row = dual_data.normal.row(r);
        if (row.size() != data.normal_row_len[r]) {
            std::fprintf(stderr, "error: load_dual_row_dataset normal row %zu length mismatch\n", r);
            return 1;
        }
        std::vector<GeneId> got(row.begin(), row.end());
        std::sort(got.begin(), got.end());
        std::vector<GeneId> want;
        for (std::size_t g = 0; g < data.normal.cols(); ++g) {
            if (data.normal.get(r, g)) want.push_back(static_cast<GeneId>(g));
        }
        if (got != want) {
            std::fprintf(stderr, "error: load_dual_row_dataset normal row %zu mismatch\n", r);
            return 1;
        }
    }
    std::printf("genes=%zu tumour=%zu normal=%zu\n", data.genes.size(), data.tumour.rows(), data.normal.rows());
    const auto print_side = [&](const char* side, const BinaryMatrix& m, const std::vector<std::uint32_t>& len) {
        for (std::size_t r = 0; r < m.rows(); ++r) {
            std::printf("%s%zu len=%u:", side, r, len[r]);
            for (std::size_t g = 0; g < m.cols(); ++g) {
                if (m.get(r, g)) std::printf(" %zu", g);
            }
            std::printf("\n");
        }
    };
    print_side("T", data.tumour, data.tumour_row_len);
    print_side("N", data.normal, data.normal_row_len);
    return 0;
}

int run_param(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string kind = argv[1];
    Params params;
    if (argc >= 3) {
        std::string value = argv[2];
        if (value == "{empty}") value.clear();
        params["x"] = value;
    }
    if (kind == "keys_none") {
        check_param_keys(params, {});
        std::printf("ok\n");
    } else if (kind == "keys_list") {
        if (argc >= 3) {
            params.clear();
            params[argv[2]] = "1";
        }
        check_param_keys(params, {"alpha", "beta"});
        std::printf("ok\n");
    } else if (kind == "count") {
        const auto v = param_count(params, "x", 5, 2, 10);
        std::printf("count=%llu\n", static_cast<unsigned long long>(v));
    } else if (kind == "count_u64") {
        const auto v = param_count(params, "x", 0, 0, UINT64_MAX);
        std::printf("count=%llu\n", static_cast<unsigned long long>(v));
    } else if (kind == "real") {
        const double v = param_real(params, "x", 0.5, -1.5, 2.5);
        std::printf("real=%.17g\n", v);
    } else if (kind == "real_nonneg") {
        const double v = param_real(params, "x", 1.0, 0.0, std::numeric_limits<double>::infinity());
        std::printf("real=%.17g\n", v);
    } else if (kind == "switch_false") {
        std::printf("switch=%d\n", param_switch(params, "x", false) ? 1 : 0);
    } else if (kind == "switch_true") {
        std::printf("switch=%d\n", param_switch(params, "x", true) ? 1 : 0);
    } else if (kind == "choice") {
        const std::string v = param_choice(params, "x", "score", {"score", "support", "unsupport"});
        std::printf("choice=%s\n", v.c_str());
    } else {
        return 2;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "unit") return run_unit();
    if (mode == "print") return run_print();
    if (mode == "cli") return run_cli(argc - 1, argv + 1);
    if (mode == "param") return run_param(argc - 1, argv + 1);
    std::fprintf(stderr, "usage: %s unit | print | cli ARGS... | param KIND [VALUE]\n",
                 argc > 0 ? argv[0] : "common_test");
    return 2;
}
