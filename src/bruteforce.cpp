// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Exhaustive top-k: scores every combination of distinct genes whose size lies
// in the hit range, including combinations no sample carries (score 0), and
// keeps the k best. It prunes nothing, so it is usable only on small datasets;
// it is the reference the other methods are checked against.

#include <algorithm>
#include <cmath>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"

using namespace sling;

namespace {

// out = a & b; returns the number of set bits.
std::size_t intersect(const Word* a, const Word* b, Word* out, std::size_t words) {
    std::size_t count = 0;
    for (std::size_t w = 0; w < words; ++w) {
        out[w] = a[w] & b[w];
        count += static_cast<std::size_t>(__builtin_popcountll(out[w]));
    }
    return count;
}

class BruteForce {
public:
    BruteForce(const Dataset& data, const Query& query)
        : data_(data),
          query_(query),
          // A combination has at most as many genes as the dataset, so the
          // cover rows are sized by that rather than by max_hits, which may be
          // any value up to the largest unsigned.
          levels_(std::min<std::size_t>(query.max_hits, data.genes.size()) + 1),
          tumour_rows_(levels_ * data.tumour.words()),
          normal_rows_(levels_ * data.normal.words()) {
        // Row 0 covers every sample, before any gene is chosen.
        for (std::size_t s = 0; s < data.tumour.rows(); ++s) tumour_rows_[s / 64] |= Word{1} << (s % 64);
        for (std::size_t s = 0; s < data.normal.rows(); ++s) normal_rows_[s / 64] |= Word{1} << (s % 64);
    }

    std::vector<Result> run() {
        extend(0, 0);
        std::vector<Result> results;
        for (; !heap_.empty(); heap_.pop()) results.push_back(heap_.top());
        return results;
    }

    std::uint64_t evaluated() const { return evaluated_; }

private:
    // Tries each gene >= first as the next gene. Row d of tumour_rows_ and
    // normal_rows_ holds the samples covered by the first d chosen genes.
    void extend(std::size_t depth, GeneId first) {
        const std::size_t tw = data_.tumour.words();
        const std::size_t nw = data_.normal.words();
        Word* tumour = tumour_rows_.data() + depth * tw;
        Word* normal = normal_rows_.data() + depth * nw;
        for (GeneId g = first; g < data_.genes.size(); ++g) {
            const std::size_t tp = intersect(tumour, data_.tumour.column(g), tumour + tw, tw);
            const std::size_t fp = intersect(normal, data_.normal.column(g), normal + nw, nw);
            genes_.push_back(g);
            if (genes_.size() >= query_.min_hits) offer(tp, fp);
            if (genes_.size() < query_.max_hits) extend(depth + 1, g + 1);
            genes_.pop_back();
        }
    }

    void offer(std::size_t tp, std::size_t fp) {
        ++evaluated_;
        const double score = query_.score(tp, fp);
        if (std::isfinite(query_.min_score) && score <= query_.min_score) return;
        if (heap_.size() < query_.k) {
            heap_.push({genes_, tp, fp, score});
        } else if (score > heap_.top().score) {
            heap_.pop();
            heap_.push({genes_, tp, fp, score});
        }
    }

    // Keeps the lowest score of the current top k on top.
    struct WorstOnTop {
        bool operator()(const Result& a, const Result& b) const { return a.score > b.score; }
    };

    const Dataset& data_;
    const Query& query_;
    std::size_t levels_;
    std::vector<Word> tumour_rows_;
    std::vector<Word> normal_rows_;
    std::vector<GeneId> genes_;
    std::priority_queue<Result, std::vector<Result>, WorstOnTop> heap_;
    std::uint64_t evaluated_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    check_param_keys(options.params, {});

    const Timer load_timer;
    const Dataset data = load_dataset(options.data_dir);
    const double load_s = load_timer.seconds();

    const Timer query_timer;
    BruteForce search(data, options.query);
    std::vector<Result> results = search.run();
    const double query_s = query_timer.seconds();

    print_output(load_s, query_s, std::move(results), "combinations=" + std::to_string(search.evaluated()));
}
