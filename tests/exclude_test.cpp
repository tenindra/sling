// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Run every exclusion set on the same index. Exhaustive subsets of the
// original columns give the reference, including zero and negative scores.

#include <algorithm>
#include <cstdio>
#include <functional>
#include <set>
#include <vector>

#include "miner.hpp"

using namespace sling;

namespace {

constexpr unsigned kGenes = 6;
constexpr unsigned kSets = 1u << kGenes;

std::vector<GeneId> members(unsigned mask) {
    std::vector<GeneId> genes;
    for (GeneId g = 0; g < kGenes; ++g) {
        if (mask & (1u << g)) genes.push_back(g);
    }
    return genes;
}

std::size_t support(const BinaryMatrix& matrix, const std::vector<GeneId>& genes) {
    std::size_t count = 0;
    for (std::size_t r = 0; r < matrix.rows(); ++r) {
        if (std::all_of(genes.begin(), genes.end(), [&](GeneId g) { return matrix.get(r, g); })) {
            ++count;
        }
    }
    return count;
}

bool check(const Dataset& data, const Query& query, const Params& params) {
    Miner miner(data, params);
    // Return to an unrestricted query after excluding every gene.
    for (unsigned i = 0; i <= kSets; ++i) {
        const unsigned mask = i % kSets;
        std::vector<double> expected;
        for (unsigned subset = 1; subset < kSets; ++subset) {
            if (subset & mask) continue;
            const auto genes = members(subset);
            if (genes.size() < query.min_hits || genes.size() > query.max_hits) continue;
            const double score = query.score(support(data.tumour, genes), support(data.normal, genes));
            if (score > query.min_score) expected.push_back(score);
        }
        std::sort(expected.begin(), expected.end(), std::greater<double>());
        if (expected.size() > query.k) expected.resize(query.k);

        auto excluded = members(mask);
        if (!excluded.empty()) excluded.push_back(excluded.front());
        std::vector<double> scores;
        std::set<std::vector<GeneId>> seen;
        for (const Result& result : miner.run(query, excluded)) {
            const auto& genes = result.genes;
            if (genes.size() < query.min_hits || genes.size() > query.max_hits ||
                !seen.insert(genes).second || !std::is_sorted(genes.begin(), genes.end()) ||
                std::adjacent_find(genes.begin(), genes.end()) != genes.end()) return false;
            for (GeneId g : genes) {
                if (g >= kGenes || (mask & (1u << g))) return false;
            }
            if (result.tp != support(data.tumour, genes) || result.fp != support(data.normal, genes) ||
                result.score != query.score(result.tp, result.fp)) return false;
            scores.push_back(result.score);
        }
        std::sort(scores.begin(), scores.end(), std::greater<double>());
        if (scores != expected) return false;
    }
    return true;
}

}  // namespace

int main() {
    Dataset data;
    data.genes = {"A", "B", "C", "D", "E", "F"};
    // A is the most frequent gene, C and F have zero normal support,
    // and F never occurs. Excluding C and F moves the minimum FP to one.
    data.tumour = BinaryMatrix(5, kGenes);
    data.normal = BinaryMatrix(3, kGenes);
    for (std::size_t r = 0; r < 5; ++r) {
        data.tumour.set(r, 0);
        if (r < 4) data.tumour.set(r, 1);
        if (r < 3) data.tumour.set(r, 2);
        if (r >= 2) data.tumour.set(r, 3);
        if (r == 3) data.tumour.set(r, 4);
    }
    data.normal.set(0, 0);
    data.normal.set(1, 0);
    data.normal.set(0, 1);
    data.normal.set(2, 3);
    data.normal.set(2, 4);

    for (const Params& params : {Params{}, Params{{"prefix_genes", "0"}}, Params{{"prefix_genes", "2"}}}) {
        for (const Query& query : {Query{1, 2, 2, 1.0}, Query{10, 1, 4, 0.5}, Query{100, 1, 6, 10.0},
                                   Query{10, 3, 4, 0.0}, Query{10, 1, 3, 3.0, 0.0}}) {
            if (!check(data, query, params)) {
                std::fprintf(stderr, "exclusion mismatch for k=%zu hits=%u-%u w=%g prefix=%s\n",
                             query.k, query.min_hits, query.max_hits, query.fp_weight,
                             params.empty() ? "derived" : params.at("prefix_genes").c_str());
                return 1;
            }
        }
    }
    return 0;
}
