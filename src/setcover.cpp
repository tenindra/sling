// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Greedy weighted set cover via repeated exact top-1 queries (normals unchanged).
// Each round picks the highest-scoring combination (TP - w * FP) over uncovered
// tumours and drops those tumours, stopping when all tumours are covered,
// max_rounds are chosen, or the top-1 covers 0 remaining tumours (a lower-scoring
// combination may still cover some; that terminal query is timed but not counted
// as a round).
//
// Modes: rebuild=0 (default) maintains one Miner in place; rebuild=1 rebuilds a
// fresh Miner from a residual tumour matrix each round.
// Timing: query_s covers everything after loading, split into build_s,
// maintenance_s, and search_s (sum of per-round prefix_s + search_s);
// setup_s = build_s + maintenance_s.
// Output: selection order with residual TP; capped=1 if max_rounds stopped with
// tumours remaining. --k is accepted by parse_options (>= 1) but fixed to 1.
//
// Options (--param key=value, plus Miner options prefix_genes and stats cover_words):
//   max_rounds=N  max chosen combinations (0..SIZE_MAX, default 50)
//   rebuild=0|1   0 = in-place maintenance (default), 1 = rebuild each round
//   trace=0|1     1 = print per-round progress to stderr (default 0)

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common.hpp"
#include "miner.hpp"

using namespace sling;

namespace {

struct Config {
    std::size_t max_rounds = 50;
    bool trace = false;
    bool rebuild = false;
    Params miner_params;
};

bool is_miner_special_key(std::string_view key) {
#ifndef SLING_COVER_WORDS
    if (key == "cover_words") return true;
#endif
    return Miner::is_ablation_switch(key);
}

Config parse_config(const Params& params) {
    Config cfg;
    for (const auto& [key, value] : params) {
        if (key != "max_rounds" && key != "trace" && key != "rebuild") {
            cfg.miner_params.emplace(key, value);
        }
    }
    // Let Miner report tailored diagnostics for compile-time ablation switches
    // (and cover_words outside the stats build) before generic unknown-key output.
    for (const auto& [key, value] : cfg.miner_params) {
        (void)value;
        if (is_miner_special_key(key)) Miner::validate_params(cfg.miner_params);
    }
#ifdef SLING_COVER_WORDS
    check_param_keys(params, {"max_rounds", "trace", "rebuild", "prefix_genes", "cover_words"});
#else
    check_param_keys(params, {"max_rounds", "trace", "rebuild", "prefix_genes"});
#endif
    cfg.max_rounds = static_cast<std::size_t>(
        param_count(params, "max_rounds", 50, 0, std::numeric_limits<std::size_t>::max()));
    cfg.trace = param_switch(params, "trace", false);
    cfg.rebuild = param_switch(params, "rebuild", false);
    Miner::validate_params(cfg.miner_params);
    return cfg;
}

// A copy of `data` keeping only the listed tumour samples.
Dataset with_tumour_rows(const Dataset& data, const std::vector<std::size_t>& rows) {
    Dataset out;
    out.genes = data.genes;
    out.normal = data.normal;
    out.tumour = BinaryMatrix(rows.size(), data.genes.size());
    std::vector<std::int64_t> position(data.tumour.rows(), -1);
    for (std::size_t i = 0; i < rows.size(); ++i) position[rows[i]] = static_cast<std::int64_t>(i);
    for (std::size_t gene = 0; gene < data.genes.size(); ++gene) {
        const Word* column = data.tumour.column(gene);
        for (std::size_t w = 0; w < data.tumour.words(); ++w) {
            for (Word word = column[w]; word != 0; word &= word - 1) {
                const std::size_t bit = w * 64 + static_cast<std::size_t>(__builtin_ctzll(word));
                const std::int64_t row = position[bit];
                if (row >= 0) out.tumour.set(static_cast<std::size_t>(row), gene);
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    Query query = options.query;
    query.k = 1;
    const Config cfg = parse_config(options.params);

    const Timer load_timer;
    const Dataset data = load_dataset(options.data_dir);
    const double load_s = load_timer.seconds();

    const Timer cover_timer;
    const std::size_t words_t = data.tumour.words();
    const std::size_t words_n = data.normal.words();
    std::vector<Word> alive_mask(words_t);
    fill_ones(alive_mask.data(), data.tumour.rows(), words_t);
    std::size_t alive_count = data.tumour.rows();
    std::vector<Word> normal_mask(words_n, 0);
    std::vector<std::size_t> removed;
    std::vector<std::size_t> alive;
#ifdef SLING_COVER_WORDS
    const bool collect_cover = cfg.miner_params.count("cover_words") != 0;
#endif

    std::vector<Result> chosen;
    double build_s = 0.0;
    double maintenance_s = 0.0;
    double search_s = 0.0;
    double index_bytes = 0.0;
    std::size_t tumours_covered = 0;
    double phases = 0.0;
    double certified = 0.0;
    double walk_s = 0.0;
    double sort_s = 0.0;
    // In a stats build with --param cover_words=1, Miner reports cover_*
    // per-depth counters; sum them across rounds for the whole cover.
    std::map<std::string, double> cover;

    std::unique_ptr<Miner> shared;
    if (!cfg.rebuild) {
        const Timer build_timer;
        shared = std::make_unique<Miner>(data, cfg.miner_params);
        build_s = build_timer.seconds();
        index_bytes = shared->index_bytes();
    }

    while (chosen.size() < cfg.max_rounds && alive_count > 0) {
        // `residual` must outlive `owned` (Miner borrows its bitsets).
        Dataset residual;
        std::unique_ptr<Miner> owned;
        // Both modes break ties identically (see Miner::tie_order_).
        if (cfg.rebuild) {
            if (chosen.empty()) {
                const Timer build_timer;
                owned = std::make_unique<Miner>(data, cfg.miner_params);
                build_s = build_timer.seconds();
                index_bytes = owned->index_bytes();
            } else {
                const Timer rebuild_timer;
                alive.clear();
                alive.reserve(alive_count);
                for (std::size_t w = 0; w < words_t; ++w) {
                    for (Word bits = alive_mask[w]; bits != 0; bits &= bits - 1) {
                        alive.push_back(w * 64 + static_cast<std::size_t>(__builtin_ctzll(bits)));
                    }
                }
                residual = with_tumour_rows(data, alive);
                owned = std::make_unique<Miner>(residual, cfg.miner_params);
                maintenance_s += rebuild_timer.seconds();
            }
        }
        Miner& miner = cfg.rebuild ? *owned : *shared;
        const std::vector<Result> best = miner.run(query);
        const Miner::RoundSummary rs = miner.round_summary();
        const double round_s = rs.prefix_s + rs.search_s;
        search_s += round_s;
        phases += rs.phases;
        certified += rs.certified;
        if (cfg.rebuild) {
            walk_s += rs.walk_s;
            sort_s += rs.sort_s;
        }
        std::string per_round;
#ifdef SLING_COVER_WORDS
        if (collect_cover) {
            for (const auto& [name, value] : miner.counters()) {
                if (name.rfind("cover_", 0) == 0) {
                    cover[name] += value;
                    if (cfg.trace && name.rfind("cover_d", 0) == 0) {
                        per_round += " " + format_stat(name, value);
                    }
                }
            }
        }
#endif
        if (cfg.trace) {
            // One line per query (including a terminal zero-hit query if any).
            std::fprintf(stderr,
                         "round=%zu alive=%zu score=%.17g phases=%.0f certified=%.0f widened=%.0f s=%.6f%s\n",
                         chosen.size() + 1, alive_count, best.empty() ? 0.0 : best[0].score,
                         rs.phases, rs.certified, rs.widened, round_s, per_round.c_str());
        }
        if (best.empty()) break;

        // Track coverage on full-cohort matrices (best[0].tp is residual TP; fp is full FP).
        const std::vector<GeneId>& combo = best[0].genes;
        const bool need_removed = !cfg.rebuild;
        if (need_removed) removed.clear();
        std::size_t round_hits = 0;
        for (std::size_t w = 0; w < words_t; ++w) {
            Word hit = alive_mask[w];
            for (const GeneId gene : combo) hit &= data.tumour.column(gene)[w];
            if (hit == 0) continue;
            alive_mask[w] &= ~hit;
            if (need_removed) {
                for (Word bits = hit; bits != 0; bits &= bits - 1) {
                    removed.push_back(w * 64 + static_cast<std::size_t>(__builtin_ctzll(bits)));
                }
            }
            round_hits += static_cast<std::size_t>(__builtin_popcountll(hit));
        }
        if (round_hits == 0) break;

        if (best[0].fp > 0) {
            for (std::size_t w = 0; w < words_n; ++w) {
                Word hit = ~Word{0};
                if (w + 1 == words_n && data.normal.rows() % 64 != 0) {
                    hit = (Word{1} << (data.normal.rows() % 64)) - 1;
                }
                for (const GeneId gene : combo) hit &= data.normal.column(gene)[w];
                normal_mask[w] |= hit;
            }
        }
        tumours_covered += round_hits;
        alive_count -= round_hits;

        chosen.push_back(best[0]);

        if (!cfg.rebuild && alive_count > 0 && chosen.size() < cfg.max_rounds) {
            const Timer update_timer;
            shared->remove_tumour_samples(removed);
            maintenance_s += update_timer.seconds();
        }
    }
    const double cover_s = cover_timer.seconds();
    if (!cfg.rebuild && shared) {
        const Miner::RoundSummary rs = shared->round_summary();
        walk_s = rs.walk_s;
        sort_s = rs.sort_s;
    }

    std::size_t normals = 0;
    for (const Word w : normal_mask) normals += static_cast<std::size_t>(__builtin_popcountll(w));
    const bool capped = chosen.size() >= cfg.max_rounds && alive_count > 0;
    const double setup_s = build_s + maintenance_s;
    const std::string stats =
        "rounds=" + std::to_string(chosen.size()) +
        " capped=" + std::to_string(capped ? 1 : 0) +
        " rebuild=" + std::to_string(cfg.rebuild ? 1 : 0) +
        " tumours_covered=" + std::to_string(tumours_covered) +
        " tumours_total=" + std::to_string(data.tumour.rows()) +
        " normals_covered=" + std::to_string(normals) +
        " normals_total=" + std::to_string(data.normal.rows()) +
        " " + format_stat("index_bytes", index_bytes) +
        " phases=" + std::to_string(static_cast<std::uint64_t>(phases)) +
        " certified=" + std::to_string(static_cast<std::uint64_t>(certified)) +
        " " + format_stat("walk_s", walk_s) +
        " " + format_stat("sort_s", sort_s) +
        " " + format_stat("build_s", build_s) +
        " " + format_stat("maintenance_s", maintenance_s) +
        " " + format_stat("setup_s", setup_s) +
        " " + format_stat("search_s", search_s);
    std::string cover_fields;
    for (const auto& [name, value] : cover) cover_fields += " " + format_stat(name, value);
    // The lines of print_output(), but in selection order.
    std::printf("%s %s results=%zu %s\n", format_stat("load_s", load_s).c_str(),
                format_stat("query_s", cover_s).c_str(), chosen.size(),
                (stats + cover_fields).c_str());
    for (const Result& r : chosen) {
        std::printf("%.17g %zu %zu", r.score, r.tp, r.fp);
        for (const GeneId gene : r.genes) std::printf(" %u", gene);
        std::printf("\n");
    }
}
