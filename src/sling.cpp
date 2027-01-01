// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Command-line driver for the exact top-k search, its ablations and the
// query-time gene exclusion variant. Options and the fields of the summary line
// are described in miner.hpp.
//
// The exclusion variant (sling_exclude) also takes --exclude-genes FILE and
// returns only combinations that hold none of the genes named there. FILE gives
// one name per line, matching genes.txt exactly, including case. Blank lines
// and repeated names have no effect, an unknown name stops the program with the
// file and line, and an empty file excludes nothing. Every sample stays in the
// query, gene ids in the output still refer to genes.txt, and the summary line
// counts the distinct genes excluded as `excluded_genes`.

#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "miner.hpp"

using namespace sling;

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    Miner::validate_params(options.params);

    const Timer load_timer;
    const Dataset data = load_dataset(options.data_dir);
#ifdef SLING_EXCLUDE
    const auto excluded = read_exclusions(data, options.exclude_genes);
#endif
    const double load_s = load_timer.seconds();

    const Timer query_timer;
    Miner miner(data, options.params);
#ifdef SLING_EXCLUDE
    std::vector<Result> results = miner.run(options.query, excluded);
#else
    std::vector<Result> results = miner.run(options.query);
#endif
    const double query_s = query_timer.seconds();

    std::string stats;
    for (const auto& [name, value] : miner.counters()) {
        stats += (stats.empty() ? "" : " ") + format_stat(name, value);
    }
    print_output(load_s, query_s, std::move(results), stats);
}
