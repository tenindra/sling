// Copyright (c) 2027 Tenindra Abeywickrama
// Copyright (c) 2026 Rick Willemsen (derived from ColGenFramework.java, PricingProblemRandom.java and GlobalParam.java of MHCDSCP, MIT)
// SPDX-License-Identifier: MIT

// GR-MIP case study: set-level MIP selection (at most beta combinations) over
// either sling's exact top-k pool (default) or GR-MIP's random pool (pool=random).
// The model follows the published code, MHCDSCP, variable for variable and row for row:
//     R.S.H. Willemsen, T. Abeywickrama and R. Anandakrishnan. Identifying
//     Multi-Hit Cancer Drivers Without Massive Parallelization: A CP, MIP, and
//     Column Generation Framework. CP 2026, 57:1-57:21.
//     max  sum_t x_t - alpha * sum_n y_n
//     s.t. x_t - sum_{c covering t} z_c <= 0     (one row per tumour)
//          sum_{c covering n} z_c - y_n <= 0     (one row per normal)
//          sum_c z_c <= beta
//          x in [0, 1], y >= 0, z binary
// Defaults: alpha = 1, beta = 10 (each normal charged once per covering selected
// combination); output lists combinations with z = 1.
//
// Random pool (matching MHCDSCP): top 100 genes by tumour support (ties by
// lower gene id); repeatedly draw uniform size in hit range and uniform distinct
// genes from the 100, keeping unique combinations with TP > 0 until k are drawn
// (published: 100,000) or 1,001 consecutive draws add nothing (in draw order).
//
// Differences from published GR-MIP:
//   - Default pool is exact top-k (best first) instead of random.
//   - Random pool uses std::mt19937_64 (seed 123) + rejection sampling instead of
//     Java Random/Collections.shuffle: same distribution and identical draws on every
//     platform, but not GR-MIP's own pool, which also depends on its unpublished
//     training split.
//   - Single-threaded HiGHS replaces multi-core CPLEX (same 30 s solve limit and
//     default MIP gaps), solving the negated minimization so improving-solution
//     callbacks report objectives (printed objectives are maximized).
//   - Selection reads z > 0.5 (MHCDSCP takes the ceil(sum z) largest z, which can
//     include a z = 0 column if solver tolerance nudges sum z past an integer).
//
// Timing & reporting: query_s = pool_s + build_s + incumbent_s (to last improving
// callback, the least chargeable time for the returned answer); run_s uses full
// solve_s (loading excluded from both). If no feasible solution is found
// (solution=0), output is empty and objectives are nan. Chosen combinations print
// score = TP - alpha * FP; `objective` is recounted from data, while `mip_objective`,
// `bound`, and `gap` come from HiGHS. A solve stopped before proving optimality can
// undercount what its selection covers, so `mip_objective` can be below `objective`,
// which never exceeds `bound`.
//
// Options (--param key=value, validated before loading):
//   pool=topk|random  pool source; --k bounds pool size (random refuses --min-score)
//   alpha=A           normal charge per covering combination (finite >= 0; default 1)
//   beta=N            max combinations chosen (>= 1; default 10)
//   time_limit=S      solve time limit in seconds (> 0 or inf; default 30; HiGHS
//                     may exceed it on large pools)
//   dump_pool=FILE    write pool (summary + 'score tp fp gene...') in pool order

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "Highs.h"
#include "common.hpp"
#include "miner.hpp"

using namespace sling;

namespace {

// Published GR-MIP defaults: normal penalty, selection budget, and solve limit (s).
constexpr double kAlpha = 1.0;
constexpr std::uint64_t kBeta = 10;
constexpr double kTimeLimit = 30.0;
// Published GR-MIP random-pool parameters: top-support gene pool width, RNG
// seed, and maximum consecutive non-adding draws before stopping.
constexpr std::size_t kRandomPoolGenes = 100;
constexpr std::uint64_t kRandomPoolSeed = 123;
constexpr std::size_t kRandomPoolPatience = 1000;

[[noreturn]] void die(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

HighsInt checked_highs_int(std::size_t value, const char* what) {
    constexpr std::size_t kMax = static_cast<std::size_t>(std::numeric_limits<HighsInt>::max());
    if (value > kMax) die(std::string(what) + " exceeds HiGHS index limit");
    return static_cast<HighsInt>(value);
}

std::string format_exact(const char* name, double value) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", value);
    return std::string(name) + "=" + buf;
}

struct Config {
    bool random_pool = false;
    double alpha = kAlpha;
    std::uint64_t beta = kBeta;
    double time_limit = kTimeLimit;
    std::string dump_path;
};

Config parse_config(const Params& params) {
    check_param_keys(params, {"pool", "alpha", "beta", "time_limit", "dump_pool"});
    Config cfg;
    cfg.random_pool = param_choice(params, "pool", "topk", {"topk", "random"}) == "random";
    const double max = std::numeric_limits<double>::max();
    cfg.alpha = param_real(params, "alpha", kAlpha, 0.0, max);
    // HiGHS stores the budget as a double (exact up to 2^53).
    cfg.beta = param_count(params, "beta", kBeta, 1, std::uint64_t{1} << 53);
    const auto limit = params.find("time_limit");
    if (limit != params.end() && limit->second == "inf") {
        cfg.time_limit = std::numeric_limits<double>::infinity();
    } else {
        cfg.time_limit = param_real(params, "time_limit", kTimeLimit, 0.0, max);
        if (cfg.time_limit == 0.0) {
            param_error("--param time_limit must be positive, or inf, got '" + limit->second + "'");
        }
    }
    const auto dump = params.find("dump_pool");
    if (dump != params.end()) {
        if (dump->second.empty()) param_error("--param dump_pool needs a file name");
        cfg.dump_path = dump->second;
    }
    return cfg;
}

void covered_rows(const BinaryMatrix& matrix, const std::vector<GeneId>& genes,
                  std::vector<std::size_t>& rows) {
    rows.clear();
    if (genes.empty()) return;
    for (std::size_t w = 0; w < matrix.words(); ++w) {
        Word word = ~Word{0};
        for (const GeneId gene : genes) word &= matrix.column(gene)[w];
        for (; word; word &= word - 1) rows.push_back(w * 64 + static_cast<std::size_t>(__builtin_ctzll(word)));
    }
}

std::size_t count_column(const BinaryMatrix& matrix, GeneId gene) {
    const Word* col = matrix.column(gene);
    std::size_t count = 0;
    for (std::size_t w = 0; w < matrix.words(); ++w) {
        count += static_cast<std::size_t>(__builtin_popcountll(col[w]));
    }
    return count;
}

std::size_t count_rows(const BinaryMatrix& matrix, const std::vector<GeneId>& genes) {
    if (genes.empty()) return 0;
    std::size_t count = 0;
    for (std::size_t w = 0; w < matrix.words(); ++w) {
        Word word = ~Word{0};
        for (const GeneId gene : genes) word &= matrix.column(gene)[w];
        count += static_cast<std::size_t>(__builtin_popcountll(word));
    }
    return count;
}

// Uniform integer in [0, bound), bound >= 1, via rejection sampling (cross-platform,
// unlike std::uniform_int_distribution whose algorithm is library-defined).
std::uint64_t below(std::mt19937_64& rng, std::uint64_t bound) {
    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t limit = max - max % bound;  // a multiple of bound
    std::uint64_t value = rng();
    while (value >= limit) value = rng();
    return value % bound;
}

std::vector<Result> random_pool(const Dataset& data, const Query& query) {
    std::vector<std::size_t> support(data.tumour.cols(), 0);
    for (std::size_t gene = 0; gene < support.size(); ++gene) {
        support[gene] = count_column(data.tumour, static_cast<GeneId>(gene));
    }
    std::vector<GeneId> top(support.size());
    for (std::size_t gene = 0; gene < top.size(); ++gene) top[gene] = static_cast<GeneId>(gene);
    std::stable_sort(top.begin(), top.end(), [&](GeneId a, GeneId b) { return support[a] > support[b]; });
    top.resize(std::min(top.size(), kRandomPoolGenes));

    std::mt19937_64 rng(kRandomPoolSeed);
    std::set<std::vector<GeneId>> drawn;
    std::vector<Result> pool;
    std::size_t idle = 0;
    while (pool.size() < query.k && idle <= kRandomPoolPatience) {
        // A size from the hit range, then that many distinct genes by a
        // partial Fisher-Yates shuffle; like GR-MIP, a size above the number
        // of genes takes them all.
        const std::size_t size =
            std::min<std::size_t>(query.min_hits + below(rng, query.max_hits - query.min_hits + 1), top.size());
        for (std::size_t i = 0; i < size; ++i) std::swap(top[i], top[i + below(rng, top.size() - i)]);
        std::vector<GeneId> genes(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(size));
        std::sort(genes.begin(), genes.end());
        bool added = false;
        if (size >= query.min_hits) {
            const std::size_t tp = count_rows(data.tumour, genes);
            if (tp > 0 && drawn.insert(genes).second) {
                const std::size_t fp = count_rows(data.normal, genes);
                pool.push_back(Result{genes, tp, fp, query.score(tp, fp)});
                added = true;
            }
        }
        idle = added ? 0 : idle + 1;
    }
    return pool;
}

// When the solver last improved its incumbent, in seconds from `start`, and to
// what.
struct Incumbent {
    std::chrono::steady_clock::time_point start;
    double at_s = 0.0;
    double objective = std::numeric_limits<double>::quiet_NaN();
    std::uint64_t improvements = 0;
};

std::string status_name(HighsModelStatus status) {
    if (status == HighsModelStatus::kOptimal) return "optimal";
    if (status == HighsModelStatus::kTimeLimit) return "time_limit";
    return "status_" + std::to_string(static_cast<int>(status));
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const Config cfg = parse_config(options.params);
    if (cfg.random_pool && std::isfinite(options.query.min_score)) {
        param_error("--min-score is not supported with --param pool=random");
    }

    const Timer load_timer;
    const Dataset data = load_dataset(options.data_dir);
    const double load_s = load_timer.seconds();

    // The pool. By default `sling`'s search with its default settings, best
    // first, ties broken as print_output breaks them, so the columns are in
    // the order `sling` prints them.
    const Timer pool_timer;
    std::vector<Result> pool;
    if (cfg.random_pool) {
        pool = random_pool(data, options.query);
    } else {
        pool = Miner(data, Params{}).run(options.query);
        std::sort(pool.begin(), pool.end(), [](const Result& a, const Result& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.tp != b.tp) return a.tp > b.tp;
            return a.genes < b.genes;
        });
    }
    const double pool_s = pool_timer.seconds();

    // Columns: x_t for each tumour sample, y_n for each normal sample, then z_c
    // for each combination in pool order. Rows: one per tumour sample, one per
    // normal sample, then the budget. The objective is GR-MIP's negated, to be
    // minimized.
    const Timer build_timer;
    const std::size_t n_tumour = data.tumour.rows();
    const std::size_t n_normal = data.normal.rows();
    const std::size_t n_pool = pool.size();
    constexpr std::size_t kMaxHighs = static_cast<std::size_t>(std::numeric_limits<HighsInt>::max());
    if (n_tumour > kMaxHighs || n_normal > kMaxHighs - n_tumour || n_tumour + n_normal >= kMaxHighs ||
        n_pool > kMaxHighs - (n_tumour + n_normal)) {
        die("MIP dimensions exceed HiGHS index limit");
    }
    const std::size_t n_col = n_tumour + n_normal + n_pool;
    const std::size_t n_row = n_tumour + n_normal + 1;
    const std::size_t budget_row = n_tumour + n_normal;

    HighsLp lp;
    lp.num_col_ = checked_highs_int(n_col, "column count");
    lp.num_row_ = checked_highs_int(n_row, "row count");
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.col_cost_.assign(n_col, 0.0);
    lp.col_lower_.assign(n_col, 0.0);
    lp.col_upper_.assign(n_col, 1.0);
    lp.integrality_.assign(n_col, HighsVarType::kContinuous);
    lp.row_lower_.assign(n_row, -kHighsInf);
    lp.row_upper_.assign(n_row, 0.0);
    lp.row_upper_[budget_row] = static_cast<double>(cfg.beta);

    HighsSparseMatrix& matrix = lp.a_matrix_;
    matrix.format_ = MatrixFormat::kColwise;
    matrix.num_col_ = lp.num_col_;
    matrix.num_row_ = lp.num_row_;
    matrix.start_.assign(1, 0);
    matrix.index_.clear();
    matrix.value_.clear();
    const auto entry = [&](std::size_t row, double value) {
        matrix.index_.push_back(static_cast<HighsInt>(row));
        matrix.value_.push_back(value);
    };
    const auto end_column = [&] {
        matrix.start_.push_back(checked_highs_int(matrix.index_.size(), "matrix nonzero count"));
    };

    for (std::size_t t = 0; t < n_tumour; ++t) {
        lp.col_cost_[t] = -1.0;
        entry(t, 1.0);
        end_column();
    }
    for (std::size_t n = 0; n < n_normal; ++n) {
        const std::size_t col = n_tumour + n;
        lp.col_cost_[col] = cfg.alpha;
        lp.col_upper_[col] = kHighsInf;
        entry(n_tumour + n, -1.0);
        end_column();
    }
    std::vector<std::size_t> rows;
    for (std::size_t c = 0; c < n_pool; ++c) {
        lp.integrality_[n_tumour + n_normal + c] = HighsVarType::kInteger;
        covered_rows(data.tumour, pool[c].genes, rows);
        if (rows.size() != pool[c].tp) die("the pool's TP disagrees with a recount");
        for (const std::size_t t : rows) entry(t, -1.0);
        covered_rows(data.normal, pool[c].genes, rows);
        if (rows.size() != pool[c].fp) die("the pool's FP disagrees with a recount");
        for (const std::size_t n : rows) entry(n_tumour + n, 1.0);
        entry(budget_row, 1.0);
        end_column();
    }

    Highs highs;
    const bool options_ok = highs.setOptionValue("output_flag", false) == HighsStatus::kOk &&
                            highs.setOptionValue("threads", HighsInt{1}) == HighsStatus::kOk &&
                            highs.setOptionValue("time_limit", cfg.time_limit) == HighsStatus::kOk;
    if (!options_ok) die("HiGHS refused an option");
    if (highs.passModel(std::move(lp)) != HighsStatus::kOk) die("HiGHS refused the model");
    Incumbent incumbent;
    const HighsCallbackFunctionType on_improvement = [](int type, const std::string&,
                                                        const HighsCallbackOutput* out,
                                                        HighsCallbackInput*, void* user) {
        if (type != kCallbackMipImprovingSolution) return;
        Incumbent& state = *static_cast<Incumbent*>(user);
        state.at_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - state.start).count();
        state.objective = out->objective_function_value;
        ++state.improvements;
    };
    highs.setCallback(on_improvement, &incumbent);
    highs.startCallback(kCallbackMipImprovingSolution);
    const double build_s = build_timer.seconds();

    incumbent.start = std::chrono::steady_clock::now();
    const HighsStatus run_status = highs.run();
    const double solve_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - incumbent.start).count();
    if (run_status == HighsStatus::kError) die("HiGHS failed: " + highs.modelStatusToString(highs.getModelStatus()));

    const HighsModelStatus status = highs.getModelStatus();
    const HighsInfo& info = highs.getInfo();
    const bool solved = info.primal_solution_status == kSolutionStatusFeasible;
    const std::vector<double>& value = highs.getSolution().col_value;
    if (solved && value.size() != n_col) die("HiGHS returned a solution with the wrong number of columns");

    // The answer, and its objective recounted from the data rather than taken
    // from the solver: tumour samples covered at least once, less alpha per
    // normal sample per covering combination.
    std::vector<Result> results;
    std::vector<char> tumour_covered(n_tumour, 0);
    double charged = 0.0;
    for (std::size_t c = 0; c < n_pool; ++c) {
        if (!solved || value[n_tumour + n_normal + c] <= 0.5) continue;
        Result result = pool[c];
        result.score = static_cast<double>(result.tp) - cfg.alpha * static_cast<double>(result.fp);
        covered_rows(data.tumour, result.genes, rows);
        for (const std::size_t t : rows) tumour_covered[t] = 1;
        charged += cfg.alpha * static_cast<double>(result.fp);
        results.push_back(std::move(result));
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double objective =
        solved ? static_cast<double>(std::count(tumour_covered.begin(), tumour_covered.end(), 1)) - charged : nan;
    const double mip_objective = solved ? -info.objective_function_value : nan;
    const double bound = -info.mip_dual_bound;
    const double incumbent_objective = incumbent.improvements > 0 ? -incumbent.objective : nan;
    // Matches HiGHS's default mip_feasibility_tolerance (1e-6). On a non-optimal
    // stopped solve, one-sided bounds on x and y allow mip_objective < objective
    // provided objective <= bound + tol; any other discrepancy is warned.
    constexpr double kObjectiveTolerance = 1e-6;
    const bool undercounted = status != HighsModelStatus::kOptimal && objective > mip_objective &&
                              objective <= bound + kObjectiveTolerance;
    if (solved && results.size() > cfg.beta) {
        std::fprintf(stderr, "warning: HiGHS returned %zu combinations, exceeding beta=%llu\n",
                     results.size(), static_cast<unsigned long long>(cfg.beta));
    }
    if (solved && !undercounted && std::abs(objective - mip_objective) > kObjectiveTolerance) {
        std::fprintf(stderr, "warning: HiGHS reports objective %.9g for a selection that recounts to %.9g\n",
                     mip_objective, objective);
    }
    if (solved && incumbent.improvements > 0 &&
        std::abs(incumbent_objective - mip_objective) > kObjectiveTolerance) {
        std::fprintf(stderr,
                     "warning: the last improving solution had objective %.9g but HiGHS returned %.9g, "
                     "so incumbent_s does not time the answer returned\n",
                     incumbent_objective, mip_objective);
    }

    // If no improving callback fired, charge the whole solve time.
    const double incumbent_s = incumbent.improvements > 0 ? incumbent.at_s : solve_s;
    const double answer_s = pool_s + build_s + incumbent_s;
    const double run_s = pool_s + build_s + solve_s;

    const std::string stats =
        format_stat("run_s", run_s) + " " + format_stat("pool_s", pool_s) + " " +
        format_stat("build_s", build_s) + " " + format_stat("solve_s", solve_s) + " " +
        format_stat("incumbent_s", incumbent_s) + " pool=" + std::to_string(n_pool) +
        (cfg.random_pool ? " pool_kind=random " : " pool_kind=topk ") +
        format_exact("pool_w", options.query.fp_weight) + " " + format_exact("alpha", cfg.alpha) +
        " beta=" + std::to_string(cfg.beta) + " " + format_exact("time_limit", cfg.time_limit) +
        " mip_status=" + status_name(status) + " " +
        format_exact("objective", objective) + " " +
        format_exact("mip_objective", mip_objective) + " " +
        format_exact("incumbent_objective", incumbent_objective) + " " +
        format_exact("bound", bound) + " " + format_exact("gap", info.mip_gap) +
        " nodes=" + std::to_string(info.mip_node_count) +
        " improvements=" + std::to_string(incumbent.improvements) +
        (solved ? " solution=1" : " solution=0") + " highs=" + highs.version();
    print_output(load_s, answer_s, results, stats);

    if (!cfg.dump_path.empty()) {
        std::FILE* out = std::fopen(cfg.dump_path.c_str(), "w");
        if (!out) die("cannot write " + cfg.dump_path);
        std::fprintf(out, "pool=%zu pool_w=%.17g\n", n_pool, options.query.fp_weight);
        for (const Result& r : pool) {
            std::fprintf(out, "%.17g %zu %zu", r.score, r.tp, r.fp);
            for (const GeneId gene : r.genes) std::fprintf(out, " %u", gene);
            std::fprintf(out, "\n");
        }
        if (std::fclose(out) != 0) die("cannot write " + cfg.dump_path);
    }
    return 0;
}
