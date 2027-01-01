// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

#include "common.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string_view>
#include <unordered_map>

namespace sling {
namespace {

[[noreturn]] void fail(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

// Parses a count written as plain decimal digits: no sign, space, or other
// character is accepted, and values above `max` are rejected rather than
// wrapped or clamped.
bool parse_count(std::string_view text, std::uint64_t max, std::uint64_t& out) {
    if (text.empty()) return false;
    std::uint64_t value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') return false;
        const auto digit = static_cast<std::uint64_t>(c - '0');
        if (digit > max || value > (max - digit) / 10) return false;
        value = value * 10 + digit;
    }
    out = value;
    return true;
}

// Parses a finite decimal floating-point number, the whole string and nothing
// else. Rejects leading white space, leading '+', hexadecimal floats, overflow,
// and non-zero inputs that underflow to zero. strtod rounds correctly, so a
// value printed with 17 significant digits reads back as the same double.
bool parse_real(const std::string& text, double& out) {
    if (text.empty() || text[0] == '+' || std::isspace(static_cast<unsigned char>(text[0]))) {
        return false;
    }
    if (text.find_first_of("xX") != std::string::npos) return false;
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !std::isfinite(value)) return false;
    if (errno == ERANGE && value == 0.0) return false;
    out = value;
    return true;
}

std::string join_views(std::initializer_list<std::string_view> items) {
    std::string out;
    for (const std::string_view item : items) {
        if (!out.empty()) out += ", ";
        out.append(item.data(), item.size());
    }
    return out;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream in(path);
    if (!in) fail("cannot open " + path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    if (in.bad()) fail("cannot read " + path);
    return lines;
}

std::string location(const std::string& path, std::size_t line_index) {
    return path + ":" + std::to_string(line_index + 1);
}

std::vector<std::string> read_genes(const std::string& dir) {
    const std::string genes_path = dir + "/genes.txt";
    std::vector<std::string> genes = read_lines(genes_path);
    // Gene ids are stored as GeneId and per-sample counts as uint32_t, so the
    // number of genes must fit both.
    constexpr std::size_t max_genes = std::numeric_limits<GeneId>::max();
    static_assert(std::numeric_limits<GeneId>::max() <= std::numeric_limits<std::uint32_t>::max());
    if (genes.size() > max_genes) {
        fail(genes_path + ": " + std::to_string(genes.size()) + " genes; at most " +
             std::to_string(max_genes) + " are supported");
    }
    // An empty or repeated name means a malformed file; an extra blank line
    // would otherwise add a gene that no sample carries.
    std::unordered_map<std::string_view, std::size_t> first_line;
    for (std::size_t i = 0; i < genes.size(); ++i) {
        if (genes[i].empty()) fail(location(genes_path, i) + ": empty gene name");
        const auto [it, inserted] = first_line.emplace(genes[i], i);
        if (!inserted) {
            fail(location(genes_path, i) + ": gene name '" + genes[i] + "' repeats line " +
                 std::to_string(it->second + 1));
        }
    }
    return genes;
}

template <typename OnGene>
void parse_sample_line(const std::string& path, std::size_t row, std::string_view line,
                       std::size_t n_genes, OnGene&& on_gene) {
    std::size_t pos = 0;
    while (true) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos == line.size()) break;
        std::size_t end = pos;
        while (end < line.size() && line[end] != ' ' && line[end] != '\t') ++end;
        const std::string_view token = line.substr(pos, end - pos);
        pos = end;

        std::uint64_t id = 0;
        if (!parse_count(token, UINT64_MAX, id)) {
            fail(location(path, row) + ": '" + std::string(token) + "' is not a gene id");
        }
        if (id >= n_genes) {
            fail(location(path, row) + ": gene id " + std::string(token) +
                 " is out of range (the dataset has " + std::to_string(n_genes) + " genes)");
        }
        on_gene(static_cast<std::size_t>(id));
    }
}

BinaryMatrix read_matrix(const std::string& path, std::size_t n_genes,
                         std::vector<std::uint32_t>& row_len) {
    const std::vector<std::string> lines = read_lines(path);
    BinaryMatrix matrix(lines.size(), n_genes);
    row_len.assign(lines.size(), 0);
    for (std::size_t row = 0; row < lines.size(); ++row) {
        parse_sample_line(path, row, lines[row], n_genes, [&](std::size_t gene) {
            // Counted only when the bit was not already set, so a line that
            // repeats a gene still reports the number of mutations the matrix
            // holds. row_len cannot overflow: it is at most n_genes, which
            // read_genes bounds by the range of GeneId.
            if (!matrix.get(row, gene)) {
                matrix.set(row, gene);
                ++row_len[row];
            }
        });
    }
    return matrix;
}

RowMatrix read_rows(const std::string& path, std::size_t n_genes) {
    const std::vector<std::string> lines = read_lines(path);
    RowMatrix matrix(n_genes);
    matrix.reserve_rows(lines.size());
    std::vector<std::size_t> seen(n_genes, 0);
    for (std::size_t row = 0; row < lines.size(); ++row) {
        const std::size_t stamp = row + 1;
        parse_sample_line(path, row, lines[row], n_genes, [&](std::size_t gene) {
            if (seen[gene] != stamp) {
                seen[gene] = stamp;
                matrix.push_item(static_cast<GeneId>(gene));
            }
        });
        matrix.finish_row();
    }
    return matrix;
}

}  // namespace

Dataset load_dataset(const std::string& dir) {
    Dataset data;
    data.genes = read_genes(dir);
    data.tumour = read_matrix(dir + "/tumour.txt", data.genes.size(), data.tumour_row_len);
    data.normal = read_matrix(dir + "/normal.txt", data.genes.size(), data.normal_row_len);
    return data;
}

RowDataset load_row_dataset(const std::string& dir) {
    RowDataset data;
    data.genes = read_genes(dir);
    data.tumour = read_rows(dir + "/tumour.txt", data.genes.size());
    std::vector<std::uint32_t> normal_row_len;
    data.normal = read_matrix(dir + "/normal.txt", data.genes.size(), normal_row_len);
    return data;
}

DualRowDataset load_dual_row_dataset(const std::string& dir) {
    DualRowDataset data;
    data.genes = read_genes(dir);
    data.tumour = read_rows(dir + "/tumour.txt", data.genes.size());
    data.normal = read_rows(dir + "/normal.txt", data.genes.size());
    return data;
}

#ifdef SLING_EXCLUDE
std::vector<GeneId> read_exclusions(const Dataset& data, const std::string& path) {
    if (path.empty()) return {};
    const auto lines = read_lines(path);
    // Both files may use either LF or CRLF. Keep all other name characters.
    const auto name_of = [](std::string_view line) {
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        return line;
    };
    std::unordered_map<std::string_view, GeneId> ids;
    ids.reserve(data.genes.size());
    for (std::size_t i = 0; i < data.genes.size(); ++i) {
        const auto name = name_of(data.genes[i]);
        if (!ids.emplace(name, static_cast<GeneId>(i)).second) {
            fail("ambiguous gene name '" + std::string(name) + "' in genes.txt");
        }
    }
    std::vector<GeneId> excluded;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto name = name_of(lines[i]);
        if (name.empty()) continue;
        const auto it = ids.find(name);
        if (it == ids.end()) fail(location(path, i) + ": unknown gene '" + std::string(name) + "'");
        excluded.push_back(it->second);
    }
    return excluded;
}
#endif

Options parse_options(int argc, char** argv) {
    const std::string program = argc > 0 && argv[0] != nullptr ? argv[0] : "sling";
    const std::string usage_line =
        "usage: " + program +
        " --data DIR --k K --hits H|H1-H2 [--fp-weight W] [--min-score S] "
#ifdef SLING_EXCLUDE
        "[--exclude-genes FILE] "
#endif
        "[--param KEY=VALUE]...\n";
    const std::string help =
        usage_line +
        "\n"
        "Finds the K gene combinations with the highest score TP - W * FP, where TP and FP\n"
        "count the tumour and normal samples in which every gene of the combination is\n"
        "mutated.\n"
        "\n"
        "  --data DIR         dataset directory holding genes.txt, tumour.txt and normal.txt\n"
        "  --k K              number of combinations to return (K >= 1)\n"
        "  --hits H|H1-H2     combination size H, or every size from H1 to H2 inclusive\n"
        "                     (1 <= H1 <= H2), ranked together\n"
        "  --fp-weight W      weight W >= 0 of normal samples in the score (default 10)\n"
        "  --min-score S      return only combinations scoring above S (default: no limit)\n"
#ifdef SLING_EXCLUDE
        "  --exclude-genes FILE  omit listed genes from every combination (one genes.txt name per line)\n"
#endif
        "  --param KEY=VALUE  method-specific option; each KEY at most once\n";
    const auto usage_error = [&](const std::string& message) {
        std::fprintf(stderr, "error: %s\n%s", message.c_str(), usage_line.c_str());
        std::exit(2);
    };

    Options options;
    std::set<std::string> given;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::fputs(help.c_str(), stdout);
            std::exit(0);
        }
        if (flag != "--data" && flag != "--k" && flag != "--hits" && flag != "--fp-weight" &&
#ifdef SLING_EXCLUDE
            flag != "--exclude-genes" &&
#endif
            flag != "--min-score" && flag != "--param") {
            usage_error("unknown option " + flag);
        }
        if (i + 1 >= argc) usage_error("missing value for " + flag);
        const std::string value = argv[++i];
        if (flag != "--param" && !given.insert(flag).second) usage_error(flag + " given more than once");

        if (flag == "--data") {
            if (value.empty()) usage_error("--data must name a directory");
            options.data_dir = value;
#ifdef SLING_EXCLUDE
        } else if (flag == "--exclude-genes") {
            if (value.empty()) usage_error("--exclude-genes must name a file");
            options.exclude_genes = value;
#endif
        } else if (flag == "--k") {
            std::uint64_t k = 0;
            if (!parse_count(value, SIZE_MAX, k) || k == 0) {
                usage_error("--k must be a whole number >= 1, got '" + value + "'");
            }
            options.query.k = static_cast<std::size_t>(k);
        } else if (flag == "--hits") {
            const auto dash = value.find('-');
            const std::string first = value.substr(0, dash);
            const std::string second = dash == std::string::npos ? first : value.substr(dash + 1);
            std::uint64_t min_hits = 0;
            std::uint64_t max_hits = 0;
            if (!parse_count(first, UINT_MAX, min_hits) || !parse_count(second, UINT_MAX, max_hits) ||
                min_hits == 0 || max_hits < min_hits) {
                usage_error("--hits must be H or H1-H2 with 1 <= H1 <= H2, got '" + value + "'");
            }
            options.query.min_hits = static_cast<unsigned>(min_hits);
            options.query.max_hits = static_cast<unsigned>(max_hits);
        } else if (flag == "--fp-weight") {
            double w = 0.0;
            if (!parse_real(value, w) || w < 0.0) {
                usage_error("--fp-weight must be a finite number >= 0, got '" + value + "'");
            }
            // -0 is stored as +0, so every later test and score sees one zero.
            options.query.fp_weight = w == 0.0 ? 0.0 : w;
        } else if (flag == "--min-score") {
            double s = 0.0;
            if (!parse_real(value, s)) usage_error("--min-score must be a finite number, got '" + value + "'");
            options.query.min_score = s;
        } else {
            const auto eq = value.find('=');
            if (eq == std::string::npos || eq == 0) usage_error("--param expects KEY=VALUE, got '" + value + "'");
            const std::string key = value.substr(0, eq);
            if (!options.params.emplace(key, value.substr(eq + 1)).second) {
                usage_error("--param " + key + " given more than once");
            }
        }
    }

    for (const char* required : {"--data", "--k", "--hits"}) {
        if (given.count(required) == 0) usage_error(std::string("missing required option ") + required);
    }
    return options;
}

[[noreturn]] void param_error(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(2);
}

void check_param_keys(const Params& params, std::initializer_list<std::string_view> allowed) {
    for (const auto& [key, value] : params) {
        (void)value;
        bool found = false;
        for (const std::string_view name : allowed) {
            if (key == name) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (allowed.size() == 0) {
                param_error("unknown --param '" + key + "' (this executable takes no --param options)");
            }
            param_error("unknown --param '" + key + "' (accepted: " + join_views(allowed) + ")");
        }
    }
}

std::uint64_t param_count(const Params& params, const std::string& key, std::uint64_t fallback,
                          std::uint64_t min, std::uint64_t max) {
    const auto it = params.find(key);
    if (it == params.end()) return fallback;
    std::uint64_t value = 0;
    if (!parse_count(it->second, max, value) || value < min) {
        param_error("--param " + key + " must be a whole number in [" + std::to_string(min) + ", " +
                    std::to_string(max) + "], got '" + it->second + "'");
    }
    return value;
}

double param_real(const Params& params, const std::string& key, double fallback, double min,
                  double max) {
    const auto it = params.find(key);
    if (it == params.end()) return fallback;
    double value = 0.0;
    if (!parse_real(it->second, value) || value < min || value > max) {
        char range[128];
        std::snprintf(range, sizeof range, "[%.17g, %.17g]", min, max);
        param_error("--param " + key + " must be a finite number in " + range + ", got '" +
                    it->second + "'");
    }
    return value == 0.0 ? 0.0 : value;
}

bool param_switch(const Params& params, const std::string& key, bool fallback) {
    const auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (it->second == "0") return false;
    if (it->second == "1") return true;
    param_error("--param " + key + " must be 0 or 1, got '" + it->second + "'");
}

std::string param_choice(const Params& params, const std::string& key, std::string_view fallback,
                         std::initializer_list<std::string_view> allowed) {
    const auto it = params.find(key);
    if (it == params.end()) return std::string(fallback);
    for (const std::string_view option : allowed) {
        if (it->second == option) return it->second;
    }
    param_error("--param " + key + " must be one of {" + join_views(allowed) + "}, got '" +
                it->second + "'");
}

std::string format_stat(const std::string& name, double value) {
    const bool timer = name.size() > 2 && name.compare(name.size() - 2, 2, "_s") == 0;
    std::vector<char> buffer(32);
    while (true) {
        const int length = timer ? std::snprintf(buffer.data(), buffer.size(), "%.9f", value)
                                 : std::snprintf(buffer.data(), buffer.size(), "%.9g", value);
        if (length < 0) fail("cannot format statistic " + name);
        if (static_cast<std::size_t>(length) < buffer.size()) return name + "=" + buffer.data();
        buffer.resize(static_cast<std::size_t>(length) + 1);
    }
}

void print_output(double load_s, double query_s, std::vector<Result> results,
                  const std::string& stats) {
    std::sort(results.begin(), results.end(), [](const Result& a, const Result& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.tp != b.tp) return a.tp > b.tp;
        return a.genes < b.genes;
    });
    std::printf("%s %s results=%zu%s%s\n", format_stat("load_s", load_s).c_str(),
                format_stat("query_s", query_s).c_str(), results.size(), stats.empty() ? "" : " ",
                stats.c_str());
    for (const Result& r : results) {
        std::printf("%.17g %zu %zu", r.score, r.tp, r.fp);
        for (const GeneId g : r.genes) std::printf(" %u", g);
        std::printf("\n");
    }
}

}  // namespace sling
