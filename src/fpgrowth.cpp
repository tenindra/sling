// Copyright (c) 2027 Tenindra Abeywickrama
// Copyright (c) 2004-2022 Christian Borgelt (derived from fpgrowth.c v6.21 and fim16.c, MIT)
// SPDX-License-Identifier: MIT

// FP-growth baseline for w = 0: item enumeration over a frequent-pattern tree
// with conditional projections per item. It shares data loading, timing and
// output with the other methods, so that only the search differs.
//
// Algorithm:
//   J. Han, J. Pei, and Y. Yin. Mining Frequent Patterns without Candidate
//   Generation. SIGMOD 2000, 1-12.
// Implementation form:
//   C. Borgelt. An Implementation of the FP-growth Algorithm. OSDM 2005, 1-5.
// 16-items machine:
//   T. Uno, M. Kiyomi, and H. Arimura. LCM ver.3. OSDM 2005.
//
// Derived from Christian Borgelt's FP-growth v6.21 (2022-11-22, MIT license).
//
// Options (--param KEY=VALUE):
//   - perfect=0|1 (default 1): perfect-extension pruning;
//   - reorder=0|1 (default 1): reorder conditional projections by descending
//     conditional support;
//   - fim16=0|1 (default 1): use the 16-items bit-table machine on projections
//     of at most 16 items;
//   - item_order=sizesum|support|input (default sizesum): initial item order
//     (descending transaction-size sum, descending support, or input order);
//   - tfp=0|1 (default 1): range-aware initial floor raising.
//
// The shared support floor starts at 1 (raised before mining when tfp=1) and is
// updated dynamically to the k-th largest support found so far; the recursion,
// projections, the reporter, and the 16-items machine all read that single floor.
//
// Scope differences from upstream FP-growth:
//   - finds the k best itemsets and raises its support floor as it goes, instead
//     of taking a minimum support;
//   - reads this repository's cohort format as per-sample tumour gene lists
//     with loading timed outside the query window;
//   - always materializes perfect-extension hypercubes (needed for top-k
//     reporting);
//   - implements only the default children/sibling tree variant and frequent
//     itemset target (omitting closed/maximal/generator modes and rules).
//
// Supports --fp-weight 0 only, without --min-score, and returns only
// combinations that some tumour sample carries. Normal-sample false positives
// are counted only for the returned top-k results after timing, to satisfy the
// shared output format.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "itemset_report.hpp"

using namespace sling;

namespace {

using sling::itemsets::Found;
using sling::itemsets::Item;
using sling::itemsets::Reporter;
using sling::itemsets::Supp;

constexpr Item kEnd = -1;

struct Config {
    bool tfp = true;
    bool perfect = true;
    bool reorder = true;
    bool use_fim16 = true;
    std::string item_order = "sizesum";
};

Config parse_config(const Query& query, const Params& params) {
    if (query.fp_weight != 0.0) {
        param_error("fpgrowth supports --fp-weight 0 only (score must be antimonotone)");
    }
    if (std::isfinite(query.min_score)) {
        param_error("fpgrowth does not support --min-score");
    }
    check_param_keys(params, {"item_order", "perfect", "reorder", "fim16", "tfp"});
    Config cfg;
    cfg.tfp = param_switch(params, "tfp", true);
    cfg.perfect = param_switch(params, "perfect", true);
    cfg.reorder = param_switch(params, "reorder", true);
    cfg.use_fim16 = param_switch(params, "fim16", true);
    cfg.item_order =
        param_choice(params, "item_order", "sizesum", {"sizesum", "support", "input"});
    return cfg;
}

struct Node {
    Item id;
    Supp supp;
    Node* children;
    Node* sibling;
    Node* parent;
    Node* succ;  // next node carrying the same item
};

struct Head {
    Item item;  // recoded index in the initial tree
    Supp supp;
    Node* list;
};

struct Tree {
    Item cnt = 0;
    Node root{kEnd, 0, nullptr, nullptr, nullptr, nullptr};
    std::vector<Head> heads;
    explicit Tree(std::size_t capacity) : heads(capacity) {}
};

// Block bump arena with mark/release so each conditional tree is reclaimed on return.
class Arena {
public:
    struct Mark {
        std::size_t block;
        std::size_t used;
    };

    Node* alloc() {
        if (block_ == blocks_.size() || used_ == kBlock) {
            if (block_ < blocks_.size() && used_ == kBlock) ++block_;
            if (block_ == blocks_.size()) blocks_.emplace_back(std::make_unique<Node[]>(kBlock));
            used_ = 0;
        }
        ++allocated_;
        return blocks_[block_].get() + used_++;
    }

    Mark mark() const { return {block_, used_}; }
    void release(Mark m) {
        block_ = m.block;
        used_ = m.used;
    }
    std::size_t allocated() const { return allocated_; }
    std::size_t bytes() const { return blocks_.size() * kBlock * sizeof(Node); }

private:
    static constexpr std::size_t kBlock = 65535;
    std::vector<std::unique_ptr<Node[]>> blocks_;
    std::size_t block_ = 0;
    std::size_t used_ = 0;
    std::size_t allocated_ = 0;
};

// The position of the highest set bit of every 16-bit value (0 for the value 0).
const std::array<std::uint8_t, std::size_t{1} << 16>& hibit_table() {
    static const auto table = []() {
        std::array<std::uint8_t, std::size_t{1} << 16> t{};
        std::size_t i = 0;
        for (unsigned k = 0; k < 16; ++k) {
            const std::size_t limit = std::size_t{1} << (k + 1);
            while (i < limit) t[i++] = static_cast<std::uint8_t>(k);
        }
        return t;
    }();
    return table;
}

// Forward-direction 16-items machine: encodes projected transactions as 16-bit
// masks bucketed by highest set bit and projects buckets downward in place.
class Fim16 {
public:
    using Bitta = std::uint16_t;

    Fim16(Reporter& rep, Supp* floor) : rep_(rep), floor_(floor), hibit_(hibit_table()) {
        wgts_.assign(std::size_t{1} << 16, 0);
        for (int i = 0; i < 16; ++i) {
            btas_[i].assign(i > 1 ? std::size_t{1} << i : 2, 0);
            ends_[i] = 0;
            map_[i] = i;
        }
    }

    void setmap(int i, Item id) { map_[i] = id; }

    void add(Bitta tract, Supp wgt) {
        ttw_ += wgt;
        if (tract == 0) return;
        tor_ = static_cast<Bitta>(tor_ | tract);
        if ((wgts_[tract] += wgt) <= wgt) {
            const std::uint8_t hi = hibit_[tract];
            btas_[hi][ends_[hi]++] = tract;
        }
    }

    void mine() {
        ++mines_;
        if (ttw_ == 0) return;
        const Supp s = rep_.supp();  // threshold for perfect extensions
        Bitta m = tor_;
        if (wgts_[m] >= s) {
            // Single combined transaction: every present item is a perfect extension.
            wgts_[m] = 0;
            for (int i = 0; (1u << i) <= m; ++i) {
                if ((m & (1u << i)) != 0) rep_.addpex(map_[i]);
            }
            ends_[hibit_[m]] = 0;
            ttw_ = 0;
            tor_ = 0;
            return;
        }
        const int n = static_cast<int>(hibit_[m]) + 1;
        count(n);
        m = filter(n, s);
        rec_pos(n, m);
        ttw_ = 0;
        tor_ = 0;
    }

    std::size_t mines() const { return mines_; }

private:
    static constexpr Bitta kProjMasks[16] = {0x0000, 0x0001, 0x0003, 0x0007, 0x000f, 0x001f,
                                             0x003f, 0x007f, 0x00ff, 0x01ff, 0x03ff, 0x07ff,
                                             0x0fff, 0x1fff, 0x3fff, 0x7fff};

    void project(int item, Bitta mask) {
        mask = static_cast<Bitta>(mask & kProjMasks[item]);
        supps_[item] = 0;
        const std::size_t e = ends_[item];
        ends_[item] = 0;
        const Bitta* t = btas_[item].data();
        for (std::size_t j = 0; j < e; ++j) {
            Supp& w = wgts_[t[j]];
            const Bitta p = static_cast<Bitta>(t[j] & mask);
            if (p != 0) {
                if ((wgts_[p] += w) <= w) {
                    const std::uint8_t hi = hibit_[p];
                    btas_[hi][ends_[hi]++] = p;
                }
            }
            w = 0;
        }
    }

    void count(int n) {
        while (--n > 1) {
            const std::size_t e = ends_[n];
            const Bitta* t = btas_[n].data();
            Supp s = 0;
            for (std::size_t j = 0; j < e; ++j) {
                const Supp w = wgts_[t[j]];
                s += w;
                const Bitta p = static_cast<Bitta>(t[j] & kProjMasks[n]);
                if (p == 0) continue;
                if ((wgts_[p] += w) <= w) {
                    const std::uint8_t hi = hibit_[p];
                    btas_[hi][ends_[hi]++] = p;
                }
            }
            supps_[n] = s;
        }
        supps_[1] = wgts_[2] + wgts_[3];
        supps_[0] = wgts_[1] + wgts_[3];
    }

    void clear(int item) {
        supps_[item] = 0;
        const std::size_t e = ends_[item];
        ends_[item] = 0;
        for (std::size_t j = 0; j < e; ++j) wgts_[btas_[item][j]] = 0;
    }

    Bitta filter(int n, Supp pex) {
        Bitta mask = 0;
        while (n-- > 0) {
            if (supps_[n] < *floor_) {
                clear(n);
            } else if (supps_[n] >= pex) {
                clear(n);
                rep_.addpex(map_[n]);
            } else {
                mask = static_cast<Bitta>(mask | (1u << n));
            }
        }
        return mask;
    }

    void report_item(int i, Supp s) {
        rep_.add(map_[i], s);
        rep_.report();
        rep_.remove();
    }

    void rec_pos(int n, Bitta mask) {
        const Supp floor = *floor_;
        if ((mask & 1u) != 0 && supps_[0] >= floor) report_item(0, supps_[0]);
        if ((mask & 2u) != 0 && supps_[1] >= floor) {
            rep_.add(map_[1], supps_[1]);
            if ((mask & 1u) != 0 && wgts_[3] >= floor) {
                if (wgts_[3] >= supps_[1]) {
                    rep_.addpex(map_[0]);
                } else {
                    report_item(0, wgts_[3]);
                }
            }
            rep_.report();
            rep_.remove();
        }
        if (n <= 2) {
            std::fill(wgts_.begin() + 1, wgts_.begin() + 4, 0);
            std::fill(supps_, supps_ + 2, 0);
            ends_[0] = ends_[1] = 0;
            return;
        }
        if ((mask & 4u) != 0 && supps_[2] >= floor) {
            rep_.add(map_[2], supps_[2]);
            Bitta m = 0;
            wgts_[3] = wgts_[7];
            wgts_[2] = wgts_[6];
            wgts_[1] = wgts_[5];
            Supp s = wgts_[3] + wgts_[1];
            supps_[0] = s;
            if (s >= supps_[2]) {
                rep_.addpex(map_[0]);
            } else if (s >= floor) {
                m = static_cast<Bitta>(m | (mask & 1u));
            }
            s = wgts_[3] + wgts_[2];
            supps_[1] = s;
            if (s >= supps_[2]) {
                rep_.addpex(map_[1]);
            } else if (s >= floor) {
                m = static_cast<Bitta>(m | (mask & 2u));
            }
            rec_pos(2, m);
            rep_.report();
            rep_.remove();
        }
        if (n <= 3) {
            std::fill(wgts_.begin() + 1, wgts_.begin() + 8, 0);
            std::fill(supps_, supps_ + 3, 0);
            ends_[0] = ends_[1] = ends_[2] = 0;
            return;
        }
        if ((mask & 8u) != 0 && supps_[3] >= floor) {
            rep_.add(map_[3], supps_[3]);
            Bitta m = 0;
            wgts_[4] = wgts_[12];
            wgts_[3] = wgts_[11] + (wgts_[7] = wgts_[15]);
            wgts_[2] = wgts_[10] + (wgts_[6] = wgts_[14]);
            wgts_[1] = wgts_[9] + (wgts_[5] = wgts_[13]);
            Supp s = wgts_[3] + wgts_[1];
            supps_[0] = s;
            if (s >= supps_[3]) {
                rep_.addpex(map_[0]);
            } else if (s >= floor) {
                m = static_cast<Bitta>(m | (mask & 1u));
            }
            s = wgts_[3] + wgts_[2];
            supps_[1] = s;
            if (s >= supps_[3]) {
                rep_.addpex(map_[1]);
            } else if (s >= floor) {
                m = static_cast<Bitta>(m | (mask & 2u));
            }
            s = wgts_[7] + wgts_[6] + wgts_[5] + wgts_[4];
            supps_[2] = s;
            if (s >= supps_[3]) {
                rep_.addpex(map_[2]);
            } else if (s >= floor) {
                m = static_cast<Bitta>(m | (mask & 4u));
            }
            rec_pos(3, m);
            rep_.report();
            rep_.remove();
        }
        std::fill(wgts_.begin() + 1, wgts_.begin() + 16, 0);
        std::fill(supps_, supps_ + 4, 0);
        ends_[0] = ends_[1] = ends_[2] = ends_[3] = 0;
        for (int i = 4; i < n; ++i) {
            const Supp s = supps_[i];
            if (s < *floor_) {
                // An item whose support dropped below a newly raised floor may
                // still hold transactions in its bucket; clear them first.
                clear(i);
                continue;
            }
            rep_.add(map_[i], s);
            if (ends_[i] <= 1) {
                ends_[i] = 0;
                const Bitta m = btas_[i][0];
                wgts_[m] = 0;
                for (int r = 0; (1u << r) <= m; ++r) {
                    if ((m & (1u << r)) != 0) rep_.addpex(map_[r]);
                }
            } else {
                project(i, mask);
                count(i);
                const Bitta m = filter(i, s);
                rec_pos(i, m);
            }
            rep_.report();
            rep_.remove();
        }
    }

    Reporter& rep_;
    Supp* floor_;
    const std::array<std::uint8_t, std::size_t{1} << 16>& hibit_;
    std::vector<Supp> wgts_;
    std::vector<Bitta> btas_[16];
    std::size_t ends_[16]{};
    Supp supps_[16]{};
    Item map_[16]{};
    Supp ttw_ = 0;
    Bitta tor_ = 0;
    std::size_t mines_ = 0;
};

class FpGrowth {
public:
    FpGrowth(const RowDataset& data, const Query& query, Config cfg)
        : data_(data), query_(query), cfg_(std::move(cfg)) {
        if (data_.tumour.rows() > std::numeric_limits<Supp>::max()) {
            std::fprintf(stderr, "error: tumour sample count exceeds 32-bit support limit\n");
            std::exit(1);
        }
        if (data_.genes.size() > static_cast<std::size_t>(std::numeric_limits<Item>::max())) {
            std::fprintf(stderr, "error: gene count exceeds 32-bit item index limit\n");
            std::exit(1);
        }
        zmin_ = query.min_hits;
        zmax_ = query.max_hits;
        floor_final_ = floor_;

        const Timer prep_timer;
        prepare();
        zmax_ = static_cast<unsigned>(std::min<std::size_t>(query_.max_hits, n_items_));
        prep_s_ = prep_timer.seconds();
    }

    std::vector<Result> run() {
        const Timer search_timer;
        Reporter rep(static_cast<Item>(n_items_), zmin_, zmax_, &floor_, query_.k);
        rep_ = &rep;
        std::unique_ptr<Fim16> fim;
        if (cfg_.use_fim16) fim = std::make_unique<Fim16>(rep, &floor_);
        fim_ = fim.get();
        mine();
        rep_ = nullptr;
        fim_ = nullptr;
        search_s_ = search_timer.seconds();
        fim16_mines_ = fim ? fim->mines() : 0;
        reported_ = rep.reported();
        floor_final_ = floor_;

        const Timer report_timer;
        std::vector<Result> results = take_top_k(rep.found());
        report_s_ = report_timer.seconds();
        return results;
    }

    std::string stats() const {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "nodes=%zu projections=%zu fim16_mines=%zu reported=%zu items=%zu "
                      "transactions=%zu floor=%u tfp=%d tfp_floor=%u tfp_carriers=%zu "
                      "prep_s=%.9f search_s=%.9f report_s=%.9f arena_bytes=%.0f",
                      arena_.allocated(), projections_, fim16_mines_, reported_, n_items_,
                      transactions_.size(), floor_final_, cfg_.tfp ? 1 : 0,
                      static_cast<unsigned>(tfp_floor_), tfp_carriers_, prep_s_, search_s_,
                      report_s_, static_cast<double>(arena_.bytes()));
        return buf;
    }

private:
    // Filters and recodes items, drops transactions shorter than zmin_, sorts
    // lexicographically, and merges duplicate transactions into weights.
    void prepare() {
        const std::size_t n_genes = data_.genes.size();
        const std::size_t n_rows = data_.tumour.rows();
        std::vector<Supp> freq(n_genes, 0);
        std::vector<std::uint64_t> xfq(n_genes, 0);  // sum of carrying transaction lengths
        for (std::size_t t = 0; t < n_rows; ++t) {
            const RowMatrix::Row row = data_.tumour.row(t);
            const std::uint64_t len = row.size();
            for (const GeneId g : row) {
                ++freq[g];
                xfq[g] += len;
            }
        }

        std::vector<GeneId> kept;
        for (std::size_t g = 0; g < n_genes; ++g) {
            if (freq[g] >= floor_) kept.push_back(static_cast<GeneId>(g));
        }
        if (cfg_.item_order == "sizesum") {
            std::stable_sort(kept.begin(), kept.end(),
                             [&](GeneId a, GeneId b) { return xfq[a] > xfq[b]; });
        } else if (cfg_.item_order == "support") {
            std::stable_sort(kept.begin(), kept.end(),
                             [&](GeneId a, GeneId b) { return freq[a] > freq[b]; });
        }

        genes_ = std::move(kept);
        n_items_ = genes_.size();
        item_freq_.assign(n_items_, 0);
        std::vector<Item> code(n_genes, kEnd);
        for (std::size_t i = 0; i < n_items_; ++i) {
            code[genes_[i]] = static_cast<Item>(i);
            item_freq_[i] = freq[genes_[i]];
        }

        for (std::size_t t = 0; t < n_rows; ++t) {
            const RowMatrix::Row row = data_.tumour.row(t);
            std::vector<Item> items;
            for (const GeneId g : row) {
                if (code[g] >= 0) items.push_back(code[g]);
            }
            if (items.size() < zmin_) continue;
            std::sort(items.begin(), items.end());
            transactions_.push_back({std::move(items), 1});
        }

        std::sort(transactions_.begin(), transactions_.end(),
                  [](const Transaction& a, const Transaction& b) { return a.items < b.items; });
        std::vector<Transaction> reduced;
        for (Transaction& t : transactions_) {
            if (!reduced.empty() && reduced.back().items == t.items) {
                reduced.back().wgt += t.wgt;
            } else {
                reduced.push_back(std::move(t));
            }
        }
        transactions_.swap(reduced);

        // Recompute frequencies after length filtering so genes appearing only
        // in dropped short rows get frequency 0.
        total_ = 0;
        std::fill(item_freq_.begin(), item_freq_.end(), 0);
        for (const Transaction& t : transactions_) {
            total_ += t.wgt;
            for (const Item it : t.items) item_freq_[static_cast<std::size_t>(it)] += t.wgt;
        }
    }

    void mine() {
        rep_->set_total(total_);
        if (n_items_ == 0 || total_ == 0) return;
        const Supp pex = cfg_.perfect ? total_ : std::numeric_limits<Supp>::max();
        if (cfg_.tfp) tfp_raise();  // run before item filtering to shrink the tree
        if (floor_ > total_) return;

        std::vector<Item> map(n_items_, kEnd);
        std::vector<Item> items;
        Item m = 0;
        for (std::size_t i = 0; i < n_items_; ++i) {
            if (item_freq_[i] < floor_) continue;
            if (item_freq_[i] >= pex) {
                rep_->addpex(static_cast<Item>(i));
                continue;
            }
            map[i] = m++;
            items.push_back(static_cast<Item>(i));
        }
        if (m == 0) {
            rep_->report();
            return;
        }

        const std::size_t um = static_cast<std::size_t>(m);
        Tree tree(um);
        tree.cnt = m;
        for (std::size_t i = 0; i < um; ++i) {
            const Item base = items[i];
            tree.heads[i] = {base, item_freq_[static_cast<std::size_t>(base)], nullptr};
        }
        cis_.assign(um, 0);
        set_.assign(2 * um, 0);
        map_.assign(um, kEnd);
        std::vector<Item> buf;
        buf.reserve(um);
        for (std::size_t j = transactions_.size(); j-- > 0;) {
            buf.clear();
            for (const Item it : transactions_[j].items) {
                const Item mapped = map[static_cast<std::size_t>(it)];
                if (mapped >= 0) buf.push_back(mapped);
            }
            add_cmplx(tree, buf.data(), static_cast<Item>(buf.size()), transactions_[j].wgt);
        }
        rec_cmplx(tree);
        rep_->report();
    }

    // Range-aware initial floor raising. Takes the zmin_ - 1 most frequent items
    // as an anchor set and sums each remaining item's weight across transactions
    // carrying that full anchor. Each positive sum is the exact support of a
    // distinct itemset of size zmin_, so the k-th largest sum is a sound initial
    // top-k floor computed before allocating the initial FP-tree.
    void tfp_raise() {
        if (n_items_ == 0 || zmin_ == 0 || zmin_ > n_items_ || query_.k == 0) return;
        const std::size_t need = static_cast<std::size_t>(zmin_ - 1);
        std::vector<Item> order(n_items_);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(need),
                          order.end(), [&](Item a, Item b) {
                              return item_freq_[static_cast<std::size_t>(a)] >
                                     item_freq_[static_cast<std::size_t>(b)];
                          });
        std::vector<char> anchor(n_items_, 0);
        for (std::size_t i = 0; i < need; ++i) {
            anchor[static_cast<std::size_t>(order[i])] = 1;
        }

        std::vector<Supp> sums(n_items_, 0);
        for (const Transaction& t : transactions_) {
            std::size_t have = 0;
            for (const Item it : t.items) {
                have += static_cast<std::size_t>(anchor[static_cast<std::size_t>(it)]);
            }
            if (have < need) continue;
            ++tfp_carriers_;
            for (const Item it : t.items) {
                const std::size_t idx = static_cast<std::size_t>(it);
                if (anchor[idx] == 0) sums[idx] += t.wgt;
            }
        }
        std::vector<Supp> gathered;
        for (const Supp v : sums) {
            if (v > 0) gathered.push_back(v);
        }
        if (gathered.size() < query_.k) return;
        std::nth_element(gathered.begin(),
                         gathered.begin() + static_cast<std::ptrdiff_t>(query_.k - 1),
                         gathered.end(), std::greater<Supp>());
        const Supp kth = gathered[query_.k - 1];
        if (kth > floor_) {
            tfp_floor_ = kth;
            floor_ = kth;
        }
    }

    // Inserts ascending item ids into `tree`, keeping sibling lists sorted.
    void add_cmplx(Tree& tree, const Item* ids, Item n, Supp supp) {
        Node* node = &tree.root;
        Item i = 0;
        Node** p = nullptr;
        while (true) {
            node->supp += supp;
            if (--n < 0) return;
            i = *ids++;
            p = &node->children;
            while (*p && (*p)->id < i) p = &(*p)->sibling;
            Node* c = *p;
            if (!c || c->id != i) break;
            node = c;
        }
        Node* c = arena_.alloc();
        c->id = i;
        c->supp = supp;
        c->parent = node;
        c->sibling = *p;
        c->succ = tree.heads[static_cast<std::size_t>(i)].list;
        tree.heads[static_cast<std::size_t>(i)].list = node = *p = c;
        while (--n >= 0) {
            node->children = c = arena_.alloc();
            c->id = i = *ids++;
            c->supp = supp;
            c->parent = node;
            c->sibling = nullptr;
            c->succ = tree.heads[static_cast<std::size_t>(i)].list;
            tree.heads[static_cast<std::size_t>(i)].list = node = c;
        }
        node->children = nullptr;
    }

    // Inserts items marked in `flags` (clearing them as visited) into `tree`.
    void add_reord(Tree& tree, Item* flags, Item n, Supp supp) {
        Node* node = &tree.root;
        node->supp += supp;
        if (n <= 0) return;
        Item i = 0;
        Node** p = nullptr;
        for (i = 0;; ++i) {
            if (flags[i] == 0) continue;
            flags[i] = 0;
            p = &node->children;
            while (*p && (*p)->id < i) p = &(*p)->sibling;
            Node* c = *p;
            if (!c || c->id != i) break;
            node = c;
            node->supp += supp;
            if (--n <= 0) return;
        }
        Node* c = arena_.alloc();
        c->id = i;
        c->supp = supp;
        c->parent = node;
        c->sibling = *p;
        c->succ = tree.heads[static_cast<std::size_t>(i)].list;
        tree.heads[static_cast<std::size_t>(i)].list = node = *p = c;
        if (--n <= 0) {
            node->children = nullptr;
            return;
        }
        while (true) {
            if (flags[++i] == 0) continue;
            flags[i] = 0;
            node->children = c = arena_.alloc();
            c->id = i;
            c->supp = supp;
            c->parent = node;
            c->sibling = nullptr;
            c->succ = tree.heads[static_cast<std::size_t>(i)].list;
            tree.heads[static_cast<std::size_t>(i)].list = node = c;
            if (--n <= 0) break;
        }
        node->children = nullptr;
    }

    // Sets cis_[i], for every item i < id, to the number of `src`'s transactions
    // that hold both i and `id`.
    void conditional_support(const Tree& src, Item id) {
        std::fill(cis_.begin(), cis_.begin() + static_cast<std::ptrdiff_t>(id), 0);
        for (const Node* node = src.heads[static_cast<std::size_t>(id)].list; node;
             node = node->succ) {
            for (const Node* anc = node->parent; anc->id >= 0; anc = anc->parent) {
                cis_[static_cast<std::size_t>(anc->id)] += node->supp;
            }
        }
    }

    // Projects `src` on item `id` into the 16-items machine instead of a tree,
    // and mines it there.
    void project_fim16(const Tree& src, Item id, const Tree& dst, const Item* map) {
        for (Item i = 0; i < dst.cnt; ++i) {
            fim_->setmap(i, dst.heads[static_cast<std::size_t>(i)].item);
        }
        for (const Node* node = src.heads[static_cast<std::size_t>(id)].list; node;
             node = node->succ) {
            unsigned mask = 0;
            for (const Node* anc = node->parent; anc->id >= 0; anc = anc->parent) {
                const Item i = map[anc->id];
                if (i >= 0) mask |= 1u << static_cast<unsigned>(i);
            }
            fim_->add(static_cast<Fim16::Bitta>(mask), node->supp);
        }
        fim_->mine();
    }

    // Projects `src` on item `id`, keeping existing item order. Returns 1 if
    // `dst` is left to be mined, or 0 if no item remains or the 16-items machine
    // has mined the projection.
    int proj_cmplx(Tree& dst, const Tree& src, Item id) {
        ++projections_;
        conditional_support(src, id);
        const Supp pex = cfg_.perfect ? src.heads[static_cast<std::size_t>(id)].supp
                                      : std::numeric_limits<Supp>::max();
        Item* map = map_.data();
        Item n = 0;
        for (Item i = 0; i < id; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            if (cis_[ui] < floor_) {
                map[i] = kEnd;
                continue;
            }
            if (cis_[ui] >= pex) {
                map[i] = kEnd;
                rep_->addpex(src.heads[ui].item);
                continue;
            }
            map[i] = n;
            Head& h = dst.heads[static_cast<std::size_t>(n++)];
            h.item = src.heads[ui].item;
            h.supp = cis_[ui];
            h.list = nullptr;
        }
        if (n <= 0) return 0;
        dst.cnt = n;
        if (n <= 16 && fim_) {
            project_fim16(src, id, dst, map);
            return 0;
        }
        dst.root.supp = 0;
        dst.root.children = nullptr;
        Item* d = set_.data() + id;  // filled downward while climbing parents
        for (const Node* node = src.heads[static_cast<std::size_t>(id)].list; node;
             node = node->succ) {
            Item* e = d;
            for (const Node* anc = node->parent; anc->id >= 0; anc = anc->parent) {
                const Item i = map[anc->id];
                if (i >= 0) *--e = i;
            }
            add_cmplx(dst, e, static_cast<Item>(d - e), node->supp);
        }
        return 1;
    }

    // Projects `src` on item `id`, reordering surviving items by descending
    // conditional support before inserting paths into `dst`. Returns as
    // proj_cmplx does.
    int proj_reord(Tree& dst, const Tree& src, Item id) {
        ++projections_;
        conditional_support(src, id);
        const Supp pex = cfg_.perfect ? src.heads[static_cast<std::size_t>(id)].supp
                                      : std::numeric_limits<Supp>::max();
        Item* map = set_.data();
        Item* d = map + id;
        Item n = 0;
        for (Item i = 0; i < id; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            if (cis_[ui] < floor_) {
                map[i] = kEnd;
                continue;
            }
            if (cis_[ui] >= pex) {
                map[i] = kEnd;
                rep_->addpex(src.heads[ui].item);
                continue;
            }
            d[n++] = i;
        }
        if (n <= 0) return 0;
        dst.cnt = n;
        std::stable_sort(d, d + n, [&](Item a, Item b) {
            return cis_[static_cast<std::size_t>(a)] > cis_[static_cast<std::size_t>(b)];
        });
        for (Item i = 0; i < n; ++i) {
            const Item k = d[i];
            const std::size_t uk = static_cast<std::size_t>(k);
            Head& h = dst.heads[static_cast<std::size_t>(i)];
            h.item = src.heads[uk].item;
            h.supp = cis_[uk];
            h.list = nullptr;
            map[k] = i;
        }
        if (n <= 16 && fim_) {
            project_fim16(src, id, dst, map);
            return 0;
        }
        dst.root.supp = 0;
        dst.root.children = nullptr;
        std::fill(d, d + id, 0);  // reused as containment flags
        for (const Node* node = src.heads[static_cast<std::size_t>(id)].list; node;
             node = node->succ) {
            Item k = 0;
            for (const Node* anc = node->parent; anc->id >= 0; anc = anc->parent) {
                const Item i = map[anc->id];
                if (i >= 0) {
                    d[i] = 1;
                    ++k;
                }
            }
            add_reord(dst, d, k, node->supp);
        }
        return 1;
    }

    void rec_cmplx(Tree& tree) {
        std::unique_ptr<Tree> proj;
        Arena::Mark mark{};
        if (tree.cnt > 1 && rep_->xable(2)) {
            proj = std::make_unique<Tree>(static_cast<std::size_t>(tree.cnt - 1));
            mark = arena_.mark();
        }
        for (Item i = 0; i < tree.cnt; ++i) {
            Head& h = tree.heads[static_cast<std::size_t>(i)];
            // The floor may have risen since this tree was built, and an item
            // below it can be neither reported nor extended. Later items must
            // still be tried, because a tree's items need not be in decreasing
            // order of support.
            if (h.supp < floor_) continue;
            rep_->add(h.item, h.supp);
            if (!h.list->succ) {
                // Single node in the item chain: every ancestor is a perfect extension.
                for (const Node* node = h.list->parent; node->id >= 0; node = node->parent) {
                    rep_->addpex(tree.heads[static_cast<std::size_t>(node->id)].item);
                }
            } else if (proj) {
                const int r =
                    cfg_.reorder ? proj_reord(*proj, tree, i) : proj_cmplx(*proj, tree, i);
                if (r > 0) rec_cmplx(*proj);
            }
            rep_->report();
            rep_->remove();
        }
        if (proj) arena_.release(mark);
    }

    std::vector<Result> take_top_k(std::vector<Found>& found) {
        std::priority_queue<Result, std::vector<Result>, WorstOnTop> heap;
        for (const Found& f : found) {
            const double score = query_.score(f.supp, 0);
            if (heap.size() < query_.k) {
                heap.push(make_result(f));
            } else if (score > heap.top().score) {
                heap.pop();
                heap.push(make_result(f));
            }
        }
        std::vector<Result> results;
        results.reserve(heap.size());
        for (; !heap.empty(); heap.pop()) results.push_back(heap.top());
        return results;
    }

    Result make_result(const Found& f) const {
        Result r;
        r.genes.reserve(f.items.size());
        for (const Item it : f.items) r.genes.push_back(genes_[static_cast<std::size_t>(it)]);
        std::sort(r.genes.begin(), r.genes.end());
        r.tp = f.supp;
        r.fp = 0;
        r.score = query_.score(f.supp, 0);
        return r;
    }

    struct WorstOnTop {
        bool operator()(const Result& a, const Result& b) const { return a.score > b.score; }
    };

    struct Transaction {
        std::vector<Item> items;
        Supp wgt;
    };

    const RowDataset& data_;
    const Query& query_;
    Config cfg_;
    Supp tfp_floor_ = 0;
    std::size_t tfp_carriers_ = 0;
    Supp floor_ = 1;
    unsigned zmin_ = 1;
    unsigned zmax_ = 1;
    std::vector<GeneId> genes_;    // item code -> gene id
    std::vector<Supp> item_freq_;  // per item code
    std::size_t n_items_ = 0;
    std::vector<Transaction> transactions_;
    Supp total_ = 0;
    Arena arena_;
    Reporter* rep_ = nullptr;
    Fim16* fim_ = nullptr;
    std::vector<Supp> cis_;
    std::vector<Item> set_;
    std::vector<Item> map_;
    std::size_t projections_ = 0;
    std::size_t fim16_mines_ = 0;
    std::size_t reported_ = 0;
    Supp floor_final_ = 0;
    double prep_s_ = 0.0;
    double search_s_ = 0.0;
    double report_s_ = 0.0;
};

std::size_t count_fp(const BinaryMatrix& normal, const std::vector<GeneId>& genes) {
    const std::size_t words = normal.words();
    std::size_t count = 0;
    for (std::size_t w = 0; w < words; ++w) {
        Word bits = ~Word{0};
        for (const GeneId g : genes) bits &= normal.column(g)[w];
        count += static_cast<std::size_t>(__builtin_popcountll(bits));
    }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    Config cfg = parse_config(options.query, options.params);

    const Timer load_timer;
    const RowDataset data = load_row_dataset(options.data_dir);
    const double load_s = load_timer.seconds();

    const Timer query_timer;
    FpGrowth search(data, options.query, std::move(cfg));
    std::vector<Result> results = search.run();
    const double query_s = query_timer.seconds();

    for (Result& r : results) r.fp = count_fp(data.normal, r.genes);
    print_output(load_s, query_s, std::move(results), search.stats());
}
