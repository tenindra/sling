/* Derived from LCM ver. 5.3 (Linear time Closed itemset Miner)
 * Original work: 2004/4/10 Takeaki Uno, e-mail: uno@nii.jp
 *   homepage: http://research.nii.ac.jp/~uno/index.html
 *   code:     https://research.nii.ac.jp/~uno/code/lcm.html
 *
 * Original license notice (academic use only; NOT under the MIT license of
 * the rest of this repository unless separately permitted by the author):
 *   This program is available for only academic use, basically.
 *   Anyone can modify this program, but he/she has to write down
 *    the change of the modification on the top of the source code.
 *   Neither contact nor appointment to Takeaki Uno is needed.
 *   If one wants to re-distribute this code, do not forget to
 *    refer the newest code, and show the link to homepage of
 *    Takeaki Uno, to notify the news about LCM for the users.
 *   For the commercial use, please make a contact to Takeaki Uno.
 *
 * Summary of modifications from LCM ver. 5.3 (lcm.c, trsact.c, itemset.c):
 *   - Ported to C++17 inside the harness of this repository (shared CLI, untimed horizontal
 *     RowMatrix loading for tumour and normal samples, Query::score, output).
 *   - At w = 0, loads tumour transactions only (matching unweighted LCM) and
 *     counts normal support on the returned combinations after timing.
 *   - Retained all-itemset mode (F), descending positive-support item ordering,
 *     initial and recursive radix-bucket merging of identical projected rows,
 *     occurrence delivery, exact equisupport grouping, two-pass -K cutoff
 *     discovery + retrieval, and weighted candidate bound (tp >= cutoff).
 *   - Omitted closed/maximal/LAMP/association-rule/graph-constraint/transpose
 *     modes, pattern spectra, and custom C container/allocator/I/O utilities.
 *   - Tracked exact integer (tp, fp) counts per transaction instead of summed
 *     floating-point weights and fixed 1e-7 equality tolerance.
 *   - Passed the exact in-memory double cutoff from pass 1 to pass 2 instead of
 *     formatting it through 6-decimal %f output (fixing fractional-cutoff loss).
 *   - Added a post-search zero-occurrence (TP = FP = 0) filler invoked only
 *     when score 0 can still enter the top k (fixing omitted absent itemsets).
 *   - Kept the first k combinations tied at the pass 2 cutoff instead of
 *     writing every tie to an output file.
 */

// Signed top-k baseline for all w >= 0: horizontal occurrence delivery over
// tumour (+1) and normal (-w) transactions using LCM 5.3's two-pass -K scheme.
// Pass 1 discovers the exact k-th largest score among occurring combinations;
// pass 2 re-runs from the transaction rows at that cutoff to collect results.
// Accepts no --param options (any --param exits with status 2).
//
// The summary line gives each pass's time, iterations and items (pass1_*,
// pass2_*), the duplicate rows merged (merges), the combinations that no sample
// carries added to the answer and the time to find them (absent_added,
// absent_s), and the exact cutoff that pass 2 ran at.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"

namespace sling {
namespace {

using Item = std::uint32_t;
using TxId = std::uint32_t;
using Count = std::uint32_t;

class Lcm {
public:
    Lcm(const DualRowDataset& data, const Query& query) : data_(data), query_(query) {
        n_genes_ = data_.genes.size();
        n_tumour_ = data_.tumour.rows();
        n_normal_ = data_.normal.rows();
        constexpr std::size_t kMaxCount = std::numeric_limits<Count>::max();
        if (n_tumour_ > kMaxCount || n_normal_ > kMaxCount) {
            std::fprintf(stderr, "error: sample count exceeds 32-bit support limit\n");
            std::exit(1);
        }
        if (n_tumour_ > std::numeric_limits<TxId>::max() / 2 - n_normal_) {
            std::fprintf(stderr, "error: total sample count exceeds 32-bit transaction limit\n");
            std::exit(1);
        }
        // Reserve one sentinel value (n_items_) past the last valid Item id.
        if (n_genes_ >= std::numeric_limits<Item>::max()) {
            std::fprintf(stderr, "error: gene count exceeds 32-bit item index limit\n");
            std::exit(1);
        }
        max_depth_ = static_cast<unsigned>(std::min<std::size_t>(query_.max_hits, n_genes_));
    }

    std::vector<Result> run() {
        if (query_.min_hits > n_genes_) return {};

        const bool has_min = std::isfinite(query_.min_score);

        // Pass 1 (-K k): find the exact k-th best score among combinations
        // occurring in at least one tumour or normal transaction.
        const Timer p1_timer;
        pass_ = 1;
        heap_ = {};
        if (prepare_pass(has_min, query_.min_score)) {
            recurse(n_items_, root_occ_, static_cast<Count>(n_tumour_),
                    static_cast<Count>(n_normal_));
        }
        pass1_s_ = p1_timer.seconds();
        pass1_items_ = n_items_;
        pass1_iters_ = pass_iters_;

        const bool found_any = !heap_.empty();
        const bool heap_full = heap_.size() >= query_.k;
        const double cutoff = heap_full ? heap_.front() : query_.min_score;
        const bool pass2_has_lb = heap_full || has_min;
        cutoff_ = cutoff;

        // Pass 2: retrieve combinations at or above the exact in-memory cutoff
        // (matching LCM 5.3's two-pass workflow without %f rounding).
        const Timer p2_timer;
        strict_.clear();
        ties_.clear();
        if (found_any) {
            pass_ = 2;
            pass2_heap_full_ = heap_full;
            pass2_cutoff_ = cutoff;
            if (prepare_pass(pass2_has_lb, cutoff)) {
                recurse(n_items_, root_occ_, static_cast<Count>(n_tumour_),
                        static_cast<Count>(n_normal_));
            }
        }
        pass2_s_ = p2_timer.seconds();
        pass2_items_ = found_any ? n_items_ : 0;
        pass2_iters_ = found_any ? pass_iters_ : 0;

        // Combine strict winners (at most k - 1) and boundary ties (at most k).
        std::vector<Result> results;
        results.reserve(strict_.size() + ties_.size());
        for (Result& r : strict_) results.push_back(std::move(r));
        for (Result& r : ties_) results.push_back(std::move(r));

        // Post-search zero-occurrence filler: if score 0 is allowed and fewer
        // than k non-negative combinations were found, emit absent combinations
        // (TP = FP = 0, score = 0) over the full gene universe. Never runs on
        // queries whose k-th best occurring combination scores >= 0.
        const bool zero_allowed = !has_min || 0.0 > query_.min_score;
        if (zero_allowed) {
            std::size_t nonneg = 0;
            for (const Result& r : results) {
                if (r.score >= 0.0) ++nonneg;
            }
            if (nonneg < query_.k) {
                const Timer abs_timer;
                append_absent(query_.k - nonneg, results);
                absent_s_ = abs_timer.seconds();
            }
        }

        if (results.size() > query_.k) {
            std::sort(results.begin(), results.end(), [](const Result& a, const Result& b) {
                if (a.score != b.score) return a.score > b.score;
                if (a.tp != b.tp) return a.tp > b.tp;
                return a.genes < b.genes;
            });
            results.resize(query_.k);
        }
        return results;
    }

    std::string stats() const {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "pass1_iters=%zu pass2_iters=%zu pass1_items=%u pass2_items=%u "
                      "merges=%zu absent_added=%zu cutoff=%.17g "
                      "pass1_s=%.9f pass2_s=%.9f absent_s=%.9f",
                      pass1_iters_, pass2_iters_, pass1_items_, pass2_items_, merges_,
                      absent_added_, cutoff_, pass1_s_, pass2_s_, absent_s_);
        return buf;
    }

private:
    struct Cand {
        Item item;
        Count tp;
        Count fp;
    };

    bool has_lb() const {
        if (pass_ == 1) return heap_.size() >= query_.k || std::isfinite(query_.min_score);
        return has_static_th_;
    }

    double current_lb() const {
        if (pass_ == 1) {
            const double h =
                heap_.size() >= query_.k ? heap_.front() : -std::numeric_limits<double>::infinity();
            return std::max(h, query_.min_score);
        }
        return static_th_;
    }

    // Builds filtered, descending-positive-support recoded transactions and
    // merges identical initial rows in place.
    bool prepare_pass(bool has_lb_in, double lb_in) {
        pass_iters_ = 0;
        has_static_th_ = has_lb_in;
        static_th_ = lb_in;
        n_items_ = 0;

        std::vector<Count> pos_supp(n_genes_, 0);
        std::vector<Count> occ_total(n_genes_, 0);
        for (std::size_t t = 0; t < n_tumour_; ++t) {
            for (const GeneId g : data_.tumour.row(t)) {
                ++pos_supp[g];
                ++occ_total[g];
            }
        }
        for (std::size_t t = 0; t < n_normal_; ++t) {
            for (const GeneId g : data_.normal.row(t)) ++occ_total[g];
        }

        // Keep genes occurring in at least one row whose positive support
        // satisfies the pass lower bound.
        genes_.clear();
        for (std::size_t g = 0; g < n_genes_; ++g) {
            if (occ_total[g] == 0) continue;
            if (has_lb_in && static_cast<double>(pos_supp[g]) < lb_in) continue;
            genes_.push_back(static_cast<GeneId>(g));
        }
        if (genes_.empty()) return false;

        // Sort descending by positive (tumour) support.
        std::stable_sort(genes_.begin(), genes_.end(), [&](GeneId a, GeneId b) {
            return pos_supp[a] > pos_supp[b];
        });
        n_items_ = static_cast<Item>(genes_.size());

        std::vector<Item> code(n_genes_, n_items_);
        for (Item i = 0; i < n_items_; ++i) code[genes_[i]] = i;

        const std::size_t max_rows = n_tumour_ + n_normal_;
        tx_off_.clear();
        tx_tp_.clear();
        tx_fp_.clear();
        tx_items_.clear();
        tx_off_.reserve(max_rows * 2 + 1);
        tx_tp_.reserve(max_rows * 2 + 1);
        tx_fp_.reserve(max_rows * 2 + 1);
        tx_items_.reserve(data_.tumour.nnz() + data_.normal.nnz() + max_rows + 1);

        std::vector<Item> row_buf;
        const auto add_side = [&](const RowMatrix& mat, Count tp_w, Count fp_w) {
            for (std::size_t r = 0; r < mat.rows(); ++r) {
                row_buf.clear();
                for (const GeneId g : mat.row(r)) {
                    const Item c = code[g];
                    if (c < n_items_) row_buf.push_back(c);
                }
                if (row_buf.empty()) continue;
                std::sort(row_buf.begin(), row_buf.end());
                tx_off_.push_back(tx_items_.size());
                tx_tp_.push_back(tp_w);
                tx_fp_.push_back(fp_w);
                tx_items_.insert(tx_items_.end(), row_buf.begin(), row_buf.end());
                tx_items_.push_back(n_items_);  // sentinel
            }
        };
        add_side(data_.tumour, 1, 0);
        add_side(data_.normal, 0, 1);

        const std::size_t base_tx = tx_off_.size();
        if (base_tx == 0) return false;

        tx_mark_.assign(base_tx, 0);
        tx_shift_.assign(base_tx, 0);
        itemflag_.assign(n_items_, 0);
        occ_cnt_.assign(n_items_, 0);
        occ_tp_.assign(n_items_, 0);
        occ_fp_.assign(n_items_, 0);
        oq_.assign(n_items_, {});
        oq_start_.assign(n_items_, 0);
        jump_.clear();
        jump_.reserve(n_items_);
        radix_jump_.clear();
        radix_jump_.reserve(n_items_);
        done_.clear();
        cand_stack_.clear();
        itemset_.clear();
        add_.clear();

        root_occ_.resize(base_tx);
        for (std::size_t t = 0; t < base_tx; ++t) root_occ_[t] = static_cast<TxId>(t);

        // Initial shrink: merge duplicate rows in place.
        if (root_occ_.size() > 1) {
            find_same(root_occ_, n_items_);
            merge_trsact(n_items_, false);
            reduce_occ(root_occ_);
        }
        return !root_occ_.empty();
    }

    // Radix-bucket partition of `occ` by identical items < `end` with
    // itemflag == 0. Groups of >= 2 identical transactions are placed
    // contiguously in `done_` sharing a unique tx_mark_ > 1; isolated rows get 1.
    void find_same(const std::vector<TxId>& occ, Item end) {
        std::uint32_t mark = 2;
        for (const TxId t : occ) {
            tx_mark_[t] = mark;
            tx_shift_[t] = tx_off_[t];
        }
        radix_jump_.clear();
        done_.clear();
        std::size_t done_start = 0;

        cur_bucket_.assign(occ.begin(), occ.end());
        std::size_t cur_start = 0;

        while (true) {
            if (cur_bucket_.size() - cur_start == 1) {
                tx_mark_[cur_bucket_.back()] = 1;
                cur_bucket_.pop_back();
            }
            if (!cur_bucket_.empty()) {
                ++mark;
                for (std::size_t i = cur_start; i < cur_bucket_.size(); ++i) {
                    tx_mark_[cur_bucket_[i]] = mark;
                }
                for (const TxId t : cur_bucket_) {
                    std::size_t pos = tx_shift_[t];
                    Item e = n_items_;
                    while (true) {
                        e = tx_items_[pos++];
                        if (e >= end) {
                            e = n_items_;
                            break;
                        }
                        if (itemflag_[e] == 0) break;
                    }
                    tx_shift_[t] = pos;
                    if (e == n_items_) {
                        if (done_start < done_.size() && tx_mark_[done_[done_start]] != tx_mark_[t]) {
                            if (done_.size() - done_start == 1) {
                                tx_mark_[done_.back()] = 1;
                                done_.pop_back();
                            } else {
                                ++mark;
                                for (std::size_t i = done_start; i < done_.size(); ++i) {
                                    tx_mark_[done_[i]] = mark;
                                }
                                done_start = done_.size();
                            }
                        }
                        done_.push_back(t);
                    } else {
                        std::vector<TxId>& eq = oq_[e];
                        std::size_t& eq_s = oq_start_[e];
                        if (eq_s < eq.size() && tx_mark_[eq[eq_s]] != tx_mark_[t]) {
                            if (eq.size() - eq_s == 1) {
                                tx_mark_[eq.back()] = 1;
                                eq.pop_back();
                            } else {
                                ++mark;
                                for (std::size_t i = eq_s; i < eq.size(); ++i) {
                                    tx_mark_[eq[i]] = mark;
                                }
                                eq_s = eq.size();
                            }
                        } else if (eq.empty()) {
                            radix_jump_.push_back(e);
                        }
                        eq.push_back(t);
                    }
                }
                cur_bucket_.clear();
                cur_start = 0;
            }
            if (radix_jump_.empty()) break;
            const Item next = radix_jump_.back();
            radix_jump_.pop_back();
            cur_bucket_.swap(oq_[next]);
            cur_start = oq_start_[next];
            oq_start_[next] = 0;
        }
        if (done_.size() - done_start == 1) {
            tx_mark_[done_.back()] = 1;
            done_.pop_back();
        }
    }

    // Merges each group of identical transactions listed in `done_`, adding up
    // their tumour and normal counts: into a new transaction holding only the
    // group's active items below `end` if `make_new`, otherwise into the group's
    // first transaction. Leaves in tx_mark_ what reduce_occ reads.
    void merge_trsact(Item end, bool make_new) {
        std::uint32_t mark = 0;
        TxId rep = 0;
        for (const TxId t : done_) {
            const std::uint32_t m = tx_mark_[t];
            if (m <= 1) continue;
            if (m == mark) {
                tx_mark_[t] = 0;
                tx_tp_[rep] += tx_tp_[t];
                tx_fp_[rep] += tx_fp_[t];
                ++merges_;
            } else {
                mark = m;
                if (make_new) {
                    rep = static_cast<TxId>(tx_off_.size());
                    const std::size_t src_off = tx_off_[t];
                    const std::size_t dst_off = tx_items_.size();
                    tx_off_.push_back(dst_off);
                    tx_tp_.push_back(tx_tp_[t]);
                    tx_fp_.push_back(tx_fp_[t]);
                    if (tx_mark_.size() <= rep) {
                        tx_mark_.push_back(0);
                        tx_shift_.push_back(0);
                    }
                    for (std::size_t p = src_off;; ++p) {
                        const Item e = tx_items_[p];
                        if (e >= end) break;
                        if (itemflag_[e] == 0) tx_items_.push_back(e);
                    }
                    tx_items_.push_back(n_items_);
                } else {
                    rep = t;
                }
                tx_mark_[t] = rep + 2;
            }
        }
        done_.clear();
    }

    // Replaces each merged group in `occ` by its one remaining transaction.
    void reduce_occ(std::vector<TxId>& occ) const {
        std::size_t out = 0;
        for (const TxId t : occ) {
            const std::uint32_t m = tx_mark_[t];
            if (m == 0) continue;
            occ[out++] = m > 1 ? static_cast<TxId>(m - 2) : t;
        }
        occ.resize(out);
    }

    // Lists `itemset_` plus every subset of `add_[0..add_len)` of at most
    // max_depth_ genes, as LCM 5.3 does, offering each one of at least
    // min_hits genes to the current pass. All of them share (tp, fp).
    void emit_solutions(std::size_t add_len, Count tp, Count fp, double score) {
        const std::size_t cur_sz = itemset_.size();
        if (cur_sz > max_depth_) return;
        if (cur_sz >= query_.min_hits) {
            if (pass_ == 1) {
                if (heap_.size() < query_.k) {
                    heap_.push_back(score);
                    std::push_heap(heap_.begin(), heap_.end(), std::greater<double>());
                } else if (score > heap_.front()) {
                    replace_heap_root(heap_, score, std::greater<double>());
                }
            } else if (!pass2_heap_full_ || score > pass2_cutoff_ || ties_.size() < query_.k) {
                // Pass 2 keeps every combination above the cutoff (fewer than
                // k) and the first k tied at it.
                Result r;
                r.genes.reserve(cur_sz);
                for (const Item it : itemset_) r.genes.push_back(genes_[it]);
                std::sort(r.genes.begin(), r.genes.end());
                r.tp = tp;
                r.fp = fp;
                r.score = score;
                if (!pass2_heap_full_ || score > pass2_cutoff_) {
                    strict_.push_back(std::move(r));
                } else {
                    ties_.push_back(std::move(r));
                }
            }
        }
        for (std::size_t i = add_len; i-- > 0;) {
            itemset_.push_back(add_[i]);
            emit_solutions(i, tp, fp, score);
            itemset_.pop_back();
        }
    }

    // Core LCM ver. 5 all-itemset (F) recursion.
    void recurse(Item item, std::vector<TxId>& occ, Count tp, Count fp) {
        ++pass_iters_;
        const std::size_t tx_mark_sz = tx_off_.size();
        const std::size_t buf_mark_sz = tx_items_.size();
        const std::size_t cand_base = cand_stack_.size();
        const std::size_t add_base = add_.size();

        // Count (tp, fp) for every extension x < item appearing in `occ`.
        jump_.clear();
        for (const TxId t : occ) {
            const Count t_tp = tx_tp_[t];
            const Count t_fp = tx_fp_[t];
            for (std::size_t p = tx_off_[t];; ++p) {
                const Item x = tx_items_[p];
                if (x >= item) break;
                if (occ_cnt_[x] == 0) {
                    jump_.push_back(x);
                    occ_tp_[x] = 0;
                    occ_fp_[x] = 0;
                }
                ++occ_cnt_[x];
                occ_tp_[x] += t_tp;
                occ_fp_[x] += t_fp;
            }
        }

        // Exact equisupport grouping and static-threshold marking.
        std::size_t cnt = 0;
        for (const Item x : jump_) {
            if (itemflag_[x] == 1) continue;
            if (occ_tp_[x] == tp && occ_fp_[x] == fp) {
                add_.push_back(x);
                itemflag_[x] = 1;
            } else {
                ++cnt;
                itemflag_[x] =
                    (has_static_th_ && static_cast<double>(occ_tp_[x]) < static_th_) ? 3 : 0;
            }
        }

        // Offer current itemset plus all valid subsets of `add_` when its score
        // reaches the pass's lower bound (the k-th best so far in pass 1).
        const double score = query_.score(tp, fp);
        const bool passes_min = !std::isfinite(query_.min_score) || score > query_.min_score;
        const bool passes_pass =
            pass_ == 1 ? (heap_.size() < query_.k || score >= heap_.front())
                       : (!pass2_heap_full_ || score >= pass2_cutoff_);
        if (passes_min && passes_pass && itemset_.size() + add_.size() >= query_.min_hits) {
            emit_solutions(add_.size(), tp, fp, score);
        }

        // Gather surviving candidate extensions < item and clear occ_cnt_.
        for (const Item x : jump_) {
            occ_cnt_[x] = 0;
            if (itemflag_[x] == 0) cand_stack_.push_back({x, occ_tp_[x], occ_fp_[x]});
        }

        const std::size_t n_cand = cand_stack_.size() - cand_base;
        if (n_cand > 0 && itemset_.size() < max_depth_) {
            // Sort descending by item index so popping from the tail visits
            // ascending item ids (0, 1, ...), keeping oq_[0..e-1] empty on entry.
            std::sort(cand_stack_.begin() + static_cast<std::ptrdiff_t>(cand_base),
                      cand_stack_.end(),
                      [](const Cand& a, const Cand& b) { return a.item > b.item; });
            std::sort(add_.begin() + static_cast<std::ptrdiff_t>(add_base), add_.end(),
                      std::greater<Item>());

            // Database reduction: merge identical projected transactions when cnt > 2.
            if (cnt > 2 && !itemset_.empty() && occ.size() > 1) {
                find_same(occ, item);
                merge_trsact(item, true);
                reduce_occ(occ);
            }

            // Occurrence delivery into per-candidate queues.
            for (const TxId t : occ) {
                for (std::size_t p = tx_off_[t];; ++p) {
                    const Item x = tx_items_[p];
                    if (x >= item) break;
                    if (itemflag_[x] == 0) oq_[x].push_back(t);
                }
            }

            while (cand_stack_.size() > cand_base) {
                const Cand c = cand_stack_.back();
                cand_stack_.pop_back();
                // Weighted positive-support bound: recurse when tp >= cutoff.
                if (!has_lb() || static_cast<double>(c.tp) >= current_lb()) {
                    itemset_.push_back(c.item);
                    itemflag_[c.item] = 1;
                    recurse(c.item, oq_[c.item], c.tp, c.fp);
                    itemflag_[c.item] = 0;
                    itemset_.pop_back();
                }
                oq_[c.item].clear();
            }
        }

        cand_stack_.resize(cand_base);
        while (add_.size() > add_base) {
            itemflag_[add_.back()] = 0;
            add_.pop_back();
        }
        tx_off_.resize(tx_mark_sz);
        tx_tp_.resize(tx_mark_sz);
        tx_fp_.resize(tx_mark_sz);
        tx_items_.resize(buf_mark_sz);
    }

    // Enumerates up to `need` combinations occurring in zero tumour and zero
    // normal samples (TP = FP = 0, score = 0) over [0, n_genes_).
    void append_absent(std::size_t need, std::vector<Result>& out) {
        const std::size_t total_rows = n_tumour_ + n_normal_;
        const std::size_t words = (total_rows + 63) / 64;
        BinaryMatrix any(total_rows, n_genes_);
        for (std::size_t r = 0; r < n_tumour_; ++r) {
            for (const GeneId g : data_.tumour.row(r)) any.set(r, g);
        }
        for (std::size_t r = 0; r < n_normal_; ++r) {
            for (const GeneId g : data_.normal.row(r)) any.set(n_tumour_ + r, g);
        }
        std::vector<Word> cover((static_cast<std::size_t>(max_depth_) + 1) * words, 0);
        for (std::size_t r = 0; r < total_rows; ++r) cover[r / 64] |= Word{1} << (r % 64);

        std::vector<GeneId> path;
        path.reserve(max_depth_);
        const bool init_empty = total_rows == 0;

        const auto dfs = [&](auto& self, unsigned depth, std::size_t first, bool empty) -> void {
            if (absent_added_ >= need) return;
            if (empty && depth >= query_.min_hits) {
                out.push_back(Result{path, 0, 0, query_.score(0, 0)});
                ++absent_added_;
                if (absent_added_ >= need) return;
            }
            if (depth == max_depth_) return;
            const std::size_t need_more =
                query_.min_hits > depth ? static_cast<std::size_t>(query_.min_hits - depth) : 1;
            if (n_genes_ - first < need_more) return;

            const Word* parent = cover.data() + static_cast<std::size_t>(depth) * words;
            Word* child = cover.data() + static_cast<std::size_t>(depth + 1) * words;
            for (std::size_t g = first; g + need_more <= n_genes_; ++g) {
                bool child_empty = empty;
                if (!child_empty) {
                    const Word* col = any.column(g);
                    Word acc = 0;
                    for (std::size_t w = 0; w < words; ++w) {
                        const Word v = parent[w] & col[w];
                        child[w] = v;
                        acc |= v;
                    }
                    child_empty = (acc == 0);
                }
                path.push_back(static_cast<GeneId>(g));
                self(self, depth + 1, g + 1, child_empty);
                path.pop_back();
                if (absent_added_ >= need) return;
            }
        };
        dfs(dfs, 0, 0, init_empty);
    }

    const DualRowDataset& data_;
    const Query& query_;
    std::size_t n_genes_ = 0;
    std::size_t n_tumour_ = 0;
    std::size_t n_normal_ = 0;
    unsigned max_depth_ = 0;

    int pass_ = 1;
    bool has_static_th_ = false;
    double static_th_ = -std::numeric_limits<double>::infinity();
    bool pass2_heap_full_ = false;
    double pass2_cutoff_ = -std::numeric_limits<double>::infinity();

    Item n_items_ = 0;
    std::vector<GeneId> genes_;  // recoded item index -> original gene id

    std::vector<std::size_t> tx_off_;
    std::vector<Count> tx_tp_;
    std::vector<Count> tx_fp_;
    std::vector<Item> tx_items_;
    std::vector<std::uint32_t> tx_mark_;
    std::vector<std::size_t> tx_shift_;

    std::vector<std::uint8_t> itemflag_;  // 0: active, 1: in itemset/add, 3: below static_th
    std::vector<Count> occ_cnt_;
    std::vector<Count> occ_tp_;
    std::vector<Count> occ_fp_;
    std::vector<std::vector<TxId>> oq_;
    std::vector<std::size_t> oq_start_;
    std::vector<TxId> root_occ_;
    std::vector<TxId> cur_bucket_;
    std::vector<TxId> done_;
    std::vector<Item> jump_;
    std::vector<Item> radix_jump_;
    std::vector<Cand> cand_stack_;
    std::vector<Item> itemset_;
    std::vector<Item> add_;

    std::vector<double> heap_;  // pass 1's k best scores, the worst at the root
    std::vector<Result> strict_;
    std::vector<Result> ties_;

    std::size_t pass_iters_ = 0;
    std::size_t pass1_iters_ = 0;
    std::size_t pass2_iters_ = 0;
    Item pass1_items_ = 0;
    Item pass2_items_ = 0;
    std::size_t merges_ = 0;
    std::size_t absent_added_ = 0;
    double cutoff_ = -std::numeric_limits<double>::infinity();
    double pass1_s_ = 0.0;
    double pass2_s_ = 0.0;
    double absent_s_ = 0.0;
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
}  // namespace sling

int main(int argc, char** argv) {
    const sling::Options options = sling::parse_options(argc, argv);
    sling::check_param_keys(options.params, {});

    const sling::Timer load_timer;
    const bool tumour_only = options.query.fp_weight == 0.0;
    sling::DualRowDataset data;
    sling::BinaryMatrix output_normals;
    if (tumour_only) {
        sling::RowDataset input = sling::load_row_dataset(options.data_dir);
        data = {std::move(input.genes), std::move(input.tumour),
                sling::RowMatrix(input.normal.cols())};
        output_normals = std::move(input.normal);
    } else {
        data = sling::load_dual_row_dataset(options.data_dir);
    }
    const double load_s = load_timer.seconds();

    const sling::Timer query_timer;
    sling::Lcm search(data, options.query);
    std::vector<sling::Result> results = search.run();
    const double query_s = query_timer.seconds();

    if (tumour_only) {
        for (sling::Result& r : results) r.fp = sling::count_fp(output_normals, r.genes);
    }
    sling::print_output(load_s, query_s, std::move(results), search.stats());
}
