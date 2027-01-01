# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Solve GR-MIP's selection model via scipy MILP independently of `grmip`.

With alpha >= 0, some optimum has GR-MIP's normal-coverage variable y_n equal to
the count of chosen combinations covering normal n. Substituting it out gives the
model solved here, where fp_c is the number of normal samples c covers:

    maximize  sum_t x_t - alpha * sum_c fp_c z_c
    s.t.      x_t <= sum_{c covering t} z_c     for each tumour sample t
              sum_c z_c <= beta
              x in [0, 1], z binary

Shares no code with `grmip` (used as the reference oracle by verify_grmip.py).
Reads and writes standard executable output format (compatible with evaluate.py).

Usage:
    build/bin/sling --data data/BRCA-train --hits 3 --k 1000 --fp-weight 1 > pool.txt
    .venv/bin/python scripts/choose.py pool.txt --data data/BRCA-train > chosen.txt
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, identity

import verify

# scipy.optimize.milp's status codes.
STATUS = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded", 4: "other"}


def read_pool(path):
    _, rounds = verify.read_cover(Path(path))
    return [genes for _, _, _, genes in rounds]


def covers(pool, dataset):
    """Return (tumour_bitsets, normal_bitsets) for each combination in pool."""
    tumour, normal = [], []
    for genes in pool:
        if not genes or any(not 0 <= g < dataset.n_genes for g in genes):
            sys.exit(f"error: combination {list(genes)} is not gene ids of the dataset")
        t, n = (1 << dataset.n_tumour) - 1, (1 << dataset.n_normal) - 1
        for gene in genes:
            t &= dataset.tumour[gene]
            n &= dataset.normal[gene]
        tumour.append(t)
        normal.append(n)
    return tumour, normal


def objective_of(chosen, tumour_covers, normal_covers, alpha):
    """Exact GR-MIP objective: covered tumours - alpha * sum(normal hits)."""
    covered = 0
    for c in chosen:
        covered |= tumour_covers[c]
    return covered.bit_count() - alpha * sum(normal_covers[c].bit_count() for c in chosen)


def bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def select(tumour_covers, normal_covers, n_tumour, beta, alpha, time_limit=None):
    """Solve the MILP and return (chosen_indices, solver_objective, status_name)."""
    n_pool = len(tumour_covers)
    # Variables: z (one per combination, binary), then x (one per tumour sample).
    objective = np.zeros(n_pool + n_tumour)  # milp minimizes
    objective[:n_pool] = [alpha * mask.bit_count() for mask in normal_covers]
    objective[n_pool:] = -1.0

    rows, cols = [], []
    for c, mask in enumerate(tumour_covers):
        for sample in bits(mask):
            rows.append(sample)
            cols.append(c)
    coverage = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_tumour, n_pool))
    # x_t - sum_{c covering t} z_c <= 0, and sum_c z_c <= beta.
    tumour_rows = LinearConstraint(hstack([-coverage, identity(n_tumour)]).tocsr(), -np.inf, 0.0)
    budget = np.zeros(n_pool + n_tumour)
    budget[:n_pool] = 1.0
    budget_row = LinearConstraint(budget, -np.inf, float(beta))

    integrality = np.zeros(n_pool + n_tumour)
    integrality[:n_pool] = 1
    options = {} if time_limit is None else {"time_limit": time_limit}
    result = milp(c=objective, constraints=[tumour_rows, budget_row], integrality=integrality,
                  bounds=(np.zeros(n_pool + n_tumour), np.ones(n_pool + n_tumour)), options=options)
    if result.x is None:
        sys.exit(f"error: the solver returned no solution: {result.message}")
    chosen = [c for c in range(n_pool) if result.x[c] > 0.5]
    return chosen, -result.fun, STATUS.get(result.status, str(result.status))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", type=Path, help="file of candidate combinations")
    parser.add_argument("--data", type=Path, required=True, help="dataset directory the pool was mined from")
    parser.add_argument("--beta", type=int, default=10, help="most combinations chosen (default 10)")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="charge per normal sample per covering combination (default 1)")
    parser.add_argument("--fp-weight", type=float, default=None,
                        help="w of the scores printed for the chosen combinations (default: --alpha, matching grmip)")
    parser.add_argument("--time-limit", type=float, default=None, help="solver seconds (default: none)")
    args = parser.parse_args()
    if args.beta < 1:
        parser.error("--beta must be at least 1")
    if args.fp_weight is None:
        args.fp_weight = args.alpha
    for name in ("alpha", "fp_weight"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be a finite number >= 0")
    if args.time_limit is not None and not args.time_limit > 0:
        parser.error("--time-limit must be positive")

    started = time.perf_counter()
    pool = read_pool(args.pool)
    dataset = verify.Dataset(args.data.resolve())
    tumour_covers, normal_covers = covers(pool, dataset)
    setup_s = time.perf_counter() - started
    started = time.perf_counter()
    chosen, mip_objective, status = select(tumour_covers, normal_covers, dataset.n_tumour, args.beta,
                                           args.alpha, args.time_limit)
    solve_s = time.perf_counter() - started

    print(f"load_s=0 query_s={setup_s + solve_s:.9f} results={len(chosen)} setup_s={setup_s:.9f} "
          f"solve_s={solve_s:.9f} pool={len(pool)} alpha={args.alpha:.17g} beta={args.beta} "
          f"objective={objective_of(chosen, tumour_covers, normal_covers, args.alpha):.17g} "
          f"mip_objective={mip_objective:.17g} status={status}")
    for c in chosen:
        tp, fp = tumour_covers[c].bit_count(), normal_covers[c].bit_count()
        print(f"{verify.score(tp, fp, args.fp_weight):.17g} {tp} {fp} " + " ".join(map(str, pool[c])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
