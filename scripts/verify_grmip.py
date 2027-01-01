# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Verify `grmip` against an independent scipy MILP solve (scripts/choose.py).

By default, solves each configured cohort's canonical training split at all its
hit ranges (config.GRMIP_POOL_K, config.GRMIP_FP_WEIGHT; 3 hits for --data) to
optimality (time_limit=inf) and checks:
  - dump_pool matches `sling` line for line (topk) or satisfies random-pool
    invariants (<= k distinct valid combinations from the top 100 tumour-support
    genes, TP > 0, recounted TP/FP);
  - <= beta chosen combinations, all in the pool, with recounted TP/FP;
  - HiGHS optimal status, agreement among recounted objective, mip_objective,
    incumbent_objective (and incumbent_s == solve_s when improvements == 0),
    and Python recount;
  - exact optimum match against scripts/choose.py (y substituted out).

With --time-limit S (e.g. for GR-MIP's large published random pool), checks
only the pool and answer; a stopped solve may report an objective below its
recount provided the recount does not exceed the dual upper bound.

Usage:
    .venv/bin/python scripts/verify_grmip.py
    .venv/bin/python scripts/verify_grmip.py --data data/BRCA-train --hits 3 2-3
    .venv/bin/python scripts/verify_grmip.py --pool random
    .venv/bin/python scripts/verify_grmip.py --pool random --k 30000 --time-limit 30
"""

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import choose
import config
import verify

# Top tumour-support genes drawn from by GR-MIP's random pool (matches grmip).
RANDOM_POOL_GENES = 100

# Matches HiGHS's default mip_feasibility_tolerance (1e-6).
TOLERANCE = 1e-6


def run(command):
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode != 0:
        raise verify.Failure(f"{' '.join(command)} exited with status {process.returncode}: "
                             f"{process.stderr.strip() or '(no message)'}")
    return process


def random_pool_failures(pool_rows, dataset, hits, k):
    """Return invariant violations for GR-MIP's random pool."""
    failures = []
    low, high = verify.parse_hits(hits)
    support = [column.bit_count() for column in dataset.tumour]
    top = set(sorted(range(dataset.n_genes), key=lambda gene: (-support[gene], gene))[:RANDOM_POOL_GENES])
    if len(pool_rows) > k:
        failures.append(f"the pool holds {len(pool_rows)} combinations, more than k = {k}")
    if len({genes for _, _, _, genes in pool_rows}) != len(pool_rows):
        failures.append("the pool repeats a combination")
    for _, tp, fp, genes in pool_rows:
        problem = None
        if not low <= len(genes) <= high or len(set(genes)) != len(genes):
            problem = "is not a combination of distinct genes of a size in the hit range"
        elif not set(genes) <= top:
            problem = f"has a gene outside the {RANDOM_POOL_GENES} carried by the most tumour samples"
        elif (tp, fp) != dataset.count(genes):
            problem = f"prints tp={tp} fp={fp}, recounted {dataset.count(genes)}"
        elif tp == 0:
            problem = "is carried by no tumour sample"
        if problem:
            failures.append(f"pool combination {list(genes)} {problem}")
            break
    return failures


def check(data, hits, k, weight, pool_kind="topk", time_limit=None):
    """Check one cell and return failure messages (skips optimality/choose.py if time_limit is set)."""
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        dump = Path(scratch) / "pool.txt"
        limit = "inf" if time_limit is None else repr(time_limit)
        grmip = run([str(config.BIN_DIR / "grmip"), "--data", str(data), "--k", str(k), "--hits", hits,
                     "--fp-weight", weight, "--param", f"pool={pool_kind}", "--param", f"time_limit={limit}",
                     "--param", f"dump_pool={dump}"])
        if grmip.stderr.strip():
            failures.append(f"grmip warned: {grmip.stderr.strip()}")
        lines = grmip.stdout.splitlines()
        values = dict(field.partition("=")[::2] for field in lines[0].split() if "=" in field)
        chosen = verify.parse_results([line for line in lines[1:] if line.strip()])
        pool_lines = [line for line in dump.read_text().splitlines()[1:] if line.strip()]
        dataset = verify.Dataset(Path(data).resolve())
        if pool_kind == "topk":
            sling = run([str(config.BIN_DIR / "sling"), "--data", str(data), "--k", str(k), "--hits", hits,
                         "--fp-weight", weight])
            if pool_lines != [line for line in sling.stdout.splitlines()[1:] if line.strip()]:
                failures.append("the pool differs from sling's top-k answer")
        else:
            failures += random_pool_failures(verify.parse_results(pool_lines), dataset, hits, k)

        pool = choose.read_pool(dump)
        tumour_covers, normal_covers = choose.covers(pool, dataset)
        index = {genes: c for c, genes in enumerate(pool)}
        alpha, beta = float(values["alpha"]), int(values["beta"])
        if len(chosen) > beta:
            failures.append(f"{len(chosen)} combinations chosen, more than beta = {beta}")
        answer = []
        for _, tp, fp, genes in chosen:
            if genes not in index:
                failures.append(f"chosen combination {list(genes)} is not in the pool")
                continue
            if (tp, fp) != dataset.count(genes):
                failures.append(f"chosen combination {list(genes)} prints tp={tp} fp={fp}, "
                                f"recounted {dataset.count(genes)}")
            answer.append(index[genes])

        if values["solution"] == "0":
            if time_limit is None:
                failures.append("the solve returned no solution")
            if chosen:
                failures.append("combinations are printed for a solve with no solution")
            print(f"  {data} {hits}: {pool_kind} pool {len(pool)}, no solution within the limit "
                  f"({values['mip_status']}), grmip solve {float(values['solve_s']):.2f} s"
                  + ("" if not failures else "  FAIL"), flush=True)
            return failures
        if time_limit is None and values["mip_status"] != "optimal":
            failures.append(f"not solved to optimality: mip_status={values['mip_status']}")
        objective = float(values["objective"])
        bound = float(values["bound"])

        def agrees(reported):
            """True if HiGHS's objective matches recount, or is lower on an unproved solve
            whose recount stays <= the dual bound."""
            return (abs(reported - objective) <= TOLERANCE
                    or (values["mip_status"] != "optimal" and reported < objective
                        and objective <= bound + TOLERANCE))

        if not agrees(float(values["mip_objective"])):
            failures.append(f"mip_objective={values['mip_objective']}, "
                            f"but the answer recounts to {objective:.17g}")
        if int(values["improvements"]) > 0:
            if not agrees(float(values["incumbent_objective"])):
                failures.append(f"incumbent_objective={values['incumbent_objective']}, "
                                f"but the answer recounts to {objective:.17g}")
        elif values["incumbent_s"] != values["solve_s"]:
            failures.append(f"improvements=0, but incumbent_s={values['incumbent_s']} "
                            f"differs from solve_s={values['solve_s']}")
        recount = choose.objective_of(answer, tumour_covers, normal_covers, alpha)
        if not abs(recount - objective) <= TOLERANCE:
            failures.append(f"the answer recounts to {recount:.17g} in Python, {objective:.17g} in grmip")

        if time_limit is not None:
            print(f"  {data} {hits}: {pool_kind} pool {len(pool)}, objective {objective:.17g} "
                  f"({values['mip_status']}), {len(chosen)} chosen, grmip solve {float(values['solve_s']):.2f} s"
                  + ("" if not failures else "  FAIL"), flush=True)
            return failures
        chosen_ref, reference, status = choose.select(tumour_covers, normal_covers, dataset.n_tumour,
                                                      beta, alpha)
        if status != "optimal":
            failures.append(f"choose.py did not reach optimality ({status})")
        exact_reference = choose.objective_of(chosen_ref, tumour_covers, normal_covers, alpha)
        if not abs(exact_reference - objective) <= TOLERANCE:
            failures.append(f"choose.py's optimum is {exact_reference:.17g}, grmip's {objective:.17g}")
        print(f"  {data} {hits}: {pool_kind} pool {len(pool)}, optimum {objective:.17g} "
              f"(choose.py {exact_reference:.17g}, scipy reports {reference:.17g}), {len(chosen)} chosen, "
              f"grmip solve {float(values['solve_s']):.2f} s" + ("" if not failures else "  FAIL"), flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, nargs="+",
                        help="training splits to check (default: every configured cohort's canonical one)")
    parser.add_argument("--hits", nargs="+", help="hit ranges (default: each cohort's configured ranges, or 3 with --data)")
    parser.add_argument("--k", type=int, default=config.GRMIP_POOL_K,
                        help=f"pool size (default {config.GRMIP_POOL_K})")
    parser.add_argument("--fp-weight", default=config.GRMIP_FP_WEIGHT,
                        help=f"the w the pool is mined at (default {config.GRMIP_FP_WEIGHT})")
    parser.add_argument("--pool", choices=("topk", "random"), default="topk",
                        help="the pool: sling's top k (default) or GR-MIP's random pool of up to k")
    parser.add_argument("--time-limit", type=float,
                        help="stop each solve after this many seconds, checking only the pool and the answer")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.time_limit is not None and not (math.isfinite(args.time_limit) and args.time_limit > 0):
        parser.error("--time-limit must be a positive number of seconds")
    for name in ("grmip", "sling"):
        if not verify.is_executable(config.BIN_DIR / name):
            sys.exit(f"error: {config.BIN_DIR / name} is not an executable file; build the release preset "
                     f"where HiGHS is installed (README.md)")

    if args.data:
        cells = [(data, hits) for data in args.data for hits in (args.hits or ["3"])]
    else:
        cells = [(config.split_directories(cohort, config.SPLIT_SEEDS[0])[0], hits)
                 for cohort, ranges in config.HIT_RANGES.items() for hits in (args.hits or ranges)]
    failed = 0
    for data, hits in cells:
        try:
            failures = check(data, hits, args.k, args.fp_weight, args.pool, args.time_limit)
        except verify.Failure as error:
            failures = [str(error)]
            print(f"  {data} {hits}: FAIL")
        for failure in failures:
            print(f"    {failure}")
        failed += bool(failures)
    print(f"{len(cells) - failed} of {len(cells)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
