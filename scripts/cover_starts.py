# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Build greedy set covers starting from each of sling's top combinations.

For each (cohort, hits) in config.FIGURE_HITS, mines the top config.DEFAULT_K
combinations at config.DEFAULT_FP_WEIGHT, removes each combination's covered
tumours, and finishes the cover with `setcover` (rank 1 = standard cover).
Untimed. Before writing DIR/cover_starts.json (for plot.py), recounts every
start combination, replays all remaining rounds via verify.py cover, and checks
rank 1 against whole-cohort `setcover`. Each cover entry is [score, residual_tp,
fp, gene_ids], alongside cohort checksums, build metadata, and warnings.

Usage:
    .venv/bin/python scripts/cover_starts.py --out results/cover-starts
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import config
import runner
import verify

SLING = config.BIN_DIR / "sling"
SETCOVER = config.BIN_DIR / "setcover"


def query(data, hits, k):
    return verify.Query(str(data), hits, k, config.DEFAULT_FP_WEIGHT, config.DEFAULT_FP_WEIGHT)


def set_cover(data, hits, n_tumour):
    """Run setcover to completion (each round covers >= 1 tumour, so n_tumour rounds suffice)."""
    return verify.run(SETCOVER, query(data, hits, 1), [f"max_rounds={n_tumour}"])


def replay(lines, data, hits, label):
    """Exit unless every round in lines is exact top-1 on residual data."""
    with tempfile.NamedTemporaryFile("w", suffix=".cover") as cover:
        cover.write("\n".join([f"hits={hits} fp_weight={config.DEFAULT_FP_WEIGHT}", *lines]) + "\n")
        cover.flush()
        process = subprocess.run([sys.executable, str(Path(verify.__file__)), "cover", cover.name,
                                  "--data", str(data), "--oracle", str(SLING)], capture_output=True, text=True)
    if process.returncode != 0:
        sys.exit(f"error: {label} failed its replay\n{process.stdout}{process.stderr}")


def covers_by_start(cohort, hits, data):
    """Build and verify a greedy cover starting from each of the top DEFAULT_K combinations."""
    dataset = verify.Dataset(cohort)
    tumours = (data / "tumour.txt").read_text().splitlines()
    top = query(data, hits, config.DEFAULT_K)
    starts = verify.parse_results(verify.run(SLING, top, []))
    problems = verify.check_answer(dataset, top, starts)
    if problems:
        sys.exit(f"error: {top.describe()}: " + "; ".join(problems))
    covers = []
    with tempfile.TemporaryDirectory() as directory:
        left = Path(directory)
        for name in ("genes.txt", "normal.txt"):
            shutil.copy(data / name, left / name)
        for rank, start in enumerate(starts, 1):
            covered = (1 << dataset.n_tumour) - 1
            for gene in start[3]:
                covered &= dataset.tumour[gene]
            (left / "tumour.txt").write_text(
                "".join(f"{line}\n" for i, line in enumerate(tumours) if not covered >> i & 1))
            rest = set_cover(left, hits, dataset.n_tumour)
            replay(rest, left, hits, f"{cohort}: the cover from rank {rank}")
            covers.append([start, *verify.parse_results(rest)])
    if covers[0] != verify.parse_results(set_cover(data, hits, dataset.n_tumour)):
        sys.exit(f"error: {cohort}: the cover from rank 1 is not the cover setcover builds on the whole cohort")
    return covers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, metavar="DIR", help="new or empty output directory")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; choose another --out")
    for path in (SLING, SETCOVER):
        if not verify.is_executable(path):
            sys.exit(f"error: {path} is not an executable file; build it first (README.md)")

    started = runner.now()
    build = runner.build_info(config.BIN_DIR)
    infos = {cohort: runner.cohort_info(cohort) for cohort in config.FIGURE_HITS}
    warnings = runner.preflight(runner.cpu_state(config.PIN_CORE), {"build": build},
                                {("build", path.name): path for path in (SLING, SETCOVER)}, infos)
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)
    cohorts = {}
    for cohort, hits in config.FIGURE_HITS.items():
        try:
            covers = covers_by_start(cohort, hits, infos[cohort]["directory"])
        except verify.Failure as error:
            sys.exit(f"error: {cohort}: {error}")
        sizes = [len(cover) for cover in covers]
        print(f"{cohort}, {hits} hits: {len(covers)} covers of {min(sizes)} to {max(sizes)} combinations "
              f"({sizes[0]} from rank 1), every replay passed", flush=True)
        cohorts[cohort] = {"hits": hits, "sha256": infos[cohort]["sha256"], "covers": covers}
    record = {
        "experiment": "cover-starts", "command": sys.argv, "started": started, "finished": runner.now(),
        "k": config.DEFAULT_K, "fp_weight": config.DEFAULT_FP_WEIGHT, "build": build,
        "binaries_sha256": {path.name: verify.sha256(path) for path in (SLING, SETCOVER)},
        "warnings": warnings, "cohorts": cohorts,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cover_starts.json").write_text(json.dumps(record) + "\n")
    print(f"wrote {args.out / 'cover_starts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
