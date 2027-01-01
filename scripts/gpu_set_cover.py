# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Runs the GPU greedy set cover (Bai et al., SC26) in `setcover` output format.

Expects `gpu_baseline/` (not distributed) containing `test_<h>h.py` (`read_data`,
`run`) and `params.py` (published weight and list sizes, passed as keyword args).
Prints a `key=value` summary line, then `score tp fp gene...` in selection order
(residual TP, full FP) for `scripts/verify.py cover`.

Exactness tiers (reported in summary, not enforced):
  - `exact` (2, 4 hits): no candidate cut; every round is optimal.
  - `self-checking` (3, 5..9 hits): cuts candidate lists and checks each round;
    failed checks warn and keep the answer (`certified` / `round_certified`).
    Published 7- and 9-hit scripts check against 0 instead of the cut bound;
    `gpu_baseline/` is expected to carry that bound fix.

Timing fields excluded by callers (`gpu_head_to_head.py`): `load_s` (`read_data`),
`convert_s` (writing and deleting the packed input), and `recount_s` (host copy
and FP recount). Sample counts come from `read_data()`'s matrices to avoid extra
reads inside wall time. `--fp-weight` must be an integer >= 0 (default 10).
`--from-log` rebuilds completed rounds of a killed run from `--log` (`partial=1`).

Usage:
    .venv-gpu/bin/python scripts/gpu_set_cover.py --data data/BRCA-train --hits 3 > cover.txt
    .venv-gpu/bin/python scripts/gpu_set_cover.py --data data/BRCA-train --hits 7 --log h7.log > cover.txt
    .venv-gpu/bin/python scripts/gpu_set_cover.py --data data/BRCA-train --hits 9 --from-log h9.log > partial.txt
"""

import argparse
import contextlib
import importlib
import io
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GPU_DIR = ROOT / "gpu_baseline"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from to_gpu_format import convert  # noqa: E402

# Default weight used when building --help without `gpu_baseline/` installed.
DEFAULT_FP_WEIGHT = 10


def load_gpu_params():
    """Imports `gpu_baseline/params.py` if present, else returns None."""
    if not (GPU_DIR / "params.py").is_file():
        return None
    if str(GPU_DIR) not in sys.path:
        # test_<h>h.py imports `params` as a sibling module.
        sys.path.insert(0, str(GPU_DIR))
    return importlib.import_module("params")


EXACTNESS = {2: "exact", 3: "self-checking", 4: "exact", 5: "self-checking",
             6: "self-checking", 7: "self-checking", 8: "self-checking", 9: "self-checking"}

INT_RE = re.compile(r"-?[0-9]+")

# Stdout markers for per-round selection and optimality checks across hit sizes.
ITERATION_MARK = "=== Iteration "
SELECTED_MARK = "Removing "
CERTIFIED_MARK = "globally optimal"
WARNING_MARK = "WARNING"
REMOVED_RE = re.compile(r"Removing (\d+) tumors(?:,| \()\s*(\d+) normals")
GENES_RE = re.compile(r"genes \[(.*?)\]|indices ([\d,]+) are all 1|genes (\d+(?:,\d+)+) are all 1")


class Tee:
    """Mirrors writes to a buffer and optional log file, flushing every write
    so a killed run retains completed rounds."""

    def __init__(self, buffer, log):
        self.buffer, self.log = buffer, log

    def write(self, text):
        self.buffer.write(text)
        if self.log is not None:
            self.log.write(text)
            self.log.flush()
        return len(text)

    def flush(self):
        self.buffer.flush()
        if self.log is not None:
            self.log.flush()


def covered(matrix, genes):
    present = np.ones(matrix.shape[1], dtype=bool)
    for gene in genes:
        present &= matrix[gene].astype(bool)
    return int(present.sum())


def selected_blocks(text):
    return [block for block in text.split(ITERATION_MARK)[1:] if SELECTED_MARK in block]


def certified(block):
    return CERTIFIED_MARK in block and WARNING_MARK not in block


def run_cover(data, hits, log_path, settings):
    """Runs `test_<hits>h.run()` on `data` with `settings`, returning results,
    excluded timings (load_s, convert_s, recount_s copy part), certification
    flags/warnings, copied normal matrix, and sample counts."""
    scratch = tempfile.TemporaryDirectory()
    convert_s = 0.0
    try:
        packed = Path(scratch.name) / "packed.txt"
        start = time.perf_counter()
        convert(data, packed)
        convert_s += time.perf_counter() - start

        module = importlib.import_module(f"test_{hits}h")
        elapsed = []
        recount_elapsed = []
        saved_normal = []
        counts = []
        original = module.read_data

        def timed_read(path):
            start = time.perf_counter()
            matrices = original(path)
            elapsed.append(time.perf_counter() - start)
            copy_start = time.perf_counter()
            saved_normal.append(matrices[1].copy())
            # Both matrices are gene by sample.
            counts.append((matrices[0].shape[1], matrices[1].shape[1]))
            recount_elapsed.append(time.perf_counter() - copy_start)
            return matrices

        module.read_data = timed_read
        output = io.StringIO()
        log = open(log_path, "w") if log_path is not None else None
        try:
            with contextlib.redirect_stdout(Tee(output, log)):
                results = module.run(str(packed), **settings)
        finally:
            module.read_data = original
            if log is not None:
                log.close()

        blocks = selected_blocks(output.getvalue())
        warnings = sum(WARNING_MARK in block for block in blocks)
        if EXACTNESS[hits] == "exact":
            flags = [1] * len(results)  # no candidate cut, so exact by construction
        else:
            flags = [int(certified(block)) for block in blocks]
        if len(flags) != len(results):
            sys.exit(f"error: parsed {len(flags)} selected rounds from the method's output, "
                     f"but its run() returned {len(results)}")
        if saved_normal:
            normal = saved_normal[0]
            n_tumour, n_normal = counts[0]
        else:
            copy_start = time.perf_counter()
            tumour, normal = original(str(packed))
            n_tumour, n_normal = tumour.shape[1], normal.shape[1]
            recount_elapsed.append(time.perf_counter() - copy_start)
    finally:
        # Temp-file deletion undoes conversion, so include it in convert_s.
        start = time.perf_counter()
        scratch.cleanup()
        convert_s += time.perf_counter() - start
    return {"results": results, "load_s": sum(elapsed), "convert_s": convert_s,
            "recount_s": sum(recount_elapsed), "flags": flags, "warnings": warnings,
            "normal": normal, "n_tumour": n_tumour, "n_normal": n_normal}


def rounds_from_log(path, hits, weight):
    """Rebuilds (score, tp, fp, genes) and certification flags from a streamed log."""
    if not Path(path).is_file():
        sys.exit(f"error: {path} not found")
    rounds, flags = [], []
    for block in selected_blocks(Path(path).read_text()):
        removed, genes = REMOVED_RE.search(block), GENES_RE.search(block)
        if not removed or not genes:
            sys.exit(f"error: {path}: cannot read the counts or genes of a 'Removing' line")
        text = next(group for group in genes.groups() if group)
        ids = [int(g) for g in re.findall(r"\d+", re.sub(r"np\.int64\((\d+)\)", r"\1", text))]
        if len(ids) != hits:
            sys.exit(f"error: {path}: a round selected {len(ids)} genes, not {hits}")
        tp, fp = int(removed.group(1)), int(removed.group(2))
        rounds.append((tp - weight * fp, tp, fp, ids))
        flags.append(1 if EXACTNESS[hits] == "exact" else int(certified(block)))
    return rounds, flags


def sample_counts(data):
    return tuple(len((data / f"{kind}.txt").read_text().splitlines()) for kind in ("tumour", "normal"))


def print_cover(summary, rounds):
    print(" ".join(f"{key}={value}" for key, value in summary.items()))
    for score, tp, fp, genes in rounds:
        print(f"{score:.17g} {tp} {fp} " + " ".join(str(g) for g in genes))


def main():
    params = load_gpu_params()
    published_w = params.PUBLISHED_W if params is not None else DEFAULT_FP_WEIGHT

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="dataset directory")
    parser.add_argument("--hits", type=int, required=True,
                        help=f"one hit size in {sorted(EXACTNESS)}")
    parser.add_argument("--fp-weight", type=int, default=published_w,
                        help=f"integer w >= 0 in TP - w * FP (default {published_w}, the published one)")
    parser.add_argument("--log", type=Path, default=None,
                        help="also write everything the method prints to this file, as it prints it")
    parser.add_argument("--from-log", type=Path, default=None, metavar="LOG",
                        help="run nothing; print the rounds a killed run completed, rebuilt from its --log")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a list or chunk size, e.g. top_k_2h=10000 (repeatable; "
                             "recorded as constants= in the summary line)")
    args = parser.parse_args()

    if params is None:
        sys.exit(f"error: {GPU_DIR}/params.py not found; this script runs the GPU method's own code, "
                 f"which is not distributed with this repository")

    if args.hits not in EXACTNESS:
        parser.error(f"--hits {args.hits}: the method has scripts for {sorted(EXACTNESS)} hits only")
    if not all((args.data / f"{kind}.txt").is_file() for kind in ("genes", "tumour", "normal")):
        parser.error(f"--data {args.data}: needs genes.txt, tumour.txt, and normal.txt")

    overrides = {"w": args.fp_weight}
    for item in args.set:
        name, sep, value = item.partition("=")
        if not sep or not INT_RE.fullmatch(value):
            parser.error(f"--set {item}: expected NAME=<integer>")
        overrides[name] = int(value)
    try:
        settings = params.resolve(args.hits, overrides)
    except params.ParameterError as error:
        parser.error(str(error))
    weight = settings["w"]

    if args.from_log is not None:
        n_tumour, n_normal = sample_counts(args.data)
        rounds, flags = rounds_from_log(args.from_log, args.hits, weight)
        summary = {"results": len(rounds), "rounds": len(rounds), "capped": 0, "partial": 1,
                   "tumours_covered": sum(r[1] for r in rounds), "tumours_total": n_tumour,
                   "normals_total": n_normal, "hits": args.hits, "fp_weight": weight,
                   "exactness": EXACTNESS[args.hits],
                   "constants": params.delta(args.hits, settings) or "published",
                   "certified": sum(flags), "round_certified": ",".join(map(str, flags))}
        print_cover(summary, rounds)
        return 0

    run = run_cover(args.data, args.hits, args.log, settings)
    n_tumour, n_normal = run["n_tumour"], run["n_normal"]
    # Recount FP on host: GPU counts use float16 (exact only up to 2048).
    recount_start = time.perf_counter()
    rounds, disagreements = [], 0
    for selected in run["results"]:
        genes = [int(g) for g in selected["genes"]]
        tp, fp = int(selected["removed"]), int(selected["normals_covered"])
        if fp != covered(run["normal"], genes) or int(selected["score"]) != tp - weight * fp:
            disagreements += 1
        rounds.append((tp - weight * fp, tp, fp, genes))
    recount_s = run["recount_s"] + (time.perf_counter() - recount_start)

    flags = run["flags"]
    summary = {"load_s": f"{run['load_s']:.9f}", "convert_s": f"{run['convert_s']:.9f}",
               "recount_s": f"{recount_s:.9f}",
               "results": len(rounds), "rounds": len(rounds), "capped": 0,
               "tumours_covered": sum(r[1] for r in rounds), "tumours_total": n_tumour,
               "normals_total": n_normal, "hits": args.hits, "fp_weight": weight,
               "exactness": EXACTNESS[args.hits],
               "constants": params.delta(args.hits, settings) or "published",
               "certified": sum(flags), "warnings": run["warnings"],
               "round_certified": ",".join(map(str, flags)),
               "recount_disagreements": disagreements}
    print_cover(summary, rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
