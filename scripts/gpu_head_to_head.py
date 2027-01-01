# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Head-to-head timing of the GPU method vs `setcover` (greedy set cover, w = 10).

Runs both to completion on single hit sizes; replays both via `verify.py cover`
before timing (`setcover` must pass every round; GPU failures are kept and
reported since only 2 and 4 hits are exact). Every timed run must match the
replayed cover. Published GPU list sizes are scaled via `config.GPU_LIST_SCALE`
where needed (`--set`, recorded in `constants=`).

Timing boundaries:
  - All but data loading: GPU wall time - (load_s + convert_s + recount_s)
    [incl. startup, CUDA init, JIT, transfers] vs `setcover` query_s.
  - Greedy loop only: GPU `Total loop time` (0.01 s) vs `setcover` query_s - build_s.

CuPy kernel cache: cold uses a fresh empty `CUPY_CACHE_DIR` per run; warm reuses
the untimed replay run's cache (`setcover` is compiled ahead of time). `setcover`
runs pinned (`config.PIN_CORE`), page-cache evicted, single-threaded, best of
`config.REPEATS`; the GPU method runs unpinned once per cache state (`--repeats N`
sets both). Holds the benchmark lock and prints pre-flight warnings.

With `--out DIR` (requires canonical `<cohort>-train`), runs all
`config.SPLIT_SEEDS`, prints split means, and writes `head_to_head.json` and
`covers/` for `tables.py cover`.

Usage:
    .venv/bin/python scripts/gpu_head_to_head.py --cohort BRCA-train --hits 3
    .venv/bin/python scripts/gpu_head_to_head.py --cohort PRAD-train --hits 7 --out results/gpu-PRAD-7
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import config
import report
import runner
import verify

ROOT = config.ROOT
GPU_PYTHON = ROOT / ".venv-gpu" / "bin" / "python"
GPU_SCRIPT = ROOT / "scripts" / "gpu_set_cover.py"
GPU_PARAMS = ROOT / "gpu_baseline" / "params.py"
GPU_METHOD = "gpu"
SETCOVER = config.BIN_DIR / "setcover"
FP_WEIGHT = "10"  # GPU method's published weight
GPU_HITS = range(2, 10)
LOOP_RE = re.compile(r"Total loop time: ([\d.]+)s")


def run(command, env=None):
    """Runs a command under config.TIMEOUT; returns (stdout, wall seconds)."""
    start = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, env=env, timeout=config.TIMEOUT)
    except subprocess.TimeoutExpired:
        sys.exit(f"error: {' '.join(command)} timed out after {config.TIMEOUT:g} s")
    wall = time.perf_counter() - start
    if process.returncode != 0 or process.stderr:
        sys.exit(f"error: {' '.join(command)} exited with status {process.returncode}: "
                 f"{process.stderr.strip() or '(no message)'}")
    return process.stdout, wall


def summary_of(output):
    first = output.splitlines()[0] if output else ""
    return dict(field.partition("=")[::2] for field in first.split() if "=" in field)


def rounds_of(output):
    return [line for line in output.splitlines()[1:] if line.strip()]


def split_cohort(directory):
    """The configured cohort of which `directory` is a training split, or None."""
    return next((cohort for cohort in config.HIT_RANGES for seed in config.SPLIT_SEEDS
                 if config.split_directories(cohort, seed)[0] == directory), None)


def list_sizes(cohort, hits):
    """Returns (size overrides, scale %) from config.GPU_LIST_SCALE, or ({}, None)."""
    scale = config.GPU_LIST_SCALE.get((cohort, hits))
    if scale is None:
        return {}, None
    if not GPU_PARAMS.is_file():
        sys.exit(f"error: {GPU_PARAMS} not found (README.md, 'GPU method')")
    spec = importlib.util.spec_from_file_location("gpu_params", GPU_PARAMS)
    params = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(params)
    sizes = {}
    for name, value in sorted(params.PUBLISHED[hits].items()):
        if name == "w":
            continue
        if value * scale % 100:
            sys.exit(f"error: config.GPU_LIST_SCALE: {scale}% of {name} = {value} is not a whole number")
        sizes[name] = value * scale // 100
    return sizes, scale


def gpu_once(data, hits, cache, sizes):
    """One GPU run: (all-but-loading s, loop s, output)."""
    overrides = [argument for name, value in sizes.items() for argument in ("--set", f"{name}={value}")]
    with tempfile.NamedTemporaryFile("r", suffix=".log") as log:
        output, wall = run([str(GPU_PYTHON), str(GPU_SCRIPT), "--data", str(data), "--hits", str(hits),
                            "--fp-weight", FP_WEIGHT, "--log", log.name, *overrides],
                           env={**os.environ, "CUPY_CACHE_DIR": str(cache)})
        loop = LOOP_RE.findall(log.read())
    fields = summary_of(output)
    if not loop:
        sys.exit("error: the GPU method printed no 'Total loop time'")
    excluded = float(fields["load_s"]) + float(fields["convert_s"]) + float(fields["recount_s"])
    return wall - excluded, float(loop[-1]), output


def setcover_once(data, hits, max_rounds, taskset, evict):
    """One `setcover` run: (query_s, query_s - build_s, output)."""
    if evict:
        try:
            residency = runner.drop_page_cache(SETCOVER)
        except OSError as error:
            print(f"WARNING: {SETCOVER}: could not drop page cache ({error.strerror or error})", flush=True)
        else:
            if residency is not None and residency[0] > 0:
                print(f"WARNING: {SETCOVER}: {residency[0]}/{residency[1]} page-cache pages stayed resident "
                      f"after eviction", flush=True)
    output, _ = run([*taskset, str(SETCOVER), "--data", str(data), "--k", "1", "--hits", str(hits),
                     "--fp-weight", FP_WEIGHT, "--param", f"max_rounds={max_rounds}"],
                    env={**os.environ, **runner.SINGLE_THREAD})
    fields = summary_of(output)
    if fields.get("capped") != "0":
        sys.exit(f"error: setcover reports capped={fields.get('capped')}; the cover did not run to completion")
    return float(fields["query_s"]), float(fields["query_s"]) - float(fields["build_s"]), output


def replay(output, data, hits, side, required=True):
    """Replays a cover with `verify.py cover`; returns (passed, verdict). If
    required, stops unless it passes."""
    with tempfile.NamedTemporaryFile("w", suffix=".cover") as cover:
        cover.write(output)
        cover.flush()
        process = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify.py"), "cover", cover.name,
                                  "--data", str(data), "--hits", str(hits), "--fp-weight", FP_WEIGHT],
                                 capture_output=True, text=True)
    verdict = next((line for line in process.stdout.splitlines() if "problems=" in line), "")
    verdict = verdict.split(": ", 1)[-1] or process.stderr.strip()
    print(f"  {side}: {verdict}", flush=True)
    if required and process.returncode != 0:
        sys.exit(f"error: the {side} cover failed its replay; not timing it\n{process.stdout}{process.stderr}")
    return process.returncode == 0, verdict


def gpu_environment():
    """GPU hardware/driver, Python/CuPy versions, and wrapper/baseline SHA-256s."""
    def output(command):
        try:
            process = subprocess.run(command, capture_output=True, text=True)
        except OSError as error:
            return f"(not run: {error})"
        return process.stdout.strip() if process.returncode == 0 else f"(failed: {process.stderr.strip()})"
    code = sorted((ROOT / "gpu_baseline").glob("*.py")) + [GPU_SCRIPT]
    return {"gpu": output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
            "software": output([str(GPU_PYTHON), "-c", "import sys, cupy; print('python', sys.version.split()[0], "
                                                       "'cupy', cupy.__version__)"]),
            "code_sha256": {verify.relative(path): verify.sha256(path) for path in code}}


def compare(name, info, hits, sizes, repeats, taskset, evict):
    """Replays then times both methods on one split; returns (record, {side: cover})."""
    data = info["directory"]
    max_rounds = info["n_tumour"]  # each round covers >= 1 tumour sample
    times = {"warm": [], "cold": [], "ours": []}
    with tempfile.TemporaryDirectory() as warm_cache:
        print(f"{name}: replaying both covers before timing", flush=True)
        _, _, gpu_cover = gpu_once(data, hits, warm_cache, sizes)
        _, _, our_cover = setcover_once(data, hits, max_rounds, taskset, evict)
        passed, verdict = replay(gpu_cover, data, hits, "GPU method", required=False)
        replay(our_cover, data, hits, "setcover")
        for repeat in range(max(repeats.values())):
            if repeat < repeats["gpu"]:
                with tempfile.TemporaryDirectory() as cold_cache:
                    for state, cache in (("warm", warm_cache), ("cold", cold_cache)):
                        total, loop, output = gpu_once(data, hits, cache, sizes)
                        if rounds_of(output) != rounds_of(gpu_cover):
                            sys.exit("error: a timed GPU run printed a different cover from the replayed one")
                        times[state].append((total, loop))
                        print(f"  GPU method, {state}, repeat {repeat}: all but data loading {total:.3f} s, "
                              f"loop {loop:.2f} s", flush=True)
            if repeat < repeats["setcover"]:
                total, loop, output = setcover_once(data, hits, max_rounds, taskset, evict)
                if rounds_of(output) != rounds_of(our_cover):
                    sys.exit("error: a timed setcover run printed a different cover from the replayed one")
                times["ours"].append((total, loop))
                print(f"  setcover, repeat {repeat}: query_s {total * 1e3:.3f} ms, "
                      f"loop {loop * 1e3:.3f} ms", flush=True)
    record = {
        "cohort": name, "cohort_sha256": info["sha256"], "max_rounds": max_rounds,
        "rounds": {"gpu": len(rounds_of(gpu_cover)), "setcover": len(rounds_of(our_cover))},
        "gpu_certified": int(summary_of(gpu_cover)["certified"]),
        "replay": "passed" if passed else "failed", "verdict": verdict,
        "times": {state: [{"total_s": total, "loop_s": loop} for total, loop in runs]
                  for state, runs in times.items()},
    }
    return record, {"gpu": gpu_cover, "setcover": our_cover}


def print_table(label, splits, repeats, scale):
    """Prints the Markdown head-to-head table (means of per-split best runs)."""
    best = report.head_to_head(splits)

    def total(field, side):
        return sum(split[field][side] for split in splits)

    optimal = sum(split["replay"] == "passed" for split in splits)
    mean = f"; times are means over the {len(splits)} splits" if len(splits) > 1 else ""
    print()
    print(f"| {label}, w = {FP_WEIGHT}, greedy to completion (GPU method {total('rounds', 'gpu')} rounds, "
          f"{sum(split['gpu_certified'] for split in splits)} certified by its own check, "
          f"{optimal} of {len(splits)} covers optimal in every round"
          f"{f', list sizes at {scale}%' if scale is not None else ''}; `setcover` {total('rounds', 'setcover')} "
          f"rounds, optimal in every round; best of {repeats['setcover']} for `setcover` and {repeats['gpu']} for "
          f"the GPU method{mean}) | cold | warm |")
    print("|---|---|---|")
    for boundary, text, digits in (("total", "all but data loading", 3), ("loop", "greedy loop alone", 2)):
        print(f"| GPU method - {text} | {best['cold'][boundary]:.{digits}f} s | "
              f"{best['warm'][boundary]:.{digits}f} s |")
    for boundary, text in (("total", "`setcover`, one CPU core - all but data loading"),
                           ("loop", "`setcover` - greedy loop alone")):
        ours = f"{best['ours'][boundary] * 1e3:.3f} ms"
        print(f"| {text} | {ours} | {ours} |")
    for boundary, text in (("total", "all but data loading"), ("loop", "greedy loop alone")):
        print(f"| ratio, {text} | {best['cold'][boundary] / best['ours'][boundary]:,.0f}x | "
              f"{best['warm'][boundary] / best['ours'][boundary]:,.0f}x |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", default="BRCA-train", help="dataset directory under data/ (default BRCA-train)")
    parser.add_argument("--hits", type=int, default=3, choices=GPU_HITS, metavar="H",
                        help="one hit size from 2 to 9 (default 3)")
    parser.add_argument("--repeats", type=int, default=None,
                        help=f"timed runs per side and cache state (default: {config.repeats('setcover')} for "
                             f"setcover and {config.repeats(GPU_METHOD)} for the GPU method)")
    parser.add_argument("--no-wait", action="store_true", help="fail instead of waiting for the benchmark lock")
    parser.add_argument("--out", type=Path,
                        help="new or empty directory to record the comparison in, on every split of the cohort, "
                             "for the set cover table")
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be at least 1")
    repeats = {"gpu": args.repeats or config.repeats(GPU_METHOD),
               "setcover": args.repeats or config.repeats("setcover")}
    sizes, scale = list_sizes(split_cohort(config.DATA_DIR / args.cohort), args.hits)
    names = [args.cohort]
    base = None
    if args.out:
        base = next((cohort for cohort in config.HIT_RANGES
                     if config.split_directories(cohort, config.SPLIT_SEEDS[0])[0] == config.DATA_DIR / args.cohort),
                    None)
        if base is None:
            parser.error("with --out, --cohort must be the canonical training split of a cohort in "
                         f"config.HIT_RANGES ({', '.join(f'{cohort}-train' for cohort in config.HIT_RANGES)})")
        if args.out.exists() and any(args.out.iterdir()):
            parser.error(f"{args.out} is not empty; choose another --out")
        names = runner.cover_cohorts(base)
    for path in (GPU_PYTHON, SETCOVER):
        if not verify.is_executable(path):
            sys.exit(f"error: {path} is not an executable file (README.md, 'GPU method')")

    lock = runner.acquire_lock(not args.no_wait)
    started = runner.now()
    splits = []
    try:
        cohorts = {name: runner.cohort_info(name) for name in names}
        cpu = runner.cpu_state(config.PIN_CORE)
        builds = {"build": runner.build_info(config.BIN_DIR)}
        warnings = runner.preflight(cpu, builds, {("build", "setcover"): SETCOVER}, cohorts)
        if config.build_is_portable(builds["build"]):
            warnings.append(f"{config.BIN_DIR} was built with {config.NO_SIMD_FLAG}; "
                            f"the GPU head-to-head uses the hand-written SIMD build")
        evict = runner.has_fadvise_dontneed()
        if evict:
            warnings += runner.sync_executables([SETCOVER])
            if runner._load_mincore() is None:
                warnings.append("libc mincore is unavailable; cannot verify whether evicted executable pages "
                                "stay resident")
        else:
            warnings.append("posix_fadvise(POSIX_FADV_DONTNEED) is unavailable; setcover keeps its page-cache placement")
        for warning in warnings:
            print(f"WARNING: {warning}", flush=True)
        taskset = ["taskset", "-c", str(config.PIN_CORE)] if shutil.which("taskset") else []

        print(f"{args.hits} hits, w = {FP_WEIGHT}, on {len(names)} training cohort{'s' if len(names) > 1 else ''}",
              flush=True)
        if sizes:
            print(f"GPU method's list sizes scaled to {scale}% of the published ones: "
                  + ", ".join(f"{name} = {value}" for name, value in sizes.items()), flush=True)
        for seed, name in zip(config.SPLIT_SEEDS, names):
            split, covers = compare(name, cohorts[name], args.hits, sizes, repeats, taskset, evict)
            if args.out:
                (args.out / "covers").mkdir(parents=True, exist_ok=True)
                paths = {side: f"covers/{side}_{name.replace('/', '_')}.txt" for side in covers}
                for side, cover in covers.items():
                    (args.out / paths[side]).write_text(cover)
                split = {"seed": seed, **split, "covers": paths}
            splits.append(split)
    finally:
        runner.release_lock(lock)

    label = f"{base} at {args.hits} hits, {len(splits)} training splits" if base else f"{args.cohort}, {args.hits} hits"
    print_table(label, splits, repeats, scale)

    if args.out:
        record = {
            "experiment": "gpu-head-to-head", "command": sys.argv, "started": started, "finished": runner.now(),
            "base_cohort": base, "hits": args.hits, "fp_weight": FP_WEIGHT, "repeats": repeats,
            "gpu_list_scale": scale, "gpu_list_sizes": sizes,
            "cpu": cpu, "core": config.PIN_CORE if taskset else "", "builds": builds,
            "setcover_sha256": verify.sha256(SETCOVER), "gpu": gpu_environment(), "warnings": warnings,
            "splits": splits,
        }
        (args.out / "head_to_head.json").write_text(json.dumps(record, indent=1) + "\n")
        failed = [split["cohort"] for split in splits if split["replay"] != "passed"]
        print(f"\nwrote {args.out / 'head_to_head.json'}; the GPU method's covers on "
              f"{len(splits) - len(failed)} of {len(splits)} splits replayed optimal"
              + (f" (failed: {', '.join(failed)})" if failed else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
