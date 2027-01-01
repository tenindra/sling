# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Validate a runner output directory and reduce rows to one point per configuration.

Directory layout:
  plan.json       planned runs written at start
  rows.csv        one row per timed run (config, binary/build/cohort digests, CPU state, timing, stats, score digest)
  runs/           per-invocation machine, build, and warning JSON records
  baseline-copy/  (ab) distinct-file copy of baseline executables for the noise floor
  answers/        (cover, simd-cover, pool) first successful run stdout per config (answer_path)
  replays.csv     (cover, simd-cover) round-by-round exact top-1 replay verdicts
  summary.csv     one reduced point (min timed_s) per config, written by this script

Validation requires exact planned run counts, no failed or unparseable rows,
uniform binary/build/cohort digests within each group, matching score digests
across arms/methods of the same ANSWER_KINDS (top-k or cover; selections depend
on pool so are compared only across arms), and matching kept answers where
enabled. Timeouts are valid results, not failures.

Usage:
    .venv/bin/python scripts/results.py DIR
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Aliased to avoid shadowing `config` parameters in this module.
from config import exclusion as exclusion_of

# Non-top-k answer kinds: cross-method agreement applies within a kind, except
# selections, which depend on the candidate pool.
ANSWER_KINDS = {"setcover": "cover", "grmip": "selection"}

FIELDS = [
    "run_id", "experiment", "arm", "cohort", "cohort_sha256", "method", "params", "hits", "k",
    "weight", "fp_weight", "repeat", "binary", "binary_sha256", "build_fingerprint", "git_commit",
    "git_dirty", "host", "cpu_model", "governor", "boost", "core", "status", "exit_status",
    "error", "timed_s", "query_s", "load_s", "index_s", "results", "answer_sha256", "stats",
]
# Per-arm configuration key (rows add `repeat`).
CONFIG_FIELDS = ["cohort", "method", "params", "hits", "k", "weight"]
# Cross-method query key (augmented with config.exclusion(params)).
QUERY_FIELDS = ["cohort", "hits", "k", "weight"]
SUMMARY_FIELDS = [
    "experiment", "arm", *CONFIG_FIELDS, "fp_weight", "runs", "timeouts", "best_s", "index_s",
    "results", "answer_sha256", "stats",
]
STATUSES = ("ok", "timeout", "error")
HEX_DIGITS = frozenset("0123456789abcdef")
# Problems listed before the rest are counted.
SHOWN_PROBLEMS = 20


def is_nonneg_float(text):
    try:
        value = float(text)
    except ValueError:
        return False
    return math.isfinite(value) and value >= 0


def is_sha256(text):
    return len(text) == 64 and all(char in HEX_DIGITS for char in text)


def config_key(row):
    return tuple(str(row[field]) for field in CONFIG_FIELDS)


def score_digest(scores):
    """SHA-256 of sorted scores formatted with repr()."""
    return hashlib.sha256("\n".join(map(repr, sorted(scores))).encode()).hexdigest()


def answer_digest(path):
    """score_digest of a saved answer file (skipping the summary header line)."""
    lines = Path(path).read_text().splitlines()[1:]
    return score_digest(float(line.split()[0]) for line in lines if line.strip())


def answer_path(directory, arm, config):
    """Path answers/<arm>/<cohort>/<method>_h<hits>_k<k>_w<weight>[_<params>].txt."""
    params = config["params"] if isinstance(config["params"], str) else " ".join(config["params"])
    name = f"{config['method']}_h{config['hits']}_k{config['k']}_w{config['weight']}"
    if params:
        name += "_" + params.replace(" ", "_")
    return Path(directory) / "answers" / arm / config["cohort"] / f"{name}.txt"


def planned_runs(plan):
    """{(arm, config key, repeat)} for every run the plan asks for."""
    runs = set()
    for config in plan["configurations"]:
        key = config_key({**config, "params": " ".join(config["params"])})
        for arm in plan["arms"]:
            for repeat in range(plan["repeats"][config["method"]]):
                runs.add((arm, key, str(repeat)))
    return runs


def read_rows(directory):
    path = Path(directory) / "rows.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            sys.exit(f"error: {path} does not have the expected columns")
        rows = list(reader)
    for number, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            sys.exit(f"error: {path} line {number}: wrong number of columns")
    return rows


def read_plan(directory):
    path = Path(directory) / "plan.json"
    if not path.exists():
        sys.exit(f"error: {path} does not exist")
    return json.loads(path.read_text())


def check(directory):
    """Validate directory and return (plan, rows), or print problems and exit 1."""
    plan, rows = read_plan(directory), read_rows(directory)
    problems = []
    expected = planned_runs(plan)
    expected_weights = {
        config_key({**c, "params": " ".join(c["params"])}): str(c["fp_weight"])
        for c in plan["configurations"] if "fp_weight" in c
    }
    seen = set()
    for number, row in enumerate(rows, 2):
        where = f"rows.csv line {number}"
        ckey = config_key(row)
        key = (row["arm"], ckey, row["repeat"])
        if row["experiment"] != plan["experiment"]:
            problems.append(f"{where}: experiment {row['experiment']!r}, not {plan['experiment']!r}")
        if key not in expected:
            problems.append(f"{where}: not in the plan: {key}")
        elif ckey in expected_weights and row["fp_weight"] != expected_weights[ckey]:
            problems.append(f"{where}: fp_weight {row['fp_weight']!r}, expected {expected_weights[ckey]!r}")
        if key in seen:
            problems.append(f"{where}: repeats an earlier run: {key}")
        seen.add(key)
        if row["status"] not in STATUSES:
            problems.append(f"{where}: unknown status {row['status']!r}")
        elif row["status"] == "error":
            problems.append(f"{where}: the run failed: {row['error']}")
        elif row["status"] == "ok":
            if row["exit_status"] != "0":
                problems.append(f"{where}: status is ok with exit_status {row['exit_status']!r}")
            if not is_nonneg_float(row["timed_s"]):
                problems.append(f"{where}: timed_s {row['timed_s']!r} is not a time")
            for field in ("query_s", "load_s", "index_s"):
                if row[field] and not is_nonneg_float(row[field]):
                    problems.append(f"{where}: {field} {row[field]!r} is not a time")
            if not (row["results"].isascii() and row["results"].isdigit()):
                problems.append(f"{where}: results {row['results']!r} is not a count")
            if not is_sha256(row["answer_sha256"]):
                problems.append(f"{where}: invalid answer checksum {row['answer_sha256']!r}")
    missing = sorted(expected - seen)
    problems += [f"missing run: {key}" for key in missing]
    for group_fields, column, what in ((("arm", "method"), "binary_sha256", "executables"),
                                       (("arm",), "build_fingerprint", "builds"),
                                       (("cohort",), "cohort_sha256", "versions of the cohort files")):
        values = defaultdict(set)
        for row in rows:
            values[tuple(row[field] for field in group_fields)].add(row[column])
        problems += [f"{' '.join(group)}: runs used {len(found)} different {what}"
                     for group, found in values.items() if len(found) > 1]
    answers = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if row["status"] == "ok":
            answers[config_key(row)][row["answer_sha256"]].add(row["arm"])
    for key, found in answers.items():
        if len(found) > 1:
            arms = "; ".join(", ".join(sorted(arms)) for arms in found.values())
            problems.append(f"{key}: runs returned {len(found)} different score lists (by arm: {arms})")
    # Cross-method agreement within each kind (top-k and cover, excl. pool-dependent
    # selections); configs whose own runs disagree were reported above.
    by_query = defaultdict(lambda: defaultdict(set))
    for key, found in answers.items():
        config = dict(zip(CONFIG_FIELDS, key))
        kind = ANSWER_KINDS.get(config["method"], "top-k")
        if len(found) == 1 and kind != "selection":
            run = f"{config['method']}{' ' + config['params'] if config['params'] else ''}"
            query = (*(config[field] for field in QUERY_FIELDS), exclusion_of(config["params"]))
            by_query[(kind, *query)][next(iter(found))].add(run)
    for (kind, *key), found in by_query.items():
        if len(found) > 1:
            runs = "; ".join(", ".join(sorted(runs)) for runs in found.values())
            fields = [*QUERY_FIELDS, "exclude"]
            problems.append(f"{' '.join(f'{name}={value}' for name, value in zip(fields, key) if value != '')}: "
                            f"{'covers' if kind == 'cover' else 'methods'} returned {len(found)} different "
                            f"score lists ({runs})")
    if plan.get("answers"):
        kept = {}
        for row in rows:
            if row["status"] == "ok":
                kept.setdefault((row["arm"], config_key(row)), row)
        for (arm, _), row in kept.items():
            path = answer_path(directory, arm, row)
            if not path.is_file():
                problems.append(f"{path}: missing; its configuration has a successful run")
                continue
            try:
                digest = answer_digest(path)
            except (ValueError, IndexError):
                problems.append(f"{path}: does not parse as an output file")
                continue
            if digest != row["answer_sha256"]:
                problems.append(f"{path}: its scores are not those its configuration's runs returned")
    if problems:
        for problem in problems[:SHOWN_PROBLEMS]:
            print(f"error: {problem}", file=sys.stderr)
        if len(problems) > SHOWN_PROBLEMS:
            print(f"error: and {len(problems) - SHOWN_PROBLEMS} more", file=sys.stderr)
        sys.exit(1)
    return plan, rows


def reduce(rows):
    """One point per (arm, configuration): the best of its completed runs."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["arm"], config_key(row))].append(row)
    points = []
    for (arm, _), group in groups.items():
        done = [row for row in group if row["status"] == "ok"]
        best = min(done, key=lambda row: float(row["timed_s"])) if done else None
        first = group[0]
        points.append({
            "experiment": first["experiment"], "arm": arm,
            **{field: first[field] for field in CONFIG_FIELDS}, "fp_weight": first["fp_weight"],
            "runs": len(group), "timeouts": sum(row["status"] == "timeout" for row in group),
            "best_s": best["timed_s"] if best else "", "index_s": best["index_s"] if best else "",
            "results": best["results"] if best else "",
            "answer_sha256": best["answer_sha256"] if best else "", "stats": best["stats"] if best else "",
        })
    return points


def write_summary(directory, points):
    with open(Path(directory) / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(points)


def counters(stats):
    """Return non-timing summary fields (excluding *_s)."""
    fields = dict(item.split("=", 1) for item in stats.split())
    return {key: value for key, value in fields.items() if not key.endswith("_s")}


def print_points(points):
    for point in points:
        best = f"{float(point['best_s']) * 1e3:.3f} ms" if point["best_s"] else "no completed run"
        timeouts = f", {point['timeouts']} timeouts" if point["timeouts"] else ""
        arm = f" [{point['arm']}]" if point["arm"] != "build" else ""
        print(f"{point['cohort']} {point['method']}{' ' + point['params'] if point['params'] else ''} "
              f"hits={point['hits']} k={point['k']} w={point['weight']}{arm}: {best}{timeouts}")


def print_ab(points):
    """Print after/before and copy/baseline ratios per config with symmetric noise floor max(r, 1/r)."""
    by_config = defaultdict(dict)
    for point in points:
        by_config[config_key(point)][point["arm"]] = point
    rows = []
    for key, arms in by_config.items():
        base, again, cand = (arms[arm] for arm in ("baseline", "baseline-again", "candidate"))
        if not (base["best_s"] and again["best_s"] and cand["best_s"]):
            rows.append((key, None, None, "a timeout leaves no ratio"))
            continue
        base_counters, cand_counters = counters(base["stats"]), counters(cand["stats"])
        changed = sorted(name for name in base_counters.keys() | cand_counters.keys()
                         if base_counters.get(name) != cand_counters.get(name))
        note = f"counters changed: {', '.join(changed)}" if changed else "counters unchanged"
        before, again_s = float(base["best_s"]), float(again["best_s"])
        if before == 0 or again_s == 0:
            rows.append((key, None, None, f"a zero timing leaves no ratio; {note}"))
            continue
        rows.append((key, again_s / before, float(cand["best_s"]) / before, note))
    noise = [self_ratio for _, self_ratio, _, _ in rows if self_ratio is not None]
    high = max(max(ratio, 1 / ratio) for ratio in noise) if noise else None
    low = 1 / high if noise else None
    for (cohort, method, params, hits, k, weight), self_ratio, ratio, note in rows:
        name = f"{cohort} {method}{' ' + params if params else ''} hits={hits} k={k} w={weight}"
        if ratio is None:
            print(f"{name}: {note}")
            continue
        outside = " OUTSIDE the noise floor" if not low <= ratio <= high else ""
        print(f"{name}: after / before {ratio:.3f} (copy / baseline {self_ratio:.3f}){outside}; {note}")
    if noise:
        print(f"noise floor (largest deviation of the baseline from its copy, over {len(noise)} "
              f"configurations): {low:.3f} to {high:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="runner output directory")
    args = parser.parse_args()
    plan, rows = check(args.directory)
    points = reduce(rows)
    write_summary(args.directory, points)
    if plan["experiment"] == "ab":
        print_ab(points)
    else:
        print_points(points)
    print(f"{len(rows)} runs, {len(points)} points; wrote {args.directory / 'summary.csv'}")


if __name__ == "__main__":
    main()
