# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Writes experiment tables (Markdown, CSV, and provenance text) via report.py.

`index` tabulates dataset/index sizes and build times (1x from vary-k, >1x from
scale). `cover` tabulates greedy set cover and GR-MIP across splits, plus GPU
comparisons and `gpu-speedup.md` when `--gpu` directories are given; every
answer is recounted on its training split and scored on its test split
(`setcover` replays must pass; GPU replays are reported either way).

Output paths and `--draft` follow plot.py (`index-stats`, `cover-setcover`,
`gpu-speedup`, with CSVs and provenance under `tables/`). Before writing,
representative times and canonical-split MCCs are independently cross-checked
against raw `rows.csv`, GPU records, and split files.

Usage:
    .venv/bin/python scripts/tables.py index results/vary-k results/scale
    .venv/bin/python scripts/tables.py cover results/cover --gpu results/gpu-BRCA-3 results/gpu-PRAD-7
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import config
import report
import results
import runner


def places(value):
    """Decimal places for 3 significant figures without scientific notation."""
    return 0 if value >= 100 else 1 if value >= 10 else 2 if value >= 1 else 3


def milliseconds(seconds):
    if seconds in ("", None):
        return ""
    value = float(seconds) * 1000
    return f"{value:.{places(value)}f}"


def megabytes(size):
    value = size / 1e6
    return f"{value:,.{places(value)}f}"


def mean_sd(mean, sd, places):
    """'mean ± sd', the spread left out when it is 0."""
    if mean is None:
        return ""
    text = f"{mean:.{places}f}"
    return text + (f" ± {sd:.{places}f}" if sd else "")


def runs_text(counts):
    counts = sorted(set(counts))
    return "a single run" if counts == [1] else f"best of {' or '.join(map(str, counts))} runs"


def markdown(header, body):
    widths = [max(len(header[i]), *(len(row[i]) for row in body)) for i in range(len(header))]
    lines = ["| " + " | ".join(h.ljust(w) for h, w in zip(header, widths)) + " |",
             "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    return lines + ["| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |" for row in body]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: "" if row.get(field) is None else row.get(field, "") for field in fields})


def raw_best(directory, match, field):
    """Minimum `field` over matching `ok` rows in rows.csv (bypassing report.py)."""
    with open(Path(directory) / "rows.csv", newline="") as f:
        values = [float(row[field]) for row in csv.DictReader(f) if row["status"] == "ok" and match(row)]
    return min(values) if values else None


def raw_mcc(answer, test):
    """Independent MCC recount of an answer file on a test directory."""
    lines = Path(answer).read_text().splitlines()[1:]
    combinations = [set(map(int, line.split()[3:])) for line in lines if line.strip()]

    def called(kind):
        samples = [set(map(int, line.split())) for line in (Path(test) / f"{kind}.txt").read_text().splitlines()]
        return sum(any(c <= sample for c in combinations) for sample in samples), len(samples)

    tp, tumours = called("tumour")
    fp, normals = called("normal")
    fn, tn = tumours - tp, normals - fp
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else 0.0


def close(a, b):
    return abs(a - b) <= 1e-9 + 1e-9 * abs(b)


def gpu_provenance(directory, record):
    build, cpu = record["builds"]["build"], record["cpu"]
    variant = "portable" if config.build_is_portable(build) else "SIMD"
    lines = [f"GPU comparison: {directory}; setcover built from commit {build['commit'][:12] or '(none)'}"
             f"{' with uncommitted changes' if build['dirty'] == '1' else ''}, fingerprint "
             f"{build['fingerprint'][:12]} ({build['build_type']}, {variant}, {build['compiler_version']}).",
             f"Machine: {cpu['model']}, governor {cpu['governor']}, boost {cpu['boost']}; "
             f"setcover pinned to core {record['core']}; {record['gpu']['gpu']}; {record['gpu']['software']}."]
    if record["warnings"]:
        lines.append(f"Warnings recorded by the GPU comparison: {'; '.join(record['warnings'])}")
    return lines


def write_table(paths, title, header, body, notes, problems, sources):
    """Writes Markdown table (`paths[0]`) and provenance text (`paths[1]`)."""
    table, source = paths
    lines = [title, "", *markdown(header, body)]
    if notes:
        lines += ["", *(f"- {note}" for note in notes)]
    if problems:
        lines += ["", "DRAFT, not the experiment as defined: " + "; ".join(problems)]
    table.write_text("\n".join(lines) + "\n")
    source.write_text("\n\n".join(sources) + "\n")
    print("\n".join(markdown(header, body)))


# --- Index statistics ---------------------------------------------------------

INDEX_FIELDS = ["cohort", "scale", "genes", "tumour", "normal", "dataset_bytes", "hits", "k", "fp_weight", "builds",
                "build_s", "index_bytes"]


def dataset_bytes(genes, tumour, normal):
    """In-memory BinaryMatrix size (src/common.hpp): 64-bit word-padded bitsets."""
    return genes * sum(math.ceil(samples / 64) for samples in (tumour, normal)) * 8


def index_row(cohort, scale, genes, samples, point, sizes):
    if point is None or point["best"] is None:
        report.fail(f"no completed run of sling to take the index of {cohort} at {scale}x from")
    if len(sizes) != 1:
        report.fail(f"sling's runs on {cohort} at {scale}x report different index sizes")
    return {"cohort": cohort, "scale": scale, "genes": genes, "tumour": samples[0], "normal": samples[1],
            "dataset_bytes": dataset_bytes(genes, *samples), "hits": point["hits"], "k": int(point["k"]),
            "fp_weight": point["fp_weight"], "builds": point["completed"], "build_s": point["best_s"],
            "index_bytes": float(next(iter(sizes)))}


def index_sizes(rows, cohort, hits, k):
    return {report.stats(row)["index_bytes"] for row in rows
            if row["status"] == "ok" and (row["cohort"], row["hits"], row["k"]) == (cohort, hits, k)}


def index_table(args):
    plan, rows, problems = report.load(args.directory, ("vary-k",), args.draft)
    if "sling" not in {c["method"] for c in plan["configurations"]}:
        report.fail(f"{args.directory} holds no runs of sling")
    _, scaled_builds, scaled_samples, _, scale_problems = report.scale_points(args.scale_directory, args.draft)
    scale_rows = results.read_rows(args.scale_directory)
    problems = [*problems, *scale_problems]
    weight = config.DEFAULT_FP_WEIGHT
    sling_rows = [row for row in rows
                  if row["method"] == "sling" and not row["params"] and row["weight"] == weight]
    reduced = report.points(sling_rows, field="setup_s")
    table = []
    for cohort in config.HIT_RANGES:
        hits, k = report.index_query(cohort)
        point = next((p for p in reduced.values() if (p["cohort"], p["hits"], p["k"]) == (cohort, hits, k)), None)
        if point is None and args.draft:
            continue
        info = runner.cohort_info(cohort)
        if point and point["best"] and info["sha256"] != point["best"]["cohort_sha256"]:
            report.fail(f"data/{cohort} is not the version the runs read; its sizes would not match them")
        genes = config.gene_count(info["directory"])
        table.append(index_row(cohort, 1, genes, (info["n_tumour"], info["n_normal"]), point,
                               index_sizes(sling_rows, cohort, hits, k)))
        for scale in sorted(factor for factor in config.SCALE_FACTORS if factor > 1):
            point = scaled_builds.get((cohort, scale, hits, k))
            if point is None and args.draft:
                continue
            table.append(index_row(cohort, scale, genes, scaled_samples.get((cohort, scale)), point,
                                   index_sizes(scale_rows, config.scaled_cohort(cohort, scale), hits, k)))
    if not table:
        report.fail(f"{args.directory} has no cohort to tabulate")

    problems_found = []
    for row in (table[0], table[-1]):
        raw = report_raw_index(args.directory if row["scale"] == 1 else args.scale_directory, row)
        if raw is None or not close(raw, row["build_s"]):
            problems_found.append(f"{row['cohort']} at {row['scale']}x: build time {row['build_s']!r}, but rows.csv "
                                  f"gives {raw!r}")
    report.finish_check(problems_found, "index table", "the raw outputs")

    directories = [args.directory, args.scale_directory]
    out = args.out or report.output_directory(directories)
    path, values, sources = report.output_paths(out, "index-stats", bool(problems),
                                                [("", ".md"), ("tables", ".csv"), ("tables", ".txt")])
    write_csv(values, INDEX_FIELDS, table)
    builds = sorted({row["builds"] for row in table})
    made = "a single build" if builds == [1] else f"best of {' or '.join(map(str, builds))} builds"
    header = ["Cohort", "Scale", "Genes", "Tumour", "Normal", "Dataset (MB)", "Index (MB)", "Build (ms)"]
    body = [[row["cohort"], f"{row['scale']:,}×", f"{row['genes']:,}", f"{row['tumour']:,}", f"{row['normal']:,}",
             megabytes(row["dataset_bytes"]), megabytes(row["index_bytes"]), milliseconds(row["build_s"])]
            for row in table]
    title = (f"Size of each cohort and of its enlarged versions, and the size of SLING's index and the time to build "
             f"it{' · DRAFT' if problems else ''}.")
    portable = report.is_portable(args.directory)
    variant = ("the portable executables, as in the other top-k experiments" if portable
               else "the hand-written SIMD executables")
    other = (" The set cover table's *Build* times the same construction on a training split, with the "
             "hand-written SIMD executables, so the two differ." if portable else "")
    notes = ["**Scale:** 1× is the cohort itself. At s× each class has s times its samples: its own, then samples "
             "drawn from them with replacement and copied whole.",
             "**Dataset (MB):** the dataset in memory, one bit per gene and sample, padded to whole 64-bit words for "
             "each gene and class. The index reads it in place.",
             "**Index (MB):** excludes the dataset, and each query's working space, which the query allocates and "
             "frees.",
             f"**Build (ms):** {made}, excluding loading the dataset, timed with {variant}. The index is built once "
             f"per dataset and reused by every query; it does not depend on k or w. The 1× builds are from the runs "
             f"that vary k, the others from the sample-count scaling runs.{other}"]
    write_table((path, sources), title, header, body, notes, problems,
                list(dict.fromkeys(line for directory in directories for line in report.provenance(directory))))
    print(f"wrote {values}\nwrote {sources}\nwrote {path}")


def report_raw_index(directory, row):
    cohort = row["cohort"] if row["scale"] == 1 else config.scaled_cohort(row["cohort"], row["scale"])
    return raw_best(directory, lambda r: r["method"] == "sling" and not r["params"] and r["cohort"] == cohort
                    and r["hits"] == row["hits"] and int(r["k"]) == row["k"]
                    and r["weight"] == config.DEFAULT_FP_WEIGHT, "index_s")


# --- The set cover case study -------------------------------------------------

COVER_FIELDS = [
    "cohort", "hits", "fp_weight", "splits",
    "setcover_combinations", "setcover_combinations_sd", "setcover_mcc", "setcover_mcc_sd", "setcover_scored",
    "setcover_total_s", "setcover_build_s", "setcover_maintenance_s", "setcover_search_s", "setcover_rounds",
    "setcover_runs", "rebuild_total_s", "rebuild_runs",
    "gpu_combinations", "gpu_combinations_sd", "gpu_mcc", "gpu_mcc_sd", "gpu_scored", "gpu_optimal",
    "gpu_cold_s", "gpu_warm_s", "gpu_runs", "gpu_rounds", "gpu_certified", "gpu_list_scale", "gpu_source",
    *(f"{prefix}_{field}" for prefix in report.GRMIP_POOLS.values()
      for field in ("combinations", "combinations_sd", "mcc", "mcc_sd", "scored", "optimal", "no_solution", "total_s",
                    "run_s", "pool", "pool_w", "alpha", "beta", "time_limit", "highs")),
]
# total_s is per-split best time (cold cache for GPU); warm_total_s is warm GPU.
SPLIT_FIELDS = ["cohort", "hits", "method", "seed", "split", *report.DETAIL_SCORES, "solution", "mip_status",
                "objective", "replay", "total_s", "warm_total_s"]


def raw_mean(record, side, boundary):
    """Mean of per-split best times from a GPU record (bypassing report.py)."""
    best = [min(run[boundary] for run in split["times"][side]) for split in record["splits"]]
    return sum(best) / len(best)


def check_cover(directory, table, detail):
    """Recomputes representative cells without the reduction step."""
    problems = []
    for row in table:
        names = [report.split_name(row["cohort"], seed) for seed in config.SPLIT_SEEDS]

        def match(name, method, settings):
            return lambda r: (r["cohort"] == name and r["hits"] == row["hits"] and r["method"] == method
                              and report.cover_settings(r["params"]) == settings)

        for field, method, settings in (("setcover_total_s", "setcover", ""), ("rebuild_total_s", "setcover", "rebuild=1"),
                                        *((f"{prefix}_total_s", "grmip", settings)
                                          for settings, prefix in report.GRMIP_POOLS.items())):
            if row.get(field) is None:
                continue
            best = [raw_best(directory, match(name, method, settings), "query_s") for name in names]
            raw = None if None in best else sum(best) / len(best)
            if raw is None or not close(raw, row[field]):
                problems.append(f"{row['cohort']} {row['hits']}: {field} is {row[field]!r}, rows.csv gives {raw!r}")
        parts = sum(row[f"setcover_{part}_s"] for part in ("build", "maintenance", "search"))
        if parts > row["setcover_total_s"] * (1 + 1e-9):
            problems.append(f"{row['cohort']} {row['hits']}: build, maintenance and search add up to more than "
                            f"the total")
        first = next(d for d in detail if d["cohort"] == row["cohort"] and d["hits"] == row["hits"]
                     and d["method"] == "setcover" and d["seed"] == config.SPLIT_SEEDS[0])
        _, test = config.split_directories(row["cohort"], config.SPLIT_SEEDS[0])
        with open(Path(directory) / "rows.csv", newline="") as f:
            source = next(r for r in csv.DictReader(f) if match(names[0], "setcover", "")(r) and r["status"] == "ok")
        answer = results.answer_path(directory, "build", source)
        raw = raw_mcc(answer, test)
        if not close(raw, first["mcc"]):
            problems.append(f"{row['cohort']} {row['hits']}: canonical split's MCC is {first['mcc']!r}, recounted "
                            f"{raw!r}")
        if row.get("gpu_warm_s") is not None:
            record = json.loads((Path(row["gpu_source"]) / "head_to_head.json").read_text())
            for state in ("cold", "warm"):
                raw = raw_mean(record, state, "total_s")
                if not close(raw, row[f"gpu_{state}_s"]):
                    problems.append(f"{row['cohort']} {row['hits']}: GPU {state} {row[f'gpu_{state}_s']!r}, record "
                                    f"{raw!r}")
        required = ["setcover_combinations", "setcover_mcc", "setcover_total_s", "setcover_build_s",
                    "setcover_maintenance_s", "setcover_search_s"]
        missing = [field for field in required if row.get(field) is None]
        if missing:
            problems.append(f"{row['cohort']} {row['hits']}: no value for {', '.join(missing)}")
    expected = {(c, h) for c, ranges in config.HIT_RANGES.items() for h in ranges}
    return problems, expected - {(row["cohort"], row["hits"]) for row in table}


def cover_table(args):
    table, detail, plan, problems = report.cover(args.directory, args.gpu, args.draft)
    if not table:
        report.fail(f"{args.directory} has no cohort to tabulate")
    found, absent = check_cover(args.directory, table, detail)
    if absent and not problems:
        found.append(f"no row for {', '.join(f'{c} {h}' for c, h in sorted(absent))}")
    report.finish_check(found, "set cover table", "the raw outputs")
    records = report.gpu_records(args.gpu)
    speedup = speedup_rows(table, records)

    out = args.out or report.output_directory([args.directory, *args.gpu])
    path, values, splits, sources = report.output_paths(
        out, "cover-setcover", bool(problems),
        [("", ".md"), ("tables", ".csv"), ("tables", "-splits.csv"), ("tables", ".txt")])
    write_csv(values, COVER_FIELDS, table)
    write_csv(splits, SPLIT_FIELDS, detail)

    rebuild = any(row.get("rebuild_total_s") is not None for row in table)
    gpu = any(row.get("gpu_warm_s") is not None for row in table)
    pools = {prefix: name for prefix, name in (("grmip", "GR-MIP"), ("grmip_random", "Random pool"))
             if any(row.get(f"{prefix}_total_s") is not None for row in table)}
    header = ["Cancer", "Hits", "Combinations", "MCC", "Total (ms)", "Build (ms)", "Maintenance (ms)", "Search (ms)"]
    if rebuild:
        header += ["Rebuild per round (ms)"]
    if gpu:
        header += ["GPU combinations", "GPU MCC", "GPU exact covers", "GPU cold (ms)", "GPU warm (ms)"]
    for name in pools.values():
        header += [f"{name} combinations", f"{name} MCC", f"{name} (ms)", f"{name} proved optimal"]
    body = []
    for row in table:
        cells = [row["cohort"], row["hits"].replace("-", "–"),
                 mean_sd(row["setcover_combinations"], row["setcover_combinations_sd"], 1),
                 mean_sd(row["setcover_mcc"], row["setcover_mcc_sd"], 3),
                 milliseconds(row["setcover_total_s"]), milliseconds(row["setcover_build_s"]),
                 milliseconds(row["setcover_maintenance_s"]), milliseconds(row["setcover_search_s"])]
        if rebuild:
            cells += [milliseconds(row.get("rebuild_total_s"))]
        if gpu:
            if row.get("gpu_warm_s") is None:
                cells += [""] * 5
            else:
                cells += [mean_sd(row["gpu_combinations"], row["gpu_combinations_sd"], 1),
                          mean_sd(row["gpu_mcc"], row["gpu_mcc_sd"], 3), f"{row['gpu_optimal']} of {row['splits']}",
                          milliseconds(row["gpu_cold_s"]), milliseconds(row["gpu_warm_s"])]
        for prefix in pools:
            if row.get(f"{prefix}_total_s") is None:
                cells += [""] * 4
            else:
                optimal = f"{row[f'{prefix}_optimal']} of {row['splits']}"
                if row[f"{prefix}_no_solution"]:
                    optimal += f" ({row[f'{prefix}_no_solution']} without a solution)"
                cells += [mean_sd(row[f"{prefix}_combinations"], row[f"{prefix}_combinations_sd"], 1),
                          mean_sd(row[f"{prefix}_mcc"], row[f"{prefix}_mcc_sd"], 3),
                          milliseconds(row[f"{prefix}_total_s"]), optimal]
        body.append(cells)

    count = table[0]["splits"]
    train = round((1 - config.TEST_FRACTION) * 100)
    # Name methods whose repeat count differs from setcover's (SINGLE_RUN_METHODS).
    runs = runs_text(row["setcover_runs"] for row in table)
    others = {}
    if pools:
        others.setdefault(runs_text([plan["repeats"]["grmip"]]), []).append("GR-MIP")
    if gpu:
        others.setdefault(runs_text(row["gpu_runs"] for row in table if row.get("gpu_runs")), []).append(
            "the GPU method in each cache state")
    others.pop(runs, None)
    if others:
        runs += " (" + "; ".join(f"{', and '.join(names)}: {text}" for text, names in others.items()) + ")"
    title = (f"Greedy set cover at w = {config.DEFAULT_FP_WEIGHT}, on {count} stratified {train}:{100 - train} "
             f"training/test splits of each cohort{' · DRAFT' if problems else ''}.")
    notes = [f"**Combinations, MCC:** mean ± standard deviation over the {count} splits. MCC is measured on each "
             f"split's test side: a sample is called tumour if it carries every gene of a chosen combination.",
             f"**Times (ms):** mean over the {count} splits; on each split, {runs}. Loading the dataset is excluded. "
             f"*Total* includes *Build* (the initial index), *Maintenance* (removing covered tumour samples between "
             f"rounds) and *Search* (each round's top-1 query)."]
    if not report.is_portable(args.directory):
        notes[-1] += (" SLING runs its hand-written SIMD executables here, on the training splits, while the "
                      "index-statistics table times the portable ones on the full cohort, so their index build "
                      "times differ.")
    if rebuild:
        notes.append("**Rebuild per round:** *Total* when the index is rebuilt from the remaining samples every "
                     "round instead of updated in place.")
    if gpu:
        notes.append("**GPU method** (Bai et al., SC26): single hit sizes only. *GPU exact covers*: splits whose "
                     "cover takes, in every round, a combination scoring as high as an exact top-1. Times are "
                     "wall-clock, excluding loading the data, so they include start-up and kernel compilation: "
                     "*cold* compiles every kernel, *warm* reuses kernels compiled by an earlier run (see "
                     "gpu-speedup.md)."
                     + "".join(f" On {row['cohort']} at {row['hits']} hits its list sizes are scaled to "
                               f"{row['gpu_list_scale']}% of the published ones to fit in GPU memory."
                               for row in table if row.get("gpu_list_scale")))
    if pools:
        first = {prefix: next(row for row in table if row.get(f"{prefix}_total_s") is not None) for prefix in pools}
        drawn = []
        if "grmip" in pools:
            drawn.append(f"SLING's top {first['grmip']['grmip_pool']:,} ranked at w = {first['grmip']['grmip_pool_w']}")
        if "grmip_random" in pools:
            drawn.append(f"{first['grmip_random']['grmip_random_pool']:,} drawn at random as its own code draws them "
                         f"(*Random pool*; {config.GRMIP_RANDOM_POOL_K:,} as published)")
        prefix, row = next(iter(first.items()))
        unsolved = any(row.get(f"{prefix}_no_solution") for prefix in pools for row in table)
        notes.append(f"**GR-MIP** (Willemsen et al., CP 2026): chooses at most {row[f'{prefix}_beta']} combinations "
                     f"from {', or from '.join(drawn)}, with α = {row[f'{prefix}_alpha']} and solved by HiGHS under "
                     f"its published {row[f'{prefix}_time_limit']} s limit. *(ms)*: making the pool, building the "
                     f"model and solving it up to the final solution; the limit is on the solve alone, and HiGHS can "
                     f"run past it. *Proved optimal*: splits on which its solver proved no other choice from the pool "
                     f"better{'; splits without a solution are left out of combinations and MCC' if unsolved else ''}.")
    sources_text = report.provenance(args.directory)
    for directory, record in records.values():
        sources_text += gpu_provenance(directory, record)
    write_table((path, sources), title, header, body, notes, problems, sources_text)
    print(f"wrote {values}\nwrote {splits}\nwrote {sources}\nwrote {path}")
    if speedup:
        speedup_table(out, speedup, records)


# --- The speed-up over the GPU method ----------------------------------------

SPEEDUP_FIELDS = ["cohort", "hits", "fp_weight", "time", "gpu_cold_s", "gpu_warm_s", "sling_s", "speedup_cold",
                  "speedup_warm", "splits", "gpu_rounds", "sling_rounds", "gpu_optimal", "gpu_list_scale", "gpu_runs",
                  "sling_runs", "source"]
BOUNDARIES = {"total": "All but data loading", "loop": "Greedy loop only"}


def speedup_rows(table, records):
    """Computes and cross-checks setcover speed-ups from head-to-head records."""
    rows = []
    for cover_row in table:
        key = (cover_row["cohort"], cover_row["hits"])
        if key not in records:
            continue
        directory, record = records[key]
        splits = record["splits"]
        best = report.head_to_head(splits)
        for boundary in BOUNDARIES:
            ours = best["ours"][boundary]
            rows.append({"cohort": key[0], "hits": key[1], "fp_weight": record["fp_weight"], "time": boundary,
                         "gpu_cold_s": best["cold"][boundary], "gpu_warm_s": best["warm"][boundary],
                         "sling_s": ours, "speedup_cold": best["cold"][boundary] / ours,
                         "speedup_warm": best["warm"][boundary] / ours, "splits": len(splits),
                         "gpu_rounds": sum(split["rounds"]["gpu"] for split in splits),
                         "sling_rounds": sum(split["rounds"]["setcover"] for split in splits),
                         "gpu_optimal": sum(split["replay"] == "passed" for split in splits),
                         "gpu_list_scale": record.get("gpu_list_scale") or "",
                         "gpu_runs": record["repeats"]["gpu"], "sling_runs": record["repeats"]["setcover"],
                         "source": str(directory)})
    if not rows:
        return rows
    found = []
    for row in rows:
        record = records[(row["cohort"], row["hits"])][1]
        for state in ("cold", "warm"):
            raw = raw_mean(record, state, f"{row['time']}_s") / raw_mean(record, "ours", f"{row['time']}_s")
            if not close(raw, row[f"speedup_{state}"]):
                found.append(f"{row['cohort']} {row['hits']}: {state} speed-up, {row['time']}, is "
                             f"{row[f'speedup_{state}']!r}, record gives {raw!r}")
    report.finish_check(found, "speed-up table", "the raw outputs")
    return rows


def speedup_table(out, rows, records):
    path, values, sources = report.output_paths(out, "gpu-speedup", False,
                                                [("", ".md"), ("tables", ".csv"), ("tables", ".txt")])
    write_csv(values, SPEEDUP_FIELDS, rows)
    header = ["Cancer", "Hits", "Time", "GPU cold (s)", "GPU warm (s)", "SLING (ms)", "Speed-up, cold",
              "Speed-up, warm"]
    body = [[row["cohort"], row["hits"], BOUNDARIES[row["time"]], f"{row['gpu_cold_s']:.2f}",
             f"{row['gpu_warm_s']:.2f}", milliseconds(row["sling_s"]), f"{row['speedup_cold']:,.0f}×",
             f"{row['speedup_warm']:,.0f}×"] for row in rows]
    sling_runs = " or ".join(map(str, sorted({row["sling_runs"] for row in rows})))
    gpu_runs = " or ".join(map(str, sorted({row["gpu_runs"] for row in rows})))
    totals = [row for row in rows if row["time"] == "total"]
    rounds = "; ".join(f"{row['cohort']}, {row['hits']} hits: {row['gpu_rounds']} rounds in all for the GPU method, "
                       f"optimal in every round on {row['gpu_optimal']} of {row['splits']} splits, and "
                       f"{row['sling_rounds']} for SLING" for row in totals)
    count = rows[0]["splits"]
    title = (f"Speed-up of SLING over the GPU method on the same greedy set covers, at w = "
             f"{config.DEFAULT_FP_WEIGHT}.")
    notes = [f"**Times:** mean over the {count} training splits, all timed in one sitting; on each split, best of "
             f"{sling_runs} runs of SLING and {gpu_runs} of the GPU method in each cache state. Speed-up is the GPU "
             f"method's mean time divided by SLING's. Before a split is timed, both covers of it are replayed against "
             f"an exact top-1 in every round ({rounds}). SLING's must be optimal; the GPU method guarantees optimal "
             f"rounds only at 2 and 4 hits, so its cover is timed as it is.",
             "**All but data loading:** for the GPU method, wall-clock time including start-up, CUDA "
             "initialisation, kernel compilation and transfers; for SLING, including its index build.",
             "**Greedy loop only:** without one-off setup: the GPU method's own loop timer (to 0.01 s), and "
             "SLING without its initial index build.",
             "**Cold, warm:** the GPU method compiles its kernels in every run (cold, as in a fresh container) or "
             "reuses kernels compiled by an earlier run (warm). SLING is compiled ahead of time, so its time is "
             "the same in both."]
    scaled = [row for row in totals if row["gpu_list_scale"]]
    if scaled:
        notes.append("**List sizes:** the GPU method runs with its published list sizes, except "
                     + "; ".join(f"on {row['cohort']} at {row['hits']} hits, where all are scaled to "
                                 f"{row['gpu_list_scale']}% to fit in GPU memory" for row in scaled) + ".")
    sources_text = [line for directory, record in records.values() for line in gpu_provenance(directory, record)]
    write_table((path, sources), title, header, body, notes, [], sources_text)
    print(f"wrote {values}\nwrote {sources}\nwrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("index", help="index statistics, from a vary-k directory containing sling and a scale "
                                          "directory")
    p.add_argument("directory", type=Path)
    p.add_argument("scale_directory", type=Path)
    p.set_defaults(run=index_table)
    p = commands.add_parser("cover", help="the greedy set cover case study")
    p.add_argument("directory", type=Path)
    p.add_argument("--gpu", type=Path, nargs="+", default=[], metavar="GPU_DIR",
                   help="directories written by scripts/gpu_head_to_head.py --out")
    p.set_defaults(run=cover_table)
    for p in commands.choices.values():
        p.add_argument("--out", type=Path,
                       help="directory for the tables (default: figures/ for runs under results/, "
                            "otherwise DIR/figures)")
        p.add_argument("--draft", action="store_true",
                       help="tabulate an experiment that falls short of its definition, marked as a draft")
    args = parser.parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
