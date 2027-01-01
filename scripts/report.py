# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Shared reduction layer for plot.py and tables.py.

Validates runner directories with results.check and config.py, then reduces
each configuration to a point (best/slowest completed run by timed window or
a summary field, run/timeout counts, and best run's summary). Unless draft=True,
every directory must match its experiment's full definition in config.py.
"""

import csv
import heapq
import json
import shlex
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import config
import evaluate
import results
import verify

def fail(message):
    sys.exit(f"error: {message}")


def finish_check(problems, name, source):
    """Print check problems and exit if any, preventing partial output."""
    for problem in problems:
        print(f"error: {name}: {problem}", file=sys.stderr)
    if problems:
        fail(f"{name} failed its check against {source}; nothing written")


DRAFT_PREFIX = "DRAFT-"


def output_directory(directories):
    """Return config.FIGURES_DIR if all directories lie under config.RESULTS_DIR,
    else <first>/figures so trial runs never overwrite reported figures."""
    results_dir = config.RESULTS_DIR.resolve()
    if all(Path(directory).resolve().is_relative_to(results_dir) for directory in directories):
        return config.FIGURES_DIR
    return Path(directories[0]) / "figures"


def output_paths(out, stem, draft, files):
    """Return output paths for (subdir, suffix) pairs, prefixing DRAFT- when draft
    and unlinking the opposite (draft/final) files so stale copies never coexist."""
    name, other = (DRAFT_PREFIX + stem, stem) if draft else (stem, DRAFT_PREFIX + stem)
    paths = []
    for subdirectory, suffix in files:
        directory = Path(out) / subdirectory
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{other}{suffix}").unlink(missing_ok=True)
        paths.append(directory / f"{name}{suffix}")
    return paths


def grid(experiment):
    """Return required {(cohort, hits, k, weight)} queries for experiment."""
    cells = [(cohort, hits) for cohort, ranges in config.HIT_RANGES.items() for hits in ranges]
    if experiment == "vary-k":
        return {
            (cohort, hits, str(k), str(weight))
            for cohort in config.HIT_RANGES
            for weight in config.DEFAULT_FP_WEIGHTS
            for hits in config.HIT_RANGES[cohort]
            for k in config.K_VALUES
        }
    if experiment == "vary-w":
        return {
            (cohort, hits, str(k), str(weight))
            for cohort in config.HIT_RANGES
            for k in config.DEFAULT_KS
            for hits in config.HIT_RANGES[cohort]
            for weight in config.W_VALUES
        }
    if experiment == "ablation":
        return {(c, h, str(k), config.DEFAULT_FP_WEIGHT) for c, h in cells for k in config.K_VALUES}
    if experiment == "w0":
        return {(c, h, str(k), "0") for c, h in cells for k in config.K_VALUES}
    if experiment == "exclude":
        return {(c, h, str(k), config.DEFAULT_FP_WEIGHT) for c, h in cells for k in config.EXCLUDE_KS}
    if experiment == "scale":
        return {(config.scaled_cohort(c, factor), h, str(k), config.DEFAULT_FP_WEIGHT)
                for c, h in cells for factor in config.SCALE_FACTORS for k in config.SCALE_KS}
    fail(f"no definition for experiment {experiment!r}")


def compared(experiment):
    """Return expected methods for experiment, or None for cover (checked in cover_problems)."""
    if experiment in ("vary-k", "vary-w"):
        return set(config.sweep_methods())
    if experiment == "w0":
        return set(config.w0_methods())
    if experiment == "ablation":
        return {config.ABLATION_METHOD}
    if experiment == "exclude":
        return {config.EXCLUDE_METHOD, config.EXCLUDE_REFERENCE}
    if experiment == "scale":
        return {config.SCALE_METHOD}
    if experiment == "simd-cover":
        return {"setcover"}
    if experiment == "pool":
        return {"grmip"}
    return None


def records(directory):
    found = {}
    for path in sorted((Path(directory) / "runs").glob("*.json")):
        record = json.loads(path.read_text())
        found[record["run_id"]] = record
    return found


def load(directory, experiments, draft=False):
    """Validate directory via results.check and config.py; return (plan, rows, problems),
    exiting on definition problems unless draft=True."""
    directory = Path(directory)
    if not (directory / "plan.json").exists():
        fail(f"{directory} is not a runner output directory (no plan.json)")
    plan, rows = results.check(directory)
    if plan["experiment"] not in experiments:
        fail(f"{directory} holds the {plan['experiment']} experiment, not {' or '.join(experiments)}")
    problems = definition_problems(plan, directory)
    if problems and not draft:
        for problem in problems:
            print(f"error: {directory}: {problem}", file=sys.stderr)
        fail(f"{directory} does not hold the whole experiment as config.py defines it; "
             f"pass --draft to reduce it anyway, marked as a draft")
    return plan, rows, problems


def definition_problems(plan, directory):
    """Return mismatches between a directory's plan/build variant and config.py."""
    experiment = plan["experiment"]
    problems = []
    if experiment == "simd-cover":
        problems += variant_problems(directory)
    else:
        portable = is_portable(directory)
        if experiment in config.PORTABLE_EXPERIMENTS and not portable:
            problems.append(f"was built without {config.NO_SIMD_FLAG}, but {experiment} uses the portable build")
        elif experiment in config.SIMD_EXPERIMENTS and portable:
            problems.append(f"was built with {config.NO_SIMD_FLAG}, but {experiment} uses the hand-written "
                            f"SIMD build")
    series = defaultdict(set)
    for c in plan["configurations"]:
        series[(c["method"], " ".join(c["params"]))].add((c["cohort"], c["hits"], str(c["k"]), str(c["weight"])))
    if experiment not in ("cover", "simd-cover", "pool"):
        expected = grid(experiment)
        for (method, params), cells in sorted(series.items()):
            name = f"{method}{' ' + params if params else ''}"
            if cells - expected:
                problems.append(f"{name} has queries outside the definition, e.g. {sorted(cells - expected)[0]}")
            if expected - cells:
                problems.append(f"{name} lacks {len(expected - cells)} of the definition's {len(expected)} queries, "
                                f"e.g. {sorted(expected - cells)[0]}")
    if experiment == "cover":
        problems += cover_problems(series)
    if experiment == "simd-cover":
        problems += simd_cover_problems(series)
    if experiment == "pool":
        problems += pool_problems(series)
    methods = {method for method, _ in series}
    wanted = compared(experiment)
    if wanted is not None and methods != wanted:
        if wanted - methods:
            problems.append(f"lacks methods {', '.join(sorted(wanted - methods))}")
        if methods - wanted:
            problems.append(f"has methods outside the comparison: {', '.join(sorted(methods - wanted))}")
    if experiment == "ablation":
        tiers = {params for _, params in series}
        missing = [label for label, settings in config.ABLATION_TIERS.items() if " ".join(settings) not in tiers]
        if missing:
            problems.append(f"lacks ablation tiers {', '.join(missing)}")
        unknown = tiers - {" ".join(settings) for settings in config.ABLATION_TIERS.values()}
        if unknown:
            problems.append(f"has settings that are no tier in config.ABLATION_TIERS: {', '.join(sorted(unknown))}")
    if experiment == "exclude":
        wanted_lists = {"", *(config.exclusion_setting(name) for name in config.exclusion_names())}
        for method in sorted(compared(experiment)):
            found = {params for m, params in series if m == method}
            if wanted_lists - found:
                problems.append(f"{method} lacks {len(wanted_lists - found)} of the {len(wanted_lists)} exclusion "
                                f"lists (none included), e.g. {sorted(wanted_lists - found)[0]!r}")
            if found - wanted_lists:
                problems.append(f"{method} has settings that are no exclusion list: "
                                f"{', '.join(sorted(found - wanted_lists))}")
    for method, repeats in plan["repeats"].items():
        if repeats != config.repeats(method):
            problems.append(f"runs {method} {repeats} times per configuration, not {config.repeats(method)}")
    return problems


def split_name(cohort, seed):
    return str(config.split_directories(cohort, seed)[0].relative_to(config.DATA_DIR))


def cover_settings(params):
    """Strip runner-added max_rounds= from cover params."""
    return " ".join(item for item in params.split() if not item.startswith("max_rounds="))


def cover_problems(series):
    """Return mismatches between a cover plan's series and config.COVER_METHODS."""
    problems = []
    expected = {(split_name(cohort, seed), hits) for cohort, ranges in config.HIT_RANGES.items()
                for seed in config.SPLIT_SEEDS for hits in ranges}
    found = defaultdict(set)
    for (method, params), cells in series.items():
        settings = cover_settings(params)
        found[(method, settings)] |= {(cohort, hits) for cohort, hits, _, _ in cells}
        if settings.split() not in config.COVER_METHODS.get(method, []):
            continue  # reported below
        k = "1" if method == "setcover" else str(config.GRMIP_COVER_K[settings])
        want_w = config.DEFAULT_FP_WEIGHT if method == "setcover" else config.GRMIP_FP_WEIGHT
        for cohort, hits, run_k, weight in cells:
            if run_k != k or weight != want_w:
                problems.append(f"{method} {params} runs k={run_k} w={weight}, not k={k} w={want_w}")
                break
    for method, settings_list in config.COVER_METHODS.items():
        for settings in settings_list:
            name = f"{method}{' ' + ' '.join(settings) if settings else ''}"
            cells = found.pop((method, " ".join(settings)), set())
            if expected - cells:
                problems.append(f"{name} lacks {len(expected - cells)} of the case study's {len(expected)} "
                                f"(split, hit range) cells, e.g. {sorted(expected - cells)[0]}")
            if cells - expected:
                problems.append(f"{name} has cells outside the case study, e.g. {sorted(cells - expected)[0]}")
    problems += [f"{method} {settings} is not in config.COVER_METHODS" for method, settings in found]
    return problems


def pool_problems(series):
    """Return mismatches between a pool sweep's series and config.GRMIP_POOL_SWEEP."""
    problems = []
    found = {params: cells for (method, params), cells in series.items() if method == "grmip"}
    for settings, sizes in config.GRMIP_POOL_SWEEP.items():
        name = f"grmip {settings}".strip()
        expected = {(split_name(cohort, config.SPLIT_SEEDS[0]), hits, str(size), config.GRMIP_FP_WEIGHT)
                    for cohort, ranges in config.GRMIP_SWEEP_HITS.items() for hits in ranges for size in sizes}
        cells = found.pop(settings, set())
        if expected - cells:
            problems.append(f"{name} lacks {len(expected - cells)} of the sweep's {len(expected)} pools, "
                            f"e.g. {sorted(expected - cells)[0]}")
        if cells - expected:
            problems.append(f"{name} has pools outside the sweep, e.g. {sorted(cells - expected)[0]}")
    problems += [f"grmip {settings} is not in config.GRMIP_POOL_SWEEP" for settings in found]
    return problems


def variant_problems(directory):
    """Verify each simd-cover arm matches its portable/SIMD setting in config.SIMD_COVER_ARMS."""
    problems = []
    found = builds(directory)
    if set(found) != set(config.SIMD_COVER_ARMS):
        problems.append(f"has arms {', '.join(sorted(found))}, not {', '.join(config.SIMD_COVER_ARMS)}")
    for arm, records_of_arm in found.items():
        if arm not in config.SIMD_COVER_ARMS:
            continue
        portable = config.SIMD_COVER_ARMS[arm] == config.PORTABLE_BIN_DIR
        if any(config.build_is_portable(build) != portable for build in records_of_arm):
            problems.append(f"arm {arm} was not built {'with' if portable else 'without'} {config.NO_SIMD_FLAG}")
    return problems


def simd_cover_problems(series):
    """Verify a simd-cover plan runs in-place setcover on every split and hit range."""
    problems = []
    expected = {(split_name(cohort, seed), hits) for cohort, ranges in config.HIT_RANGES.items()
                for seed in config.SPLIT_SEEDS for hits in ranges}
    cells_found = set()
    for (method, params), cells in series.items():
        if method != "setcover" or cover_settings(params):
            problems.append(f"{method} {params} is not setcover with its index maintained in place")
            continue
        for cohort, hits, k, weight in cells:
            if k != "1" or weight != config.DEFAULT_FP_WEIGHT:
                problems.append(f"setcover runs k={k} w={weight}, not k=1 w={config.DEFAULT_FP_WEIGHT}")
                break
        cells_found |= {(cohort, hits) for cohort, hits, _, _ in cells}
    if expected - cells_found:
        problems.append(f"lacks {len(expected - cells_found)} of its {len(expected)} (split, hit range) cells, "
                        f"e.g. {sorted(expected - cells_found)[0]}")
    if cells_found - expected:
        problems.append(f"has cells outside its definition, e.g. {sorted(cells_found - expected)[0]}")
    return problems


def tier_label(params):
    for label, settings in config.ABLATION_TIERS.items():
        if " ".join(settings) == params:
            return label
    fail(f"settings {params!r} are no tier in config.ABLATION_TIERS")


def prefix_motivation(rows, draft):
    """Return (panels, notes) for the prefix motivation figure from vary-k rows.

    Widening queries (phases == 2) use recorded prefix_theta; queries settled by
    the first prefix compute theta here via prefix_kth_score.
    """
    from runner import cohort_info

    panels, notes = [], []
    k, weight = config.DEFAULT_K, config.DEFAULT_FP_WEIGHT
    for cohort, hits in config.FIGURE_HITS.items():
        name = f"{cohort} h={hits} k={k} w={weight}"
        selected = [r for r in rows if r["method"] == "sling" and not r["params"]
                    and r["cohort"] == cohort and r["hits"] == hits
                    and r["k"] == str(k) and r["weight"] == weight]
        if not selected:
            if not draft:
                fail(f"{name}: no default sling runs for the prefix figure")
            notes.append(f"{name} omitted because there are no default sling runs.")
            continue
        reduced = points(selected)
        if len(reduced) != 1:
            fail(f"{name}: expected a single sling configuration")
        point = next(iter(reduced.values()))
        if not point["completed"]:
            notes.append(f"{name} omitted because all runs timed out.")
            continue
        info = cohort_info(cohort)
        if info["sha256"] != point["best"]["cohort_sha256"]:
            fail(f"{name}: data/{cohort} differs from the cohort used for the runs")
        dataset = verify.Dataset(info["directory"])
        support = sorted((column.bit_count() for column in dataset.tumour), reverse=True)
        try:
            counters = stats(point["best"])
            width = int(counters["first_width"])
            widens = int(counters["phases"]) == 2
            theta = (float(counters["prefix_theta"]) if widens else
                     prefix_kth_score(dataset, width, hits, k, float(weight)))
        except (KeyError, ValueError) as error:
            fail(f"{name}: invalid prefix counters: {error}")
        if theta is None:
            fail(f"{name}: the first prefix holds fewer than {k} combinations")
        # Ties with theta cannot improve the top k; 1-based first excluded rank
        # lies past both the prefix and all genes with support > theta.
        above = sum(t > theta for t in support)
        limit = max(width, above)
        if not (0 < width < len(support) and limit < len(support) and (above > width) == widens):
            fail(f"{name}: expected a nonempty prefix, an excluded suffix, and widening exactly when a gene "
                 f"past the prefix has support above the threshold")
        panels.append({**point, "support": support, "first_width": width, "widens": widens, "prefix_theta": theta,
                       "first_excluded": limit + 1, "excluded_percent": 100 * (len(support) - limit) / len(support)})
    return panels, notes


def prefix_kth_score(dataset, width, hits, k, weight):
    """Return the k-th best score over the first `width` genes in sling's order
    ((-tp, +fp, +id)), or None if fewer than k combinations exist."""
    low, _, high = hits.partition("-")
    low, high = int(low), int(high or low)
    genes = sorted(range(len(dataset.tumour)),
                   key=lambda g: (-dataset.tumour[g].bit_count(), dataset.normal[g].bit_count(), g))[:width]
    best = []  # min-heap of k best scores

    def extend(start, depth, tumour, normal):
        for i in range(start, len(genes)):
            both = tumour & dataset.tumour[genes[i]]
            # Score upper bound: any superset has score <= TP.
            if len(best) == k and both.bit_count() <= best[0]:
                continue
            others = normal & dataset.normal[genes[i]]
            if depth + 1 >= low:
                score = both.bit_count() - weight * others.bit_count()
                if len(best) < k:
                    heapq.heappush(best, score)
                elif score > best[0]:
                    heapq.heapreplace(best, score)
            if depth + 1 < high:
                extend(i + 1, depth + 1, both, others)

    extend(0, 0, (1 << dataset.n_tumour) - 1, (1 << dataset.n_normal) - 1)
    return best[0] if len(best) == k else None


def cover_share(cover, other):
    """Dice overlap 2|A & B| / (|A| + |B|) between two combination sets."""
    return 2 * len(cover & other) / (len(cover) + len(other))


def cover_starts(directory):
    """Reduce cover_starts.json to ({cohort: {"hits", "size", "points"}}, record).

    Truncates longer covers to the rank-1 cover's size (shorter covers kept whole)
    so extra combinations cannot inflate accuracy; recounts TP/FP against the cohort
    files and computes classifier metrics plus mean pairwise Dice overlap.
    """
    from runner import cohort_info

    path = Path(directory) / "cover_starts.json"
    record = json.loads(path.read_text())
    found = {cohort: entry["hits"] for cohort, entry in record["cohorts"].items()}
    if (found, record["k"], record["fp_weight"]) != (config.FIGURE_HITS, config.DEFAULT_K,
                                                     config.DEFAULT_FP_WEIGHT):
        fail(f"{path} does not hold the queries config.py defines; run scripts/cover_starts.py again")
    reduced = {}
    for cohort, entry in record["cohorts"].items():
        info = cohort_info(cohort)
        if info["sha256"] != entry["sha256"]:
            fail(f"data/{cohort} differs from the cohort the covers of {path} were built on")
        if len(entry["covers"]) != record["k"]:
            fail(f"{path}: {cohort} has {len(entry['covers'])} covers, not {record['k']}")
        dataset = verify.Dataset(cohort)
        size = len(entry["covers"][0])
        rows = []
        for rank, cover in enumerate(entry["covers"], 1):
            tumours = normals = 0
            for _, tp, fp, genes in cover[:size]:
                tumour, normal = (1 << dataset.n_tumour) - 1, (1 << dataset.n_normal) - 1
                for gene in genes:
                    tumour &= dataset.tumour[gene]
                    normal &= dataset.normal[gene]
                if (tp, fp) != ((tumour & ~tumours).bit_count(), normal.bit_count()):
                    fail(f"{path}: {cohort}, cover from rank {rank}: {genes} prints tp={tp} fp={fp}, which does "
                         f"not recount on data/{cohort}")
                tumours |= tumour
                normals |= normal
            tp, fp = tumours.bit_count(), normals.bit_count()
            rows.append({"start_rank": rank, "start_score": cover[0][0], "cover_size": len(cover),
                         "combinations": frozenset(frozenset(genes) for *_, genes in cover[:size]),
                         **evaluate.metrics(tp, dataset.n_tumour - tp, dataset.n_normal - fp, fp)})
        for row in rows:
            row["mean_share"] = statistics.fmean(cover_share(row["combinations"], other["combinations"])
                                                 for other in rows if other is not row)
        reduced[cohort] = {"hits": entry["hits"], "size": size, "points": rows}
    return reduced, record


def exclusion_points(directory, draft=False):
    """Return (by_timed, by_query, plan, problems) keyed by (cohort, hits, k, list),
    with list="" for no exclusion."""
    plan, rows, problems = load(directory, ("exclude",), draft)
    found = []
    for field in ("timed_s", "query_s"):
        by_query = defaultdict(dict)
        for point in points(rows, field).values():
            by_query[(point["cohort"], point["hits"], point["k"],
                      config.exclusion(point["params"]))][point["method"]] = point
        found.append(by_query)
    return *found, plan, problems


def scale_points(directory, draft=False):
    """Return (by_timed, by_setup, samples, plan, problems) keyed by (cohort, scale, hits, k),
    verifying each enlarged cohort's digest before reading its sample counts."""
    from runner import cohort_info

    plan, rows, problems = load(directory, ("scale",), draft)
    found = []
    for field in ("timed_s", "setup_s"):
        by_query = {}
        for point in points(rows, field).values():
            cohort, scale = config.scale_parts(point["cohort"])
            by_query[(cohort, scale, point["hits"], point["k"])] = point
        found.append(by_query)
    samples = {}
    for name, digest in sorted({(row["cohort"], row["cohort_sha256"]) for row in rows}):
        info = cohort_info(name)
        if info["sha256"] != digest:
            fail(f"data/{name} differs from the cohort used for the runs")
        samples[config.scale_parts(name)] = (info["n_tumour"], info["n_normal"])
    return *found, samples, plan, problems


def index_query(cohort):
    """Return (hits, k) for reading cohort index stats (index is query-independent):
    first hit range reaching the global max hit count at min(SCALE_KS)."""
    largest = max(int(hits.split("-")[-1]) for ranges in config.HIT_RANGES.values() for hits in ranges)
    hits = next((h for h in config.HIT_RANGES[cohort] if int(h.split("-")[-1]) == largest), None)
    if hits is None:
        fail(f"no hit range of {cohort} reaches {largest} genes, the largest configured")
    return hits, str(min(config.SCALE_KS))


def pool_points(directory, draft=False):
    """Return ({(cohort, hits, settings, pool_size): solve}, problems);
    solve["objective"] is None when the solver returned no solution."""
    _, rows, problems = load(directory, ("pool",), draft)
    cohorts = {split_name(cohort, config.SPLIT_SEEDS[0]): cohort for cohort in config.GRMIP_SWEEP_HITS}
    found = {}
    for point in points(rows).values():
        if point["cohort"] not in cohorts:
            fail(f"{point['cohort']} is not the canonical training split of a cohort in config.GRMIP_SWEEP_HITS")
        fields = stats(point["best"]) if point["best"] else {}
        objective = float(fields["objective"]) if fields.get("solution") == "1" else None
        found[(cohorts[point["cohort"]], point["hits"], point["params"], int(point["k"]))] = {
            **point, "stats": fields, "objective": objective}
    return found, problems


def series_label(experiment, row):
    if experiment == "ablation":
        return tier_label(row["params"])
    return row["method"] + (f" {row['params']}" if row["params"] else "")


def stats(row):
    return dict(item.split("=", 1) for item in row["stats"].split())


def value(row, field):
    if field in row:
        return float(row[field])
    return float(stats(row)[field])


def points(rows, field="timed_s"):
    """Reduce rows to {(arm, config_key): point} ranked by `field`."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["arm"], results.config_key(row))].append(row)
    reduced = {}
    for key, group in groups.items():
        done = [row for row in group if row["status"] == "ok"]
        timed = sorted(((value(row, field), row) for row in done), key=lambda pair: pair[0])
        first = group[0]
        reduced[key] = {
            **{name: first[name] for name in results.CONFIG_FIELDS}, "arm": key[0], "fp_weight": first["fp_weight"],
            "field": field, "runs": len(group), "completed": len(done),
            "timeouts": sum(row["status"] == "timeout" for row in group),
            "best_s": timed[0][0] if timed else None, "slowest_s": timed[-1][0] if timed else None,
            "best": timed[0][1] if timed else None,
        }
    return reduced


def x_value(experiment, point):
    if experiment == "vary-w":
        return float(point["fp_weight"])
    return int(point["k"])


def curves(experiment, rows, field="timed_s", label=None):
    """Return {cohort: {hits: {series: [point, ...]}}} sorted by x."""
    label = label or (lambda row: series_label(experiment, row))
    reduced = points(rows, field)
    labels = {}
    for row in rows:
        labels.setdefault((row["arm"], results.config_key(row)), label(row))
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, point in reduced.items():
        point = {**point, "series": labels[key], "x": x_value(experiment, point)}
        data[point["cohort"]][point["hits"]][point["series"]].append(point)
    for panels in data.values():
        for lines in panels.values():
            for series, line in lines.items():
                line.sort(key=lambda p: p["x"])
                xs = [p["x"] for p in line]
                if len(set(xs)) != len(xs):
                    fail(f"series {series!r} has two points at one position on the axis; its points differ in "
                         f"something the figure does not show")
    return data


def builds(directory):
    found = defaultdict(list)
    for record in records(directory).values():
        for arm, build in record["builds"].items():
            found[arm].append(build)
    return found


def simd_settings(build, label):
    """Extract comparable build metadata (type, compiler, source digest, per-target flags
    excluding NO_SIMD_FLAG) for SIMD comparisons."""
    settings = {}
    for field in ("build_type", "compiler", "compiler_version", "digest", "flags"):
        if not build.get(field):
            fail(f"{label}: missing {field} for SIMD comparison")
        settings[field] = build[field]
    portable = config.build_is_portable(build)
    flags = {}
    for target, value in build["flags"].items():
        # Make stores one string per target; Ninja stores a list (incl. definitions-only lines).
        lines = value if isinstance(value, list) else [value]
        commands = [shlex.split(line) for line in lines]
        if any(config.NO_SIMD_PATTERN.fullmatch(t) for cmd in commands for t in cmd) != portable:
            fail(f"{label}: inconsistent {config.NO_SIMD_FLAG} for {target}")
        flags[target] = {tuple(t for t in cmd if not config.NO_SIMD_PATTERN.fullmatch(t)) for cmd in commands} - {()}
    settings["flags"] = flags
    return settings


def check_simd_builds(directory):
    """Require matching sources and compiler settings across both variants and all invocations."""
    reference = None
    for arm, records_of_arm in builds(directory).items():
        for build in records_of_arm:
            label = f"{directory} ({arm})"
            settings = simd_settings(build, label)
            if reference is None:
                reference, origin = settings, label
            for field in settings:
                if settings[field] == reference[field]:
                    continue
                if field == "digest":
                    fail(f"{label}: built from different sources than {origin}, so the comparison would also "
                         f"compare code changes")
                fail(f"{label}: mismatch in {field} compared with {origin} after excluding {config.NO_SIMD_FLAG}")


def is_portable(directory):
    """Return whether all builds in directory used NO_SIMD_FLAG; exit if mixed or missing."""
    flags = {config.build_is_portable(build)
             for found in builds(directory).values() for build in found}
    if not flags:
        fail(f"{directory}: no build records found in runs/")
    if len(flags) != 1:
        fail(f"{directory}: its runs were built both with and without {config.NO_SIMD_FLAG}")
    return flags.pop()


def warnings(directory):
    return list(dict.fromkeys(warning for record in records(directory).values()
                              for warning in record["warnings"]))


def provenance(directory, problems=()):
    """Format run directory, build, machine, warning, and draft lines for figure/table notes."""
    lines = []
    for arm, found in builds(directory).items():
        described = sorted({f"commit {b['commit'][:12] or '(none)'}"
                            f"{' with uncommitted changes' if b['dirty'] == '1' else ''}, "
                            f"fingerprint {b['fingerprint'][:12]}" for b in found})
        variant = "portable" if config.build_is_portable(found[0]) else "SIMD"
        lines.append(f"Runs: {directory}{'' if arm == 'build' else ' (' + arm + ')'}; built from "
                     f"{'; '.join(described)} ({found[0]['build_type']}, {variant}, "
                     f"{found[0]['compiler_version']}).")
    machines = sorted({f"{r['cpu_start']['model']}, governor {r['cpu_start']['governor']}, boost "
                       f"{r['cpu_start']['boost']}"
                       for r in records(directory).values()})
    lines.append(f"Machine: {'; '.join(machines)}; every run pinned to core {config.PIN_CORE}.")
    found = warnings(directory)
    if found:
        lines.append("Warnings recorded by the runs: " + "; ".join(found))
    if problems:
        lines.append("DRAFT, not the experiment as defined: " + "; ".join(problems))
    return lines


# --- The set cover case study -------------------------------------------------

def score_split(path, cohort, seed):
    """Recount a kept answer on the training split and score it on the test split
    (unsolved solution=0 answers are not scored)."""
    summary, rounds = verify.read_cover(Path(path))
    if summary.get("solution") == "0":
        return {"summary": summary, "solution": False}
    combinations = [(tp, fp, genes) for _, tp, fp, genes in rounds]
    train, test = config.split_directories(cohort, seed)
    evaluate.check_trained_on(Path(path), "rounds" in summary, combinations, train)
    return {"summary": summary, "solution": True, "combinations": len(combinations),
            **evaluate.evaluate(test, [genes for _, _, genes in combinations])}


def spread(values):
    values = list(values)
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def replay_records(directory):
    """Return {rel_answer_path: (answer_sha256, status)} from replays.csv."""
    path = Path(directory) / "replays.csv"
    found = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                found[row["answer"]] = (row["answer_sha256"], row["status"])
    return found


# Label and field name for each timed phase of a set cover.
COVER_PARTS = (("Build", "build_s"), ("Maintenance", "maintenance_s"), ("Search", "search_s"),
               ("Total", "timed_s"))


def simd_cover(directory, draft=False):
    """Reduce a simd-cover directory to (groups, plan, problems): per-(cohort, hits)
    split-mean phase times across arms, requiring uncapped covers and passed replays."""
    plan, rows, problems = load(directory, ("simd-cover",), draft)
    check_simd_builds(directory)
    capped = [row for row in rows if row["status"] == "ok" and stats(row).get("capped") != "0"]
    if capped:
        fail(f"{len(capped)} setcover runs stopped at max_rounds with tumour samples left, e.g. {capped[0]['cohort']} "
             f"hits={capped[0]['hits']}")
    replays = replay_records(directory)
    reduced = {(point["arm"], point["cohort"], point["hits"]): point for point in points(rows).values()}
    groups = []
    for cohort, ranges in config.HIT_RANGES.items():
        names = [split_name(cohort, seed) for seed in config.SPLIT_SEEDS]
        for hits in ranges:
            found = {arm: [reduced.get((arm, name, hits)) for name in names] for arm in config.SIMD_COVER_ARMS}
            if all(point is None for of_arm in found.values() for point in of_arm):
                continue  # a draft without this cell
            times = {}
            for arm, of_arm in found.items():
                for name, point in zip(names, of_arm):
                    if point is None or point["best"] is None:
                        fail(f"{name} hits={hits} has no completed run in arm {arm}")
                    path = results.answer_path(directory, arm, point)
                    replay = replays.get(str(path.relative_to(directory)))
                    if replay is None or replay[1] != "passed" or replay[0] != verify.sha256(path):
                        fail(f"{path} has no passed replay against an exact top-1 (runner.py simd-cover replays "
                             f"every cover when it finishes)")
                times[arm] = {field: statistics.mean(value(point["best"], field) for point in of_arm)
                              for _, field in COVER_PARTS}
            groups.append({"cohort": cohort, "splits": names, "hits": hits, "points": found, "times": times})
    return groups, plan, problems


def gpu_records(directories):
    found = {}
    for directory in directories:
        path = Path(directory) / "head_to_head.json"
        if not path.is_file():
            fail(f"{directory} holds no head_to_head.json (scripts/gpu_head_to_head.py --out)")
        record = json.loads(path.read_text())
        key = (record["base_cohort"], str(record["hits"]))
        if key in found:
            fail(f"{found[key][0]} and {directory} both hold the GPU method on {key[0]} at {key[1]} hits")
        found[key] = (Path(directory), record)
    return found


def cover(directory, gpu_directories=(), draft=False):
    """Reduce a cover directory (and optional GPU directories) to (table, detail, plan,
    problems): split-mean times and summed rounds, requiring uncapped covers, passed
    replays, and training-side recounts."""
    plan, rows, problems = load(directory, ("cover",), draft)
    reduced = {(point["cohort"], point["method"], cover_settings(point["params"]), point["hits"]): point
               for point in points(rows).values()}
    capped = [row for row in rows if row["method"] == "setcover" and row["status"] == "ok"
              and stats(row).get("capped") != "0"]
    if capped:
        fail(f"{len(capped)} setcover runs stopped at max_rounds with tumour samples left, e.g. {capped[0]['cohort']} "
             f"hits={capped[0]['hits']}")
    replays = replay_records(directory)
    gpu = gpu_records(gpu_directories)
    sha256 = {row["cohort"]: row["cohort_sha256"] for row in rows}
    table, detail = [], []
    used_gpu = set()
    for cohort, ranges in config.HIT_RANGES.items():
        names = [split_name(cohort, seed) for seed in config.SPLIT_SEEDS]
        for hits in ranges:
            if (names[0], "setcover", "", hits) not in reduced:
                continue  # a draft without this cohort
            row = {"cohort": cohort, "hits": hits, "fp_weight": config.DEFAULT_FP_WEIGHT}

            def scored(method, settings, label):
                found, scores = [], []
                for seed, name in zip(config.SPLIT_SEEDS, names):
                    point = reduced.get((name, method, settings, hits))
                    if point is None or point["best"] is None:
                        fail(f"{label} has no completed run on {name} at hits={hits}")
                    path = results.answer_path(directory, "build", point)
                    if method == "setcover":
                        replay = replays.get(str(path.relative_to(directory)))
                        if replay is None or replay[1] != "passed" or replay[0] != verify.sha256(path):
                            fail(f"{path} has no passed replay against an exact top-1 (runner.py cover replays "
                                 f"every cover when it finishes)")
                    result = score_split(path, cohort, seed)
                    found.append(point)
                    scores.append(result)
                    detail.append({"cohort": cohort, "hits": hits, "method": label, "seed": seed, "split": name,
                                   **{field: result.get(field, "") for field in DETAIL_SCORES},
                                   "solution": int(result["solution"]),
                                   "mip_status": result["summary"].get("mip_status", ""),
                                   "objective": result["summary"].get("objective", ""), "replay": "passed"
                                   if method == "setcover" else "", "total_s": point["best_s"]})
                return found, scores

            found, scores = scored("setcover", "", "setcover")
            parts = [stats(point["best"]) for point in found]
            row.update({f"setcover_{part}_s": statistics.mean(float(split[f"{part}_s"]) for split in parts)
                        for part in ("build", "maintenance", "search")},
                       setcover_rounds=sum(int(split["rounds"]) for split in parts),
                       **timed("setcover", found), **aggregate("setcover", scores))
            if (names[0], "setcover", "rebuild=1", hits) in reduced:
                found, _ = scored("setcover", "rebuild=1", "setcover rebuild=1")
                # The two times compare only if both loops build the same cover.
                for name in names:
                    covers = [verify.read_cover(results.answer_path(
                        directory, "build", reduced[(name, "setcover", settings, hits)]))[1]
                        for settings in ("", "rebuild=1")]
                    if covers[0] != covers[1]:
                        fail(f"setcover rebuild=1 built a different cover from setcover in place on {name} at "
                             f"hits={hits}; the two loops must break ties alike")
                row.update(timed("rebuild", found))
            for settings, prefix in GRMIP_POOLS.items():
                if (names[0], "grmip", settings, hits) not in reduced:
                    continue
                label = f"grmip {settings}".strip()
                found, scores = scored("grmip", settings, label)
                summaries = [stats(point["best"]) for point in found]
                shared = {field: {summary[field] for summary in summaries}
                          for field in ("pool", "pool_w", "alpha", "beta", "time_limit", "highs")}
                mixed = [field for field, found_values in shared.items() if len(found_values) > 1]
                if mixed:
                    fail(f"{label} ran with different {', '.join(mixed)} on the splits of {cohort} at hits={hits}")
                values = {**{field: found_values.pop() for field, found_values in shared.items()},
                          "run_s": statistics.mean(float(summary["run_s"]) for summary in summaries),
                          "optimal": sum(s["summary"].get("mip_status") == "optimal" for s in scores),
                          "no_solution": sum(not s["solution"] for s in scores)}
                values["pool"] = int(values["pool"])
                row.update({f"{prefix}_{field}": value for field, value in values.items()},
                           **timed(prefix, found), **aggregate(prefix, [s for s in scores if s["solution"]]))
            if (cohort, hits) in gpu:
                used_gpu.add((cohort, hits))
                row.update(gpu_columns(cohort, hits, names, *gpu[(cohort, hits)], sha256, detail))
            row["splits"] = len(names)
            table.append(row)
    unused = set(gpu) - used_gpu
    if unused:
        fail(f"the GPU method's records for {', '.join(f'{c} at {h} hits' for c, h in sorted(unused))} have no "
             f"row in the set cover table")
    return table, detail, plan, problems


# grmip settings -> table column prefix (top-k pool vs GR-MIP's random pool).
GRMIP_POOLS = {"": "grmip", "pool=random": "grmip_random"}

DETAIL_SCORES = ["combinations", "tp", "fn", "tn", "fp", "sens", "spec", "prec", "f1", "mcc"]


def timed(prefix, found):
    return {f"{prefix}_total_s": statistics.mean(point["best_s"] for point in found),
            f"{prefix}_runs": min(point["completed"] for point in found)}


def aggregate(prefix, splits):
    combinations = spread(s["combinations"] for s in splits)
    mcc = spread(s["mcc"] for s in splits)
    return {f"{prefix}_combinations": combinations[0], f"{prefix}_combinations_sd": combinations[1],
            f"{prefix}_mcc": mcc[0], f"{prefix}_mcc_sd": mcc[1], f"{prefix}_scored": len(splits)}


def head_to_head(splits):
    """Split-mean best times for (cold, warm, ours) at both total and loop boundaries."""
    return {side: {boundary: statistics.mean(min(run[f"{boundary}_s"] for run in split["times"][side])
                                             for split in splits)
                   for boundary in ("total", "loop")} for side in ("cold", "warm", "ours")}


def gpu_columns(cohort, hits, names, directory, record, sha256, detail):
    """Validate and summarize one (cohort, hits) GPU head-to-head record for the cover table."""
    if config.build_is_portable(record["builds"]["build"]):
        fail(f"{directory}: setcover was built with {config.NO_SIMD_FLAG}, but the GPU comparison uses the "
             f"hand-written SIMD build")
    if record["fp_weight"] != config.DEFAULT_FP_WEIGHT:
        fail(f"{directory}: the GPU method ran at w = {record['fp_weight']}, not {config.DEFAULT_FP_WEIGHT}")
    splits = record["splits"]
    if [split["cohort"] for split in splits] != names:
        fail(f"{directory}: the GPU method's covers are not one per split of {cohort}, in order")
    scored = []
    for seed, split in zip(config.SPLIT_SEEDS, splits):
        if split["cohort_sha256"] != sha256.get(split["cohort"]):
            fail(f"{directory}: the GPU method ran on another version of {split['cohort']} than the set cover")
        for side, method in (("cold", "gpu"), ("warm", "gpu"), ("ours", "setcover")):
            if len(split["times"][side]) != record["repeats"][method]:
                fail(f"{directory}: {split['cohort']} has {len(split['times'][side])} {side} times, not "
                     f"{record['repeats'][method]}")
        result = score_split(directory / split["covers"]["gpu"], cohort, seed)
        scored.append(result)
        best = head_to_head([split])
        detail.append({"cohort": cohort, "hits": hits, "method": "GPU method", "seed": seed, "split": split["cohort"],
                       **{field: result.get(field, "") for field in DETAIL_SCORES}, "solution": 1,
                       "mip_status": "", "objective": "", "replay": split["replay"],
                       "total_s": best["cold"]["total"], "warm_total_s": best["warm"]["total"]})
    best = head_to_head(splits)
    return {"gpu_cold_s": best["cold"]["total"], "gpu_warm_s": best["warm"]["total"],
            "gpu_runs": record["repeats"]["gpu"],
            "gpu_optimal": sum(split["replay"] == "passed" for split in splits),
            "gpu_rounds": sum(split["rounds"]["gpu"] for split in splits),
            "gpu_certified": sum(split["gpu_certified"] for split in splits),
            "gpu_list_scale": record.get("gpu_list_scale") or "", "gpu_source": str(directory),
            **aggregate("gpu", scored)}
