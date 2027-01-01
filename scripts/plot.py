# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Draw experiment figures from runner output directories.

Validates directories via report.py (refusing incomplete runs unless --draft)
and independently re-verifies every plotted value before writing: timing points
against rows.csv summary fields, pool objectives against recounted selections,
cover-starts against per-sample classification, and prefix cutoffs against
completed-run counters and cohort checksums.

Outputs go to figures/ (for runs under results/), DIR/figures/ (otherwise), or
--out, as <stem>.pdf plus tables/<stem>.csv and tables/<stem>.txt (prefixed
DRAFT- for drafts; writing final removes draft and vice versa). Figures are
sized for a two-column page; cohort rows share page width with a standalone
legend (*-key*.pdf). Log time axes use µs and span at least two powers of ten
per cohort (compare cohorts by labels).

Input modes:
  1 dir   vary-k (plus prefix-motivation), vary-w, w0 (plus w0-time_vs_k),
          ablation (plus ablation-time_vs_k_w<w>), exclude, scale, pool
          (objectives + solve-time bars), simd-cover, or cover-starts
  2 dirs  vary-k then vary-w -> side-by-side vary_kw-time_vs_{k,w} + vary_kw-key

Usage:
    .venv/bin/python scripts/plot.py results/vary-k
    .venv/bin/python scripts/plot.py results/vary-k results/vary-w
    .venv/bin/python scripts/plot.py results/pool
    .venv/bin/python scripts/plot.py results/cover-starts
"""

import argparse
import csv
import itertools
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import choose  # noqa: E402
import config  # noqa: E402
import evaluate  # noqa: E402
import report  # noqa: E402
import results  # noqa: E402
import verify  # noqa: E402

RED, VIOLET, AMBER, CYAN = "#e41a1c", "#6250d6", "#eda100", "#17a2c4"
GREEN, PINK = "#008300", "#e87ba4"
INK = "#191919"
MUTED = "#666666"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

WITH_INDEX = "sling incl. build"
# Gene-exclusion series: in-query exclusion vs rebuilt index (query only / incl. build).
EXCLUDED = "excluded"
REBUILT = "rebuilt"
REBUILT_BUILD = "rebuilt incl. build"

# Consistent colour/marker per series across figures: RED is reserved for sling,
# PINK never appears alongside RED, and co-plotted series stay colorblind-distinct
# with distinct markers.
STYLES = {
    # Methods.
    "sling": (RED, "o"),
    "lcm": (VIOLET, "s"),
    "fpgrowth": (AMBER, "D"),
    "eclat": (CYAN, "v"),
    # Ablation tiers.
    "UE": (CYAN, "s"),
    "RE": (INK, "p"),
    "RE+CS": (AMBER, "D"),
    "RE+CS+ME": (VIOLET, "^"),
    # Gene exclusion.
    EXCLUDED: (RED, "o"),
    REBUILT: (INK, "s"),
    REBUILT_BUILD: (MUTED, "^"),
    # Hit ranges.
    "2-3": (AMBER, "o"),
    "3": (VIOLET, "s"),
    "6-7": (GREEN, "^"),
    "7": (PINK, "D"),
}

plt.rcParams.update({
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "pdf.fonttype": 42,
})

# Unscaled two-column print dimensions (acmart sigconf: 506.295 pt text,
# 241.147 pt column; 72.27 TeX pt/in).
PRINT_PAGE = 506.295 / 72.27
PRINT_COLUMN = 241.147 / 72.27
# Page-width share filled by side-by-side figures (remainder is inter-figure gap).
PRINT_ROW_FILL = 0.99
# Heights (in): side-by-side row, one-column figure, and one standalone legend line.
PRINT_ROW_HEIGHT, PRINT_COLUMN_HEIGHT, KEY_LINE_HEIGHT = 1.25, 1.55, 0.17
# Top-edge legend above bold, centred panel titles.
TOP_LEGEND = {"loc": "outside upper center", "borderaxespad": 0}
# Compact legend spacing (w=0); shorter handles (ablation) suit solid lines only.
CLOSE_LEGEND = {"handletextpad": 0.4, "columnspacing": 0.8}
SHORT_SAMPLE_LEGEND = {**CLOSE_LEGEND, "handlelength": 1.3}
COLUMN_TITLE = {"fontweight": "bold"}
# Taller for upright x tick labels.
POOL_HEIGHT = 1.7
# Print-size typography and spacing (pt).
PRINT_STYLE = {
    "font.size": 7, "axes.titlesize": 7, "legend.fontsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "ytick.minor.size": 1, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "axes.titlepad": 2, "figure.constrained_layout.w_pad": 0.01,
    "figure.constrained_layout.h_pad": 0.01, "figure.constrained_layout.wspace": 0.01, "hatch.linewidth": 0.5,
    # Minimum handle length for dash patterns.
    "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.columnspacing": 1.2,
}
# Line and marker weights (pt).
PRINT_MARKS = {"linewidth": 1, "markersize": 3.2, "markeredgewidth": 0.7}
# Per-line PRINT_MARKS overrides: REBUILT's open squares enclose coinciding EXCLUDED points.
EXCLUDE_MARKS = {
    EXCLUDED: {},
    REBUILT: {"markersize": 5.4, "markerfacecolor": "white", "markeredgecolor": INK},
    REBUILT_BUILD: {"linestyle": "--", "markersize": 4, "markerfacecolor": "white", "markeredgecolor": MUTED},
}


def series_order(experiment, labels):
    """Return legend order for experiment (ablation tiers, or sling first then config order)."""
    if experiment == "ablation":
        order = list(config.ABLATION_TIERS)
    elif experiment == "w0":
        order = ["sling", WITH_INDEX, *config.SIGNED_BASELINES, *config.W0_BASELINES]
    elif experiment in ("vary-k", "vary-w"):
        order = ["sling", WITH_INDEX, *config.SIGNED_BASELINES]
    else:
        report.fail(f"no series order for experiment {experiment!r}")
    missing = set(labels) - set(order)
    if missing:
        report.fail(f"series {', '.join(sorted(missing))} have no place in the {experiment} figures")
    return order


def styles(order):
    """Map series to (color, marker, linestyle, facecolor); WITH_INDEX uses sling dashed/open."""
    named = [label for label in order if label != WITH_INDEX]
    missing = [label for label in named if label not in STYLES]
    if missing:
        report.fail(f"no colour for {', '.join(missing)}: add each to STYLES in scripts/plot.py")
    if len({STYLES[label][0] for label in named}) < len(named):
        report.fail(f"two of {', '.join(named)} have one colour: give each series of a figure its own in STYLES in "
                    f"scripts/plot.py")
    found = {label: (*STYLES[label], "-", None) for label in named}
    if WITH_INDEX in order:
        colour, marker, _, _ = found["sling"]
        found[WITH_INDEX] = (colour, marker, "--", "white")
    return found


def line_style(style, marks):
    colour, marker, dash, face = style
    return {"color": colour, "marker": marker, "linestyle": dash, "markeredgecolor": colour if face else "white",
            "markerfacecolor": face or colour, **marks}


def timed_from_summary(row, field):
    """Recompute a run's timed window or named field directly from its summary line."""
    if field == "query_s":
        return float(row["query_s"])
    fields = dict(item.split("=", 1) for item in row["stats"].split())
    if field != "timed_s":
        return float(fields[field])
    parts = config.timed_window(row["method"])
    return sum(float(fields[part]) if part in fields else float(row[part]) for part in parts)


def nodes_visited(row):
    """Return total sling nodes visited: prefix_nodes (0 unless widened) + nodes."""
    fields = report.stats(row)
    return int(fields["prefix_nodes"]) + int(fields["nodes"])


def raw_times(directory, key_of, field):
    """Map key_of(row) -> min completed time by field (or None if all timed out) from rows.csv."""
    found = defaultdict(list)
    with open(Path(directory) / "rows.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = key_of(row)
            if key is None:
                continue
            completed = found[key]
            if row["status"] == "ok":
                completed.append(timed_from_summary(row, field))
    return {key: min(completed, default=None) for key, completed in found.items()}


def raw_points(directory, label_of, field):
    """raw_times keyed by (cohort, hits, series, k, weight, params)."""
    def key_of(row):
        series = label_of(row)
        if series is None:
            return None
        return row["cohort"], row["hits"], series, row["k"], row["weight"], row["params"]

    return raw_times(directory, key_of, field)


def close(a, b):
    # timed_s has 1 ns precision; recomputed sums may differ in the last place.
    return abs(a - b) <= 1e-9 + 1e-9 * abs(b)


def check_figure(panels, expected_x, raw, cohort, x_field, order, skipped, expected_series):
    """Verify plotted lines against recomputed rows.csv bests, expected x positions,
    captioned timeouts, and expected_series presence; return list of problems."""
    problems = []
    for hits, ax in panels.items():
        drawn = {line.get_label(): line for line in ax.get_lines() if not line.get_label().startswith("_")}
        for series in order:
            cells = {key: value for key, value in raw.items()
                     if key[0] == cohort and key[1] == hits and key[2] == series}
            if not cells:
                if series in expected_series:
                    problems.append(f"{cohort} h={hits} {series}: no runs found")
                if series in drawn:
                    problems.append(f"{cohort} h={hits} {series}: drawn, but no raw rows found")
                continue
            line = drawn.get(series)
            xs = list(line.get_xdata()) if line is not None else []
            ys = list(line.get_ydata()) if line is not None else []
            for x in expected_x:
                matches = [key for key in cells if x_field(key) == x]
                if not matches:
                    problems.append(f"{cohort} h={hits} {series}: no run at {x}")
                    continue
                if len(matches) > 1:
                    problems.append(f"{cohort} h={hits} {series}: {len(matches)} distinct runs share x={x}")
                    continue
                fastest = cells[matches[0]]
                if fastest is None:
                    if (hits, series, x) not in skipped:
                        problems.append(f"{cohort} h={hits} {series} at {x}: every run timed out, but the "
                                        f"caption does not say so")
                    if x in xs:
                        problems.append(f"{cohort} h={hits} {series} at {x}: drawn, but no run completed")
                    continue
                if x not in xs:
                    problems.append(f"{cohort} h={hits} {series}: point at {x} is missing from the figure")
                    continue
                if not close(ys[xs.index(x)], fastest):
                    problems.append(f"{cohort} h={hits} {series} at {x}: drawn {ys[xs.index(x)]!r}, but the "
                                    f"fastest run recomputes to {fastest!r}")
            if len(xs) != len(set(xs)):
                problems.append(f"{cohort} h={hits} {series}: a position is drawn twice")
    return problems


TIME_UNIT = " (µs)"
OWN_TIME_AXES = "Each cohort has its own time axis."


def format_axes(ax, xs, x_label, tick_label=None):
    """Configure log axes with ticks at xs; y values are seconds labelled in microseconds."""
    ax.set_xlabel(x_label)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    label = tick_label or (lambda v: f"{v:,g}")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: label(v)))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"$10^{{{round(math.log10(v * 1e6))}}}$"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def thin_x_labels(fig, axes):
    """Hide x tick labels within half a fontsize of a neighbour (first and last win)."""
    fig.draw_without_rendering()
    for ax in axes:
        first, *rest = ax.get_xticklabels()
        gap = first.get_fontsize() / 2 * fig.dpi / 72
        start, edge = first.get_window_extent().x1, math.inf
        for label in reversed(rest):
            box = label.get_window_extent()
            if box.x1 + gap > edge or box.x0 - gap < start:
                label.set_visible(False)
            else:
                edge = box.x0


def compact_count(value):
    return f"{value / 1000:g}k" if value >= 1000 and value % 1000 == 0 else f"{value:,g}"


def fit_legend(fig, handles, labels, **legend):
    """Place a row-major legend using the most columns that fit fig width; return line count."""
    for columns in range(len(labels), 0, -1):
        # Matplotlib fills legends column-major; reorder for row-major display.
        order = [i for column in range(columns) for i in range(column, len(labels), columns)]
        placed = fig.legend([handles[i] for i in order], [labels[i] for i in order], ncols=columns, **legend)
        fig.draw_without_rendering()
        if columns == 1 or placed.get_window_extent().width <= fig.bbox.width:
            return math.ceil(len(labels) / columns)
        placed.remove()


def time_range(low, high):
    """Widen a log time range to the nearest powers of ten containing at least two ticks."""
    low, high = math.log10(low), math.log10(high)
    while math.floor(high) - math.ceil(low) < 1:
        below, above = math.ceil(low) - 1, math.floor(high) + 1
        if low - below <= above - high:
            low = below
        else:
            high = above
    return 10.0 ** low, 10.0 ** high


def fit_time_axis(axes):
    if not any(ax.lines for ax in axes):
        return  # every run timed out
    axes[0].set_ylim(*time_range(*axes[0].get_ylim()))
    axes[0].yaxis.set_major_locator(ticker.LogLocator(numticks=7))


def plot_series(ax, hits, lines, order, style):
    """Plot one panel's series; return {(hits, series, x)} that had no completed run."""
    skipped = set()
    for rank, series in enumerate(order):
        line = lines.get(series)
        if not line:
            continue
        drawn = [p for p in line if p["best_s"] is not None]
        skipped |= {(hits, series, p["x"]) for p in line if p["best_s"] is None}
        xs = [p["x"] for p in drawn]
        ax.plot(xs, [p["best_s"] for p in drawn], label=series, **line_style(style[series], PRINT_MARKS),
                # Draw earlier series on top so sling stays visible on overlap.
                zorder=3 + len(order) - rank)
    return skipped


def write_series_points(path, points):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "cohort", "hits", "series", "method", "params", "k", "weight", "fp_weight",
                         "time", "best_s", "slowest_s", "runs", "completed", "timeouts"])
        for series, p in points:
            writer.writerow([p["source"], p["cohort"], p["hits"], series, p["method"], p["params"], p["k"],
                             p["weight"], p["fp_weight"], p["field"],
                             "" if p["best_s"] is None else repr(p["best_s"]),
                             "" if p["slowest_s"] is None else repr(p["slowest_s"]),
                             p["runs"], p["completed"], p["timeouts"]])


@plt.rc_context(PRINT_STYLE)
def draw(spec, out_dir):
    """Draw, check, and write one figure of a row sized by set_print_row; return written paths.
    The row's shared legend is drawn by draw_series_key."""
    data, order, style = spec["data"], spec["order"], styles(spec["order"])
    panels = [hits for hits in spec["hits"] if hits in data]
    fig, axes = plt.subplots(1, len(panels), figsize=(spec["print_width"], PRINT_ROW_HEIGHT), sharey=True,
                             squeeze=False, layout="constrained")
    axes = list(axes[0])
    skipped = set()
    for ax, hits in zip(axes, panels):
        skipped |= plot_series(ax, hits, data[hits], order, style)
        mark = " · DRAFT" if spec["draft"] and ax is axes[0] else ""
        ax.set_title(f"h = {hits.replace('-', '–')}{mark}", loc="left")
        format_axes(ax, spec["x_values"], spec["x_label"])
    fit_time_axis(axes)
    axes[0].set_ylabel(spec["y_label"] + TIME_UNIT)

    notes = [f"{spec['cohort']} h={hits.replace('-', '–')} {series} at {spec['x_name']} = {x:g}: every run timed "
             f"out ({config.TIMEOUT:g} s), so no point is drawn" for hits, series, x in sorted(skipped)]
    problems = []
    expected_series = () if spec["draft"] else spec["expected_series"]
    for directory, label_of, field, series in spec["sources"]:
        problems += check_figure(dict(zip(panels, axes)), spec["x_values"], raw_points(directory, label_of, field),
                                 spec["cohort"], spec["x_of"], [s for s in order if s in series], skipped,
                                 expected_series)
    for hits, ax in zip(panels, axes):
        extra = {line.get_label() for line in ax.get_lines() if not line.get_label().startswith("_")} - set(order)
        if extra:
            problems.append(f"{spec['cohort']} h={hits}: lines with no series: {', '.join(sorted(extra))}")
    missing = [hits for hits in spec["hits"] if hits not in data]
    if missing and not spec["draft"]:
        problems.append(f"{spec['cohort']}: no panel for hit ranges {', '.join(missing)}")
    report.finish_check(problems, spec["stem"], "the raw rows")

    pdf, points, caption = report.output_paths(out_dir, spec["stem"], spec["draft"],
                                               [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
    thin_x_labels(fig, axes)
    fig.savefig(pdf)
    plt.close(fig)
    write_series_points(points, [(series, p) for hits in panels for series in order
                                 for p in data[hits].get(series, [])])
    lines = [spec["caption"], "", *(f"- {note}" for note in spec["notes"] + spec["legend_notes"] + notes)]
    caption.write_text("\n".join(lines) + "\n\n" + "\n\n".join(spec["provenance"]) + "\n")
    return [pdf, points, caption]


@plt.rc_context(PRINT_STYLE)
def draw_key(out_dir, key, draft, handles, labels, width, **legend):
    """Draw a standalone legend PDF of width `width`; return its path."""
    fig = plt.figure(figsize=(width, KEY_LINE_HEIGHT))
    lines = fit_legend(fig, handles, labels, loc="center", **legend)
    fig.set_size_inches(width, lines * KEY_LINE_HEIGHT)
    pdf, = report.output_paths(out_dir, key, draft, [("", ".pdf")])
    fig.savefig(pdf)
    plt.close(fig)
    return pdf


def draw_series_key(specs, out_dir):
    order = specs[0]["order"]
    style = styles(order)
    drawn = {series for spec in specs for panel in spec["data"].values() for series in panel}
    labels = [series for series in order if series in drawn]
    handles = [Line2D([], [], **line_style(style[series], PRINT_MARKS)) for series in labels]
    return draw_key(out_dir, specs[0]["key"], any(spec["draft"] for spec in specs), handles, labels, PRINT_PAGE)


def row_width(panels, total):
    return PRINT_PAGE * PRINT_ROW_FILL * panels / total


def set_print_row(specs, key):
    """Assign panel-proportional print widths and shared legend key to a row of specs."""
    panels = [sum(hits in spec["data"] for hits in spec["hits"]) for spec in specs]
    name = (report.DRAFT_PREFIX if any(spec["draft"] for spec in specs) else "") + key
    for spec, count in zip(specs, panels):
        spec["print_width"] = row_width(count, sum(panels))
        spec["key"] = key
        spec["legend_notes"] = [f"The legend, shared by the cohorts set side by side, is {name}.pdf."]


def repeats_text(plan):
    count, = set(plan["repeats"].values())
    return f"the best of {count} runs" if count > 1 else "a single run"


def points_text(plan):
    return f"Each point is {repeats_text(plan)}."


TIMED_COMPARISON = (
    "Loading the dataset is excluded. Competitors build their own structures in every query, so their time "
    "includes them. sling is shown twice, from the same runs: query time alone (its index is built once per "
    "dataset and reported separately), and including its index build (the cost of a single query on a new "
    "dataset)."
)
TIMED_COMPETITORS_ONLY = (
    "Loading the dataset is excluded. These methods build their own structures in every query, so their time "
    "includes them."
)


def with_index_curves(experiment, rows, data):
    """Add sling query_s (incl. index build) curves to data if default sling runs exist."""
    sling = [row for row in rows if row["method"] == "sling" and not row["params"]]
    if not sling:
        return False
    extra = report.curves(experiment, sling, field="query_s", label=lambda row: WITH_INDEX)
    for cohort, panels in extra.items():
        for hits, lines in panels.items():
            data[cohort][hits].update(lines)
    return True


def cohort_order(cohorts):
    known = list(config.HIT_RANGES)
    return sorted(cohorts, key=lambda c: (known.index(c) if c in known else len(known), c))


def slice_specs(directory, experiment, slice_rows, problems, row_filter, expected,
                x_of, x_name, x_label, x_values, include_build, describe):
    """Builds one figure spec per cohort for a single fixed slice of rows."""
    data = report.curves(experiment, slice_rows)
    has_build = include_build and with_index_curves(experiment, slice_rows, data)
    labels = {series for panels in data.values() for lines in panels.values() for series in lines}
    order = series_order(experiment, labels)
    sources = [(directory,
                lambda row, f=row_filter: report.series_label(experiment, row) if f(row) else None,
                "timed_s", set(order) - {WITH_INDEX})]
    if has_build:
        sources.append((directory,
                        lambda row, f=row_filter: (WITH_INDEX if f(row) and row["method"] == "sling"
                                                   and not row["params"] else None),
                        "query_s", {WITH_INDEX}))
    specs = []
    for cohort in cohort_order(data):
        hits = config.HIT_RANGES.get(cohort, [])
        info = describe(cohort, has_build)
        specs.append({
            "cohort": cohort, "data": data[cohort], "order": order, "hits": hits,
            "expected_series": expected, "draft": bool(problems),
            "sources": sources, "x_of": x_of, "x_name": x_name, "x_label": x_label,
            "x_values": x_values, "y_label": "Time" if include_build else "Query time",
            "provenance": report.provenance(directory, problems), **info,
        })
    return specs


def experiment_specs(directory, plan, rows, problems):
    experiment = plan["experiment"]
    specs = []
    if experiment == "vary-k":
        present = {row["weight"] for row in rows}
        weights = ([w for w in config.DEFAULT_FP_WEIGHTS if w in present]
                   + sorted(present - set(config.DEFAULT_FP_WEIGHTS)))
        for weight in weights:
            slice_rows = [row for row in rows if row["weight"] == weight]

            def describe_k(cohort, has_build, weight=weight):
                timed_note = TIMED_COMPARISON if has_build else TIMED_COMPETITORS_ONLY
                return {
                    "stem": f"vary_k-time_vs_k-{cohort}_w{weight}",
                    "caption": f"Time against k on {cohort} at w = {weight}, one panel per hit range h.",
                    "notes": [points_text(plan), timed_note],
                }

            found = slice_specs(
                directory, experiment, slice_rows, problems,
                row_filter=lambda row, w=weight: row["weight"] == w,
                expected={*config.sweep_methods(), WITH_INDEX},
                x_of=lambda key: int(key[3]), x_name="k", x_label="k",
                x_values=config.K_VALUES, include_build=True, describe=describe_k,
            )
            set_print_row(found, f"vary_k-key_w{weight}")
            specs += found
    elif experiment == "vary-w":
        present = {int(row["k"]) for row in rows}
        ks = [k for k in config.DEFAULT_KS if k in present] + sorted(present - set(config.DEFAULT_KS))
        for fixed_k in ks:
            slice_rows = [row for row in rows if int(row["k"]) == fixed_k]

            def describe_w(cohort, has_build, fixed_k=fixed_k):
                timed_note = TIMED_COMPARISON if has_build else TIMED_COMPETITORS_ONLY
                return {
                    "stem": f"vary_w-time_vs_w-{cohort}_k{fixed_k}",
                    "caption": f"Time against w on {cohort} at k = {fixed_k}, one panel per hit range h.",
                    "notes": [points_text(plan), timed_note],
                }

            found = slice_specs(
                directory, experiment, slice_rows, problems,
                row_filter=lambda row, k=str(fixed_k): row["k"] == k,
                expected={*config.sweep_methods(), WITH_INDEX},
                x_of=lambda key: float(key[4]), x_name="w", x_label="w",
                x_values=[float(w) for w in config.W_VALUES], include_build=True, describe=describe_w,
            )
            set_print_row(found, f"vary_w-key_k{fixed_k}")
            specs += found
    elif experiment == "w0":
        found = slice_specs(
            directory, experiment, rows, problems,
            row_filter=lambda row: True,
            expected={*config.w0_methods(), WITH_INDEX},
            x_of=lambda key: int(key[3]), x_name="k", x_label="k",
            x_values=config.K_VALUES, include_build=True,
            describe=lambda cohort, has_build: {
                "stem": f"w0-time_vs_k-{cohort}",
                "caption": f"Time against k on {cohort} at w = 0 (score = sup_T: ordinary top-k itemset mining), "
                           f"one panel per hit range h.",
                "notes": [points_text(plan),
                          *(["At w = 0, lcm mines tumour rows only."] if "lcm" in plan["repeats"] else []),
                          TIMED_COMPARISON if has_build else TIMED_COMPETITORS_ONLY],
            },
        )
        set_print_row(found, "w0-key")
        specs += found
    else:
        found = slice_specs(
            directory, experiment, rows, problems,
            row_filter=lambda row: True,
            expected=set(config.ABLATION_TIERS),
            x_of=lambda key: int(key[3]), x_name="k", x_label="k",
            x_values=config.K_VALUES, include_build=False,
            describe=lambda cohort, has_build: {
                "stem": f"ablation-time_vs_k-{cohort}_w{config.DEFAULT_FP_WEIGHT}",
                "caption": f"Query time against k on {cohort} at w = {config.DEFAULT_FP_WEIGHT} as the "
                           f"search's components are added, one panel per hit range h.",
                "notes": [points_text(plan),
                          "UE: unordered expansion, one tree per gene in input order, bounding scores by tumour "
                          "support alone; RE: root expansion, the same in decreasing order of tumour support, "
                          "which ends the search early; IP: the initial prefix, which searches the genes of highest "
                          "tumour support first and skips the expansion if no other gene can beat the k-th best "
                          "score; CS: the common-support lower bound on normal support; ME: the maximum-extension "
                          "lower bound. sling adds IP to RE+CS+ME.",
                          "CS runs while at least three genes can still be added, or two in RE+CS, which has no ME.",
                          "Every tier is the same build, reading its switches at run time, and returned the same "
                          "scores.",
                          "Query time excludes loading the dataset and building the index; it includes "
                          "allocating the query's per-depth working space."],
            },
        )
        set_print_row(found, f"ablation-key_w{config.DEFAULT_FP_WEIGHT}")
        specs += found
    return specs


def sweep_specs(directory, experiment, draft):
    """Return {cohort: spec} at the default fixed setting (DEFAULT_FP_WEIGHT or DEFAULT_K)."""
    plan, rows, problems = report.load(directory, (experiment,), draft)
    suffix = f"_w{config.DEFAULT_FP_WEIGHT}" if experiment == "vary-k" else f"_k{config.DEFAULT_K}"
    specs = {}
    for spec in experiment_specs(directory, plan, rows, problems):
        if spec["stem"].endswith(suffix):
            for panel in spec["data"].values():
                for line in panel.values():
                    for p in line:
                        p["source"] = str(directory)
            specs[spec["cohort"]] = spec
    return specs


def fastest_times(figures):
    """Recompute {(dir, cohort, hits, k, weight, series): best_s} across all cells from rows.csv."""
    times = {}
    for spec in figures:
        for directory, label_of, field, _ in spec["sources"]:
            for (cohort, hits, series, k, weight, _), fastest in raw_points(directory, label_of, field).items():
                if fastest is not None:
                    times[(str(directory), cohort, hits, k, weight, series)] = fastest
    return times


def ratios_to(times, own):
    """{series: every ratio of its time to own's at the same query}."""
    base = {key[:5]: t for key, t in times.items() if key[5] == own}
    found = defaultdict(list)
    for key, t in times.items():
        if key[:5] in base:
            found[key[5]].append(t / base[key[:5]])
    return found


def upper_ms(seconds):
    """Round seconds up to 0.01 ms as an upper bound; pre-round to 1 ns to avoid float overshoot."""
    return math.ceil(round(seconds * 1e9) / 10_000) / 100


def bounds_notes(times, over):
    """Return caption note summarizing sling's max time and min speedup over competitors across `times`."""
    parts = []
    for own in ("sling", WITH_INDEX):
        others = [r for series, ratios in ratios_to(times, own).items() if series not in ("sling", WITH_INDEX)
                  for r in ratios]
        if others:
            slowest = max(t for key, t in times.items() if key[5] == own)
            parts.append((upper_ms(slowest), math.floor(min(others))))
    if not parts:
        return []
    note = (f"Over {over}, including those not drawn, sling takes at most {parts[0][0]:.2f} ms and every other "
            f"method at least {parts[0][1]:,} times as long")
    if len(parts) > 1:
        note += f"; counting the index build, at most {parts[1][0]:.2f} ms and at least {parts[1][1]:,} times"
    return [note + "."]


def draw_hit_range_figure(figures, stem, out_dir, size, what, notes, y_ranges=None, own_legend=True,
                          sources=None, legend_spacing=None):
    """Draw, check, and write a per-cohort figure at config.FIGURE_HITS; return (paths, handles).
    With own_legend, adds a top legend (growing height for lines past 2); `sources` overrides provenance."""
    draft = any(spec["draft"] for spec in figures.values())
    cohorts = [cohort for cohort, hits in config.FIGURE_HITS.items()
               if hits in figures.get(cohort, {}).get("data", {})]
    if not cohorts or (not draft and len(cohorts) < len(config.FIGURE_HITS)):
        report.fail(f"{stem}: a cohort's hit range in config.FIGURE_HITS has no data")
    order = max((figures[cohort]["order"] for cohort in cohorts), key=len)
    style = styles(order)
    fig, axes = plt.subplots(1, len(cohorts), figsize=size, squeeze=False, layout="constrained")
    axes = list(axes[0])
    points, skipped_all, problems, handles = [], [], [], {}
    for ax, cohort in zip(axes, cohorts):
        hits, spec = config.FIGURE_HITS[cohort], figures[cohort]
        drawn = spec["order"]
        skipped = plot_series(ax, hits, spec["data"][hits], drawn, style)
        mark = " · DRAFT" if spec["draft"] and ax is axes[0] else ""
        ax.set_title(f"{cohort} ({hits_label(hits)}){mark}", **COLUMN_TITLE)
        format_axes(ax, spec["x_values"], spec["x_label"])
        if y_ranges and cohort in y_ranges:
            ax.set_ylim(*y_ranges[cohort])
        fit_time_axis([ax])
        expected = () if spec["draft"] else spec["expected_series"]
        for directory, label_of, field, series in spec["sources"]:
            problems += check_figure({hits: ax}, spec["x_values"], raw_points(directory, label_of, field), cohort,
                                     spec["x_of"], [s for s in drawn if s in series], skipped, expected)
        points += [(series, p) for series in drawn for p in spec["data"][hits].get(series, [])]
        skipped_all += [(cohort, series, spec["x_name"], x) for _, series, x in sorted(skipped)]
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    axes[0].set_ylabel(figures[cohorts[0]]["y_label"] + TIME_UNIT)
    handles = {label: handles[label] for label in sorted(handles, key=order.index)}
    report.finish_check(problems, stem, "the raw rows")
    if own_legend:
        lines = fit_legend(fig, list(handles.values()), list(handles), **TOP_LEGEND, labelspacing=0.3,
                           **(legend_spacing or {}))
        fig.set_size_inches(size[0], size[1] + max(0, lines - 2) * KEY_LINE_HEIGHT)
    pdf, table, caption = report.output_paths(out_dir, stem, draft,
                                              [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
    thin_x_labels(fig, axes)
    fig.savefig(pdf)
    plt.close(fig)
    write_series_points(table, points)
    every = list(dict.fromkeys(note for cohort in cohorts for note in figures[cohort]["notes"]))
    every += [OWN_TIME_AXES, *notes]
    every += [f"{cohort} {series} at {name} = {x:g}: every run timed out ({config.TIMEOUT:g} s), so no point is "
              f"drawn" for cohort, series, name, x in skipped_all]
    caption.write_text(f"{what}, one panel per cohort at the hit range in its title.\n\n"
                       + "".join(f"- {note}\n" for note in every) + "\n"
                       + "\n\n".join(sources or figures[cohorts[0]]["provenance"]) + "\n")
    return [pdf, table, caption], handles


@plt.rc_context(PRINT_STYLE)
def draw_one_hit_range(specs, experiment, out_dir):
    """Draw one-column ablation or w=0 summary figure at config.FIGURE_HITS."""
    figures = {spec["cohort"]: spec for spec in specs}
    times = fastest_times(specs)
    if experiment == "ablation":
        stem = f"ablation-time_vs_k_w{config.DEFAULT_FP_WEIGHT}"
        what = f"Query time against k at w = {config.DEFAULT_FP_WEIGHT} as the search's components are added"
        ratios = ratios_to(times, "sling")
        notes = ["Each tier's time over sling's, across every hit range and k including those not drawn: "
                 + "; ".join(f"{tier} {min(ratios[tier]):.3g} to {max(ratios[tier]):.3g} times"
                             for tier in config.ABLATION_TIERS if tier != "sling" and ratios.get(tier)) + "."]
    else:
        stem = "w0-time_vs_k"
        what = "Time against k at w = 0 (score = sup_T: ordinary top-k itemset mining)"
        notes = bounds_notes(times, "every hit range and k")
    paths, _ = draw_hit_range_figure(figures, stem, out_dir, (PRINT_COLUMN, PRINT_COLUMN_HEIGHT), what, notes,
                                     legend_spacing=SHORT_SAMPLE_LEGEND if experiment == "ablation" else CLOSE_LEGEND)
    return paths


@plt.rc_context(PRINT_STYLE)
def draw_sweep_pair(k_directory, w_directory, out_dir, draft):
    """Draw side-by-side vary-k and vary-w figures at config.FIGURE_HITS with a shared legend."""
    sweeps = [sweep_specs(k_directory, "vary-k", draft), sweep_specs(w_directory, "vary-w", draft)]
    draft = any(spec["draft"] for specs in sweeps for spec in specs.values())
    # One range of times per cohort for both figures, so that they compare at a glance.
    times = {cohort: [p["best_s"] for specs in sweeps
                      for line in specs.get(cohort, {}).get("data", {}).get(hits, {}).values() for p in line
                      if p["best_s"] is not None] for cohort, hits in config.FIGURE_HITS.items()}
    ranges = {cohort: (min(of) / 2, max(of) * 2) for cohort, of in times.items() if of}
    every = fastest_times([spec for specs in sweeps for spec in specs.values()])
    key, paths, handles = "vary_kw-key", [], {}
    notes = ["A cohort's time axis has the same range in the two sweeps' figures.",
             *bounds_notes(every, "every hit range, k and w of the two sweeps"),
             f"The legend, shared by the two sweeps' figures, is {report.DRAFT_PREFIX if draft else ''}{key}.pdf."]
    held = [f"w = {config.DEFAULT_FP_WEIGHT}", f"k = {config.DEFAULT_K}"]
    # The bounds take in both sweeps' runs, so each caption names both, its own first.
    k_runs, w_runs = (next(iter(specs.values()))["provenance"] if specs else [] for specs in sweeps)
    for specs, x_name, fixed, sources in zip(sweeps, ("k", "w"), held, (k_runs + w_runs, w_runs + k_runs)):
        written, found = draw_hit_range_figure(
            specs, f"vary_kw-time_vs_{x_name}", out_dir, (row_width(1, len(sweeps)), PRINT_ROW_HEIGHT),
            f"Time against {x_name} at {fixed}", notes,
            y_ranges=ranges, own_legend=False, sources=sources)
        paths += written
        handles.update(found)
    paths.append(draw_key(out_dir, key, draft, list(handles.values()), list(handles), PRINT_PAGE))
    return paths


def check_prefix_motivation(directory, panels):
    """Verify prefix counters across all completed runs in rows.csv (widening vs settled)."""
    raw = results.read_rows(directory)
    for p in panels:
        runs = [r for r in raw if r["status"] == "ok" and r["arm"] == p["arm"]
                and results.config_key(r) == results.config_key(p)]
        # Widening queries record prefix_theta and widened; settled queries record 0 for both.
        expected = ((2, 1, p["first_width"], p["prefix_theta"], p["first_excluded"] - 1, int(p["k"]))
                    if p["widens"] else (1, 1, p["first_width"], 0.0, 0, int(p["k"])))
        try:
            recorded = set()
            for run in runs:
                fields = report.stats(run)
                recorded.add((int(fields["phases"]), int(fields["certified"]), int(fields["first_width"]),
                              float(fields["prefix_theta"]), int(fields["widened"]), int(run["results"])))
        except (KeyError, ValueError) as error:
            report.fail(f"{p['cohort']}: invalid prefix counters in rows.csv: {error}")
        if len(runs) != p["completed"] or recorded != {expected}:
            report.fail(f"{p['cohort']}: expected (phases, certified, first_width, prefix_theta, widened, results) "
                        f"{expected}, got {recorded} from rows.csv")


@plt.rc_context(PRINT_STYLE)
def draw_prefix_motivation(directory, out_dir, rows, problems):
    """Draw one-column prefix-bound motivation figure on ranked tumour supports."""
    draft = bool(problems)
    panels, notes = report.prefix_motivation(rows, draft)
    if not panels:
        print("Skipping prefix motivation figure. " + " ".join(notes), file=sys.stderr)
        return []
    check_prefix_motivation(directory, panels)

    fig, axes = plt.subplots(1, len(panels), figsize=(PRINT_COLUMN, PRINT_ROW_HEIGHT), layout="constrained",
                             squeeze=False)
    for ax, p in zip(axes[0], panels):
        support, first, m, theta = p["support"], p["first_excluded"], p["first_width"], p["prefix_theta"]
        n = len(support)
        hits = p["hits"].replace("-", "–")
        ax.set_title(f"{p['cohort']} (h = {hits})" + (" · DRAFT" if draft else ""), **COLUMN_TITLE)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000, n])
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlim(1, n)
        # Four major intervals and space above the last gridline for the percentage.
        ticks = ticker.MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(0, support[0])
        ax.set_yticks(ticks[:5])
        ax.set_ylim(0, max(support[0], 4.8 * ticks[1]))
        ax.axvspan(first, n, facecolor=MUTED, alpha=0.12, linewidth=0, zorder=0)
        # First excluded rank can overlap prefix end on log scale; mark prefix end only.
        curve, = ax.plot(range(1, n + 1), support, color=VIOLET, linewidth=1, zorder=3,
                         marker="o", markevery=[m - 1], markersize=3.5, markeredgecolor="white", markeredgewidth=0.6)
        threshold = ax.axhline(theta, color=RED, linewidth=1, linestyle="--", zorder=2)
        ax.text(0.97, 0.9, f"{p['excluded_percent']:.2f}% excluded", transform=ax.transAxes,
                ha="right", va="center", fontsize=6.5)
        ax.annotate(f"{m} genes", (m, support[m - 1]), xytext=(5, 1), textcoords="offset points",
                    va="center", fontsize=6.5)
        ax.annotate(f"θ = {theta:g}", (1, theta), xytext=(2, -2), textcoords="offset points",
                    va="top", fontsize=6.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    axes[0, 0].set_ylabel("Tumor support")
    # The panels share one x label and legend: a column is too narrow to repeat them.
    fig.supxlabel("Gene rank by tumor support", fontsize="medium", color=MUTED)
    fig.legend([curve, threshold], ["End of prefix", f"{config.DEFAULT_K}th score in prefix (θ)"],
               **TOP_LEGEND, ncols=2)
    pdf, points, caption = report.output_paths(out_dir, "prefix-motivation", draft,
                                              [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
    fig.savefig(pdf)
    plt.close(fig)
    fields = ["cohort", "hits", "method", "params", "k", "weight", "fp_weight", "runs", "completed",
              "first_width", "prefix_theta", "first_excluded", "excluded_percent"]
    with points.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*fields, "genes", "rank", "tumour_support"])
        for p in panels:
            values = [p[field] for field in fields]
            for rank, t in enumerate(p["support"], 1):
                writer.writerow([*values, len(p["support"]), rank, t])
    lines = [f"Tumour support by gene rank and the initial threshold of sling at k = {panels[0]['k']} and "
             f"w = {panels[0]['weight']}, one panel per cohort at the hit range h in its title.",
             "The circle marks the end of the default prefix. The dashed line gives its k-th score.",
             "Shading covers the ranks the search rules out: past the initial prefix, the genes with support "
             "at most that score. The percentage is the number of shaded genes divided by all genes in the "
             "cohort. Rank uses a logarithmic scale.",
             *(f"{p['cohort']}: the initial prefix settles the query, so the search does not widen; its k-th "
               f"score is computed here from the prefix's combinations." for p in panels if not p["widens"]),
             *(f"data/{p['cohort']} (cohort SHA-256 {p['best']['cohort_sha256']})" for p in panels),
             *notes, *report.provenance(directory, problems)]
    caption.write_text("\n\n".join(lines) + "\n")
    return [pdf, points, caption]


def check_cover_starts(record, drawn):
    """Verify plotted MCC and overlap independently of bitsets via per-sample classification."""
    for cohort, (ranks, mcc, shares) in drawn.items():
        covers = record["cohorts"][cohort]["covers"]
        size = len(covers[0])
        sorted_covers = [[sorted(genes) for *_, genes in cover[:size]] for cover in covers]
        tumour, normal = (evaluate.read_samples(config.DATA_DIR / cohort, kind) for kind in ("tumour", "normal"))
        if ranks != list(range(1, len(covers) + 1)):
            report.fail(f"cover starts figure: {cohort} does not draw every starting rank once")
        for rank, got_mcc, got_share in zip(ranks, mcc, shares):
            used = [genes for *_, genes in covers[rank - 1][:size]]
            tp, fp = evaluate.classify(tumour, used), evaluate.classify(normal, used)
            want_mcc = evaluate.metrics(tp, len(tumour) - tp, len(normal) - fp, fp)["mcc"]
            own = sorted_covers[rank - 1]
            others = sorted_covers[:rank - 1] + sorted_covers[rank:]
            want_share = sum(sum(genes in other for genes in own) / ((len(own) + len(other)) / 2)
                             for other in others) / len(others)
            if not (math.isclose(got_mcc, want_mcc, abs_tol=1e-12) and math.isclose(got_share, want_share)):
                report.fail(f"cover starts figure: {cohort}, rank {rank}: drawn {got_mcc!r} and {got_share!r}, but "
                            f"the cover recounts to {want_mcc!r} and {want_share!r}")


@plt.rc_context(PRINT_STYLE)
def draw_cover_starts(directory, out_dir):
    """Draw, check, and write the one-column cover-starts figure."""
    reduced, record = report.cover_starts(directory)
    series = [("MCC at standard size", (VIOLET, "o")), ("Mean share with other covers", (GREEN, "s"))]
    fig, axes = plt.subplots(1, len(reduced), figsize=(PRINT_COLUMN, PRINT_COLUMN_HEIGHT), sharey=True,
                             squeeze=False, layout="constrained")
    drawn = {}
    for ax, (cohort, found) in zip(axes[0], reduced.items()):
        ranks = [p["start_rank"] for p in found["points"]]
        mcc = [p["mcc"] for p in found["points"]]
        shares = [p["mean_share"] for p in found["points"]]
        for (label, (colour, marker)), values in zip(series, (mcc, shares)):
            ax.plot(ranks, values, linestyle="none", marker=marker, markersize=2.2, color=colour,
                    markeredgewidth=0, label=label, clip_on=False, zorder=3)
        drawn[cohort] = (ranks, mcc, shares)
        ax.set_title(f"{cohort} ({hits_label(found['hits'])})", **COLUMN_TITLE)
        ax.annotate("standard greedy\nset cover", (1, mcc[0]), xytext=(10, 0.72), va="center", fontsize=6.5,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6, "shrinkB": 2})
        ax.set_xlim(-1, record["k"] + 1)
        ax.set_xticks([1, *range(record["k"] // 4, record["k"] + 1, record["k"] // 4)])
        ax.set_ylim(0, 1.04)
    fig.supxlabel("Rank of the combination the cover starts from", fontsize="medium", color=MUTED)
    # The legend's samples are markers alone, which need no length.
    fig.legend(*axes[0][0].get_legend_handles_labels(), **TOP_LEGEND, ncols=len(series), handlelength=1,
               handletextpad=0.2, markerscale=1.5)
    check_cover_starts(record, drawn)

    pdf, points, caption = report.output_paths(out_dir, "cover_starts-mcc_and_overlap", False,
                                               [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
    fig.savefig(pdf)
    plt.close(fig)
    fields = ["start_rank", "start_score", "cover_size", "tp", "fp", "mcc", "mean_share"]
    with points.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cohort", "hits", "k", "weight", *fields, "combinations_used"])
        for cohort, found in reduced.items():
            for p in found["points"]:
                writer.writerow([cohort, found["hits"], record["k"], record["fp_weight"],
                                 *(p[field] for field in fields), len(p["combinations"])])
    notes = [
        f"Each cover starts from one of the top {record['k']} combinations on all of the cohort's samples at "
        f"w = {record['fp_weight']}, removes the tumour samples it covers, and then takes the best combination left in "
        f"every round. The standard cover starts from rank 1. Combinations with equal scores are ranked in the order "
        f"sling returns them.",
        "Every cover is held to the number of combinations in the standard cover: a longer one is cut to its first "
        "choices, and a shorter one, which already covers every tumour sample it can, is used whole.",
        "MCC classifies a sample as tumour if it carries every gene of at least one combination used, on the samples "
        "the covers were built from.",
        "The share of two covers is twice the number of combinations in both, divided by the sum of their sizes. Two "
        "combinations are the same only if all their genes are. Each point is the mean over the other covers, so the "
        "mean of a panel's points is the mean over all pairs of covers.",
    ]
    for cohort, found in reduced.items():
        first, *others = found["points"]
        covers = [p["combinations"] for p in found["points"]]
        pairs = [report.cover_share(a, b) for a, b in itertools.combinations(covers, 2)]
        # Covers run to completion that differ only in the combination they start from.
        later_choices = {frozenset(frozenset(genes) for *_, genes in cover[1:])
                         for cover in record["cohorts"][cohort]["covers"]}
        notes.append(f"{cohort}: the standard cover has MCC {first['mcc']:.3f} with {found['size']} combinations. The "
                     f"other {len(others)} have MCC {min(p['mcc'] for p in others):.3f} to "
                     f"{max(p['mcc'] for p in others):.3f}. Run to completion they have "
                     f"{min(p['cover_size'] for p in others)} to {max(p['cover_size'] for p in others)}.")
        notes.append(f"{cohort}: {len(set(covers))} of the {len(covers)} covers are distinct. Over all {len(pairs):,} "
                     f"pairs, two covers share a mean {statistics.fmean(pairs):.0%} of their combinations (median "
                     f"{statistics.median(pairs):.0%}, maximum {max(pairs):.0%}). Run to completion, "
                     f"{len(covers) - len(later_choices)} covers repeat a higher-ranked one except for the "
                     f"combination they start from.")
    build = record["build"]
    sources = [f"Covers: {directory}; built from commit {build['commit'][:12] or '(none)'}"
               f"{' with uncommitted changes' if build['dirty'] == '1' else ''}, fingerprint "
               f"{build['fingerprint'][:12]} ({build['build_type']}, {build['compiler_version']}).",
               *(f"data/{cohort} (cohort SHA-256 {entry['sha256']})" for cohort, entry in record["cohorts"].items())]
    if record["warnings"]:
        sources.append("Warnings recorded by the run: " + "; ".join(record["warnings"]))
    caption.write_text("Accuracy of the greedy set cover that starts from each of sling's top combinations, and the "
                       "mean share of combinations it has in common with each of the others, one panel per cohort.\n\n"
                       + "".join(f"- {note}\n" for note in notes) + "\n" + "\n\n".join(sources) + "\n")
    return [pdf, points, caption]


def time_pair(first, second):
    """Format "first → second <unit>" to 3 significant digits using first's engineering unit."""
    exponent = 3 * math.floor(math.log10(first) / 3)
    unit = ticker.EngFormatter.ENG_PREFIXES[exponent] + "s"

    def digits(seconds):
        scaled = seconds / 10 ** exponent
        return f"{scaled:.{max(0, 2 - math.floor(math.log10(scaled)))}f}"

    return f"{digits(first)} → {digits(second)}\N{THIN SPACE}{unit}"


def raw_cover_times(directory):
    """Return {(arm, cohort, hits): {field: time}} for fastest completed runs from rows.csv."""
    best = {}
    with open(Path(directory) / "rows.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                continue
            key = (row["arm"], row["cohort"], row["hits"])
            total = timed_from_summary(row, "timed_s")
            if key not in best or total < best[key][0]:
                best[key] = (total, row)
    found = {}
    for key, (total, row) in best.items():
        fields = dict(item.split("=", 1) for item in row["stats"].split())
        found[key] = {field: total if field == "timed_s" else float(fields[field])
                      for _, field in report.COVER_PARTS}
    return found


@plt.rc_context(PRINT_STYLE)
def draw_simd_cover(directory, out_dir, draft):
    """Draw, check, and write the one-column set-cover SIMD speedup figure."""
    groups, plan, problems = report.simd_cover(directory, draft)
    if not groups:
        report.fail(f"{directory} holds no cover to draw")
    draft = bool(problems)
    colours = [VIOLET, AMBER, GREEN, INK]
    parts = report.COVER_PARTS
    width = 0.8 / len(parts)
    fig, ax = plt.subplots(figsize=(PRINT_COLUMN, PRINT_COLUMN_HEIGHT), layout="constrained")
    bars = []
    for g, group in enumerate(groups):
        # Mean times over the splits, so a bar is a ratio of two means.
        simd, portable = group["times"]["simd"], group["times"]["portable"]
        for p, ((label, field), colour) in enumerate(zip(parts, colours)):
            speedup = portable[field] / simd[field]
            x = g + (p - (len(parts) - 1) / 2) * width
            ax.bar(x, speedup, width * 0.88, color=colour, label=label if g == 0 else "_", zorder=3)
            ax.annotate(f"{speedup:.2f}×", (x, speedup), xytext=(0, 1.5), textcoords="offset points",
                        rotation=90, ha="center", va="bottom", fontsize=5.5, color=INK)
            bars.append((group, label, field, speedup))
    ax.axhline(1, color=MUTED, linewidth=0.6, linestyle="--", zorder=2)
    ax.set_xticks(range(len(groups)), [f"{group['cohort']} {group['hits'].replace('-', '–')}\n"
                                       + time_pair(group["times"]["portable"]["timed_s"],
                                                   group["times"]["simd"]["timed_s"]).replace(" → ", " →\n")
                                       for group in groups])
    ax.tick_params(axis="x", length=0, labelsize=5.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Speed-up")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    # Room above the tallest bar for its label.
    ax.set_ylim(0, max(speedup for *_, speedup in bars) * 1.3)
    fit_legend(fig, *ax.get_legend_handles_labels(), **TOP_LEGEND)
    if draft:
        fig.suptitle("DRAFT", x=0.01, ha="left")

    # Checked against the raw rows, independently of the reduction step.
    raw = raw_cover_times(directory)
    errors = []
    for group, label, field, speedup in bars:
        name = f"{group['cohort']} h={group['hits']}"
        found = {arm: [raw.get((arm, split, group["hits"])) for split in group["splits"]]
                 for arm in config.SIMD_COVER_ARMS}
        if any(times is None for of_arm in found.values() for times in of_arm):
            errors.append(f"{name}: drawn, but a split's completed run is missing in rows.csv")
            continue
        mean = {arm: sum(times[field] for times in of_arm) / len(of_arm) for arm, of_arm in found.items()}
        for arm in found:
            if not close(mean[arm], group["times"][arm][field]):
                errors.append(f"{name} {label} ({arm}): drawn from {group['times'][arm][field]!r}, but the splits' "
                              f"fastest runs average {mean[arm]!r}")
        if not math.isclose(speedup, mean["portable"] / mean["simd"], rel_tol=1e-9):
            errors.append(f"{name} {label}: drawn {speedup!r}, but the raw rows give "
                          f"{mean['portable'] / mean['simd']!r}")
    report.finish_check(errors, "simd_cover-speedup", "the raw rows")

    pdf, points, caption = report.output_paths(out_dir, "simd_cover-speedup", draft,
                                               [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
    fig.savefig(pdf)
    plt.close(fig)
    with open(points, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "cohort", "splits", "hits", "part", "field", "portable_s", "simd_s", "speedup",
                         "portable_runs", "simd_runs"])
        for group, label, field, speedup in bars:
            # The runs are the fewest that any split's best run was chosen from.
            writer.writerow([str(directory), group["cohort"], len(group["splits"]), group["hits"], label, field,
                             repr(group["times"]["portable"][field]), repr(group["times"]["simd"][field]),
                             repr(speedup), *(min(point["completed"] for point in group["points"][arm])
                                              for arm in ("portable", "simd"))])
    notes = [
        "Each bar is a part's mean time over the splits with portable code divided by its mean time with the "
        "hand-written SIMD code, "
        "so a bar above the dashed line at 1× ran faster with the hand-written code. *Build* builds the initial "
        "index, *Maintenance* removes covered tumour samples between rounds (recounting gene supports with "
        "AVX-512 and projecting once to one 64-bit word when at most 64 tumours remain), *Search* "
        "runs every round's top-1 query, and *Total* is the whole cover, excluding loading the dataset. Below "
        "each group: its mean total time with portable code → with the hand-written code.",
        f"On each split, a build's times come from its run with the best total, {repeats_text(plan)}; the two builds "
        f"take turns. A bar's height says nothing of its part's share of the total, which the set cover table gives.",
        f"The portable build turns the hand-written SIMD code off; every other build setting is the same. Both builds "
        f"returned the same score in every round, and every cover was replayed round by round against an exact "
        f"top-1 from its own build.",
    ]
    caption.write_text(f"How many times faster greedy set cover runs at w = {config.DEFAULT_FP_WEIGHT} on the "
                       f"{len(config.SPLIT_SEEDS)} training splits of each cohort with sling's hand-written SIMD code "
                       f"than with portable code in its place, for each timed part of the cover and the whole.\n\n"
                       + "".join(f"- {note}\n" for note in notes) + "\n"
                       + "\n\n".join(report.provenance(directory, problems)) + "\n")
    return [pdf, points, caption]


@plt.rc_context(PRINT_STYLE)
def draw_exclude(directory, out_dir, draft):
    """Draw, check, and write one-column gene-exclusion figures (one per k);
    the CSV also records non-plotted hit ranges and the 0-excluded query."""
    found, built, plan, problems = report.exclusion_points(directory, draft)
    draft = bool(problems)
    method, reference = config.EXCLUDE_METHOD, config.EXCLUDE_REFERENCE
    # Each line's executable, the time it shows, and its best runs by that time.
    lines = {EXCLUDED: (method, "timed_s", found), REBUILT: (reference, "timed_s", found),
             REBUILT_BUILD: (reference, "query_s", built)}
    style = styles(list(lines))
    raw = {field: raw_times(directory, lambda row: (row["cohort"], row["hits"], row["k"], row["method"],
                                                    config.exclusion(row["params"])), field)
           for field in ("timed_s", "query_s")}
    cohorts = cohort_order({key[0] for key in found})
    paths = []
    for k in map(str, config.EXCLUDE_KS):
        settings = [(cohort, hits) for cohort in cohorts for hits in config.HIT_RANGES.get(cohort, [])
                    if (cohort, hits, k, "") in found]
        shown = [(cohort, hits) for cohort, hits in settings if config.FIGURE_HITS.get(cohort) == hits]
        if not shown:
            continue
        stem = f"exclude-ratio_vs_genes-k{k}"
        rows, ratios, skipped, errors = [], {}, [], []
        if not draft:
            errors += [f"{cohort} h={hits}: no data" for cohort in cohorts for hits in config.HIT_RANGES[cohort]
                       if (cohort, hits) not in settings]
        for cohort, hits in settings:
            for line, (binary, field, table) in lines.items():
                for size in (0, *config.EXCLUDE_SIZES):
                    name = config.exclusion_name(size)
                    point = table.get((cohort, hits, k, name), {}).get(binary)
                    base = found.get((cohort, hits, k, name), {}).get(reference)
                    seconds = point["best_s"] if point else None
                    ratio = seconds / base["best_s"] if seconds and base and base["best_s"] else None
                    # Independently verify against raw rows.csv.
                    want = [raw[f].get((cohort, hits, k, b, name))
                            for b, f in ((binary, field), (reference, "timed_s"))]
                    if (ratio is None) != (None in want) or ratio is not None and not (
                            close(seconds, want[0]) and close(ratio, want[0] / want[1])):
                        errors.append(f"{cohort} h={hits} {line} at {size}: {ratio!r}, but the raw rows give {want}")
                    if ratio is None:
                        skipped.append((cohort, hits, line, size))
                        continue
                    ratios[cohort, hits, line, size] = ratio
                    rows.append([str(directory), cohort, hits, k, config.DEFAULT_FP_WEIGHT, line, size, repr(seconds),
                                 repr(ratio), nodes_visited(point["best"]), int((cohort, hits) in shown and size > 0)])

        fig, axes = plt.subplots(1, len(shown), figsize=(PRINT_COLUMN, PRINT_COLUMN_HEIGHT), sharey=True,
                                 squeeze=False, layout="constrained")
        axes = list(axes[0])
        for ax, (cohort, hits) in zip(axes, shown):
            # The baseline's larger squares go behind the points they enclose.
            for depth, line in enumerate((REBUILT, REBUILT_BUILD, EXCLUDED)):
                sizes = [size for size in config.EXCLUDE_SIZES if (cohort, hits, line, size) in ratios]
                ax.plot(sizes, [ratios[cohort, hits, line, size] for size in sizes], label=line,
                        zorder=3 + depth, **line_style(style[line], PRINT_MARKS) | EXCLUDE_MARKS[line])
            ax.margins(y=0.09)
            ax.set_title(f"{cohort} (h = {hits.replace('-', '–')})", **COLUMN_TITLE)
            format_axes(ax, config.EXCLUDE_SIZES, "", compact_count)
            ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 1.5, 2, 3, 5)))
            ax.yaxis.set_minor_locator(ticker.NullLocator())
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        report.finish_check(errors, stem, "the raw rows")
        axes[0].set_ylabel("Relative time")
        fig.supxlabel("Genes excluded", fontsize="medium", color=MUTED)
        handles = {handle.get_label(): handle for handle in axes[0].get_lines()}
        fit_legend(fig, [handles[line] for line in lines], list(lines), **TOP_LEGEND, labelspacing=0.3)
        if draft:
            fig.suptitle("DRAFT", x=0.01, ha="left")
        pdf, points, caption = report.output_paths(out_dir, stem, draft,
                                                   [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
        thin_x_labels(fig, axes)
        fig.savefig(pdf)
        plt.close(fig)
        with open(points, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "cohort", "hits", "k", "weight", "line", "genes_excluded", "time_s", "ratio",
                             "nodes", "drawn"])
            writer.writerows(rows)
        others = [f"{cohort} h = {hits.replace('-', '–')}" for cohort, hits in settings
                  if (cohort, hits) not in shown]
        notes = [
            "The n genes excluded are the cohort's n genes of highest tumour support, ties by gene id.",
            f"{EXCLUDED}: query time of {method}, which excludes the genes at query time, on the index of the whole "
            f"cohort. {REBUILT}: query time of {reference} on an index built without the genes. {REBUILT_BUILD}: that "
            f"query time plus the time to build that index.",
            f"Each time is the best of {plan['repeats'][method]} runs and excludes loading the dataset and reading "
            f"the list.",
            f"{method} returned the same scores as {reference} on the rebuilt index for every list.",
            f"Listed in the CSV but not drawn (drawn = 0): {', '.join([*others, 'the query that excludes nothing'])}.",
            *(f"{cohort} h={hits.replace('-', '–')} {line} at {size} genes: no completed run (every run timed out "
              f"after {config.TIMEOUT:g} s), so nothing is drawn" for cohort, hits, line, size in skipped),
        ]
        caption.write_text(f"Time to answer a query without n genes, relative to the query time on an index rebuilt "
                           f"without them, against n at w = {config.DEFAULT_FP_WEIGHT} and k = {k}, one panel per "
                           f"cohort at the hit range h in its title.\n\n"
                           + "".join(f"- {note}\n" for note in notes) + "\n"
                           + "\n\n".join(report.provenance(directory, problems)) + "\n")
        paths += [pdf, points, caption]
    return paths


# Solid query-time lines vs dashed index-build line, and their paired CSV counters.
SCALE_FIELDS = ("timed_s", "setup_s")
SCALE_COUNTERS = {"timed_s": "nodes", "setup_s": "index_bytes"}
INDEX_BUILD = "index build"


def hits_label(hits):
    return f"h = {hits.replace('-', '–')}"


@plt.rc_context(PRINT_STYLE)
def draw_scale(directory, out_dir, draft):
    """Draw, check, and write one-column sample-count scaling figures (one per k)."""
    query, built, samples, plan, problems = report.scale_points(directory, draft)
    draft = bool(problems)
    method = config.SCALE_METHOD
    found = dict(zip(SCALE_FIELDS, (query, built)))
    raw = {field: raw_times(directory, lambda row: (*config.scale_parts(row["cohort"]), row["hits"], row["k"]), field)
           for field in SCALE_FIELDS}
    scales = sorted(config.SCALE_FACTORS)
    cohorts = cohort_order({key[0] for key in query})
    style = styles(list(dict.fromkeys(hits for cohort in cohorts for hits in config.HIT_RANGES.get(cohort, []))))
    paths = []
    for k in [str(k) for k in config.SCALE_KS]:
        panels = [cohort for cohort in cohorts if any(key[0] == cohort and key[3] == k for key in query)]
        if not panels:
            continue
        stem = f"scale-time_vs_samples-k{k}"
        fig, axes = plt.subplots(1, len(panels), figsize=(PRINT_COLUMN, PRINT_COLUMN_HEIGHT),
                                 squeeze=False, layout="constrained")
        axes = list(axes[0])
        drawn, skipped, absent, errors = [], [], [], []
        for ax, cohort in zip(axes, panels):
            lines = [(hits_label(hits), "timed_s", hits, k) for hits in config.HIT_RANGES.get(cohort, [])]
            lines.append((INDEX_BUILD, "setup_s", *report.index_query(cohort)))
            for rank, (label, field, hits, line_k) in enumerate(lines):
                line = []
                for scale in scales:
                    point = found[field].get((cohort, scale, hits, line_k))
                    if point is None:
                        # Only in a draft: the definition was checked.
                        absent.append((cohort, label, scale))
                        continue
                    if point["best_s"] is None:
                        skipped.append((cohort, label, scale))
                        continue
                    line.append((scale, point))
                    drawn.append((cohort, scale, label, field, point))
                xs = [scale for scale, _ in line]
                best = [point["best_s"] for _, point in line]
                if field == "timed_s":
                    colour, marker, _, _ = style[hits]
                    ax.plot(xs, best, label=label, color=colour, marker=marker, markeredgecolor="white",
                            zorder=3 + len(lines) - rank, **PRINT_MARKS)
                else:
                    ax.plot(xs, best, label=label, color=MUTED, marker="o", linestyle="--", linewidth=0.9,
                            markersize=2.6, markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=0.6,
                            zorder=2)
            ax.set_title(cohort, **COLUMN_TITLE)
            format_axes(ax, scales, "", lambda v: f"{v:,g}×")

            # Independently verify every drawn value and definition point against rows.csv.
            by_label = {line2d.get_label(): line2d for line2d in ax.get_lines()}
            for label, field, hits, line_k in lines:
                plotted = by_label.get(label)
                xs = list(plotted.get_xdata()) if plotted is not None else []
                ys = list(plotted.get_ydata()) if plotted is not None else []
                for scale in scales:
                    want = raw[field].get((cohort, scale, hits, line_k))
                    if want is None:
                        if (cohort, label, scale) not in skipped + absent:
                            errors.append(f"{cohort} {label} at {scale}x: no completed run, but the caption does "
                                          f"not say so")
                        elif scale in xs:
                            errors.append(f"{cohort} {label} at {scale}x: drawn, but no run completed")
                    elif scale not in xs:
                        errors.append(f"{cohort} {label} at {scale}x: missing from the figure")
                    elif not close(ys[xs.index(scale)], want):
                        errors.append(f"{cohort} {label} at {scale}x: drawn {ys[xs.index(scale)]!r}, raw rows give "
                                      f"{want!r}")
            extra = set(by_label) - {label for label, *_ in lines}
            if extra:
                errors.append(f"{cohort}: lines with no definition: {', '.join(sorted(extra))}")
        missing = [cohort for cohort in config.HIT_RANGES if cohort not in panels]
        if missing and not draft:
            errors.append(f"no panel for cohorts {', '.join(missing)}")
        report.finish_check(errors, stem, "the raw rows")
        for ax in axes:
            fit_time_axis([ax])
        axes[0].set_ylabel("Time" + TIME_UNIT)

        handles, labels = [], []
        for ax in axes:
            for handle, label in zip(*ax.get_legend_handles_labels()):
                if label not in labels and label != INDEX_BUILD:
                    handles.append(handle)
                    labels.append(label)
        handles.append(Line2D([], [], color=MUTED, marker="o", linestyle="--", linewidth=0.9, markersize=2.6,
                              markerfacecolor="white", markeredgecolor=MUTED))
        labels.append(INDEX_BUILD)
        fig.supxlabel("Samples, relative to the cohort", fontsize="medium", color=MUTED)
        # Spaced tightly enough for the hit ranges and the build line to share one line.
        fit_legend(fig, handles, labels, **TOP_LEGEND, columnspacing=0.8, handletextpad=0.4)
        if draft:
            fig.suptitle("DRAFT", x=0.01, ha="left")

        pdf, points_path, caption = report.output_paths(out_dir, stem, draft,
                                                        [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
        thin_x_labels(fig, axes)
        fig.savefig(pdf)
        plt.close(fig)
        with open(points_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "cohort", "scale", "tumour", "normal", "line", "hits", "k", "weight", "time",
                             "best_s", "slowest_s", "runs", "completed", "timeouts", *SCALE_COUNTERS.values()])
            for cohort, scale, label, field, point in drawn:
                counters = {**report.stats(point["best"]), "nodes": nodes_visited(point["best"])}
                writer.writerow([str(directory), cohort, scale, *samples[(cohort, scale)], label, point["hits"],
                                 point["k"], config.DEFAULT_FP_WEIGHT, field, repr(point["best_s"]),
                                 repr(point["slowest_s"]), point["runs"], point["completed"], point["timeouts"],
                                 *(counters.get(name, "") if own == field else ""
                                   for own, name in SCALE_COUNTERS.items())])
        counts = [f"{cohort}: " + ", ".join(f"{samples[(cohort, scale)][0]:,} and {samples[(cohort, scale)][1]:,} "
                                            f"at {scale:,}×" for scale in scales if (cohort, scale) in samples)
                  for cohort in panels]
        sources = "; ".join(f"{cohort} h = {hits.replace('-', '–')}"
                            for cohort, (hits, _) in ((cohort, report.index_query(cohort)) for cohort in panels))
        notes = [
            f"At scale s, a cohort of n tumour and m normal samples holds round(s·n) tumour and round(s·m) normal "
            f"samples: its own, then samples drawn with replacement from its own samples of the class and copied "
            f"whole, so |T|/|N| and the co-occurrence of mutations are kept; 1× is the cohort itself. The cohort at "
            f"a smaller scale is the start of the cohort at every larger one.",
            "Tumour and normal samples: " + "; ".join(counts) + ".",
            f"{points_text(plan)} Solid lines are query time, which excludes loading the dataset and "
            f"building the index.",
            f"The dashed line is building the index (setup_s), which is built from the cohort alone, so every "
            f"query on a cohort builds the same index. It is taken from the runs at the largest hit count "
            f"configured and k = {report.index_query(panels[0])[1]} ({sources}), each point the best run by build "
            f"time; the same line is drawn for every k. Query time includes allocating and freeing the "
            f"query's own working space.",
            OWN_TIME_AXES,
            *(f"{cohort} {label} at {scale:,}×: no completed run (every run timed out after {config.TIMEOUT:g} s), "
              f"so nothing is drawn" for cohort, label, scale in skipped),
            *(f"{cohort} {label} at {scale:,}×: not run in this directory, so nothing is drawn"
              for cohort, label, scale in absent),
        ]
        caption.write_text(f"Query time (solid) and index build time (dashed) of {method} against the number of "
                           f"samples, on each cohort enlarged to {scales[0]:,}× to {scales[-1]:,}× its tumour and "
                           f"normal samples, at w = {config.DEFAULT_FP_WEIGHT} and k = {k}; one panel per cohort "
                           f"and one solid line per hit range h.\n\n" + "".join(f"- {note}\n" for note in notes)
                           + "\n" + "\n\n".join(report.provenance(directory, problems)) + "\n")
        paths += [pdf, points_path, caption]
    return paths


# Pool settings matching config.GRMIP_POOL_SWEEP keys.
TOP_K_POOL, RANDOM_POOL = "", "pool=random"
POOL_LABELS = {
    TOP_K_POOL: "sling's top-k pool",
    RANDOM_POOL: "random pool",
}
# Max bar height share, keeping bars and the time-limit line below objective curves.
POOL_TIME_SHARE = 0.42
POOL_FIELDS = ["pool", "pool_w", "combinations", "objective", "mip_objective", "solution", "mip_status", "bound", "gap",
               "alpha", "beta", "time_limit", "highs", "pool_s", "solve_s", "incumbent_s", "run_s"]


def recounted_objective(directory, solve, dataset):
    """Validate a kept selection (budget, hit range, uniqueness, TP/FP) and recount its
    objective (covered tumours - alpha * normal hits), or return None if solution=0."""
    summary, chosen = verify.read_cover(results.answer_path(directory, "build", solve))
    if summary["solution"] == "0":
        if chosen:
            raise ValueError("combinations printed for a solve with solution=0")
        return None
    beta = int(summary["beta"])
    if len(chosen) > beta:
        raise ValueError(f"{len(chosen)} combinations chosen, more than beta = {beta}")
    low, high = verify.parse_hits(solve["hits"])
    seen = set()
    for _, tp, fp, genes in chosen:
        if not low <= len(genes) <= high or len(set(genes)) != len(genes):
            raise ValueError(f"combination {list(genes)} is outside hit range {solve['hits']}")
        if frozenset(genes) in seen:
            raise ValueError(f"combination {list(genes)} repeated")
        seen.add(frozenset(genes))
        if (tp, fp) != dataset.count(genes):
            raise ValueError(f"combination {list(genes)} prints tp={tp} fp={fp}, recounted {dataset.count(genes)}")
    tumour, normal = choose.covers([genes for _, _, _, genes in chosen], dataset)
    return choose.objective_of(range(len(chosen)), tumour, normal, float(summary["alpha"]))


@plt.rc_context(PRINT_STYLE)
def draw_pool(directory, out_dir, draft):
    """Draw, check, and write side-by-side pool-size figures (1 column total) and pool-key."""
    solves, problems = report.pool_points(directory, draft)
    draft = bool(problems)
    if set(config.GRMIP_POOL_SWEEP) != set(POOL_LABELS):
        report.fail("config.GRMIP_POOL_SWEEP has settings the pool-size figures do not draw")
    ticks = sorted({size for sizes in config.GRMIP_POOL_SWEEP.values() for size in sizes})
    # One colour per hit range across all cohort figures.
    style = styles(list(dict.fromkeys(hits for ranges in config.GRMIP_SWEEP_HITS.values() for hits in ranges)))
    # Shared bar time scale; unsolved solves get no bar.
    longest_total = max((float(solve["stats"]["run_s"]) for solve in solves.values()
                         if solve["objective"] is not None), default=0)
    paths = []
    cohorts = cohort_order({key[0] for key in solves})
    size_in = (PRINT_COLUMN * PRINT_ROW_FILL / len(cohorts), POOL_HEIGHT)
    listed_hits, listed_pools = set(), set()
    for cohort in cohorts:
        stem = f"pool-objective_vs_size-{cohort}"
        hit_ranges = [hits for hits in config.GRMIP_SWEEP_HITS[cohort] if any(key[:2] == (cohort, hits)
                                                                              for key in solves)]
        own = {key[1:]: solve for key, solve in solves.items() if key[0] == cohort}
        train = config.DATA_DIR / report.split_name(cohort, config.SPLIT_SEEDS[0])
        from runner import cohort_info
        digests = {solve["best"]["cohort_sha256"] for solve in own.values() if solve["best"]}
        if digests != {cohort_info(report.split_name(cohort, config.SPLIT_SEEDS[0]))["sha256"]}:
            report.fail(f"{train} differs from the cohort used for the runs")
        dataset = verify.Dataset(train)

        reference = next(solve["stats"] for solve in own.values() if solve["stats"])
        limit = float(reference["time_limit"])

        fig, ax = plt.subplots(figsize=size_in, layout="constrained")
        time_ax = ax.twinx()
        time_ax.grid(False)
        time_ax.spines["right"].set_visible(True)
        # The lines are drawn over the bars.
        ax.set_zorder(time_ax.get_zorder() + 1)
        ax.patch.set_visible(False)

        # Centred bar group per pool size, with one bar's gap at the tightest tick pair.
        group = {size: [(hits, settings) for hits in hit_ranges for settings in POOL_LABELS
                        if own.get((hits, settings, size), {}).get("objective") is not None] for size in ticks}
        widest = max(map(len, group.values()))
        step = min((math.log10(b / a) for a, b in zip(ticks, ticks[1:])), default=1) / (widest + 1)
        bars = {}
        for size, solved in group.items():
            for place, (hits, settings) in enumerate(solved):
                total = float(own[(hits, settings, size)]["stats"]["run_s"])
                left, right = (size * 10 ** ((place + side - len(solved) / 2) * step) for side in (0, 1))
                colour = style[hits][0]
                look = (dict(facecolor=to_rgba(colour, 0.45), edgecolor="white") if settings == TOP_K_POOL else
                        dict(facecolor="white", edgecolor=to_rgba(colour, 0.6), hatch="/////"))
                bars[(hits, settings, size)] = time_ax.bar(left, total, width=right - left, align="edge",
                                                           linewidth=0.4, **look)[0]
        time_ax.axhline(limit, color=MUTED, linewidth=0.6, linestyle=(0, (1, 2)))

        drawn, empty = {}, set()
        for hits in hit_ranges:
            colour, marker, _, _ = style[hits]
            for settings, dash in ((TOP_K_POOL, "-"), (RANDOM_POOL, "--")):
                pts = [(size, own[(hits, settings, size)]) for size in ticks if (hits, settings, size) in own]
                kept = [(size, solve) for size, solve in pts if solve["objective"] is not None]
                empty |= {(hits, settings, size) for size, solve in pts if solve["objective"] is None}
                if kept:
                    xs = [size for size, _ in kept]
                    ys = [solve["objective"] for _, solve in kept]
                    drawn[(hits, settings)] = ax.plot(
                        xs, ys, linestyle=dash, marker=marker, color=colour, markerfacecolor=colour,
                        markeredgecolor="white", zorder=3, clip_on=False, **PRINT_MARKS)[0]

        # Independently verify recounted objectives, plotted presence, and bar heights (pool_s+build_s+solve_s).
        errors = []
        for (hits, settings, size), solve in own.items():
            where = f"{cohort} h={hits} {POOL_LABELS[settings]} at {size:,}"
            try:
                want = recounted_objective(directory, solve, dataset) if solve["best"] else None
            except ValueError as err:
                errors.append(f"{where}: {err}")
                continue
            same = (want is None and solve["objective"] is None) or (
                want is not None and solve["objective"] is not None
                and math.isclose(want, solve["objective"], abs_tol=1e-9))
            if not same:
                errors.append(f"{where}: the run reports {solve['objective']!r}, its selection recounts to {want!r}")
            marks = drawn.get((hits, settings))
            at = dict(zip(marks.get_xdata(), marks.get_ydata())) if marks is not None else {}
            if size in at and (want is None or not math.isclose(at[size], want, abs_tol=1e-9)):
                errors.append(f"{where}: drawn {at[size]!r}, its selection recounts to {want!r}")
            if size not in at and (hits, settings, size) not in empty:
                errors.append(f"{where}: missing from the figure")
            height = bars[(hits, settings, size)].get_height() if (hits, settings, size) in bars else None
            total = None
            if want is not None:
                summary, _ = verify.read_cover(results.answer_path(directory, "build", solve))
                total = sum(float(summary[part]) for part in ("pool_s", "build_s", "solve_s"))
            if (height is None) != (total is None) or (
                    total is not None and not math.isclose(height, total, abs_tol=1e-6)):
                errors.append(f"{where}: time bar {height!r}, its answer gives {total!r} s")
        report.finish_check(errors, stem, "the kept selections")

        ax.set_xscale("log")
        ax.set_xticks(ticks)
        # Keep every configured tick (incl. unsolved sizes) with padding for outer bars.
        pad = 10 ** ((widest / 2 + 0.6) * step)
        ax.set_xlim(ticks[0] / pad, ticks[-1] * pad)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: compact_count(v)))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(bottom=0)
        # Label columns where every solve failed to return a selection (single line clears right axis).
        for size in ticks:
            at_size = [solve["objective"] for (_, _, run_size), solve in own.items() if run_size == size]
            if at_size and all(objective is None for objective in at_size):
                ax.text(size, 0.5, "no selection returned", transform=ax.get_xaxis_transform(), rotation=90,
                        ha="center", va="center", fontsize=6, color=MUTED,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
        time_ax.set_ylim(0, max(limit, longest_total) / POOL_TIME_SHARE)
        time_ax.set_yticks([0, limit / 2, limit])
        time_ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        # The y labels of the cohorts' row go on its outer sides.
        if cohort == cohorts[-1]:
            time_ax.set_ylabel("Time (s), bars")
        if cohort == cohorts[0]:
            ax.set_ylabel("Objective, lines")
        ax.set_xlabel("Combinations in the pool")
        # Upright, so that every pool size keeps its label.
        ax.tick_params(axis="x", labelrotation=90)
        listed_hits |= set(hit_ranges)
        listed_pools |= {key[1] for key in drawn}
        if draft:
            fig.suptitle("DRAFT", x=0.01, ha="left")

        pdf, points_path, caption = report.output_paths(out_dir, stem, draft,
                                                        [("", ".pdf"), ("tables", ".csv"), ("tables", ".txt")])
        fig.savefig(pdf)
        plt.close(fig)
        with open(points_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "cohort", "hits", "settings", "size", "drawn", "timeouts", *POOL_FIELDS])
            for (hits, settings, size), solve in sorted(own.items(), key=lambda item: (
                    hit_ranges.index(item[0][0]), list(POOL_LABELS).index(item[0][1]), item[0][2])):
                shown = solve["objective"] is not None
                fields = {**solve["stats"], "combinations": solve["best"]["results"] if solve["best"] else ""}
                writer.writerow([str(directory), cohort, hits, settings, size, int(shown), solve["timeouts"],
                                 *(fields.get(name, "") for name in POOL_FIELDS)])

        def listed(cells):
            return ", ".join(f"h = {hits.replace('-', '–')} at {size:,}" for hits, size in cells)

        solve_s = {key: float(solve["stats"]["solve_s"]) for key, solve in own.items() if solve["stats"]}
        longest = max(solve_s.values())
        notes = [
            f"The objective is the number of training tumour samples covered by at least one chosen combination, less "
            f"{float(reference['alpha']):g} per normal sample per chosen combination covering it, of at most "
            f"{reference['beta']} combinations chosen from the pool: higher is better. Each point is the selection "
            f"HiGHS {reference['highs']} returned from a single run on one thread under its default settings and a "
            f"{limit:g} s limit, whether or not it was proved optimal."
            + (f" HiGHS can run past its limit: the longest solve took {longest:.1f} s."
               if longest > limit + 0.05 else ""),
            f"Solid lines and bars choose from SLING's top-k combinations, dashed lines and hatched bars from "
            f"GR-MIP's random pool of the same size, whose published size is {config.GRMIP_RANDOM_POOL_K:,}. The "
            f"top-k pool is not run past {max(config.GRMIP_POOL_SWEEP[TOP_K_POOL]):,}.",
            f"Bars (right axis) give the total time of each solve that returned a selection: making the pool, "
            f"building the model, and solving it until HiGHS stopped. The dotted line marks the {limit:g} s limit.",
        ]
        for settings, label in POOL_LABELS.items():
            unsolved = [(hits, size) for (hits, used, size), solve in own.items()
                        if used == settings and solve["objective"] is None]
            if unsolved:
                # A run killed at the runner's timeout records no solve time.
                cells = [listed([(hits, size)]) + (f" ({solve_s[(hits, settings, size)]:.1f} s)"
                                                   if (hits, settings, size) in solve_s else "")
                         for hits, size in unsolved]
                notes.append(f"No selection returned (no point or bar drawn; solve time in brackets), {label}: "
                             f"{', '.join(cells)}.")
            unproved = [(hits, size) for (hits, used, size), solve in own.items() if used == settings
                        and solve["objective"] is not None and solve["stats"]["mip_status"] != "optimal"]
            if unproved:
                notes.append(f"Returned without a proof of optimality, {label}: {listed(unproved)}.")
        short = [(hits, size) for (hits, _, size), solve in own.items()
                 if solve["stats"] and int(solve["stats"]["pool"]) < size]
        if short:
            notes.append(f"Pools that hold fewer combinations than the size asked for: {listed(short)}.")
        notes.append(f"The legend, shared by the cohorts set side by side, is "
                     f"{report.DRAFT_PREFIX if draft else ''}pool-key.pdf.")
        caption.write_text(f"Objective of the combinations GR-MIP selects under a {limit:g} s limit against the size "
                           f"of the pool it selects from, on the {cohort} training split (SLING's top-k pool ranked at "
                           f"w = {config.GRMIP_FP_WEIGHT}); one colour per hit range h.\n\n"
                           + "".join(f"- {note}\n" for note in notes) + "\n"
                           + "\n\n".join(report.provenance(directory, problems)) + "\n")
        paths += [pdf, points_path, caption]
    hit_ranges = [hits for hits in style if hits in listed_hits]
    handles = [Line2D([], [], color=style[hits][0], marker=style[hits][1], linestyle="none",
                      markersize=PRINT_MARKS["markersize"]) for hits in hit_ranges]
    labels = [hits_label(hits) for hits in hit_ranges]
    for settings, dash in ((TOP_K_POOL, "-"), (RANDOM_POOL, "--")):
        if settings in listed_pools:
            look = (dict(facecolor=to_rgba(MUTED, 0.45)) if settings == TOP_K_POOL else
                    dict(facecolor="white", hatch="/////"))
            handles.append((Line2D([], [], color=MUTED, linestyle=dash, linewidth=1),
                            Patch(edgecolor=to_rgba(MUTED, 0.6), linewidth=0.4, **look)))
            labels.append(POOL_LABELS[settings])
    # A pool's sample is a line and a bar side by side, so it is longer.
    paths.append(draw_key(out_dir, "pool-key", draft, handles, labels, PRINT_COLUMN, handlelength=2.4,
                          labelspacing=0.3,
                          handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)}))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", nargs="+", type=Path, metavar="DIR",
                        help="a runner output directory; or a vary-k and a vary-w directory for their figures "
                             "at one hit range per cohort")
    parser.add_argument("--out", type=Path,
                        help="directory for the figures (default: figures/ for runs under results/, "
                             "otherwise DIR/figures)")
    parser.add_argument("--draft", action="store_true",
                        help="draw an experiment that falls short of its definition, marked as a draft")
    args = parser.parse_args()
    if len(args.directories) > 2:
        parser.error("give one directory, or a vary-k and a vary-w directory")
    out = args.out or report.output_directory(args.directories)
    if len(args.directories) == 1 and (args.directories[0] / "cover_starts.json").exists():
        for path in draw_cover_starts(args.directories[0], out):
            print(f"wrote {path}")
        return 0
    if len(args.directories) == 2:
        for path in draw_sweep_pair(*args.directories, out, args.draft):
            print(f"wrote {path}")
        return 0
    own = {"simd-cover": draw_simd_cover, "exclude": draw_exclude, "scale": draw_scale,
           "pool": draw_pool}
    directory = args.directories[0]
    if (directory / "plan.json").exists() and results.read_plan(directory)["experiment"] in own:
        for path in own[results.read_plan(directory)["experiment"]](directory, out, args.draft):
            print(f"wrote {path}")
        return 0
    plan, rows, problems = report.load(directory, ("vary-k", "vary-w", "w0", "ablation"), args.draft)
    specs = experiment_specs(directory, plan, rows, problems)
    for spec in specs:
        for lines in spec["data"].values():
            for line in lines.values():
                for p in line:
                    p["source"] = str(directory)
    for spec in specs:
        for path in draw(spec, out):
            print(f"wrote {path}")
    for key in dict.fromkeys(spec["key"] for spec in specs):
        print(f"wrote {draw_series_key([spec for spec in specs if spec['key'] == key], out)}")
    if plan["experiment"] in ("ablation", "w0"):
        for path in draw_one_hit_range(specs, plan["experiment"], out):
            print(f"wrote {path}")
    if plan["experiment"] == "vary-k":
        for path in draw_prefix_motivation(directory, out, rows, problems):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
