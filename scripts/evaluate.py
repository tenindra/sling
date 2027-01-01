# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Score selected gene combinations as a binary tumour classifier.

A sample is classified as tumour iff it carries every gene of at least one
combination. Reads executable output (summary line + 'score tp fp gene...') and
reports sensitivity, specificity, precision, F1, and MCC; refuses `solution=0`.

  --dataset DIR...  score one file on each dataset directory
  --splits COHORT   score a '{seed}' path template on each test split in
                    config.SPLIT_SEEDS, printing mean ± sd of size and MCC;
                    first verifies printed TP/FP on each training split
                    (residual TP if summary has `rounds=`, else full TP)

`tables.py cover` scores `runner.py cover` answers the same way.

Usage:
    build/bin/setcover --data data/BRCA-train --k 1 --hits 3 --fp-weight 10 > cover.txt
    .venv/bin/python scripts/evaluate.py cover.txt --dataset data/BRCA-train data/BRCA-test
    .venv/bin/python scripts/evaluate.py 'covers/BRCA_3_s{seed}.txt' --splits BRCA
"""

import argparse
import statistics
import sys
from math import sqrt
from pathlib import Path

import config
import verify

COLUMNS = ["tp", "fn", "tn", "fp", "sens", "spec", "prec", "f1", "mcc"]


def read_combinations(path, limit=None):
    """Return (summary, [(tp, fp, genes), ...]); exit if summary reports solution=0."""
    if not path.is_file():
        sys.exit(f"error: {path} not found")
    summary, rounds = verify.read_cover(path)
    if summary.get("solution") == "0":
        sys.exit(f"error: {path} reports solution=0 (the solver returned no feasible selection); "
                 f"refusing to score it as an empty classifier")
    combinations = [(tp, fp, genes) for _, tp, fp, genes in rounds]
    return summary, combinations[:limit] if limit else combinations


def read_samples(directory, kind):
    text = (Path(directory) / f"{kind}.txt").read_text().splitlines()
    return [frozenset(int(g) for g in line.split()) for line in text]


def classify(samples, combinations):
    sets = [frozenset(genes) for genes in combinations]
    return sum(any(genes <= sample for genes in sets) for sample in samples)


def metrics(tp, fn, tn, fp):
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "sens": sensitivity, "spec": specificity,
            "prec": precision, "f1": f1, "mcc": mcc}


def check_gene_ids(path, combinations, directory):
    """Exit unless every combination has non-empty distinct valid gene ids."""
    genes_file = Path(directory) / "genes.txt"
    if not genes_file.is_file():
        sys.exit(f"error: {directory} is missing genes.txt")
    n_genes = len(genes_file.read_text().splitlines())
    for number, genes in enumerate(combinations, 1):
        if not genes or len(set(genes)) != len(genes) or any(not 0 <= g < n_genes for g in genes):
            sys.exit(f"error: {path}: combination {number} is not distinct gene ids of {directory}")


def evaluate(directory, combinations):
    tumour = read_samples(directory, "tumour")
    normal = read_samples(directory, "normal")
    tp = classify(tumour, combinations)
    fp = classify(normal, combinations)
    return metrics(tp, len(tumour) - tp, len(normal) - fp, fp)


def check_trained_on(path, cover, combinations, train):
    """Exit unless printed TP/FP match a recount on `train` (residual TP if `cover`)."""
    dataset = verify.Dataset(train.resolve())
    alive = (1 << dataset.n_tumour) - 1
    for number, (tp, fp, genes) in enumerate(combinations, 1):
        if not genes or len(set(genes)) != len(genes) or any(not 0 <= g < dataset.n_genes for g in genes):
            sys.exit(f"error: {path}: combination {number} is not distinct gene ids of {train}")
        tumours, normals = alive, (1 << dataset.n_normal) - 1
        for gene in genes:
            tumours &= dataset.tumour[gene]
            normals &= dataset.normal[gene]
        if (tp, fp) != (tumours.bit_count(), normals.bit_count()):
            sys.exit(f"error: {path}: combination {number} prints tp={tp} fp={fp}, but recounts as "
                     f"tp={tumours.bit_count()} fp={normals.bit_count()} on {train}"
                     f"{' after the earlier rounds' if cover else ''}; it was not selected there")
        if cover:
            alive &= ~tumours


def row(label, values, width):
    return label.ljust(width) + "".join(f"{values[c]:8d}" if isinstance(values[c], int) else f"{values[c]:8.3f}"
                                        for c in COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="file of selected combinations; with --splits, a name containing {seed}")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--dataset", type=Path, nargs="+", help="dataset directories to score on")
    target.add_argument("--splits", metavar="COHORT", help="score on the test side of each split of COHORT")
    parser.add_argument("--limit", type=int, help="use only the first N combinations")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    if args.dataset:
        _, combinations = read_combinations(Path(args.results), args.limit)
        gene_sets = [g for _, _, g in combinations]
        for directory in args.dataset:
            check_gene_ids(args.results, gene_sets, directory)
        print(f"{len(combinations)} combinations from {args.results}")
        width = max(len("dataset"), *(len(str(d)) for d in args.dataset)) + 2
        print("dataset".ljust(width) + "".join(c.rjust(8) for c in COLUMNS))
        for directory in args.dataset:
            print(row(str(directory), evaluate(directory, gene_sets), width))
        return 0

    if args.results.count("{seed}") != 1:
        parser.error("with --splits, the file name must contain {seed} once")
    counts, mccs = [], []
    print(f"{args.splits}, test side of each split, combinations from {args.results}")
    print("seed".ljust(6) + "combinations".rjust(14) + "".join(c.rjust(8) for c in COLUMNS))
    for seed in config.SPLIT_SEEDS:
        path = Path(args.results.replace("{seed}", str(seed)))
        train, test = config.split_directories(args.splits, seed)
        for directory in (train, test):
            if not all((directory / f"{kind}.txt").is_file() for kind in ("genes", "tumour", "normal")):
                sys.exit(f"error: {directory} is not a prepared split; prepare the data first (README.md)")
        summary, combinations = read_combinations(path, args.limit)
        check_trained_on(path, "rounds" in summary, combinations, train)
        values = evaluate(test, [g for _, _, g in combinations])
        counts.append(len(combinations))
        mccs.append(values["mcc"])
        print(row(str(seed).ljust(6) + str(len(combinations)).rjust(14), values, 20))
    print(f"mean ± sd over {len(mccs)} splits: combinations {statistics.mean(counts):.1f} ± "
          f"{statistics.stdev(counts):.1f}, MCC {statistics.mean(mccs):.3f} ± {statistics.stdev(mccs):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
