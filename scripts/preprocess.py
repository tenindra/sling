# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Build sparse dataset directories (genes.txt, tumour.txt, normal.txt).

Format: genes.txt has one gene name per line (line i = gene id i); tumour.txt
and normal.txt have one sample per line of space-separated mutated gene ids.

Sources (random ones are deterministic via --seed):
  synthetic  random mutations with optional planted combinations
  csv        tumour/normal gene-by-sample CSVs ("n_genes,n_samples" header, then
             "index,name,0/1..." per gene in matching gene order)
  bootstrap  enlarged cohort: original samples plus resampled whole copies
  split      stratified train/test split

Usage:
    .venv/bin/python scripts/preprocess.py synthetic data/synthetic --plant 2:0.25 --plant 3:0.15
    .venv/bin/python scripts/preprocess.py csv data/BRCA --tumour data/real/BRCA-tumor.csv --normal data/real/BRCA-normal.csv
    .venv/bin/python scripts/preprocess.py bootstrap data/scaled/BRCA-x10 --input data/BRCA --scale 10
    .venv/bin/python scripts/preprocess.py split data/BRCA --input data/BRCA --test-fraction 0.25
"""

import argparse
from pathlib import Path

import numpy as np


def sample_line(row):
    return " ".join(map(str, row))


def write_lines(out_dir, genes, tumour, normal):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "genes.txt").write_text("".join(f"{gene}\n" for gene in genes))
    for name, lines in (("tumour", tumour), ("normal", normal)):
        with open(out_dir / f"{name}.txt", "w") as f:
            for line in lines:
                f.write(line + "\n")


def write_transactions(out_dir, genes, tumour, normal):
    write_lines(out_dir, genes, map(sample_line, tumour), map(sample_line, normal))


def write_dataset(out_dir, genes, tumour, normal):
    """Write 0/1 sample-by-gene matrices in sparse dataset format."""
    write_transactions(out_dir, genes,
                       (np.flatnonzero(row) for row in tumour),
                       (np.flatnonzero(row) for row in normal))


def read_dataset(path):
    """Return (genes, tumour_rows, normal_rows) with each row an int64 array of gene ids."""
    path = Path(path)
    genes = (path / "genes.txt").read_text().splitlines()
    rows = [[np.array(line.split(), dtype=np.int64)
             for line in (path / f"{name}.txt").read_text().splitlines()]
            for name in ("tumour", "normal")]
    return genes, rows[0], rows[1]


def bootstrap(src, scale, seed):
    """Enlarge each class to round(n * scale) (scale >= 1): original samples followed by
    whole-sample draws with replacement (preserving |T|/|N| and co-occurrence).

    Independent SeedSequence.spawn(2) streams keep smaller scales exact prefixes of larger
    ones in both classes; returns (genes, tumour_lines, normal_lines)."""
    genes, tumour, normal = read_dataset(src)
    streams = np.random.SeedSequence(seed).spawn(2)

    def enlarge(rows, stream):
        n_drawn = round(len(rows) * scale) - len(rows)
        if not rows:
            return []
        lines = [sample_line(row) for row in rows]
        return lines + [lines[index] for index in np.random.default_rng(stream).integers(0, len(rows), n_drawn)]

    return genes, enlarge(tumour, streams[0]), enlarge(normal, streams[1])


def read_gene_csv(path):
    """Read a gene-by-sample CSV into (gene_ids, 0/1 sample-by-gene uint8 matrix)."""
    with open(path) as f:
        header = f.readline().strip().split(",")
        if len(header) != 2 or not all(field.isdigit() for field in header):
            raise ValueError(f"{path}: expected a header 'n_genes,n_samples', got {','.join(header)!r}")
        n_genes, n_samples = map(int, header)
        rows = [line.rstrip("\n").split(",") for line in f]
    if len(rows) != n_genes or any(len(row) != n_samples + 2 for row in rows):
        raise ValueError(f"{path}: expected {n_genes} genes with {n_samples} values each")
    values = [row[2:] for row in rows]
    if any(value not in ("0", "1") for row in values for value in row):
        raise ValueError(f"{path}: values must be 0 or 1")
    matrix = np.array(values, dtype=np.uint8).reshape(n_genes, n_samples)
    return [row[1] for row in rows], matrix.T


def gene_csv(tumour_path, normal_path):
    """Read matching tumour/normal gene-by-sample CSVs into (genes, tumour, normal)."""
    genes, tumour = read_gene_csv(tumour_path)
    normal_genes, normal = read_gene_csv(normal_path)
    if genes != normal_genes:
        raise ValueError(f"{tumour_path} and {normal_path} list different genes")
    return genes, tumour, normal


def split(src, test_fraction, seed):
    """Stratified train/test split preserving |T|/|N|; returns (genes, train, test)."""
    genes, tumour, normal = read_dataset(src)
    rng = np.random.default_rng(seed)

    def parts(rows):
        order = rng.permutation(len(rows))
        n_test = round(len(rows) * test_fraction)
        test = [rows[i] for i in sorted(order[:n_test])]
        train = [rows[i] for i in sorted(order[n_test:])]
        return train, test

    tumour_train, tumour_test = parts(tumour)
    normal_train, normal_test = parts(normal)
    return genes, (tumour_train, normal_train), (tumour_test, normal_test)


def synthetic(n_genes, n_tumour, n_normal, density, planted, seed):
    """Generate (genes, tumour, normal) with mean-1 lognormal(-0.5, 1.0) gene/sample
    rate factors scaled by `density`, plus planted (hits, fraction) tumour combinations."""
    rng = np.random.default_rng(seed)
    gene_rate = rng.lognormal(-0.5, 1.0, n_genes)

    def random_matrix(n_samples):
        sample_rate = rng.lognormal(-0.5, 1.0, n_samples)
        p = np.clip(density * np.outer(sample_rate, gene_rate), 0.0, 1.0)
        return (rng.random((n_samples, n_genes)) < p).astype(np.uint8)

    tumour = random_matrix(n_tumour)
    normal = random_matrix(n_normal)
    for hits, fraction in planted:
        genes = np.sort(rng.choice(n_genes, hits, replace=False))
        rows = rng.random(n_tumour) < fraction
        tumour[np.ix_(rows, genes)] = 1
        print(f"planted genes {genes.tolist()} in {rows.sum()} tumour samples")
    return [f"G{i}" for i in range(n_genes)], tumour, normal


def count(minimum):
    """argparse type: an integer >= minimum."""
    def parse(text):
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {text}")
        return value
    return parse


def real(low, high, low_open=False, high_open=False):
    """argparse type: a finite real in [low, high], either end optionally open."""
    def parse(text):
        value = float(text)
        if not (low < value if low_open else low <= value) or not (value < high if high_open else value <= high):
            raise argparse.ArgumentTypeError(
                f"must be in {'(' if low_open else '['}{low}, {high}{')' if high_open else ']'}, got {text}")
        return value
    return parse


def parse_plant(text):
    parts = text.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected HITS:FRACTION, got {text}")
    return count(1)(parts[0]), real(0.0, 1.0)(parts[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sources = parser.add_subparsers(dest="source", required=True)

    p = sources.add_parser("synthetic")
    p.add_argument("out", type=Path)
    p.add_argument("--genes", type=count(1), default=60)
    p.add_argument("--tumour", type=count(0), default=200)
    p.add_argument("--normal", type=count(0), default=80)
    p.add_argument("--density", type=real(0.0, 1.0), default=0.05)
    p.add_argument("--plant", type=parse_plant, action="append", default=[], metavar="HITS:FRACTION")
    p.add_argument("--seed", type=count(0), default=0)

    p = sources.add_parser("csv")
    p.add_argument("out", type=Path)
    p.add_argument("--tumour", type=Path, required=True, help="gene-by-sample CSV of tumour samples")
    p.add_argument("--normal", type=Path, required=True, help="gene-by-sample CSV of normal samples")

    p = sources.add_parser("bootstrap")
    p.add_argument("out", type=Path)
    p.add_argument("--input", type=Path, required=True, help="dataset directory to enlarge")
    p.add_argument("--scale", type=real(1.0, float("inf"), high_open=True), required=True,
                   help="multiply both sample counts by this, at least 1")
    p.add_argument("--seed", type=count(0), default=0)

    p = sources.add_parser("split")
    p.add_argument("out", type=Path, help="prefix; writes <out>-train and <out>-test")
    p.add_argument("--input", type=Path, required=True, help="dataset directory to split")
    p.add_argument("--test-fraction", type=real(0.0, 1.0, low_open=True, high_open=True), default=0.25)
    p.add_argument("--seed", type=count(0), default=42)

    args = parser.parse_args()
    if args.source == "synthetic":
        for hits, _ in args.plant:
            if hits > args.genes:
                parser.error(f"--plant {hits}:... needs at least {hits} genes, got --genes {args.genes}")
        genes, tumour, normal = synthetic(args.genes, args.tumour, args.normal, args.density, args.plant, args.seed)
    elif args.source == "csv":
        genes, tumour, normal = gene_csv(args.tumour, args.normal)
    elif args.source == "bootstrap":
        genes, tumour, normal = bootstrap(args.input, args.scale, args.seed)
        write_lines(args.out, genes, tumour, normal)
        print(f"wrote {args.out}: {len(genes)} genes, {len(tumour)} tumour and {len(normal)} normal samples")
        return
    else:
        genes, train, test = split(args.input, args.test_fraction, args.seed)
        for part, (tumour, normal) in (("train", train), ("test", test)):
            out = Path(f"{args.out}-{part}")
            write_transactions(out, genes, tumour, normal)
            print(f"wrote {out}: {len(genes)} genes, {len(tumour)} tumour and {len(normal)} normal samples")
        return

    write_dataset(args.out, genes, tumour, normal)
    print(f"wrote {args.out}: {len(genes)} genes, {len(tumour)} tumour and {len(normal)} normal samples")


if __name__ == "__main__":
    main()
