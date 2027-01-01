# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Reduce a dataset to the N genes with highest tumour support (for 3–4 hit brute force).

Breaks support ties in ascending gene id order (deterministic), preserves
relative gene order, and keeps all samples (including ones left empty).

Usage:
    .venv/bin/python scripts/reduce.py data/BRCA data/BRCA-top300 300
"""

import argparse
from pathlib import Path


def reduce_dataset(src: Path, dst: Path, n_genes: int) -> int:
    genes = (src / "genes.txt").read_text().splitlines()
    if not 1 <= n_genes <= len(genes):
        raise ValueError(f"{src} has {len(genes)} genes; cannot keep {n_genes}")
    rows = {kind: [line.split() for line in (src / f"{kind}.txt").read_text().splitlines()]
            for kind in ("tumour", "normal")}
    support = [0] * len(genes)
    for row in rows["tumour"]:
        for gene in row:
            support[int(gene)] += 1
    # sorted() is stable, so genes tied on support stay in ascending id order.
    keep = sorted(sorted(range(len(genes)), key=lambda g: -support[g])[:n_genes])
    index = {gene: i for i, gene in enumerate(keep)}
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "genes.txt").write_text("".join(genes[gene] + "\n" for gene in keep))
    for kind, matrix in rows.items():
        lines = (" ".join(str(index[int(g)]) for g in row if int(g) in index) for row in matrix)
        (dst / f"{kind}.txt").write_text("".join(line + "\n" for line in lines))
    return len(keep)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path, help="dataset directory to reduce")
    parser.add_argument("dst", type=Path, help="dataset directory to write")
    parser.add_argument("n_genes", type=int, help="number of genes to keep (1 to the dataset's gene count)")
    args = parser.parse_args()
    try:
        kept = reduce_dataset(args.src, args.dst, args.n_genes)
    except ValueError as error:
        parser.error(str(error))
    print(f"wrote {args.dst}: {kept} genes")


if __name__ == "__main__":
    main()
