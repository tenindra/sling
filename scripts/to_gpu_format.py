# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Convert a dataset directory into the packed format read by gpu_baseline/.

Header: "n_genes n_samples -1 n_tumour n_normal", followed by one '0'/'1' line
per gene (tumour samples first), preserving 0-based gene ids from genes.txt.

Usage:
    .venv-gpu/bin/python scripts/to_gpu_format.py data/BRCA-train BRCA-train.txt
"""

import argparse
from pathlib import Path

import numpy as np


def load(directory, kind):
    lines = (Path(directory) / f"{kind}.txt").read_text().splitlines()
    return [[int(g) for g in line.split()] for line in lines]


def convert(directory, out_path):
    """Write `directory` in packed GPU format; return (n_genes, n_tumour, n_normal)."""
    directory = Path(directory)
    n_genes = len((directory / "genes.txt").read_text().splitlines())
    tumour = load(directory, "tumour")
    normal = load(directory, "normal")
    n_tumour, n_normal = len(tumour), len(normal)

    # Transpose to genes x samples.
    matrix = np.full((n_genes, n_tumour + n_normal), ord("0"), dtype=np.uint8)
    for sample, genes in enumerate(tumour):
        matrix[genes, sample] = ord("1")
    for sample, genes in enumerate(normal):
        matrix[genes, n_tumour + sample] = ord("1")

    with open(out_path, "wb") as f:
        f.write(f"{n_genes} {n_tumour + n_normal} -1 {n_tumour} {n_normal}\n".encode())
        f.write(b"\n".join(matrix[i].tobytes() for i in range(n_genes)))
        f.write(b"\n")
    return n_genes, n_tumour, n_normal


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="dataset directory")
    parser.add_argument("out", type=Path, help="file to write")
    args = parser.parse_args()

    counts = convert(args.data, args.out)
    print(f"{args.out}: {counts[0]} genes, {counts[1]} tumour, {counts[2]} normal")


if __name__ == "__main__":
    main()
