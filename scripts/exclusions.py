# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Build inputs for the gene-exclusion experiment (config.EXCLUDE_*).

For each cohort in config.HIT_RANGES, clears config.EXCLUSIONS_DIR/<cohort>/
and writes nested lists of the top `size` genes by tumour support (ties broken
by ascending gene id) for each size in config.EXCLUDE_SIZES:
  high_tp-<size>.txt  excluded gene names, decreasing tumour support (--exclude-genes)
  high_tp-<size>/     cohort without those genes (preserving gene order and empty samples)

scripts/prepare_data.sh checks every file against scripts/checksums/exclusions.sha256.

Usage:
    .venv/bin/python scripts/exclusions.py
"""

import argparse
import shutil
import sys

import numpy as np

import config
import preprocess


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for cohort in config.HIT_RANGES:
        names, tumour, normal = preprocess.read_dataset(config.DATA_DIR / cohort)
        if len(set(names)) != len(names):
            sys.exit(f"error: {cohort}/genes.txt repeats a gene name, so a list of names is ambiguous")
        if max(config.EXCLUDE_SIZES) >= len(names):
            sys.exit(f"error: {cohort} has {len(names)} genes; config.EXCLUDE_SIZES must stay below that")
        support = np.bincount(np.concatenate(tumour), minlength=len(names))
        # Stable sort breaks support ties in ascending gene id order.
        order = np.argsort(-support, kind="stable")
        out = config.EXCLUSIONS_DIR / cohort
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for size in config.EXCLUDE_SIZES:
            name = config.exclusion_name(size)
            excluded = order[:size]
            config.exclusion_list(cohort, name).write_text("".join(names[g] + "\n" for g in excluded))
            # Map kept genes to compact ascending ids (-1 = excluded), preserving row order.
            new_id = np.full(len(names), -1, dtype=np.int64)
            kept = np.setdiff1d(np.arange(len(names)), excluded)
            new_id[kept] = np.arange(len(kept))
            project = [[mapped[mapped >= 0] for mapped in (new_id[row] for row in rows)] for rows in (tumour, normal)]
            preprocess.write_transactions(config.exclusion_copy(cohort, name), [names[g] for g in kept], *project)
        print(f"wrote {len(config.exclusion_names())} exclusion lists of {cohort} and the copies without them")


if __name__ == "__main__":
    main()
