# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Write stratified train/test splits for each cohort and seed in config.SPLIT_SEEDS.

First seed writes canonical data/<cohort>-{train,test}/; remaining seeds write
data/splits/<cohort>-s<seed>-{train,test}/. Verifies exact test fraction and partition.

Usage:
    .venv/bin/python scripts/prepare_splits.py
"""

import argparse
import sys
from collections import Counter

import config
import preprocess


def check_split(cohort, seed, original, train, test):
    """Verify per-class test size round(n * TEST_FRACTION) and exact sample partition."""
    for kind, rows, train_rows, test_rows in zip(("tumour", "normal"), original, train, test):
        expected = round(len(rows) * config.TEST_FRACTION)
        if len(test_rows) != expected:
            sys.exit(f"error: {cohort} seed {seed}: {len(test_rows)} {kind} test samples, expected {expected}")
        samples = Counter(tuple(row) for row in rows)
        if Counter(tuple(row) for row in list(train_rows) + list(test_rows)) != samples:
            sys.exit(f"error: {cohort} seed {seed}: the {kind} train and test samples are not the cohort's")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for cohort in config.HIT_RANGES:
        _, tumour, normal = preprocess.read_dataset(config.DATA_DIR / cohort)
        for seed in config.SPLIT_SEEDS:
            genes, train, test = preprocess.split(config.DATA_DIR / cohort, config.TEST_FRACTION, seed)
            check_split(cohort, seed, (tumour, normal), train, test)
            for directory, (part_tumour, part_normal) in zip(config.split_directories(cohort, seed),
                                                             (train, test)):
                preprocess.write_transactions(directory, genes, part_tumour, part_normal)
        print(f"wrote {len(config.SPLIT_SEEDS)} splits of {cohort}")


if __name__ == "__main__":
    main()
