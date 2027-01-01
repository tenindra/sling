# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Build enlarged cohorts for the sample-count scaling experiment (config.SCALE_*).

Clears config.SCALED_DIR, then writes preprocess.bootstrap(cohort, factor,
config.SCALE_SEED) to config.SCALED_DIR/<cohort>-x<scale>/ for each cohort in
config.HIT_RANGES and factor in config.SCALE_FACTORS (~7 GB total, ~6 GB at
1,000x). Whole samples are resampled without perturbation to isolate sample-count
scaling. Verifies exact class sizes round(n * s), sample membership, and prefix
nesting across scales before writing; scripts/prepare_data.sh checks checksums.

Usage:
    .venv/bin/python scripts/prepare_scaled.py
"""

import argparse
import shutil
import sys

import config
import preprocess


def check(cohort, original, enlarged):
    """Verify class sizes, sample membership, and prefix nesting across scales."""
    for kind, rows, index in (("tumour", original[0], 1), ("normal", original[1], 2)):
        source = list(map(preprocess.sample_line, rows))
        lines = set(source)
        previous = (cohort, source)
        for scale, parts in enlarged.items():
            samples = parts[index]
            if len(samples) != round(len(rows) * scale):
                sys.exit(f"error: {cohort} x{scale}: {len(samples)} {kind} samples, expected "
                         f"{round(len(rows) * scale)}")
            if not lines.issuperset(samples):
                sys.exit(f"error: {cohort} x{scale}: a {kind} sample is none of the cohort's")
            if samples[:len(previous[1])] != previous[1]:
                sys.exit(f"error: the {kind} samples of {previous[0]} do not start those of {cohort} x{scale}")
            previous = (f"{cohort} x{scale}", samples)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if config.SCALED_DIR.exists():
        shutil.rmtree(config.SCALED_DIR)
    factors = sorted(config.SCALE_FACTORS)
    for cohort in config.HIT_RANGES:
        source = config.DATA_DIR / cohort
        _, tumour, normal = preprocess.read_dataset(source)
        enlarged = {scale: preprocess.bootstrap(source, scale, config.SCALE_SEED) for scale in factors}
        check(cohort, (tumour, normal), enlarged)
        for scale, (genes, scaled_tumour, scaled_normal) in enlarged.items():
            preprocess.write_lines(config.DATA_DIR / config.scaled_cohort(cohort, scale), genes,
                                   scaled_tumour, scaled_normal)
        print(f"wrote {cohort} at {', '.join(f'{scale}x' for scale in factors)}")


if __name__ == "__main__":
    main()
