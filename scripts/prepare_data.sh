#!/usr/bin/env bash
# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
#
# Prepare all verification and benchmark datasets deterministically and verify
# every output against scripts/checksums/.
#
# Usage: scripts/prepare_data.sh
#   Reads data/real/ CSVs and writes data/<cohort>/, splits (data/<cohort>-{train,test}/
#   and data/splits/), data/exclusions/, and data/scaled/ (~7 GB total).
#   Uses .venv/bin/python by default; set PYTHON to override.
set -euo pipefail
if [ $# -gt 0 ]; then
  if [ "$1" = -h ] || [ "$1" = --help ]; then
    # Print description header from line 5 up to `set`.
    sed -n '5,/^set /s/^# \{0,1\}//p' "$0"
    exit 0
  fi
  echo "usage: $0 (it takes no arguments; see $0 --help)" >&2
  exit 2
fi
cd "$(dirname "$0")/.."

python=${PYTHON:-.venv/bin/python}
if command -v sha256sum >/dev/null; then
  sha256=(sha256sum)
else
  sha256=(shasum -a 256)
fi

# Check raw CSVs before deriving datasets.
"${sha256[@]}" --check scripts/checksums/raw.sha256

"$python" scripts/preprocess.py csv data/BRCA \
  --tumour data/real/BRCA-tumor.csv --normal data/real/BRCA-normal.csv
"$python" scripts/preprocess.py csv data/PRAD \
  --tumour data/real/PRAD-tumor.csv --normal data/real/PRAD-normal.csv

# Reduced real cohorts small enough for 4-hit brute force in seconds.
"$python" scripts/reduce.py data/BRCA data/BRCA-top300 300
"$python" scripts/reduce.py data/PRAD data/PRAD-top200 200

# Synthetic cohorts: two with planted 2/3-hit combinations, and `ties` with
# dense score ties plus |T|/|N| = 21/9 (non-exact in binary floating point).
"$python" scripts/preprocess.py synthetic data/synthetic \
  --plant 2:0.25 --plant 3:0.15 --seed 1
"$python" scripts/preprocess.py synthetic data/syn-b \
  --genes 45 --tumour 120 --normal 60 --density 0.08 --plant 3:0.2 --plant 2:0.3 --seed 5
"$python" scripts/preprocess.py synthetic data/ties \
  --genes 40 --tumour 21 --normal 9 --density 0.15 --seed 7

# Stratified train/test splits (config.SPLIT_SEEDS).
"$python" scripts/prepare_splits.py

# Gene-exclusion lists and gene-removed cohort copies.
"$python" scripts/exclusions.py

# Resampled cohorts for the sample-count scaling experiment.
"$python" scripts/prepare_scaled.py

"${sha256[@]}" --check scripts/checksums/cohorts.sha256
"${sha256[@]}" --check scripts/checksums/splits.sha256
"${sha256[@]}" --check scripts/checksums/exclusions.sha256
