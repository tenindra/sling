#!/bin/bash
# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
#
# Run the GPU greedy set cover across hit sizes (time-capped) and replay every
# cover round by round via verify.py cover; killed/failed runs rebuild and
# replay completed rounds as a partial cover from the log.
#
# Usage: scripts/gpu_sweep.sh DATA OUT_DIR HITS...
# Env:   EXTRA (extra gpu_set_cover.py args), SUFFIX (output name suffix),
#        CAP (seconds per hit size, default 900)
# Outputs under OUT_DIR: <name><SUFFIX>_h<h>.{cover,log,err,replay} and sweep.log.
#
# Example (top_k_2h=10000 fits the 4-gene join in 32 GB GPU memory):
#   EXTRA="--set top_k_2h=10000" SUFFIX="_k10000" scripts/gpu_sweep.sh data/BRCA-train scratch/gpu 5 6 7 8 9
set -u
if [ $# -lt 3 ]; then
  echo "usage: $0 DATA OUT_DIR HITS..." >&2
  exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GPU_PYTHON=$ROOT/.venv-gpu/bin/python
PYTHON=$ROOT/.venv/bin/python
DATA=$1; OUT=$2; shift 2
NAME=$(basename "$DATA")${SUFFIX:-}
CAP=${CAP:-900}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
for h in "$@"; do
  base=$OUT/${NAME}_h$h
  start=$(date +%s)
  # EXTRA is intentionally word-split.
  # shellcheck disable=SC2086
  timeout "$CAP" "$GPU_PYTHON" "$ROOT/scripts/gpu_set_cover.py" --data "$DATA" --hits "$h" \
    --log "$base.log" $EXTRA > "$base.cover" 2> "$base.err"
  rc=$?
  echo "$NAME hits=$h rc=$rc wall_s=$(( $(date +%s) - start )) rounds_started=$(grep -c '=== Iteration' "$base.log" 2>/dev/null)" >> "$OUT/sweep.log"
  if [ $rc -ne 0 ]; then
    echo "  error: $(tail -1 "$base.err")" >> "$OUT/sweep.log"
    # shellcheck disable=SC2086
    if ! "$GPU_PYTHON" "$ROOT/scripts/gpu_set_cover.py" --data "$DATA" --hits "$h" $EXTRA \
         --from-log "$base.log" > "$base.cover" 2>> "$base.err"; then
      echo "  no partial cover: $(tail -1 "$base.err")" >> "$OUT/sweep.log"
      continue
    fi
  fi
  "$PYTHON" "$ROOT/scripts/verify.py" cover "$base.cover" --data "$DATA" > "$base.replay" 2>&1
  echo "  replay: $(grep 'problems=' "$base.replay" || tail -1 "$base.replay")" >> "$OUT/sweep.log"
done
echo "done" >> "$OUT/sweep.log"
