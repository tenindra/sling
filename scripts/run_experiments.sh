#!/usr/bin/env bash
# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
#
# Run experiments and draw the figures and tables made from them.
#
# Usage: scripts/run_experiments.sh [--figures-only] NAME...
#
# Experiments:
#   vary-k        query time against k, with LCM
#   vary-w        query time against w, with LCM
#   w0            query time at w = 0, with LCM, FP-growth and Eclat
#   ablation      query time as the search's components are added
#   exclude       excluding genes in the query or from the index
#   scale         query time against the number of samples
#   simd-cover    set cover with and without hand-written SIMD code
#   cover-starts  set covers from each of the top combinations
#   cover         set cover and GR-MIP on ten splits (needs HiGHS)
#   pool          GR-MIP on pools of different sizes (needs HiGHS)
#   gpu-BRCA-3, gpu-PRAD-7
#                 set cover against the GPU method (needs an NVIDIA GPU
#                 and the method's code, see README.md)
#
# Groups:
#   topk          vary-k vary-w w0 ablation exclude scale
#   casestudies   simd-cover cover-starts cover pool
#   all           topk and casestudies
#   gpu           gpu-BRCA-3 gpu-PRAD-7
#
#   --figures-only  only draw, from the runs already in results/
#
# Runs are kept in results/NAME/, figures and tables are written to figures/,
# and the values plotted to figures/tables/. To repeat an experiment, including
# an interrupted one, delete or move results/NAME/ first. Runs are never added
# to an existing directory.
#
# Uses .venv/bin/python by default; set PYTHON to override.
set -euo pipefail
cd "$(dirname "$0")/.."

topk="vary-k vary-w w0 ablation exclude scale"
casestudies="simd-cover cover-starts cover pool"
gpu="gpu-BRCA-3 gpu-PRAD-7"

usage() {
  echo "error: $1" >&2
  echo "usage: scripts/run_experiments.sh [--figures-only] NAME... (see --help)" >&2
  exit 2
}

figures_only=false
wanted=" "
for argument in "$@"; do
  case $argument in
    -h | --help)
      # Print the description above, from line 5 up to `set`.
      sed -n '5,/^set /s/^# \{0,1\}//p' scripts/run_experiments.sh
      exit 0
      ;;
    --figures-only) figures_only=true ;;
    topk) wanted+="$topk " ;;
    casestudies) wanted+="$casestudies " ;;
    gpu) wanted+="$gpu " ;;
    all) wanted+="$topk $casestudies " ;;
    *)
      [[ -n $argument && " $topk $casestudies $gpu " == *" $argument "* ]] || usage "unknown name '$argument'"
      wanted+="$argument "
      ;;
  esac
done
[ "$wanted" != " " ] || usage "name at least one experiment or group"

python=${PYTHON:-.venv/bin/python}

wants() { [[ $wanted == *" $1 "* ]]; }

has_runs() { [ -e "results/$1" ]; }

# --- Experiments --------------------------------------------------------------

need() {
  command -v "$1" > /dev/null || { echo "error: $1 not found; $2" >&2; exit 1; }
}

run() {
  echo
  echo "== $1"
  case $1 in
    vary-k) "$python" scripts/runner.py vary k --out results/vary-k ;;
    vary-w) "$python" scripts/runner.py vary w --out results/vary-w ;;
    cover-starts) "$python" scripts/cover_starts.py --out results/cover-starts ;;
    gpu-BRCA-3) "$python" scripts/gpu_head_to_head.py --cohort BRCA-train --hits 3 --out "results/$1" ;;
    gpu-PRAD-7) "$python" scripts/gpu_head_to_head.py --cohort PRAD-train --hits 7 --out "results/$1" ;;
    *) "$python" scripts/runner.py "$1" --out "results/$1" ;;
  esac
}

need "$python" "set up Python first (README.md)"
present=()
absent=()
for name in $topk $casestudies $gpu; do
  if wants "$name"; then
    if has_runs "$name"; then present+=("results/$name"); else absent+=("results/$name"); fi
  fi
done
if $figures_only; then
  if [ ${#absent[@]} -gt 0 ]; then
    echo "error: no runs to draw in: ${absent[*]}" >&2
    exit 1
  fi
else
  if [ ${#present[@]} -gt 0 ]; then
    echo "error: already there: ${present[*]}" >&2
    echo "To run these again, delete or move them first. Otherwise name only the other" >&2
    echo "experiments, or add --figures-only to draw from the runs already there." >&2
    exit 1
  fi
  # Check what every experiment needs before the first one starts.
  for name in $topk simd-cover; do
    ! wants "$name" || need build-portable/bin/sling "build the portable preset first (README.md)"
  done
  for name in $casestudies $gpu; do
    ! wants "$name" || need build/bin/setcover "build the release preset first (README.md)"
  done
  for name in cover pool; do
    ! wants "$name" || need build/bin/grmip "$name needs it, and it is built only if HiGHS is installed"
  done
  for name in $topk $casestudies $gpu; do
    if wants "$name" && ! run "$name"; then
      echo "error: $name stopped. If it left results/$name, delete that before running it again." >&2
      exit 1
    fi
  done
fi

# --- Figures and tables -------------------------------------------------------

skipped=()
failed=()

# draw "NAME..." SCRIPT ARGUMENT...: run SCRIPT, which reads the results of
# every NAME, if at least one of them is wanted and all of them have runs.
draw() {
  local names=$1 name missing="" affected=false
  shift
  for name in $names; do
    ! wants "$name" || affected=true
    has_runs "$name" || missing+=" results/$name"
  done
  $affected || return 0
  if [ -n "$missing" ]; then
    skipped+=("$* (no runs in$missing)")
    return 0
  fi
  "$python" "$@" || failed+=("$*")
}

echo
echo "== figures and tables"
draw "vary-k" scripts/plot.py results/vary-k
draw "vary-w" scripts/plot.py results/vary-w
draw "vary-k vary-w" scripts/plot.py results/vary-k results/vary-w
draw "w0" scripts/plot.py results/w0
draw "ablation" scripts/plot.py results/ablation
draw "exclude" scripts/plot.py results/exclude
draw "scale" scripts/plot.py results/scale
draw "vary-k scale" scripts/tables.py index results/vary-k results/scale
draw "simd-cover" scripts/plot.py results/simd-cover
draw "cover-starts" scripts/plot.py results/cover-starts
draw "pool" scripts/plot.py results/pool
# The set cover table includes the GPU method once both comparisons have finished.
if wants gpu-BRCA-3 || wants gpu-PRAD-7 ||
  { has_runs gpu-BRCA-3/head_to_head.json && has_runs gpu-PRAD-7/head_to_head.json; }; then
  draw "cover $gpu" scripts/tables.py cover results/cover --gpu results/gpu-BRCA-3 results/gpu-PRAD-7
else
  draw "cover" scripts/tables.py cover results/cover
fi

for command in "${skipped[@]}"; do
  echo "not drawn: $command"
done
for command in "${failed[@]}"; do
  echo "error: failed: $command" >&2
done
[ ${#failed[@]} -eq 0 ]
