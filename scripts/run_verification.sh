#!/usr/bin/env bash
# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
#
# Check the answers of every method, on the builds the experiments use.
#
# Usage: scripts/run_verification.sh
#
#   1. Brute force answers 630 queries on small cohorts, and on the full ones
#      at 2 genes. Its answers are kept in data/ground-truth/ for later runs.
#   2. Each top-k method, and each tier of the ablation, answers the same
#      queries and must return the same scores.
#   3. The same methods must agree with sling on the full cohorts at the hit
#      ranges of the experiments, where brute force cannot run. sling and lcm
#      are also compared at every weight of the experiments.
#   4. sling and sling_exclude are checked on every query of the scale and
#      exclude experiments.
#   5. grmip must reach the optimum of a separate implementation of its model,
#      solved through SciPy (needs HiGHS).
#
# Every combination returned is recounted from the cohort's files. Set covers
# are not checked here: the experiments check each one they build, round by
# round. Exits with status 1 if any check fails, or leaves a query unanswered
# within the experiments' time limit.
#
# Uses .venv/bin/python by default; set PYTHON to override.
set -euo pipefail
if [ $# -gt 0 ]; then
  if [ "$1" = -h ] || [ "$1" = --help ]; then
    # Print the description above, from line 5 up to `set`.
    sed -n '5,/^set /s/^# \{0,1\}//p' "$0"
    exit 0
  fi
  echo "usage: $0 (it takes no arguments; see $0 --help)" >&2
  exit 2
fi
cd "$(dirname "$0")/.."

python=${PYTHON:-.venv/bin/python}
export PYTHONUNBUFFERED=1
failed=()
incomplete=()
log=$(mktemp)
trap 'rm -f "$log"' EXIT

verify() {
  echo "== $*"
  if ! "$python" "$@" | tee "$log"; then
    failed+=("$*")
  elif grep -q '^TIMED OUT' "$log"; then
    incomplete+=("$*")  # verify.py does not count a timeout as a failure
  fi
}

if [ ! -d data/ground-truth ]; then
  echo "== scripts/verify.py generate"
  "$python" scripts/verify.py generate
fi

# The weights of the experiments, as --weight options.
weights=$(PYTHONPATH=scripts "$python" -c 'import config
print(*(f"--weight {weight}" for weight in ["0", *config.W_VALUES]))')
read -r -a weights <<< "$weights"

verify scripts/verify.py check build/bin/sling
for method in sling lcm; do
  verify scripts/verify.py check "build-portable/bin/$method"
  verify scripts/verify.py agree "build-portable/bin/$method" "${weights[@]}"
done
for method in fpgrowth eclat sling_exclude; do
  verify scripts/verify.py check "build-portable/bin/$method"
  verify scripts/verify.py agree "build-portable/bin/$method"
done

# One line per tier of config.ABLATION_TIERS: its name, then its settings as
# --param options (none for the last tier).
tiers=$(PYTHONPATH=scripts "$python" -c 'import config
for name, settings in config.ABLATION_TIERS.items():
    print(name, *(f"--param {setting}" for setting in settings))')
mapfile -t tiers <<< "$tiers"
for tier in "${tiers[@]}"; do
  read -r -a settings <<< "$tier"
  settings=("${settings[@]:1}")
  verify scripts/verify.py check build-portable/bin/sling_ablation "${settings[@]}"
  verify scripts/verify.py agree build-portable/bin/sling_ablation "${settings[@]}"
done

verify scripts/verify.py exclude build-portable/bin/sling_exclude
verify scripts/verify.py scale build-portable/bin/sling

if [ -x build/bin/grmip ]; then
  verify scripts/verify_grmip.py
  verify scripts/verify_grmip.py --pool random
else
  echo "== grmip is not built (it needs HiGHS), so it is not checked"
fi

echo
for command in "${failed[@]}"; do
  echo "failed: $command" >&2
done
for command in "${incomplete[@]}"; do
  echo "incomplete (some queries timed out): $command" >&2
done
[ $((${#failed[@]} + ${#incomplete[@]})) -eq 0 ] || exit 1
echo "every check passed"
