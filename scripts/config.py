# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Shared experiment definitions, measurement protocol, and benchmark CPU settings."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
# build/ has hand-written SIMD; build-portable/ sets -DSLING_NO_SIMD=1 while
# keeping -march=native, -O3, and compiler auto-vectorization for every method.
BIN_DIR = ROOT / "build" / "bin"
PORTABLE_BIN_DIR = ROOT / "build-portable" / "bin"
NO_SIMD_FLAG = "-DSLING_NO_SIMD=1"
# Matches NO_SIMD_FLAG regardless of macro prefix in saved build records.
NO_SIMD_PATTERN = re.compile(r"-D\w*NO_SIMD=1")
PORTABLE_EXPERIMENTS = ("vary-k", "vary-w", "w0", "ablation", "exclude", "scale")
SIMD_EXPERIMENTS = ("cover", "pool")
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# --- Experiment definitions -------------------------------------------------

# Hit ranges per cohort ("2-3" pools 2- and 3-gene combinations; "3" is fixed).
HIT_RANGES = {
    "BRCA": ["2-3", "3", "6-7"],
    "PRAD": ["6-7", "7"],
}

# Name of w = |T|/|N| (2.75 BRCA, 1.27 PRAD) in verify.py's grid: the unique w
# where TP - w * FP equals WRAcc up to a positive constant.
RATIO_WEIGHT = "ratio"

# Default w for vary-k and single-weight experiments (10 = GPU published weight).
DEFAULT_FP_WEIGHTS = ["10"]
DEFAULT_FP_WEIGHT = DEFAULT_FP_WEIGHTS[0]

# k sweep values (vary-k, w0, ablation) and default k for vary-w.
K_VALUES = [1, 5, 10, 25, 50, 100]
DEFAULT_KS = [100]
DEFAULT_K = DEFAULT_KS[0]

# w sweep values at DEFAULT_KS (span |T|/|N| of both cohorts).
W_VALUES = ["1", "2", "5", "10", "20", "50"]

SIGNED_BASELINES = ["lcm"]  # all w >= 0, all hit ranges
# w = 0 frequent itemset miners (score = TP; report only TP > 0 combinations).
W0_BASELINES = ["fpgrowth", "eclat"]

# Smoke test: k = 1 on all hit ranges, plus SMOKE_KS on affected hit ranges (at DEFAULT_FP_WEIGHT).
SMOKE_KS = [10, 100]

# Stratified 75:25 splits, the ratio used in earlier work on multi-hit
# combinations, over 10 seeds. The first seed is canonical
# (data/<cohort>-{train,test}, also used by `pool`); the rest go to data/splits/.
TEST_FRACTION = 0.25
SPLIT_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]

# Ablation (HIT_RANGES x K_VALUES at DEFAULT_FP_WEIGHT) via sling_ablation so
# every tier pays runtime switch overhead; all tiers return identical answers.
#   UE  unordered input-order expansion; tumour-support UB only (normal LB = 0)
#   RE  root expansion in descending tumour-support order (early stop)
#   IP  initial prefix over highest-TP genes; skips widening if certified
#   CS  common-support normal LB (CSLB); active at >=3 additions left (>=2 without ME)
#   ME  maximum-extension normal LB (MELB)
# Every tier orders candidates by normal support and filters by its best LB;
# sling = RE+CS+ME+IP. The bounds in RE and RE+CS are similar to those of
# Grosskreutz et al. and of Bay and Pazzani, but the tiers do not stand in for
# those methods.
ABLATION_METHOD = "sling_ablation"
ABLATION_TIERS = {
    "UE": ["root_order=0", "prefix=0", "cslb=0", "melb=0"],
    "RE": ["prefix=0", "cslb=0", "melb=0"],
    "RE+CS": ["prefix=0", "melb=0"],
    "RE+CS+ME": ["prefix=0"],
    "sling": [],
}

FIGURE_HITS = {"BRCA": "2-3", "PRAD": "6-7"}  # single-range figures per cohort

# Gene exclusion: sling_exclude (--exclude-genes) vs sling on gene-removed copies
# (plus empty exclusion on both) across top-TP nested lists (scripts/exclusions.py):
# frequently mutated genes are the ones a user may leave out as potential passengers.
# Sizes step by decade up to the largest power of 10 below both cohorts' gene counts.
EXCLUDE_METHOD = "sling_exclude"
EXCLUDE_REFERENCE = "sling"
EXCLUDE_SIZES = [1, 10, 100, 1000, 10000]
EXCLUDE_KS = [1, 100]
EXCLUSIONS_DIR = DATA_DIR / "exclusions"
EXCLUDE_SETTING = "exclude"

# Sample-count scaling: cohorts enlarged by whole-sample bootstrap with replacement
# (scripts/prepare_scaled.py), keeping |T|/|N| and mutation co-occurrence. 1..10x
# stays near real cohort sizes (1, 2, 5); 100x and 1,000x stress beyond. Using
# SCALE_SEED makes each scale a prefix of every larger one (1x is the cohort itself).
SCALE_METHOD = "sling"
SCALE_FACTORS = [1, 2, 5, 10, 100, 1000]
SCALE_KS = [1, 100]
SCALE_SEED = 0
SCALED_DIR = DATA_DIR / "scaled"

# Set cover & GR-MIP case study (cover) on all training splits; each method lists
# its --param variants (setcover: in-place vs rebuild=1; grmip: top-k vs random pool).
COVER_METHODS = {"setcover": [[], ["rebuild=1"]], "grmip": [[], ["pool=random"]]}

# SIMD on/off set cover comparison (in-place maintenance, alternating arms).
SIMD_COVER_ARMS = {"simd": BIN_DIR, "portable": PORTABLE_BIN_DIR}

# GR-MIP case study: top-k pool of 1,000 (1% of published 100k random pool) ranked
# at w = 1 (matching GR-MIP's alpha = 1). In `cover`, pool=random uses 30,000,
# the largest sweep size returning a HiGHS solution within the time limit (100k yields none).
GRMIP_FP_WEIGHT = "1"
GRMIP_POOL_K = 1000
GRMIP_RANDOM_POOL_K = 100000
GRMIP_COVER_K = {"": GRMIP_POOL_K, "pool=random": 30000}

# Pool-size sweep (canonical training split, HiGHS defaults): 1-3-10 log-spaced
# steps from 300 to 100k for random pool. The top-k pool stops one step past
# GRMIP_POOL_K, to show whether a larger one still helps. Each cohort has two hit
# ranges; BRCA's are a small and a large one, as its 2-3 and 3 behave alike.
GRMIP_SWEEP_HITS = {
    "BRCA": ["3", "6-7"],
    "PRAD": ["6-7", "7"],
}
GRMIP_POOL_SWEEP = {
    "": [300, GRMIP_POOL_K, 3000],
    "pool=random": [300, GRMIP_POOL_K, 3000, 10000, GRMIP_COVER_K["pool=random"], GRMIP_RANDOM_POOL_K],
}

# --- Measurement protocol ---------------------------------------------------

REPEATS = 3

# Deterministic slow methods timed once instead of REPEATS times, with rationales.
SINGLE_RUN_METHODS = {
    "grmip": "single-threaded HiGHS solve, deterministic unless stopped by its time limit; runs take "
             "seconds to tens of seconds, nearly all of it the solver",
    "gpu": "the GPU method's greedy cover in scripts/gpu_head_to_head.py, once per split and kernel-cache state; "
           "deterministic, and every timed run must print the replayed cover; runs take seconds (BRCA, "
           "3 hits) to minutes (PRAD, 7 hits)",
}

# Empirical whole-% scale for GPU list sizes that OOM on 32 GB, keyed by (cohort, hits).
# PRAD 7-hit published sizes (25,000 / 50,000 / 10,000) OOM at any 4-hit chunk size,
# as does 70%; 69% (17,250 / 34,500 / 6,900) completes all 10 splits. Adjust for other GPUs.
GPU_LIST_SCALE = {("PRAD", 7): 69}

TIMEOUT = 900.0  # per-run limit in seconds (runner.py and verify.py)

# Summary-line fields summed for a method's timed window (default: query_s; see runner.py).
TIMED_WINDOWS = {
    "sling": ("prefix_s", "search_s"),
    "sling_ablation": ("prefix_s", "search_s"),
    "sling_exclude": ("prefix_s", "search_s"),
}

# Core for taskset pinning and expected CPU state (runner warns on mismatch; edit for host).
PIN_CORE = 2
EXPECTED_CPU = {
    "model": "AMD Ryzen 7 9700X 8-Core Processor",
    "governor": "performance",
    "boost": "1",
}

# Fixed path so concurrent timed runs from any checkout on one host serialize.
LOCK_FILE = Path("/tmp/sling-benchmark.lock")


def build_is_portable(build):
    """True if the build record was compiled with NO_SIMD_FLAG."""
    return any(NO_SIMD_PATTERN.search(str(flag)) for flag in build.get("flags", {}).values())


def sweep_methods():
    return ["sling", *SIGNED_BASELINES]


def w0_methods():
    return ["sling", *SIGNED_BASELINES, *W0_BASELINES]


def exclusion_name(size):
    """Name of the top-TP exclusion list of length `size`, or '' for 0."""
    return f"high_tp-{size}" if size else ""


def exclusion_names():
    return [exclusion_name(size) for size in EXCLUDE_SIZES]


def exclusion_setting(name):
    return f"{EXCLUDE_SETTING}={name}"


def exclusion(params):
    """Exclusion list named in `params` (list or space-joined str), or ''."""
    items = params.split() if isinstance(params, str) else params
    names = [item.partition("=")[2] for item in items if item.partition("=")[0] == EXCLUDE_SETTING]
    if len(names) > 1:
        raise ValueError(f"settings {params!r} name more than one exclusion list")
    return names[0] if names else ""


def exclusion_list(cohort, name):
    return EXCLUSIONS_DIR / cohort / f"{name}.txt"


def exclusion_copy(cohort, name):
    return EXCLUSIONS_DIR / cohort / name


def scaled_cohort(cohort, scale):
    """Cohort path relative to DATA_DIR for an enlarged cohort."""
    return f"{SCALED_DIR.relative_to(DATA_DIR).as_posix()}/{cohort}-x{scale}"


def scale_parts(name):
    prefix = SCALED_DIR.relative_to(DATA_DIR).as_posix() + "/"
    cohort, _, scale = name.removeprefix(prefix).rpartition("-x")
    if not name.startswith(prefix) or not cohort or not scale.isdigit():
        raise ValueError(f"{name!r} names no enlarged cohort ({prefix}<cohort>-x<scale>)")
    return cohort, int(scale)


def timed_window(method):
    return TIMED_WINDOWS.get(method, ("query_s",))


def repeats(method):
    return 1 if method in SINGLE_RUN_METHODS else REPEATS


def ratio_weight(n_tumour, n_normal):
    """w = |T|/|N| as the shortest decimal that round-trips to the exact double."""
    return repr(n_tumour / n_normal)


def sample_counts(cohort_dir):
    """(tumour, normal) sample counts (empty lines count as mutation-free samples)."""
    return tuple(len((Path(cohort_dir) / f"{kind}.txt").read_text().splitlines())
                 for kind in ("tumour", "normal"))


def gene_count(cohort_dir):
    return len((Path(cohort_dir) / "genes.txt").read_text().splitlines())


def split_directories(cohort, seed):
    stem = DATA_DIR / cohort if seed == SPLIT_SEEDS[0] else DATA_DIR / "splits" / f"{cohort}-s{seed}"
    return Path(f"{stem}-train"), Path(f"{stem}-test")
