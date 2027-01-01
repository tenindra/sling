# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Generate brute-force ground truth and verify method executables and covers.

Grid queries (`generate`, `check`, `enumerate`) cover COHORTS x KS x WEIGHTS,
where w="ratio" is each cohort's |T|/|N| passed as the same round-trip decimal;
small cohorts use SMALL_HITS (1..4 genes) and full cohorts use FULL_HITS (2).
Full-scale cross-checks (`agree`, `scale`, `exclude`) compare against
build/bin/sling (or --reference) and independently recount every combination.

An answer passes when:
  - it has min(k, eligible) results (including uncarried score-0 combinations);
  - every result has distinct in-range gene IDs of valid size, with no repeats;
  - recounted TP and FP match, and score equals TP - w * FP in IEEE double
    (multiply then subtract);
  - the score multiset matches expected (tied combinations at rank k may vary);
  - the executable exits 0 with empty stderr.

Frequent itemset miners (config.W0_BASELINES, matched by filename) support only
w=0 and report carried combinations (TP > 0); they are checked with min_score=0
against the ground truth's positive scores. Cohort files, saved ground truth,
and exclusion files are checked against scripts/checksums/ first.

Every run is stopped after config.TIMEOUT s. `check`, `agree`, `scale`, and
`exclude` report timeouts and exit 1 only on wrong/malformed answers; `generate`
and `cover` fail on timeout.

Usage:
    .venv/bin/python scripts/verify.py generate
    .venv/bin/python scripts/verify.py check build/bin/sling [--param K=V] [--cohort C] [--weight W]
    .venv/bin/python scripts/verify.py agree build/bin/sling_ablation --weight 10 --weight 0
    .venv/bin/python scripts/verify.py exclude build/bin/sling_exclude
    .venv/bin/python scripts/verify.py scale build-portable/bin/sling
    .venv/bin/python scripts/verify.py enumerate --max-hits 4 synthetic syn-b ties BRCA-top300 PRAD-top200
    .venv/bin/python scripts/verify.py enumerate --max-hits 2 BRCA PRAD
    .venv/bin/python scripts/verify.py cover cover.txt --data data/BRCA-train --hits 2-3 --fp-weight 10
"""

import argparse
import hashlib
import itertools
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import config

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GROUND_TRUTH = DATA / "ground-truth"
COHORT_SUMS = ROOT / "scripts" / "checksums" / "cohorts.sha256"
GROUND_TRUTH_SUMS = ROOT / "scripts" / "checksums" / "ground-truth.sha256"
EXCLUSION_SUMS = ROOT / "scripts" / "checksums" / "exclusions.sha256"
BRUTEFORCE = ROOT / "build" / "bin" / "bruteforce"
SLING = ROOT / "build" / "bin" / "sling"

SMALL_HITS = ("1", "2", "3", "4", "1-2", "2-3", "2-4", "1-4")
# Full cohorts are limited to pairs (~10^12 3-gene combinations).
FULL_HITS = ("2",)
COHORTS = {
    "synthetic": SMALL_HITS,
    "syn-b": SMALL_HITS,
    "ties": SMALL_HITS,
    "BRCA-top300": SMALL_HITS,
    "PRAD-top200": SMALL_HITS,
    "BRCA": FULL_HITS,
    "PRAD": FULL_HITS,
}
KS = (1, 10, 100)
WEIGHTS = ("0", "0.5", "1", config.RATIO_WEIGHT, "10")

# Problems listed per failed query; the rest are counted.
SHOWN_PROBLEMS = 5


class Failure(Exception):
    """Executable failed or printed malformed output."""


class TimedOut(Failure):
    """Executable exceeded config.TIMEOUT seconds."""


@dataclass(frozen=True)
class Query:
    cohort: str
    hits: str       # H or H1-H2, as passed to --hits
    k: int
    weight: str     # an entry of WEIGHTS
    fp_weight: str  # the decimal passed to --fp-weight

    @property
    def name(self):
        return query_name(self.hits, self.k, self.weight)

    @property
    def hit_range(self):
        low, _, high = self.hits.partition("-")
        return int(low), int(high or low)

    def describe(self):
        return f"{self.cohort} hits={self.hits} k={self.k} w={self.fp_weight}"

    def header(self):
        return f"# cohort={self.cohort} hits={self.hits} k={self.k} fp_weight={self.fp_weight}"


def query_name(hits, k, weight):
    return f"h{hits}_k{k}_w{weight}"


class Dataset:
    """Cohort loaded independently of executables, with each gene's samples as a bitset int."""

    def __init__(self, cohort):
        path = DATA / cohort
        self.n_genes = len((path / "genes.txt").read_text().splitlines())
        self.n_tumour, self.tumour = self._read(path / "tumour.txt")
        self.n_normal, self.normal = self._read(path / "normal.txt")

    def _read(self, path):
        """Return (n_samples, gene_bitsets), parsing each distinct line once for enlarged cohorts."""
        lines = path.read_text().splitlines()
        samples_of = defaultdict(list)
        for sample, line in enumerate(lines):
            samples_of[line].append(sample)
        columns = [0] * self.n_genes
        # First-appearance order ensures the earliest invalid line is reported.
        for line, samples in samples_of.items():
            carriers = bitset(samples, len(lines))
            for token in line.split():
                gene = int(token)
                if not 0 <= gene < self.n_genes:
                    sys.exit(f"error: {path}:{samples[0] + 1}: gene id {token} is outside 0..{self.n_genes - 1}")
                columns[gene] |= carriers
        return len(lines), columns

    def count(self, genes):
        """Return (TP, FP) for genes."""
        tumour = (1 << self.n_tumour) - 1
        normal = (1 << self.n_normal) - 1
        for gene in genes:
            tumour &= self.tumour[gene]
            normal &= self.normal[gene]
        return tumour.bit_count(), normal.bit_count()

    def eligible(self, low, high, excluded=0):
        """Count combinations of low..high distinct genes outside `excluded`."""
        n = self.n_genes - excluded
        return sum(math.comb(n, size) for size in range(low, min(high, n) + 1))


def bitset(positions, size):
    """Return a bitset int of length `size` with bits at `positions` set."""
    # Lazy import: runner.py imports this module, and importing numpy starts
    # its thread pool alongside timed runs.
    import numpy as np

    bits = np.zeros(size, dtype=bool)
    bits[positions] = True
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def score(tp, fp, w):
    return float(tp) - w * float(fp)


def grid(cohort, dataset):
    if dataset.n_normal == 0:
        sys.exit(f"error: {cohort} has no normal samples, so its |T|/|N| is undefined")
    ratio = config.ratio_weight(dataset.n_tumour, dataset.n_normal)
    return [Query(cohort, hits, k, weight, ratio if weight == config.RATIO_WEIGHT else weight)
            for hits in COHORTS[cohort] for k in KS for weight in WEIGHTS]


def answer_path(cohort, name, root=None):
    return (root or GROUND_TRUTH) / cohort / f"{name}.txt"


def relative(path):
    return path.relative_to(ROOT).as_posix()


def is_executable(path):
    return path.is_file() and os.access(path, os.X_OK)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sums(path):
    """Reads a checksum file in the format of sha256sum: '<digest>  <path>'."""
    if not path.exists():
        sys.exit(f"error: {relative(path)} does not exist")
    sums = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        digest, separator, name = line.partition("  ")
        if not separator or len(digest) != 64 or name in sums:
            sys.exit(f"error: {relative(path)}:{number}: malformed or repeated entry")
        sums[name] = digest
    return sums


def verify_files(sums_path, expected):
    """Verify that `expected` (repo-relative) matches the entries and digests in sums_path."""
    sums = read_sums(sums_path)
    directories = {name.rsplit("/", 1)[0] + "/" for name in expected}
    recorded = {name for name in sums if any(name.startswith(d) for d in directories)}
    problems = [f"{name}: no checksum recorded" for name in sorted(set(expected) - recorded)]
    problems += [f"{name}: recorded but not expected" for name in sorted(recorded - set(expected))]
    for name in expected:
        if name not in sums:
            continue
        path = ROOT / name
        if not path.exists():
            problems.append(f"{name}: missing")
        elif sha256(path) != sums[name]:
            problems.append(f"{name}: checksum differs from {relative(sums_path)}")
    if problems:
        print("\n".join(f"error: {problem}" for problem in problems), file=sys.stderr)
        sys.exit(1)


def verify_cohorts(cohorts):
    verify_files(COHORT_SUMS, [f"data/{cohort}/{name}.txt"
                               for cohort in cohorts for name in ("genes", "tumour", "normal")])


def verify_ground_truth(cohorts):
    expected = [relative(answer_path(cohort, query_name(hits, k, weight)))
                for cohort in cohorts for hits in COHORTS[cohort] for k in KS for weight in WEIGHTS]
    verify_files(GROUND_TRUTH_SUMS, expected)
    for cohort in cohorts:
        extra = sorted(set(map(relative, (GROUND_TRUTH / cohort).iterdir())) - set(expected))
        if extra:
            sys.exit(f"error: files outside the grid in {relative(GROUND_TRUTH / cohort)}: {', '.join(extra)}")


def parse_results(lines):
    """Parses result lines 'score tp fp gene...' into (score, tp, fp, genes)."""
    results = []
    for number, line in enumerate(lines, 1):
        fields = line.split()
        if len(fields) < 3 or not all(field.isascii() and field.isdigit() for field in fields[1:]):
            raise Failure(f"result line {number} is malformed: {line!r}")
        try:
            value = float(fields[0])
        except ValueError:
            raise Failure(f"result line {number} has a malformed score: {line!r}") from None
        if not math.isfinite(value):
            raise Failure(f"result line {number} has a non-finite score: {line!r}")
        results.append((value, int(fields[1]), int(fields[2]), tuple(map(int, fields[3:]))))
    return results


def run(binary, query, params, inputs=()):
    """Run a method executable on query (with optional extra args) and return result lines."""
    command = [str(binary), "--data", str(DATA / query.cohort), "--k", str(query.k),
               "--hits", query.hits, "--fp-weight", query.fp_weight, *inputs]
    for param in params:
        command += ["--param", param]
    # Own process group so timeout/interrupt kills any child processes too.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=config.TIMEOUT)
        except BaseException as stop:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            if isinstance(stop, subprocess.TimeoutExpired):
                raise TimedOut(f"no answer within {config.TIMEOUT:g} s (config.TIMEOUT); stopped") from None
            raise
    if process.returncode != 0 or stderr:
        message = stderr.strip().splitlines()[-1:] or ["(no message)"]
        raise Failure(f"exit status {process.returncode}; standard error: {message[0]}")
    lines = stdout.splitlines()
    summary = dict(field.partition("=")[::2] for field in lines[0].split()) if lines else {}
    count = summary.get("results", "")
    if not (count.isascii() and count.isdigit()):
        raise Failure("the first output line does not give results=N")
    if int(count) != len(lines) - 1:
        raise Failure(f"the first output line gives results={count}, followed by {len(lines) - 1} result lines")
    return lines[1:]


def check_answer(dataset, query, results, expected_scores=None, min_score=None, excluded=frozenset()):
    """Return answer-predicate violations for `results` (empty if valid).
    Skips multiset comparison when expected_scores is None; when min_score is set,
    only scores > min_score are eligible (count taken from expected_scores). Genes in
    `excluded` are ineligible."""
    problems = []
    low, high = query.hit_range
    if min_score is None:
        want = min(query.k, dataset.eligible(low, high, len(excluded)))
        if len(results) != want:
            problems.append(f"{len(results)} results, expected min(k, eligible) = {want}")
    elif len(results) != len(expected_scores):
        problems.append(f"{len(results)} results, expected min(k, eligible above the minimum score "
                        f"{min_score!r}) = {len(expected_scores)}")
    w = float(query.fp_weight)
    seen = set()
    for number, (value, tp, fp, genes) in enumerate(results, 1):
        where = f"result {number} ({' '.join(map(str, genes))})"
        if not low <= len(genes) <= high:
            problems.append(f"{where} has {len(genes)} genes, outside hits={query.hits}")
        if len(set(genes)) != len(genes):
            problems.append(f"{where} repeats a gene")
        if any(not 0 <= gene < dataset.n_genes for gene in genes):
            problems.append(f"{where} has a gene id outside 0..{dataset.n_genes - 1}")
            continue
        if excluded.intersection(genes):
            problems.append(f"{where} holds an excluded gene")
        combination = frozenset(genes)
        if combination in seen:
            problems.append(f"{where} is returned twice")
        seen.add(combination)
        actual = dataset.count(genes)
        if (tp, fp) != actual:
            problems.append(f"{where} reports tp={tp} fp={fp}, recounted tp={actual[0]} fp={actual[1]}")
        if value != score(*actual, w):
            problems.append(f"{where} reports score {value!r}, recounted {score(*actual, w)!r}")
        if min_score is not None and not value > min_score:
            problems.append(f"{where} scores {value!r}, not above the minimum score {min_score!r}")
    if expected_scores is not None:
        got, want_scores = Counter(r[0] for r in results), Counter(expected_scores)
        if got != want_scores:
            missing = sorted((want_scores - got).elements(), reverse=True)
            extra = sorted((got - want_scores).elements(), reverse=True)
            problems.append(f"score multiset differs from the ground truth: missing {missing[:3]}"
                            f"{' ...' if len(missing) > 3 else ''}, unexpected {extra[:3]}"
                            f"{' ...' if len(extra) > 3 else ''}")
    return problems


def report_timeout(query, error):
    print(f"TIMED OUT {query.describe()}: {error}")


def timeout_note(timed_out):
    return f", {timed_out} timed out" if timed_out else ""


def report(query, problems):
    print(f"FAIL {query.describe()}")
    for problem in problems[:SHOWN_PROBLEMS]:
        print(f"    {problem}")
    if len(problems) > SHOWN_PROBLEMS:
        print(f"    and {len(problems) - SHOWN_PROBLEMS} more")


def read_answer(query):
    path = answer_path(query.cohort, query.name)
    lines = path.read_text().splitlines()
    if not lines or lines[0] != query.header():
        sys.exit(f"error: {relative(path)} does not start with {query.header()!r}")
    try:
        return parse_results(lines[1:])
    except Failure as error:
        sys.exit(f"error: {relative(path)}: {error}")


def generate(args):
    """Run brute force over the grid; replace data/ground-truth/ only if checksums match (or --write-checksums)."""
    if not is_executable(BRUTEFORCE):
        sys.exit(f"error: {relative(BRUTEFORCE)} is not an executable file; build the release preset first")
    if not args.write_checksums and not GROUND_TRUTH_SUMS.exists():
        sys.exit(f"error: {relative(GROUND_TRUTH_SUMS)} does not exist; pass --write-checksums to record it")
    verify_cohorts(COHORTS)
    staging = GROUND_TRUTH.with_name(GROUND_TRUTH.name + ".new")
    if staging.exists():
        shutil.rmtree(staging)
    failed = 0
    sums = []
    for cohort in COHORTS:
        dataset = Dataset(cohort)
        queries = grid(cohort, dataset)
        (staging / cohort).mkdir(parents=True)
        for query in queries:
            try:
                lines = run(BRUTEFORCE, query, [])
                problems = check_answer(dataset, query, parse_results(lines))
            except Failure as error:
                lines, problems = [], [str(error)]
            if problems:
                failed += 1
                report(query, problems)
            path = answer_path(cohort, query.name, staging)
            path.write_text("".join(line + "\n" for line in [query.header()] + lines))
            sums.append((sha256(path), relative(answer_path(cohort, query.name))))
        print(f"{cohort}: {len(queries)} queries")
    if failed:
        sys.exit(f"error: brute force failed the answer predicate on {failed} queries; "
                 f"its answers are left in {relative(staging)}")
    if args.write_checksums:
        GROUND_TRUTH_SUMS.write_text("".join(f"{digest}  {name}\n" for digest, name in sums))
        print(f"recorded {len(sums)} checksums in {relative(GROUND_TRUTH_SUMS)}")
    else:
        recorded = read_sums(GROUND_TRUTH_SUMS)
        differing = [name for digest, name in sums if recorded.get(name) != digest]
        differing += sorted(set(recorded) - {name for _, name in sums})
        if differing:
            print("\n".join(f"differs: {name}" for name in differing[:20]), file=sys.stderr)
            sys.exit(f"error: {len(differing)} answers differ from {relative(GROUND_TRUTH_SUMS)}; "
                     f"they are left in {relative(staging)}")
        print(f"all {len(sums)} answers match {relative(GROUND_TRUTH_SUMS)}")
    if GROUND_TRUTH.exists():
        shutil.rmtree(GROUND_TRUTH)
    staging.rename(GROUND_TRUTH)


def itemset_miner(binary):
    return Path(binary).name in config.W0_BASELINES


def carried_scores(scores):
    """Return scores > 0 (carried combinations reportable by W0_BASELINES at w=0)."""
    return [value for value in scores if value > 0]


def check(args):
    cohorts = list(dict.fromkeys(args.cohort)) if args.cohort else list(COHORTS)
    weights = list(dict.fromkeys(args.weight)) if args.weight else list(WEIGHTS)
    weight_set = set(weights)
    hit_set = set(args.hits) if args.hits else None
    if hit_set is not None and not any(hit_set & set(COHORTS[cohort]) for cohort in cohorts):
        sys.exit(f"error: no checked cohort has a grid query at hit spec {', '.join(args.hits)}")
    miner = itemset_miner(args.binary)
    verify_cohorts(cohorts)
    verify_ground_truth(cohorts)
    digest = sha256(args.binary)
    total = failed = timed_out = 0
    for cohort in cohorts:
        dataset = Dataset(cohort)
        queries = [q for q in grid(cohort, dataset)
                   if q.weight in weight_set and (hit_set is None or q.hits in hit_set)]
        cohort_failed = cohort_timed_out = 0
        for query in queries:
            expected = [result[0] for result in read_answer(query)]
            min_score = None
            if miner:
                expected, min_score = carried_scores(expected), 0.0
            try:
                problems = check_answer(dataset, query, parse_results(run(args.binary, query, args.param)),
                                        expected, min_score)
            except TimedOut as error:
                cohort_timed_out += 1
                report_timeout(query, error)
                continue
            except Failure as error:
                problems = [str(error)]
            if problems:
                cohort_failed += 1
                report(query, problems)
        print(f"{cohort}: {len(queries)} queries, {cohort_failed} failed{timeout_note(cohort_timed_out)}")
        total += len(queries)
        failed += cohort_failed
        timed_out += cohort_timed_out
    weight_note = "" if weight_set == set(WEIGHTS) else f" [weights={','.join(weights)}]"
    if hit_set is not None:
        weight_note += f" [hits={','.join(dict.fromkeys(args.hits))}]"
    print(f"{args.binary}{''.join(' --param ' + p for p in args.param)}{weight_note}: "
          f"{total} queries, {failed} failed{timeout_note(timed_out)}")
    if sha256(args.binary) != digest:
        sys.exit(f"error: {args.binary} changed while it was being checked")
    sys.exit(1 if failed else 0)


def parse_hit_spec(text):
    try:
        parse_hits(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return text


def parse_agree_weight(text):
    if text == config.RATIO_WEIGHT:
        return text
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"weight must be a finite number >= 0 or 'ratio', got {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"weight must be a finite number >= 0 or 'ratio', got {text!r}")
    return text


def agree_cells(binary, reference, params, cohorts, hit_specs, ks, weights):
    """Compare binary vs reference over hit_specs(cohort) x ks x weights, recounting both;
    return (total, failed, timed_out)."""
    miner = itemset_miner(binary)
    total = failed = timed_out = 0
    for cohort in cohorts:
        dataset = Dataset(cohort)
        ratio = None
        if config.RATIO_WEIGHT in weights:
            if dataset.n_normal == 0:
                sys.exit(f"error: {cohort} has no normal samples, so its |T|/|N| is undefined")
            ratio = config.ratio_weight(dataset.n_tumour, dataset.n_normal)
        queries = [Query(cohort, hits, k, weight, ratio if weight == config.RATIO_WEIGHT else weight)
                   for hits in hit_specs(cohort) for k in ks for weight in weights]
        cohort_failed = cohort_timed_out = 0
        for query in queries:
            problems = []
            ref_scores = None
            try:
                ref_results = parse_results(run(reference, query, []))
                ref_problems = check_answer(dataset, query, ref_results)
                if ref_problems:
                    problems += [f"reference: {problem}" for problem in ref_problems]
                else:
                    ref_scores = [result[0] for result in ref_results]
            except TimedOut as error:
                cohort_timed_out += 1
                report_timeout(query, f"reference: {error}")
                continue
            except Failure as error:
                problems.append(f"reference: {error}")
            if ref_scores is not None:
                min_score = None
                if miner:
                    ref_scores, min_score = carried_scores(ref_scores), 0.0
                try:
                    got_results = parse_results(run(binary, query, params))
                    problems += check_answer(dataset, query, got_results, ref_scores, min_score)
                except TimedOut as error:
                    cohort_timed_out += 1
                    report_timeout(query, error)
                    continue
                except Failure as error:
                    problems.append(str(error))
            if problems:
                cohort_failed += 1
                report(query, problems)
        print(f"{cohort}: {len(queries)} queries, {cohort_failed} failed{timeout_note(cohort_timed_out)}",
              flush=True)
        total += len(queries)
        failed += cohort_failed
        timed_out += cohort_timed_out
    return total, failed, timed_out


def agree(args):
    cohorts = list(dict.fromkeys(args.cohort)) if args.cohort else list(config.HIT_RANGES)
    weights = list(dict.fromkeys(args.weight)) if args.weight else [config.DEFAULT_FP_WEIGHT]
    ks = sorted({1, *config.SMOKE_KS})
    verify_cohorts(cohorts)
    ref_digest = sha256(args.reference)
    bin_digest = sha256(args.binary)
    total, failed, timed_out = agree_cells(
        args.binary, args.reference, args.param, cohorts,
        lambda cohort: list(dict.fromkeys(args.hits)) if args.hits else config.HIT_RANGES[cohort], ks, weights)
    print(f"{args.binary}{''.join(' --param ' + p for p in args.param)} vs {args.reference} "
          f"[weights={','.join(weights)}]"
          f"{' [hits=' + ','.join(dict.fromkeys(args.hits)) + ']' if args.hits else ''}: "
          f"{total} queries, {failed} failed{timeout_note(timed_out)}")
    if sha256(args.reference) != ref_digest:
        sys.exit(f"error: {args.reference} changed while it was being checked")
    if sha256(args.binary) != bin_digest:
        sys.exit(f"error: {args.binary} changed while it was being checked")
    sys.exit(1 if failed else 0)


def scale(args):
    cohorts = [config.scaled_cohort(cohort, factor)
               for cohort in config.HIT_RANGES for factor in config.SCALE_FACTORS]
    verify_cohorts(cohorts)
    ref_digest, bin_digest = sha256(args.reference), sha256(args.binary)
    total, failed, timed_out = agree_cells(
        args.binary, args.reference, [], cohorts,
        lambda cohort: config.HIT_RANGES[config.scale_parts(cohort)[0]], config.SCALE_KS,
        [config.DEFAULT_FP_WEIGHT])
    print(f"{args.binary} vs {args.reference} on the scaling experiment's cohorts: {total} queries, "
          f"{failed} failed{timeout_note(timed_out)}")
    if sha256(args.reference) != ref_digest:
        sys.exit(f"error: {args.reference} changed while it was being checked")
    if sha256(args.binary) != bin_digest:
        sys.exit(f"error: {args.binary} changed while it was being checked")
    sys.exit(1 if failed else 0)


def exclusion_files(cohort, name):
    copy = config.exclusion_copy(cohort, name)
    return [relative(config.exclusion_list(cohort, name)),
            *(relative(copy / f"{kind}.txt") for kind in ("genes", "tumour", "normal"))]


def exclude(args):
    """Check binary with --exclude-genes on the whole cohort against reference on the
    gene-removed copy (both on the whole cohort for the empty exclusion list)."""
    cohorts = list(dict.fromkeys(args.cohort)) if args.cohort else list(config.HIT_RANGES)
    names = ["", *config.exclusion_names()]
    verify_cohorts(cohorts)
    verify_files(EXCLUSION_SUMS, [path for cohort in cohorts for name in names[1:]
                                  for path in exclusion_files(cohort, name)])
    ref_digest, bin_digest = sha256(args.reference), sha256(args.binary)
    w = config.DEFAULT_FP_WEIGHT
    total = failed = timed_out = 0
    for cohort in cohorts:
        dataset = Dataset(cohort)
        ids = {gene: number for number, gene in enumerate((DATA / cohort / "genes.txt").read_text().splitlines())}
        cohort_total = cohort_failed = cohort_timed_out = 0
        for name in names:
            listed = config.exclusion_list(cohort, name)
            excluded = frozenset(ids[gene] for gene in listed.read_text().splitlines()) if name else frozenset()
            copy_name = relative(config.exclusion_copy(cohort, name)).removeprefix("data/") if name else cohort
            copy = Dataset(copy_name) if name else dataset
            if copy.n_genes != dataset.n_genes - len(excluded):
                sys.exit(f"error: {copy_name} has {copy.n_genes} genes, not the {dataset.n_genes - len(excluded)} "
                         f"left after excluding {relative(listed)}")
            for hits in config.HIT_RANGES[cohort]:
                for k in config.EXCLUDE_KS:
                    query = Query(cohort, hits, k, w, w)
                    shown = f"{query.describe()}{' exclude=' + name if name else ''}"
                    cohort_total += 1
                    problems = []
                    try:
                        ref_query = Query(copy_name, hits, k, w, w)
                        ref_results = parse_results(run(args.reference, ref_query, []))
                        problems += [f"reference: {problem}" for problem in check_answer(copy, ref_query, ref_results)]
                        got = parse_results(run(args.binary, query, [],
                                                ["--exclude-genes", str(listed)] if name else []))
                        problems += check_answer(dataset, query, got, [result[0] for result in ref_results],
                                                 excluded=excluded)
                    except TimedOut as error:
                        cohort_timed_out += 1
                        print(f"TIMED OUT {shown}: {error}")
                        continue
                    except Failure as error:
                        problems.append(str(error))
                    if problems:
                        cohort_failed += 1
                        print(f"FAIL {shown}")
                        for problem in problems[:SHOWN_PROBLEMS]:
                            print(f"    {problem}")
        print(f"{cohort}: {cohort_total} queries over {len(names)} lists (none included), "
              f"{cohort_failed} failed{timeout_note(cohort_timed_out)}", flush=True)
        total += cohort_total
        failed += cohort_failed
        timed_out += cohort_timed_out
    print(f"{args.binary} vs {args.reference} on the copies without each list: "
          f"{total} queries, {failed} failed{timeout_note(timed_out)}")
    if sha256(args.reference) != ref_digest:
        sys.exit(f"error: {args.reference} changed while it was being checked")
    if sha256(args.binary) != bin_digest:
        sys.exit(f"error: {args.binary} changed while it was being checked")
    sys.exit(1 if failed else 0)


def top_scores(counts, low, high, k, w):
    """Return the k best scores in low..high from a Counter of (size, tp, fp)."""
    by_score = Counter()
    for (size, tp, fp), number in counts.items():
        if low <= size <= high:
            by_score[score(tp, fp, w)] += number
    best = []
    for value in sorted(by_score, reverse=True):
        best += [value] * min(by_score[value], k - len(best))
        if len(best) == k:
            break
    return best


def enumerate_all(args):
    verify_cohorts(args.cohorts)
    verify_ground_truth(args.cohorts)
    failed = 0
    for cohort in args.cohorts:
        dataset = Dataset(cohort)
        counts = Counter()
        for size in range(1, min(args.max_hits, dataset.n_genes) + 1):
            for genes in itertools.combinations(range(dataset.n_genes), size):
                counts[(size, *dataset.count(genes))] += 1
        checked = skipped = 0
        for query in grid(cohort, dataset):
            low, high = query.hit_range
            if high > args.max_hits:
                skipped += 1
                continue
            checked += 1
            expected = top_scores(counts, low, high, query.k, float(query.fp_weight))
            saved = [result[0] for result in read_answer(query)]
            if Counter(saved) != Counter(expected):
                failed += 1
                report(query, ["saved score multiset differs from the enumeration"])
        print(f"{cohort}: {checked} queries checked, {skipped} with more than {args.max_hits} genes skipped")
    sys.exit(1 if failed else 0)


# --- Set cover replay --------------------------------------------------------

def parse_hits(text):
    """A hit spec 'H' or 'H1-H2' (1 <= H1 <= H2) as (low, high)."""
    low, dash, high = text.partition("-")
    if not (low.isascii() and low.isdigit()) or (dash and not (high.isascii() and high.isdigit())):
        raise ValueError(f"malformed hit spec {text!r}")
    low, high = int(low), int(high or low)
    if not 1 <= low <= high:
        raise ValueError(f"hit spec {text!r} needs 1 <= H1 <= H2")
    return low, high


def read_cover(path):
    """Parse a setcover/gpu_set_cover.py cover into (summary dict, rounds)."""
    lines = path.read_text().splitlines()
    if not lines:
        sys.exit(f"error: {path} is empty")
    summary = dict(field.partition("=")[::2] for field in lines[0].split() if "=" in field)
    try:
        rounds = parse_results([line for line in lines[1:] if line.strip()])
    except Failure as error:
        sys.exit(f"error: {path}: {error}")
    return summary, rounds


def exact_top1(oracle, directory, hits, fp_weight):
    """Return oracle's top-1 (score, tp, fp, genes) on directory, or None."""
    results = parse_results(run(oracle, Query(str(directory), hits, 1, fp_weight, fp_weight), []))
    return results[0] if results else None


def cover(args):
    """Replay a greedy cover round by round against an exact top-1 oracle on residual
    tumour samples (normals unchanged), comparing scores rather than genes so tie-breaking
    may differ. An uncapped, uncut cover must stop only when no score > 0 remains."""
    summary, rounds = read_cover(args.cover)
    hits = args.hits or summary.get("hits")
    fp_weight = args.fp_weight or summary.get("fp_weight")
    if hits is None or fp_weight is None:
        sys.exit("error: the cover's summary line gives no hits= or fp_weight=; pass --hits and --fp-weight")
    try:
        low, high = parse_hits(hits)
    except ValueError as error:
        sys.exit(f"error: {error}")
    try:
        w = float(fp_weight)
    except ValueError:
        w = math.nan
    if not math.isfinite(w) or w < 0:
        sys.exit(f"error: fp_weight {fp_weight!r} is not a finite number >= 0 (give the decimal the cover was built with)")

    args.oracle = args.oracle.resolve()
    data = args.data.resolve()
    dataset = Dataset(data)
    tumour_lines = (data / "tumour.txt").read_text().splitlines()
    problems = []
    for key, actual in (("results", len(rounds)), ("rounds", len(rounds)),
                        ("tumours_total", dataset.n_tumour), ("normals_total", dataset.n_normal)):
        if key in summary and summary[key] != str(actual):
            problems.append(f"summary gives {key}={summary[key]}, but the cover has {actual}")
    if "tumours_covered" in summary and summary["tumours_covered"] != str(sum(r[1] for r in rounds)):
        problems.append(f"summary gives tumours_covered={summary['tumours_covered']}, "
                        f"but its rounds cover {sum(r[1] for r in rounds)}")
    certified = summary.get("round_certified", "").split(",") if summary.get("round_certified") else []

    alive = (1 << dataset.n_tumour) - 1
    all_normal = (1 << dataset.n_normal) - 1
    suboptimal = 0
    table = []
    with tempfile.TemporaryDirectory() as scratch:
        residual = Path(scratch)
        shutil.copy(data / "genes.txt", residual / "genes.txt")
        shutil.copy(data / "normal.txt", residual / "normal.txt")

        def best_on_residual():
            (residual / "tumour.txt").write_text(
                "".join(tumour_lines[i] + "\n" for i in range(dataset.n_tumour) if alive >> i & 1))
            try:
                return exact_top1(args.oracle, residual, hits, fp_weight)
            except Failure as error:
                sys.exit(f"error: the oracle failed on round {number}'s residual: {error}")

        for number, (printed, tp, fp, genes) in enumerate(rounds, 1):
            label = f"round {number}"
            if (len(set(genes)) != len(genes) or not low <= len(genes) <= high
                    or any(not 0 <= g < dataset.n_genes for g in genes)):
                problems.append(f"{label}: genes {list(genes)} are not {hits} distinct gene ids of the dataset")
                break
            covered_tumours = alive
            covered_normals = all_normal
            for gene in genes:
                covered_tumours &= dataset.tumour[gene]
                covered_normals &= dataset.normal[gene]
            recount = (covered_tumours.bit_count(), covered_normals.bit_count())
            ours = score(*recount, w)
            if (tp, fp) != recount:
                problems.append(f"{label}: prints tp={tp} fp={fp}, recounted {recount[0]} {recount[1]}")
            if printed != score(tp, fp, w):
                problems.append(f"{label}: prints score {printed!r}, but TP - w * FP is {score(tp, fp, w)!r}")
            if recount[0] == 0:
                problems.append(f"{label}: covers no remaining tumour sample")
            exact = best_on_residual()
            if exact is None:
                verdict = "no oracle result"
                problems.append(f"{label}: the oracle returned nothing")
            elif ours < exact[0]:
                verdict = "SUBOPTIMAL"
                suboptimal += 1
                problems.append(f"{label}: scores {ours!r}, but {exact[0]!r} was possible "
                                f"(genes {' '.join(map(str, exact[3]))})")
            elif ours > exact[0]:
                verdict = "above oracle"
                problems.append(f"{label}: scores {ours!r}, above the oracle's best {exact[0]!r}")
            else:
                verdict = "optimal"
            table.append((number, certified[number - 1] if number <= len(certified) else "-",
                          alive.bit_count(), verdict, f"{ours:.17g} ({recount[0]},{recount[1]})",
                          "-" if exact is None else f"{exact[0]:.17g} ({exact[1]},{exact[2]})",
                          " ".join(map(str, genes))))
            alive &= ~covered_tumours

        number = len(rounds) + 1
        stop = "all tumours covered"
        if alive and summary.get("capped") == "1":
            stop = "capped (not checked)"
        elif alive and summary.get("partial") == "1":
            stop = "cut short (not checked)"
        elif alive:
            leftover = best_on_residual()
            if leftover is not None and leftover[0] > 0:
                stop = "STOPPED EARLY"
                problems.append(f"after the last round, {alive.bit_count()} tumours remain and "
                                f"{leftover[0]!r} ({leftover[1]},{leftover[2]}) is still possible "
                                f"(genes {' '.join(map(str, leftover[3]))})")
            else:
                stop = "no positive score left"

    header = ("round", "certified", "alive", "verdict", "score (tp,fp)", "exact (tp,fp)", "genes")
    widths = [max(len(str(row[i])) for row in [header, *table]) for i in range(len(header))]
    for row in [header, *table]:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths)).rstrip())
    print(f"{args.cover}: data={args.data} hits={hits} fp_weight={fp_weight} rounds={len(rounds)} "
          f"suboptimal={suboptimal} tumours_left={alive.bit_count()} stop={stop.replace(' ', '_')} "
          f"problems={len(problems)}")
    for problem in problems[:SHOWN_PROBLEMS]:
        print(f"  {problem}")
    if len(problems) > SHOWN_PROBLEMS:
        print(f"  ... and {len(problems) - SHOWN_PROBLEMS} more")
    sys.exit(1 if problems else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("generate", help="run brute force over the grid and save its answers")
    p.add_argument("--write-checksums", action="store_true",
                   help=f"record the answers' checksums in {relative(GROUND_TRUTH_SUMS)} "
                        "instead of comparing with them")
    p.set_defaults(run=generate)

    p = commands.add_parser("check", help="check a method executable's answers over the grid")
    p.add_argument("binary", type=Path, help="method executable")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="passed to the executable as --param KEY=VALUE (repeatable)")
    p.add_argument("--cohort", action="append", choices=list(COHORTS),
                   help="check only this cohort (repeatable; default: all)")
    p.add_argument("--weight", action="append", choices=list(WEIGHTS),
                   help="check only this weight (repeatable; default: all, or 0 for a frequent itemset miner)")
    p.add_argument("--hits", action="append", choices=list(dict.fromkeys(SMALL_HITS + FULL_HITS)),
                   help="check only this hit spec (repeatable; default: all of each cohort's)")
    p.set_defaults(run=check)

    p = commands.add_parser("agree", help="compare a method against sling on full-scale smoke cells")
    p.add_argument("binary", type=Path, help="method executable to check")
    p.add_argument("--reference", type=Path, default=SLING,
                   help="reference executable (default: build/bin/sling)")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="passed to the checked executable as --param KEY=VALUE (repeatable)")
    p.add_argument("--cohort", action="append", choices=list(config.HIT_RANGES),
                   help="check only this cohort (repeatable; default: all)")
    p.add_argument("--weight", action="append", type=parse_agree_weight, metavar="W",
                   help="weight to check: finite real >= 0 or 'ratio' (repeatable; default: 10, "
                        "or 0 for a frequent itemset miner)")
    p.add_argument("--hits", action="append", type=parse_hit_spec, metavar="SPEC",
                   help="hit spec to check, H or H1-H2 (repeatable; default: the cohort's configured ranges)")
    p.set_defaults(run=agree)

    p = commands.add_parser("exclude", help="check the gene-exclusion executable against sling on gene-removed copies")
    p.add_argument("binary", type=Path, help=f"the {config.EXCLUDE_METHOD} executable to check")
    p.add_argument("--reference", type=Path, default=SLING,
                   help="reference executable (default: build/bin/sling)")
    p.add_argument("--cohort", action="append", choices=list(config.HIT_RANGES),
                   help="check only this cohort (repeatable; default: all)")
    p.set_defaults(run=exclude)

    p = commands.add_parser("scale", help="compare sling against build/bin/sling on the scaling experiment's cohorts")
    p.add_argument("binary", type=Path, help=f"the {config.SCALE_METHOD} executable to check")
    p.add_argument("--reference", type=Path, default=SLING,
                   help="reference executable (default: build/bin/sling)")
    p.set_defaults(run=scale)

    p = commands.add_parser("enumerate", help="check the saved answers against an exhaustive enumeration")
    p.add_argument("--max-hits", type=int, required=True,
                   help="enumerate combinations of up to this many genes; queries above it are skipped")
    p.add_argument("cohorts", nargs="+", choices=list(COHORTS))
    p.set_defaults(run=enumerate_all)

    p = commands.add_parser("cover", help="replay a greedy set cover round by round against an exact top-1")
    p.add_argument("cover", type=Path, help="a cover as setcover or gpu_set_cover.py prints it")
    p.add_argument("--data", type=Path, required=True, help="dataset directory the cover was built on")
    p.add_argument("--hits", default=None, help="hit spec H or H1-H2 (default: the cover's hits=)")
    p.add_argument("--fp-weight", default=None,
                   help="the decimal the cover was built with (default: the cover's fp_weight=)")
    p.add_argument("--oracle", type=Path, default=SLING,
                   help="exact top-1 executable (default: build/bin/sling)")
    p.set_defaults(run=cover)

    args = parser.parse_args()
    if args.command in ("check", "agree", "exclude", "scale") and not is_executable(args.binary):
        parser.error(f"{args.binary} is not an executable file")
    if args.command in ("agree", "exclude", "scale") and not is_executable(args.reference):
        parser.error(f"{args.reference} is not an executable file")
    if args.command in ("check", "agree") and itemset_miner(args.binary):
        if args.weight is None:
            args.weight = ["0"]
        elif any(weight == config.RATIO_WEIGHT or float(weight) != 0 for weight in args.weight):
            parser.error(f"{args.binary.name} is a frequent itemset miner, which answers only w = 0")
    if args.command == "enumerate" and args.max_hits < 1:
        parser.error("--max-hits must be at least 1")
    if args.command == "cover":
        if not is_executable(args.oracle):
            parser.error(f"{args.oracle} is not an executable file")
        if not args.cover.is_file():
            parser.error(f"{args.cover} is not a file")
        if not all((args.data / name).is_file() for name in ("genes.txt", "tumour.txt", "normal.txt")):
            parser.error(f"{args.data} is not a dataset directory (genes.txt, tumour.txt, normal.txt)")
    args.run(args)


if __name__ == "__main__":
    main()
