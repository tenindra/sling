# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Run timed experiments defined in config.py.

Each run executes as a fresh single-core process (`taskset`) after dropping its
executable from the OS page cache (`posix_fadvise`), so that repeats neither share
one placement in physical memory nor start with their code in the CPU caches. Runs
hold an exclusive lock (config.LOCK_FILE; --no-wait fails instead of waiting).
Preflight warns on CPU state mismatches (config.EXPECTED_CPU), non-Release or
stale builds, checksum mismatches, and page-cache eviction or residency failures.

Timed windows (dataset loading is never timed; each method loads only its own
native layout — gene bitsets, or sample gene lists for fpgrowth and lcm):
  sling                prefix_s + search_s (setup_s separate; index reused)
  lcm, fpgrowth, eclat query_s (rebuild per query; at w=0, FP counted post-timing)
  setcover             query_s (index build, maintenance/rebuilds, all queries)
  grmip                query_s (pool, model build, solve to last improving solution)

Configurations repeat config.REPEATS times (once for config.SINGLE_RUN_METHODS)
interleaved across each cohort; best run counts. Runs exceeding config.TIMEOUT s
are killed and recorded as timeouts. `cover` and `pool` default to the SIMD
build (build/bin); all other experiments default to build-portable/bin;
`simd-cover` checks and interleaves both.

Notes by subcommand:
  exclude     maps exclude=<name> to --exclude-genes or the gene-removed --data copy
  cover, simd-cover
              keep answers and replay every setcover cover round by round via
              verify.py cover against sling from the same arm; grmip returns the
              best selection found before its time limit
  ab          interleaves baseline, a distinct-file copy of baseline (noise floor),
              and candidate (default build-portable/bin). To test the SIMD build,
              pass --candidate build/bin and the snapshot's build/bin as --baseline.
              The noise floor is max(copy/baseline, baseline/copy) across configs;
              a change inside it is no evidence of a difference, whatever the
              counters did, and one outside it may still be noise (an unchanged
              candidate lands outside in about half of sittings)

Outputs go to scratch/<experiment>-<timestamp>-<pid> or --out, which must be new
or empty, and are validated and summarized via results.py. An interrupted
experiment starts over. Verify executables with verify.py / verify_grmip.py
before timing.

Usage:
    .venv/bin/python scripts/runner.py vary k --out results/vary-k
    .venv/bin/python scripts/runner.py cover --out results/cover
    .venv/bin/python scripts/runner.py snapshot scratch/baseline
    .venv/bin/python scripts/runner.py ab --baseline scratch/baseline/build-portable/bin
"""

import argparse
import atexit
import csv
import ctypes
import datetime
import fcntl
import hashlib
import json
import math
import mmap
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import config
import results
import verify

ROOT = config.ROOT
CHECKSUM_FILES = [ROOT / "scripts" / "checksums" / name
                  for name in ("cohorts.sha256", "splits.sha256", "exclusions.sha256")]
# Snapshot and build-fingerprint source set.
SOURCES = ("CMakeLists.txt", "CMakePresets.json", "src", "tests")
# Hold library thread pools to one thread in every timed process.
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
MEASUREMENT_FIELDS = ["status", "exit_status", "error", "timed_s", "query_s", "load_s", "index_s",
                      "results", "answer_sha256", "stats"]


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


# --- Machine and builds ------------------------------------------------------

def cpu_state(core):
    model = None
    for line in (read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    boost = read("/sys/devices/system/cpu/cpufreq/boost")
    if boost is None:
        no_turbo = read("/sys/devices/system/cpu/intel_pstate/no_turbo")
        boost = None if no_turbo is None else str(1 - int(no_turbo))
    return {
        "host": platform.node(), "kernel": platform.release(), "model": model or platform.processor() or None,
        "governor": read(f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_governor"),
        "boost": boost,
    }


def git(source, *args):
    try:
        return subprocess.run(["git", "-C", str(source), *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def source_state(source):
    """Hash SOURCES identically for checkouts and snapshots; add git commit/dirty if in a repo."""
    digest = hashlib.sha256()
    for name in SOURCES:
        path = source / name
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for file in files:
            digest.update(str(file.relative_to(source)).encode() + b"\0")
            digest.update(file.read_bytes() if file.exists() else b"(missing)")
            digest.update(b"\0")
    commit, dirty = "", ""
    top = git(source, "rev-parse", "--show-toplevel")
    if top is not None and Path(top.decode().strip()).resolve() == source.resolve():
        commit = (git(source, "rev-parse", "--verify", "--quiet", "HEAD") or b"").decode().strip()
        changes = git(source, "status", "--porcelain", "--untracked-files=all", "--", *SOURCES)
        dirty = "" if changes is None else "1" if changes.strip() or not commit else "0"
    return {"commit": commit, "dirty": dirty, "digest": digest.hexdigest()}


def compile_flags(build_dir):
    """Read per-target compiler flags and definitions from CMake Make/Ninja files."""
    flags = {}
    for path in sorted(build_dir.glob("CMakeFiles/*.dir/flags.make")):
        defines = cxx_flags = ""
        for line in path.read_text().splitlines():
            if line.startswith("CXX_DEFINES = "):
                defines = line.split(" = ", 1)[1].strip()
            elif line.startswith("CXX_FLAGS = "):
                cxx_flags = line.split(" = ", 1)[1].strip()
        if defines or cxx_flags:
            flags[path.parent.name.removesuffix(".dir")] = f"{defines} {cxx_flags}".strip()
    ninja = build_dir / "build.ninja"
    if not flags and ninja.exists():
        flags["all"] = sorted({line.split(" = ", 1)[1].strip() for line in ninja.read_text().splitlines()
                               if line.strip().startswith(("DEFINES = ", "FLAGS = "))})
    return flags


def build_info(bin_dir):
    """Collect CMake build settings, compiler version, source state, and combined fingerprint."""
    build_dir = bin_dir.parent
    cache = {}
    for line in (read(build_dir / "CMakeCache.txt") or "").splitlines():
        name, separator, value = line.partition("=")
        if separator and ":" in name and not line.startswith(("//", "#")):
            cache[name.split(":", 1)[0]] = value
    warnings = []
    if not cache:
        warnings.append(f"{build_dir} has no CMakeCache.txt, so how it was built is unknown")
    elif not cache.get("CMAKE_BUILD_TYPE"):
        warnings.append(f"{build_dir}/CMakeCache.txt records no build type, so it may not be a Release build")
    elif cache["CMAKE_BUILD_TYPE"] != "Release":
        warnings.append(f"{build_dir} is a {cache['CMAKE_BUILD_TYPE']} build, not Release")
    source = Path(cache["CMAKE_HOME_DIRECTORY"]) if "CMAKE_HOME_DIRECTORY" in cache else None
    if source and not source.is_dir():
        warnings.append(f"the sources of {build_dir} ({source}) are gone, so its fingerprint covers only "
                        f"how it was built")
    compiler = cache.get("CMAKE_CXX_COMPILER", "")
    version = ""
    if compiler:
        try:
            version = subprocess.run([compiler, "--version"], capture_output=True, text=True).stdout.split("\n")[0]
        except OSError:
            pass
    state = source_state(source) if source and source.is_dir() else {"commit": "", "dirty": "", "digest": ""}
    settings = {"build_type": cache.get("CMAKE_BUILD_TYPE", ""), "compiler": compiler,
                "compiler_version": version, "flags": compile_flags(build_dir)}
    fingerprint = hashlib.sha256(json.dumps({**settings, "source": state["digest"]}, sort_keys=True).encode())
    return {"bin_dir": str(bin_dir), "source": str(source or ""), **settings, **state,
            "fingerprint": fingerprint.hexdigest(), "warnings": warnings}


def depfile_inputs(depfile):
    """Parse Make-syntax depfile prerequisites (unescaping `\\ ` and `$$`), resolving
    relative paths against the parent of CMakeFiles."""
    rule = depfile.read_text().replace("\\\n", " ").split("\n", 1)[0]
    _, _, prerequisites = rule.partition(": ")
    base = depfile.parent
    while base.name != "CMakeFiles" and base != base.parent:
        base = base.parent
    paths = []
    for token in re.split(r"(?<!\\)\s+", prerequisites.strip()):
        if token:
            path = Path(token.replace("\\ ", " ").replace("$$", "$"))
            paths.append(path if path.is_absolute() else base.parent / path)
    return paths


def build_inputs(binary, build_dir):
    """Collect target and linked-library depfiles (incl. system headers), archives, and
    flags.make/link.txt (which CMake rewrites only on effective changes), or None if absent."""
    target = build_dir / "CMakeFiles" / f"{binary.name}.dir"
    if not (target / "link.txt").exists():
        return None
    archives = [Path(archive) for archive in re.findall(r"\S+\.a(?=\s|$)", (target / "link.txt").read_text())]
    targets = [target] + [build_dir / "CMakeFiles" / f"{archive.name[3:-2]}.dir"
                          for archive in archives if archive.name.startswith("lib")]
    files = [archive if archive.is_absolute() else build_dir / archive for archive in archives]
    for directory in targets:
        if not directory.exists() and directory != target:
            continue  # a library built elsewhere: only the archive counts
        depfiles = sorted(directory.rglob("*.o.d"))
        if not depfiles:
            return None
        files += [path for path in (directory / "flags.make", directory / "link.txt") if path.exists()]
        for depfile in depfiles:
            files += depfile_inputs(depfile)
    return files


def stale(binary, source, build_dir):
    """Return True if any recorded build input is missing or newer than binary
    (falling back to src/ and CMake build files when depfiles are unavailable)."""
    files = build_inputs(binary, build_dir)
    if files is None:
        files = [path for path in (Path(source) / "src").rglob("*") if path.is_file()] if source else []
        files += [*build_dir.glob("CMakeFiles/*.dir/flags.make"), *build_dir.glob("CMakeFiles/*.dir/link.txt"),
                  build_dir / "build.ninja"]
    elif not all(path.exists() for path in files):
        return True
    newest = max((path.stat().st_mtime for path in files if path.exists()), default=0)
    return newest > binary.stat().st_mtime


def cohort_info(cohort):
    directory = config.DATA_DIR / cohort
    files = [directory / f"{name}.txt" for name in ("genes", "tumour", "normal")]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        sys.exit(f"error: {', '.join(missing)} not found; prepare the data first (README.md)")
    n_tumour, n_normal = config.sample_counts(directory)
    digests = {path: verify.sha256(path) for path in files}
    return {"directory": directory, "n_tumour": n_tumour, "n_normal": n_normal, "files": digests,
            "sha256": hashlib.sha256("".join(digests.values()).encode()).hexdigest()}


def exclusion_inputs(cohort, method, name):
    """Return extra inputs for an exclusion run (list for EXCLUDE_METHOD, reduced copy otherwise)."""
    if method == config.EXCLUDE_METHOD:
        return [config.exclusion_list(cohort, name)]
    return [config.exclusion_copy(cohort, name) / f"{kind}.txt" for kind in ("genes", "tumour", "normal")]


def preflight(state, builds, binaries, cohorts, compares_variants=False, inputs=None):
    """Return warnings for CPU state, builds, staleness, and checksums.
    Set compares_variants=True when arms intentionally differ in NO_SIMD_FLAG."""
    warnings = []
    for field, expected in config.EXPECTED_CPU.items():
        if state[field] is None:
            warnings.append(f"cannot read the CPU's {field}; expected {expected}")
        elif state[field] != expected:
            warnings.append(f"CPU {field} is {state[field]}, expected {expected}")
    if not shutil.which("taskset"):
        warnings.append("taskset was not found, so runs are not pinned to a core")
    for build in builds.values():
        warnings += build["warnings"]
    # Mixing portable and SIMD arms confounds the comparison.
    variants = {arm: config.build_is_portable(build) for arm, build in builds.items() if build["flags"]}
    if len(set(variants.values())) > 1 and not compares_variants:
        portable = ", ".join(sorted(arm for arm, is_portable in variants.items() if is_portable))
        native = ", ".join(sorted(arm for arm, is_portable in variants.items() if not is_portable))
        warnings.append(f"the arms were built differently: {portable} with {config.NO_SIMD_FLAG} (portable), "
                        f"{native} without it (hand-written SIMD), so comparing them also compares that code")
    for (arm, _), binary in binaries.items():
        if stale(binary, builds[arm]["source"], Path(builds[arm]["bin_dir"]).parent):
            warnings.append(f"{binary} is older than its sources, or one of them is gone; rebuild it")
    recorded = {}
    for path in CHECKSUM_FILES:
        if path.exists():
            recorded.update(verify.read_sums(path))
    files = {path: digest for info in cohorts.values() for path, digest in info["files"].items()}
    for path, digest in {**files, **(inputs or {})}.items():
        name = verify.relative(path)
        if name not in recorded:
            warnings.append(f"{name} has no recorded checksum")
        elif recorded[name] != digest:
            warnings.append(f"{name} differs from its recorded checksum")
    return list(dict.fromkeys(warnings))


# --- Lock --------------------------------------------------------------------

def open_lock_file(path):
    """Open lock file without O_CREAT, or create mode 0666 (avoids Linux sticky-/tmp
    fs.protected_regular rejection on O_CREAT for existing files owned by another user)."""
    while True:
        try:
            return os.fdopen(os.open(path, os.O_RDWR), "r+")
        except FileNotFoundError:
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError:
                continue
            try:
                os.fchmod(fd, 0o666)  # allow other users to acquire lock
            except OSError:
                pass
            return os.fdopen(fd, "r+")


def acquire_lock(wait):
    """Acquire config.LOCK_FILE (blocking if wait) and return the open lock file."""
    lock = open_lock_file(config.LOCK_FILE)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        holder = lock.read().strip() or "another process"
        if not wait:
            sys.exit(f"error: the benchmark lock {config.LOCK_FILE} is held by {holder}")
        print(f"waiting for the benchmark lock {config.LOCK_FILE}, held by {holder}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid {os.getpid()} on {platform.node()} since {now()}: {' '.join(sys.argv)}\n")
    lock.flush()
    atexit.register(release_lock, lock)  # release on error or interrupt
    return lock


def release_lock(lock):
    if not lock.closed:
        lock.seek(0)
        lock.truncate()
        lock.close()


# --- Page-cache eviction -----------------------------------------------------

_MAP_FAILED = ctypes.c_void_p(-1).value
_MINCORE_UNSET = object()
_MINCORE_CACHE = _MINCORE_UNSET


def _load_mincore():
    """Return (mmap_fn, munmap_fn, mincore_fn, page_size) from libc, or None."""
    global _MINCORE_CACHE
    if _MINCORE_CACHE is not _MINCORE_UNSET:
        return _MINCORE_CACHE
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mmap_fn = getattr(libc, "mmap64", None)
        offset_type = ctypes.c_int64 if mmap_fn is not None else ctypes.c_long
        if mmap_fn is None:
            mmap_fn = libc.mmap
        munmap_fn = libc.munmap
        mincore_fn = libc.mincore
        page_size = os.sysconf("SC_PAGESIZE")
    except (AttributeError, OSError, ValueError):
        _MINCORE_CACHE = None
        return None
    if page_size <= 0:
        _MINCORE_CACHE = None
        return None
    mmap_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, offset_type]
    mmap_fn.restype = ctypes.c_void_p
    munmap_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    munmap_fn.restype = ctypes.c_int
    mincore_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    mincore_fn.restype = ctypes.c_int
    _MINCORE_CACHE = (mmap_fn, munmap_fn, mincore_fn, page_size)
    return _MINCORE_CACHE


def has_fadvise_dontneed():
    return hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")


def sync_executables(paths):
    """fsync each executable once so POSIX_FADV_DONTNEED can evict dirty pages; return warnings."""
    warnings = []
    for path in sorted(set(paths)):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            warnings.append(f"{path}: could not fsync before page-cache eviction ({exc.strerror or exc})")
    return warnings


def resident_pages(fd, size):
    """Return (resident, total) page counts via mincore without faulting pages in, or None."""
    if size == 0:
        return 0, 0
    api = _load_mincore()
    if api is None:
        return None
    mmap_fn, munmap_fn, mincore_fn, page_size = api
    # MAP_SHARED read-only without touching bytes avoids loading pages into cache.
    ctypes.set_errno(0)
    addr = mmap_fn(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if addr is None or addr == _MAP_FAILED:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    try:
        total = (size + page_size - 1) // page_size
        vec = (ctypes.c_ubyte * total)()
        ctypes.set_errno(0)
        if mincore_fn(addr, size, vec) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return sum(byte & 1 for byte in vec), total
    finally:
        munmap_fn(addr, size)


def drop_page_cache(path):
    """Evict path from the OS page cache and return (resident, total) via mincore, or None."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        # length=0 covers through end-of-file, including any partial trailing page.
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return resident_pages(fd, size)
    finally:
        os.close(fd)


# --- Runs --------------------------------------------------------------------

class Terminated(BaseException):
    """Raised on SIGTERM to clean up child process groups and the lock before exit."""


def handle_sigterm(_signum, _frame):
    raise Terminated


def measure(command, method, keep=None):
    """Run one timed command and return measurement fields; save stdout atomically to `keep` if absent."""
    row = dict.fromkeys(MEASUREMENT_FIELDS, "")
    # Own process group so timeout/interrupt kills child processes too.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          env={**os.environ, **SINGLE_THREAD}, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=config.TIMEOUT)
        except BaseException as stop:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            if isinstance(stop, subprocess.TimeoutExpired):
                return {**row, "status": "timeout"}
            raise
    row["exit_status"] = process.returncode
    if process.returncode != 0 or stderr:
        message = stderr.strip().splitlines()[-1:] or ["(no message)"]
        return {**row, "status": "error", "error": message[0]}
    lines = stdout.splitlines()
    fields = dict(item.partition("=")[::2] for item in lines[0].split()) if lines else {}
    try:
        if not (fields["results"].isascii() and fields["results"].isdigit()):
            raise ValueError
        count = int(fields["results"])
        parts = [float(fields[name]) for name in config.timed_window(method)]
        if any(not math.isfinite(part) or part < 0 for part in parts):
            raise ValueError
        for field in ("query_s", "load_s", "setup_s"):
            if field in fields and not results.is_nonneg_float(fields[field]):
                raise ValueError
        timed = sum(parts)
        raw_scores = [float(line.split()[0]) for line in lines[1:]]
        if not all(math.isfinite(value) for value in raw_scores):
            raise ValueError
        scores = sorted(raw_scores)
    except (KeyError, ValueError, IndexError):
        return {**row, "status": "error",
                "error": f"output lacks results= or a timed field {config.timed_window(method)}, or is malformed"}
    if count != len(scores):
        return {**row, "status": "error", "error": f"results={count} but {len(scores)} result lines"}
    if keep is not None and not keep.exists():
        # Write via temp file and atomic rename to avoid partial answers on interrupt.
        keep.parent.mkdir(parents=True, exist_ok=True)
        partial = keep.with_name(keep.name + ".partial")
        partial.write_text(stdout)
        partial.replace(keep)
    return {**row, "status": "ok", "timed_s": f"{timed:.9f}", "query_s": fields.get("query_s", ""),
            "load_s": fields.get("load_s", ""), "index_s": fields.get("setup_s", ""), "results": count,
            "answer_sha256": results.score_digest(scores),
            "stats": " ".join(f"{key}={value}" for key, value in fields.items()
                              if key not in ("load_s", "query_s", "results"))}


def take_lock(args):
    waiting = time.monotonic()
    lock = acquire_lock(not args.no_wait)
    return lock, round(time.monotonic() - waiting, 1)


def execute(args, experiment, arms, configurations, full, copies=None, answers=False, variants=None):
    """Run configurations across arms and repeats, writing rows to args.out, then check and summarize.
    `copies` maps copied arms to their source bin_dir; `answers` saves the first ok stdout per config;
    `variants` ({arm: portable}) enforces each arm's NO_SIMD_FLAG setting pre-run."""
    out = args.out
    methods = sorted({c["method"] for c in configurations})
    plan = {"experiment": experiment, "full": full,
            "arms": {arm: str(Path(bin_dir).resolve()) for arm, bin_dir in arms.items()},
            "copies": {arm: str(Path(source).resolve()) for arm, source in (copies or {}).items()},
            "repeats": {method: args.repeats or config.repeats(method) for method in methods},
            "configurations": configurations}
    if answers:
        plan["answers"] = True
    # Build dir for each arm (source dir for copied arms).
    origins = {arm: Path(plan["copies"].get(arm, plan["arms"][arm])) for arm in arms}
    # Executed binary vs its build-dir origin.
    binaries = {(arm, method): Path(plan["arms"][arm]) / method for arm in arms for method in methods}
    sources = {(arm, method): origins[arm] / method for arm, method in binaries}
    missing = sorted({str(path) for path in sources.values() if not verify.is_executable(path)})
    if missing:
        sys.exit(f"error: not an executable file: {', '.join(missing)}")
    if Path("/sys/devices/system/cpu").exists() and not Path(f"/sys/devices/system/cpu/cpu{config.PIN_CORE}").exists():
        sys.exit(f"error: this machine has no core {config.PIN_CORE}; change config.PIN_CORE")

    lock, lock_wait_s = take_lock(args)
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    started = now()
    state = cpu_state(config.PIN_CORE)
    builds = {arm: build_info(origin) for arm, origin in origins.items()}
    for arm, portable in (variants or {}).items():
        if not builds[arm]["flags"]:
            sys.exit(f"error: {origins[arm]} records no compiler flags, so whether it is portable is unknown")
        if config.build_is_portable(builds[arm]) != portable:
            sys.exit(f"error: arm {arm} ({origins[arm]}) must be built "
                     f"{'with' if portable else 'without'} {config.NO_SIMD_FLAG}")
    cohorts = {cohort: cohort_info(cohort) for cohort in dict.fromkeys(c["cohort"] for c in configurations)}
    for c in configurations:
        c["fp_weight"] = c["weight"]
    paths = list(dict.fromkeys(path for c in configurations if config.exclusion(c["params"])
                               for path in exclusion_inputs(c["cohort"], c["method"], config.exclusion(c["params"]))))
    absent = [str(path) for path in paths if not path.is_file()]
    if absent:
        sys.exit(f"error: {absent[0]}{f' and {len(absent) - 1} more' if len(absent) > 1 else ''} not found; "
                 f"prepare the data first (README.md)")
    inputs = {path: verify.sha256(path) for path in paths}

    out.mkdir(parents=True, exist_ok=True)
    # "x": fail if another invocation filled the directory while this one waited for the lock.
    with open(out / "plan.json", "x") as f:
        f.write(json.dumps(plan, indent=1) + "\n")
    for arm in plan["copies"]:
        shutil.copytree(origins[arm], plan["arms"][arm])
    digests = {key: verify.sha256(path) for key, path in binaries.items()}

    can_evict = has_fadvise_dontneed()
    warnings = preflight(state, builds, binaries, cohorts, compares_variants=bool(variants), inputs=inputs)
    if can_evict:
        warnings += sync_executables(binaries.values())
        if _load_mincore() is None:
            warnings.append("libc mincore is unavailable; cannot verify whether evicted executable pages stay resident")
    else:
        warnings.append("posix_fadvise(POSIX_FADV_DONTNEED) is unavailable; executables keep their page-cache placement")
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)

    # Write invocation record pre-run so interrupted runs still have metadata; update at end.
    record = {"run_id": run_id, "command": sys.argv, "started": started, "finished": None,
              "lock_wait_s": lock_wait_s, "python": platform.python_version(), "cpu_start": state,
              "cpu_end": None, "builds": builds,
              "inputs": {verify.relative(path): digest for path, digest in inputs.items()}, "warnings": warnings,
              "changed_executables": None}
    (out / "runs").mkdir(exist_ok=True)
    record_path = out / "runs" / f"{run_id}.json"
    record_path.write_text(json.dumps(record, indent=1) + "\n")

    taskset = ["taskset", "-c", str(config.PIN_CORE)] if shutil.which("taskset") else []
    evict_errors = {}
    evict_resident = {}
    with open(out / "rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results.FIELDS)
        writer.writeheader()
        # Cohorts outermost, methods innermost to share machine state; rotate arm order per repeat.
        for cohort, info in cohorts.items():
            for repeat in range(max(plan["repeats"].values())):
                for c in (c for c in configurations if c["cohort"] == cohort):
                    if repeat >= plan["repeats"][c["method"]]:
                        continue
                    shift = repeat % len(arms)
                    for arm in list(arms)[shift:] + list(arms)[:shift]:
                        binary = binaries[(arm, c["method"])]
                        if can_evict:
                            try:
                                residency = drop_page_cache(binary)
                            except OSError as exc:
                                detail = exc.strerror or str(exc)
                                prev = evict_errors.get(binary)
                                if prev is None:
                                    print(f"WARNING: {binary}: could not drop page cache ({detail})", flush=True)
                                    evict_errors[binary] = [1, detail]
                                else:
                                    prev[0] += 1
                            else:
                                if residency is not None and residency[0] > 0:
                                    resident, total = residency
                                    prev = evict_resident.get(binary)
                                    if prev is None:
                                        print(f"WARNING: {binary}: {resident}/{total} page-cache pages stayed resident "
                                              f"after eviction (e.g. tmpfs, dirty, or mapped elsewhere)", flush=True)
                                        evict_resident[binary] = [1, resident, total]
                                    else:
                                        prev[0] += 1
                                        if resident > prev[1]:
                                            prev[1], prev[2] = resident, total
                        data, listed = info["directory"], []
                        name = config.exclusion(c["params"])
                        if name and c["method"] == config.EXCLUDE_METHOD:
                            listed = ["--exclude-genes", str(config.exclusion_list(cohort, name))]
                        elif name:
                            data = config.exclusion_copy(cohort, name)
                        command = [*taskset, str(binary), "--data", str(data),
                                   "--k", str(c["k"]), "--hits", c["hits"], "--fp-weight", c["fp_weight"], *listed]
                        for param in c["params"]:
                            if not config.exclusion([param]):
                                command += ["--param", param]
                        build = builds[arm]
                        keep = results.answer_path(out, arm, c) if answers else None
                        row = {"run_id": run_id, "experiment": experiment, "arm": arm, "cohort": cohort,
                               "cohort_sha256": info["sha256"], "method": c["method"],
                               "params": " ".join(c["params"]), "hits": c["hits"], "k": c["k"],
                               "weight": c["weight"], "fp_weight": c["fp_weight"], "repeat": repeat,
                               "binary": str(binary), "binary_sha256": digests[(arm, c["method"])],
                               "build_fingerprint": build["fingerprint"], "git_commit": build["commit"],
                               "git_dirty": build["dirty"], "host": state["host"], "cpu_model": state["model"],
                               "governor": state["governor"], "boost": state["boost"],
                               "core": config.PIN_CORE if taskset else "",
                               **measure(command, c["method"], keep)}
                        writer.writerow(row)
                        f.flush()
                        timing = f" {float(row['timed_s']) * 1e3:.3f} ms" if row["timed_s"] else ""
                        print(f"{cohort} {c['method']} hits={c['hits']} k={c['k']} w={c['weight']}"
                              f"{'' if arm == 'build' else ' [' + arm + ']'} repeat {repeat}: "
                              f"{row['status']}{timing}{' ' + row['error'] if row['error'] else ''}", flush=True)

    changed = sorted({str(path) for key, path in binaries.items() if verify.sha256(path) != digests[key]})
    evict_warnings = [
        f"{path}: could not drop page cache on {count} run(s) ({detail})"
        for path, (count, detail) in sorted(evict_errors.items())
    ] + [
        f"{path}: page-cache pages stayed resident after eviction on {count} run(s) "
        f"(up to {resident}/{total}; e.g. tmpfs, dirty, or mapped elsewhere)"
        for path, (count, resident, total) in sorted(evict_resident.items())
    ]
    end_state = cpu_state(config.PIN_CORE)
    drift = [f"CPU {field} changed from {state[field]} to {end_state[field]} during the run"
             for field in ("model", "governor", "boost") if end_state[field] != state[field]]
    record.update(finished=now(), cpu_end=end_state, warnings=warnings + evict_warnings + drift,
                  changed_executables=changed)
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    release_lock(lock)
    for warning in drift:
        print(f"WARNING: {warning}")
    if changed:
        sys.exit(f"error: executables changed during the run: {', '.join(changed)}")
    _, rows = results.check(out)
    points = results.reduce(rows)
    results.write_summary(out, points)
    if experiment == "ab":
        results.print_ab(points)
    else:
        results.print_points(points)
    print(f"{len(rows)} runs, {len(points)} points in {out}")


# --- Experiments -------------------------------------------------------------

HITS = re.compile(r"[1-9][0-9]*(-[1-9][0-9]*)?")


def parse_affected(entries):
    """{cohort: [hit ranges]} from COHORT:HITS entries."""
    affected = {}
    for entry in entries:
        cohort, _, hits = entry.partition(":")
        low, _, high = hits.partition("-")
        if (cohort not in config.HIT_RANGES or not HITS.fullmatch(hits)
                or int(low) > int(high or low)):
            sys.exit(f"error: --affected takes COHORT:HITS with a cohort in {sorted(config.HIT_RANGES)}, "
                     f"got {entry!r}")
        affected.setdefault(cohort, []).append(hits)
    return affected


def configuration(cohort, method, params, hits, k, weight):
    return {"cohort": cohort, "method": method, "params": list(params), "hits": hits, "k": k, "weight": weight}


def smoke_configurations(cohorts, methods, params, affected):
    configurations = []
    for cohort in cohorts:
        ks = {hits: [1] for hits in config.HIT_RANGES[cohort]}
        for hits in affected.get(cohort, config.HIT_RANGES[cohort] if not affected else []):
            ks[hits] = sorted({*ks.get(hits, []), 1, *config.SMOKE_KS})
        configurations += [configuration(cohort, method, params, hits, k, config.DEFAULT_FP_WEIGHT)
                           for hits, values in ks.items() for k in values for method in methods]
    return configurations


def smoke(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    configurations = smoke_configurations(cohorts, args.methods, args.param, parse_affected(args.affected))
    execute(args, "smoke", {"build": args.bin}, configurations,
            full=cohorts == list(config.HIT_RANGES) and not args.affected)


def vary(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    if args.experiment == "k":
        configurations = [
            configuration(cohort, method, args.param, hits, k, weight)
            for cohort in cohorts
            for weight in config.DEFAULT_FP_WEIGHTS
            for hits in config.HIT_RANGES[cohort]
            for k in config.K_VALUES
            for method in args.methods
        ]
    else:
        configurations = [
            configuration(cohort, method, args.param, hits, k, weight)
            for cohort in cohorts
            for k in config.DEFAULT_KS
            for hits in config.HIT_RANGES[cohort]
            for weight in config.W_VALUES
            for method in args.methods
        ]
    execute(args, f"vary-{args.experiment}", {"build": args.bin}, configurations,
            full=cohorts == list(config.HIT_RANGES))


def w0(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    configurations = [configuration(cohort, method, args.param, hits, k, "0")
                      for cohort in cohorts for hits in config.HIT_RANGES[cohort]
                      for k in config.K_VALUES for method in args.methods]
    execute(args, "w0", {"build": args.bin}, configurations, full=cohorts == list(config.HIT_RANGES))


def ablation(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    configurations = [configuration(cohort, config.ABLATION_METHOD, settings, hits, k, config.DEFAULT_FP_WEIGHT)
                      for cohort in cohorts for hits in config.HIT_RANGES[cohort]
                      for k in config.K_VALUES for settings in config.ABLATION_TIERS.values()]
    execute(args, "ablation", {"build": args.bin}, configurations, full=cohorts == list(config.HIT_RANGES))


def exclude(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    # Pair methods per list and lists per query to share machine state.
    lists = [[], *([config.exclusion_setting(name)] for name in config.exclusion_names())]
    configurations = [configuration(cohort, method, settings, hits, k, config.DEFAULT_FP_WEIGHT)
                      for cohort in cohorts for hits in config.HIT_RANGES[cohort] for k in config.EXCLUDE_KS
                      for settings in lists for method in (config.EXCLUDE_METHOD, config.EXCLUDE_REFERENCE)]
    execute(args, "exclude", {"build": args.bin}, configurations, full=cohorts == list(config.HIT_RANGES))


def scale(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    # Run each scale factor as its own cohort, smallest first.
    configurations = [configuration(config.scaled_cohort(cohort, factor), config.SCALE_METHOD, [], hits, k,
                                    config.DEFAULT_FP_WEIGHT)
                      for cohort in cohorts for factor in sorted(config.SCALE_FACTORS)
                      for hits in config.HIT_RANGES[cohort] for k in config.SCALE_KS]
    execute(args, "scale", {"build": args.bin}, configurations, full=cohorts == list(config.HIT_RANGES))


REPLAY_FIELDS = ["answer", "answer_sha256", "data", "oracle", "oracle_sha256", "status", "verdict"]


def cover_cohorts(cohort):
    """Return training-split cohort paths under data/, canonical split first."""
    names = []
    for seed in config.SPLIT_SEEDS:
        train, _ = config.split_directories(cohort, seed)
        if not all((train / f"{kind}.txt").is_file() for kind in ("genes", "tumour", "normal")):
            sys.exit(f"error: {train} is not a prepared split; prepare the data first (README.md)")
        names.append(str(train.relative_to(config.DATA_DIR)))
    return names


def replay_covers(args, configurations, arms):
    """Replay every kept setcover answer against its arm's sling via verify.py cover,
    recording verdicts in replays.csv."""
    out = args.out
    oracles = {}
    for arm, bin_dir in arms.items():
        oracle = (Path(bin_dir) / "sling").resolve()
        if not verify.is_executable(oracle):
            sys.exit(f"error: not an executable file: {oracle} (the exact top-1 that every cover is replayed "
                     f"against)")
        oracles[arm] = (oracle, verify.sha256(oracle))
    path = out / "replays.csv"
    covers = []
    for arm, (oracle, oracle_sha256) in oracles.items():
        for c in configurations:
            if c["method"] != "setcover":
                continue
            answer = results.answer_path(out, arm, c)
            name = str(answer.relative_to(out))
            if not answer.exists():
                sys.exit(f"error: {name} is missing, so its cover cannot be replayed")
            covers.append((c, answer, name, oracle, oracle_sha256))
    if not covers:
        return
    print(f"replaying {len(covers)} covers against "
          f"{', '.join(verify.relative(oracle) for oracle, _ in oracles.values())}", flush=True)
    # Hold the lock during untimed replays so they do not perturb other timed runs.
    lock = acquire_lock(not args.no_wait)
    failed = []
    try:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=REPLAY_FIELDS)
            writer.writeheader()
            for c, answer, name, oracle, oracle_sha256 in covers:
                process = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify.py"), "cover", str(answer),
                                          "--data", str(config.DATA_DIR / c["cohort"]), "--hits", c["hits"],
                                          "--fp-weight", c["fp_weight"], "--oracle", str(oracle)],
                                         capture_output=True, text=True)
                # verify.py cover ends with "<file>: data=... problems=N".
                summary = [line for line in process.stdout.splitlines() if "problems=" in line]
                verdict = (summary[-1].split(": ", 1)[-1] if summary
                           else (process.stderr.strip().splitlines() or ["(no output)"])[-1])
                status = "passed" if process.returncode == 0 else "failed"
                writer.writerow({"answer": name, "answer_sha256": verify.sha256(answer),
                                 "data": verify.relative(config.DATA_DIR / c["cohort"]),
                                 "oracle": verify.relative(oracle), "oracle_sha256": oracle_sha256,
                                 "status": status, "verdict": verdict})
                f.flush()
                if status == "failed":
                    failed.append(f"{name}: {verdict}")
    finally:
        release_lock(lock)
    if failed:
        for line in failed:
            print(f"error: replay failed: {line}", file=sys.stderr)
        sys.exit(f"error: {len(failed)} of {len(covers)} covers failed their replay (details in {path})")
    print(f"all {len(covers)} covers replayed optimal in every round ({path})")


def cover(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    configurations = []
    for cohort in cohorts:
        for name in cover_cohorts(cohort):
            n_tumour, _ = config.sample_counts(config.DATA_DIR / name)
            for hits in config.HIT_RANGES[cohort]:
                for method in args.methods:
                    for settings in config.COVER_METHODS[method]:
                        if method == "setcover":
                            # Each round covers >= 1 tumour, so n_tumour rounds always reach completion.
                            params, k, weight = [f"max_rounds={n_tumour}", *settings], 1, config.DEFAULT_FP_WEIGHT
                        else:
                            params, k = list(settings), config.GRMIP_COVER_K[" ".join(settings)]
                            weight = config.GRMIP_FP_WEIGHT
                        configurations.append(configuration(name, method, params, hits, k, weight))
    execute(args, "cover", {"build": args.bin}, configurations, full=cohorts == list(config.HIT_RANGES),
            answers=True)
    replay_covers(args, configurations, {"build": args.bin})


def pool(args):
    cohorts = args.cohorts or list(config.GRMIP_SWEEP_HITS)
    configurations = [configuration(cover_cohorts(cohort)[0], "grmip", settings.split(), hits, size,
                                    config.GRMIP_FP_WEIGHT)
                      for cohort in cohorts for hits in config.GRMIP_SWEEP_HITS[cohort]
                      for settings, sizes in config.GRMIP_POOL_SWEEP.items() for size in sizes]
    execute(args, "pool", {"build": args.bin}, configurations, full=cohorts == list(config.GRMIP_SWEEP_HITS),
            answers=True)


def simd_cover(args):
    cohorts = args.cohorts or list(config.HIT_RANGES)
    configurations = []
    for cohort in cohorts:
        for name in cover_cohorts(cohort):
            n_tumour, _ = config.sample_counts(config.DATA_DIR / name)
            configurations += [configuration(name, "setcover", [f"max_rounds={n_tumour}"], hits, 1,
                                             config.DEFAULT_FP_WEIGHT) for hits in config.HIT_RANGES[cohort]]
    arms = dict(config.SIMD_COVER_ARMS)
    execute(args, "simd-cover", arms, configurations, full=cohorts == list(config.HIT_RANGES), answers=True,
            variants={arm: Path(bin_dir) == config.PORTABLE_BIN_DIR for arm, bin_dir in arms.items()})
    replay_covers(args, configurations, arms)


def ab(args):
    candidate = args.candidate
    if candidate is None:
        candidate = config.PORTABLE_BIN_DIR
        base_info = build_info(args.baseline)
        if base_info["flags"] and not config.build_is_portable(base_info):
            sys.exit(f"error: --baseline ({args.baseline}) was built without {config.NO_SIMD_FLAG}, "
                     f"while the default --candidate is {config.PORTABLE_BIN_DIR}; "
                     f"pass --candidate {config.BIN_DIR} to compare SIMD builds")
    cohorts = args.cohorts or list(config.HIT_RANGES)
    configurations = smoke_configurations(cohorts, args.methods, args.param, parse_affected(args.affected))
    # Compare baseline against a distinct-file copy (not the same inode) to match
    # candidate's distinct-file placement when measuring the noise floor.
    arms = {"baseline": args.baseline, "baseline-again": args.out / "baseline-copy", "candidate": candidate}
    execute(args, "ab", arms, configurations, full=cohorts == list(config.HIT_RANGES) and not args.affected,
            copies={"baseline-again": args.baseline})


def snapshot(args):
    """Copy current SOURCES (committed or not) and build both release and portable presets."""
    destination = args.directory
    if destination.exists():
        sys.exit(f"error: {destination} already exists")
    destination.mkdir(parents=True)
    for name in SOURCES:
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, destination / name)
        else:
            shutil.copy2(ROOT / name, destination / name)
    for preset in ("release", "portable"):
        for command in (["cmake", "--preset", preset], ["cmake", "--build", "--preset", preset, "-j"]):
            subprocess.run(command, cwd=destination, check=True, stdout=subprocess.DEVNULL)
    print(f"baseline executables in {destination / 'build-portable' / 'bin'} (portable) "
          f"and {destination / 'build' / 'bin'} (SIMD)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def timed(name, help_text, methods=("sling",), choices=None, settings=True, parent=commands):
        """Register a timed subcommand (methods=None or settings=False when fixed)."""
        p = parent.add_parser(name, help=help_text)
        p.add_argument("--out", type=Path,
                       help="new or empty output directory (default: scratch/<experiment>-<date>-<time>-<pid>)")
        if methods is not None:
            p.add_argument("--methods", nargs="+", default=list(methods), choices=choices,
                           help=f"method executables (default: {' '.join(methods)})")
        if settings:
            p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                           help="passed to every method as --param KEY=VALUE (repeatable)")
        p.add_argument("--cohorts", nargs="+", choices=list(config.HIT_RANGES), help="default: all")
        p.add_argument("--repeats", type=int, help="runs per configuration (default: config.repeats)")
        p.add_argument("--no-wait", action="store_true", help="fail rather than wait for the benchmark lock")
        return p

    p = timed("smoke", "the smoke test")
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.add_argument("--affected", nargs="+", default=[], metavar="COHORT:HITS",
                   help="hit ranges the change affects (default: every configured range)")
    p.set_defaults(run=smoke)

    vary_parser = commands.add_parser("vary", help="vary k (at default w values) or w (at default k values)")
    vary_commands = vary_parser.add_subparsers(dest="experiment", required=True)
    p = timed("k", "vary k at each w in config.DEFAULT_FP_WEIGHTS",
              methods=tuple(config.sweep_methods()), parent=vary_commands)
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.set_defaults(run=vary)
    p = timed("w", "vary w at each k in config.DEFAULT_KS",
              methods=tuple(config.sweep_methods()), parent=vary_commands)
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.set_defaults(run=vary)

    p = timed("w0", "the w = 0 comparison against the frequent itemset miners",
              methods=tuple(config.w0_methods()))
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.set_defaults(run=w0)

    p = timed("ablation", "query time against k as the search's components are added",
              methods=None, settings=False)
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.set_defaults(run=ablation)

    p = timed("exclude", "query time against the number of genes a query excludes",
              methods=None, settings=False)
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.set_defaults(run=exclude)

    p = timed("scale", "query time against the number of samples, on cohorts enlarged to several times theirs",
              methods=None, settings=False)
    p.add_argument("--bin", type=Path, default=config.PORTABLE_BIN_DIR,
                   help="directory of the executables (default: build-portable/bin)")
    p.set_defaults(run=scale)

    p = timed("cover", "the greedy set cover case study, with GR-MIP over the top-k pool and its random pool",
              methods=tuple(config.COVER_METHODS), choices=list(config.COVER_METHODS), settings=False)
    p.add_argument("--bin", type=Path, default=config.BIN_DIR,
                   help="directory of the executables, including sling, the oracle the covers are replayed against "
                        "(default: build/bin)")
    p.set_defaults(run=cover)

    p = timed("pool", "GR-MIP's objective against the size of its pool, top-k or random",
              methods=None, settings=False)
    p.add_argument("--bin", type=Path, default=config.BIN_DIR,
                   help="directory of the executables (default: build/bin)")
    p.set_defaults(run=pool)

    p = timed("simd-cover", "the SIMD on/off comparison on the greedy set cover case study",
              methods=None, settings=False)
    p.set_defaults(run=simd_cover)

    p = timed("ab", "a baseline build against the current one")
    p.add_argument("--baseline", type=Path, required=True, help="directory of the baseline executables")
    p.add_argument("--candidate", type=Path, default=None,
                   help="directory of the executables under test (default: build-portable/bin)")
    p.add_argument("--affected", nargs="+", default=[], metavar="COHORT:HITS",
                   help="hit ranges the change affects (default: every configured range)")
    p.set_defaults(run=ab)

    p = commands.add_parser("snapshot", help="copy and build the current sources, as an ab baseline")
    p.add_argument("directory", type=Path)
    p.set_defaults(run=snapshot)

    args = parser.parse_args()
    if getattr(args, "repeats", None) is not None and args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if getattr(args, "methods", None) is not None and len(set(args.methods)) != len(args.methods):
        parser.error("--methods must not repeat a method")
    if getattr(args, "cohorts", None) is not None and len(set(args.cohorts)) != len(args.cohorts):
        parser.error("--cohorts must not repeat a cohort")
    if any(config.exclusion([param]) for param in getattr(args, "param", [])):
        parser.error(f"--param {config.EXCLUDE_SETTING}=... is set only by the exclude experiment")
    if args.command == "snapshot":
        outcome = f"{args.directory} is incomplete; delete it before taking the snapshot again"
    else:
        if args.out is None:
            # Unique dir per invocation; PID disambiguates same-second starts.
            name = f"vary-{args.experiment}" if args.command == "vary" else args.command
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            args.out = ROOT / "scratch" / f"{name}-{stamp}-{os.getpid()}"
            print(f"output directory: {args.out}", flush=True)
        elif args.out.exists() and any(args.out.iterdir()):
            parser.error(f"{args.out} is not empty; choose another --out")
        outcome = f"any runs in {args.out} are incomplete; delete the directory before using it again"
    signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        args.run(args)
    except KeyboardInterrupt:
        sys.exit(f"interrupted; {outcome}")
    except Terminated:
        print(f"terminated; {outcome}", file=sys.stderr)
        sys.exit(128 + signal.SIGTERM)


if __name__ == "__main__":
    main()
