# SLING

This repository accompanies our paper on SLING, a technique for top-k
discriminative pattern mining on cancer mutation datasets. Given binary tumour
and normal mutation matrices over the same genes, it returns the exact `k`
combinations of `h_min` to `h_max` genes with the highest score
`sup_T - w * sup_N`, where `sup_T` and `sup_N` count the tumour and normal samples
in which every gene of the combination is mutated. The repository consists of
implementations of SLING and competitors, and scripts to process the datasets and
reproduce the results from the paper.

## Requirements

- Linux, for the timed experiments.
- CMake 3.21 or later, and GCC or Clang with C++17 support (tested with CMake 4.2
  and GCC 15.2).
- Python 3.12 or later for the scripts (tested with 3.14.4).
- Optional: the [HiGHS](https://highs.dev) solver (tested with 1.15.1), for
  GR-MIP only. Without it, CMake builds everything else.
- Optional: an NVIDIA GPU, for the GPU method only.

We ran the experiments on Ubuntu 26.04 with an AMD Ryzen 7 9700X and 64 GB of
RAM, and the GPU method on an NVIDIA RTX 5090 with 32 GB.

## Compilation

Run all commands in this README from the top-level directory of the repository.

1. Build the `release` preset, which uses hand-written AVX-512 code where the CPU
   supports it, and run its tests. The executables are written to `build/bin/`.

   ```bash
   cmake --preset release && cmake --build --preset release -j && ctest --preset release
   ```

2. Build the `portable` preset, which leaves that code out. Its executables are
   written to `build-portable/bin/`. The top-k experiments time this build, since
   the other methods have no hand-written AVX-512 code either. The case studies time
   the `release` build.

   ```bash
   cmake --preset portable && cmake --build --preset portable -j && ctest --preset portable
   ```

Note: Warnings are errors. If a newer compiler stops on one, add
`-DCMAKE_CXX_FLAGS=` to the `release` configure command, or
`-DCMAKE_CXX_FLAGS=-DSLING_NO_SIMD=1` to the `portable` one.

## Setup

1. Create the Python environment that the scripts use.

   ```bash
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```

2. Create the folder for the raw data.

   ```bash
   mkdir -p data/real
   ```

   Download `BRCA-tumor.csv`, `BRCA-normal.csv`, `PRAD-tumor.csv` and
   `PRAD-normal.csv` into it from <https://code.ornl.gov/vo0/bigpicc>. They are
   TCGA data released by the authors of BiGPICC [1].

3. Prepare the datasets. This converts the CSVs, derives every other input of the
   experiments, and compares the result with the checksums in `scripts/checksums/`.
   It needs about 7 GB of disk space.

   ```bash
   scripts/prepare_data.sh
   ```

4. Set `PIN_CORE` in `scripts/config.py` to the CPU core to run on, and
   `EXPECTED_CPU` to your CPU's model, frequency governor and boost setting. The
   scripts warn when the CPU's state differs from it.

## Datasets

| Dataset | Cancer type | Genes | Tumour samples | Normal samples |
|---|---|---:|---:|---:|
| BRCA | Breast | 19,411 | 911 | 331 |
| PRAD | Prostate | 17,274 | 421 | 331 |

## Methods

- **Top-k mining:** SLING and LCM 5.3 [2]. At `w = 0`, where the task is
  ordinary top-k itemset mining, also FP-growth [3, 5] and Eclat [4, 5].
- **Greedy set cover:** each round takes the best combination and removes the
  tumour samples it covers. SLING either updates its index between rounds or
  rebuilds it, and is compared with the GPU method [6].
- **GR-MIP:** a selection method [7] that chooses at most `beta` combinations from a
  pool by solving a mixed-integer program, here with HiGHS. The pool is either
  SLING's top k or GR-MIP's own random one.

GR-MIP runs with its published `alpha = 1`, `beta = 10` and limit of 30 s per
solve. SLING's pool holds the top 1,000 combinations at `w = 1`, which matches
`alpha`. The random pool holds 30,000 rather than the published 100,000, because
that is the largest size we tried from which HiGHS returns a selection within the
limit. Most solves on the random pool stop at this limit, so their results can vary
with the speed of the machine. The `pool` experiment varies both sizes.

## Running Experiments

Use an idle machine, and resolve every warning printed before a run.

1. Run every experiment except the comparison with the GPU method, and draw the
   figures and tables. This took about 50 minutes in our setup.

   ```bash
   scripts/run_experiments.sh all
   ```

   This needs HiGHS. Without it, give `topk` instead of `all` to run only the
   top-k experiments. To run a single experiment, give its name. For example, this
   one measures query time against `k`:

   ```bash
   scripts/run_experiments.sh vary-k
   ```

   See `scripts/run_experiments.sh --help` for the other experiments. To repeat
   one, delete its folder in `results/` first.

2. The results are in `results/`, the figures and tables in `figures/`, and the
   values they show in `figures/tables/`. To draw them again without running
   anything, add `--figures-only` to the command you ran. For example:

   ```bash
   scripts/run_experiments.sh --figures-only all
   ```

3. To include the GPU method, follow [GPU Method](#gpu-method) below.

The settings of every experiment are in `scripts/config.py`. The scripts that
`run_experiments.sh` calls have more options (see
`.venv/bin/python scripts/runner.py --help`).

### Experimental Protocol

- Each run of a CPU method is a new single-threaded process pinned to one core.
  Its executable is dropped from the page cache first, so that repeats share
  neither a placement in memory nor cached code. The GPU method is not pinned.
- We report the best of 3 runs, except for GR-MIP and the GPU method. Most of
  their runs take seconds to minutes, so timing jitter has little effect, and
  repeating them would add hours to the full experiments. GR-MIP therefore runs
  once, and the GPU method runs once cold (compiling its GPU code) and once warm
  (with that code already compiled). A run is stopped after 900 s.
- Loading the dataset is never timed, and everything else done for a query is.
  The exception is SLING's index, which serves every query on a dataset: its build
  time is reported separately. Only set cover times include it.
- The case studies use ten stratified 75:25 splits into training and test samples.
  Times are means over the ten training sets, and the chosen combinations are
  scored as a classifier on the test sets. `pool` uses one split, and
  `cover-starts` the full datasets.
- The top-k methods must return the same scores, and every round of a set cover is
  compared with an exact top-1 query.

### GPU Method

The code of the GPU method is not currently included, but the original is
available from the authors' public repository [6]. Our scripts
expect a modified copy in `gpu_baseline/`, so they do not run on the public
version as it is. In our copy:

- `run()` takes the weight and the list sizes as arguments, and `params.py` holds
  their published values.
- The 7- and 9-hit scripts check each round against the largest `sup_T` they cut,
  instead of 0.

On PRAD at 7 hits, the published list sizes do not fit in 32 GB of GPU memory, so
we scale them to 69%, the largest whole percentage that does
(`GPU_LIST_SCALE` in `scripts/config.py`).

1. Create the method's Python environment (tested with CUDA 13.1).

   ```bash
   python3 -m venv .venv-gpu && .venv-gpu/bin/pip install -r requirements-gpu.txt
   ```

2. Run both comparisons, BRCA at 3 hits and PRAD at 7, and add them to the set
   cover table. This needs the results of the `cover` experiment in
   `results/cover/`.

   ```bash
   scripts/run_experiments.sh gpu
   ```

## Running SLING

Find the 10 best combinations of 2 to 3 genes, ranked together:

```bash
build/bin/sling --data data/BRCA --k 10 --hits 2-3
```

The first line of output gives the times and counters. `query_s` is the time in
seconds without loading the data. Each line after it is one combination, best
first: its score, `sup_T`, `sup_N` and genes, numbered from 0 in the order of
`genes.txt`.

```
661 781 12 97 128
610 730 12 58 97
610 730 12 58 97 128
```

`--fp-weight W` sets the weight of normal samples in the score (default 10), and
`--hits 3` asks for combinations of exactly 3 genes. See `--help` for the rest.

To leave genes out, list their names in a file, one per line, and use
`sling_exclude`. The index does not have to be rebuilt.

```bash
echo ENSG00000205277 > exclude.txt
build/bin/sling_exclude --data data/BRCA --k 10 --hits 2-3 --exclude-genes exclude.txt
```

### Using Other Data

A dataset is a directory holding three text files:

- `genes.txt`: one gene name per line. Names must be distinct and not empty.
- `tumour.txt` and `normal.txt`: one sample per line, listing the numbers of its
  mutated genes, separated by spaces or tabs. Genes are numbered from 0 in the
  order of `genes.txt`. An empty line is a sample with no mutations.

SLING stops on malformed input and names the file and line. To try it without any
data, generate a small random dataset:

```bash
.venv/bin/python scripts/preprocess.py synthetic data/demo --plant 2:0.25 --plant 3:0.15
build/bin/sling --data data/demo --k 10 --hits 2-3
```

## Verification

Check the answers of every method:

```bash
scripts/run_verification.sh
```

This compares the top-k methods with brute force on 630 queries, nearly all over
small datasets, and then with SLING on BRCA and PRAD at the sizes of the
experiments, where brute force cannot run. It also checks GR-MIP against a
separate implementation of its model, solved through SciPy. Every combination
returned is recounted from the data. Build both presets and prepare the data
first.

## License

MIT (`LICENSE`), with one exception.

`src/lcm.cpp` is a modified version of LCM 5.3 [2] by Takeaki Uno and is not
covered by this repository's MIT licence. It is available for academic use only; for
commercial use, contact the author. The changes are listed at the top of the
file. The newest version is at <https://research.nii.ac.jp/~uno/code/lcm.html>,
and the author's homepage is <http://research.nii.ac.jp/~uno/index.html>.

`src/fpgrowth.cpp` and `src/eclat.cpp` derive from Christian Borgelt's
FP-growth and Eclat [5], and `src/grmip.cpp` from MHCDSCP [7], all under the MIT
licence. Their copyright notices are in `LICENSE`.

## References

1. V. Oles, S. Dash and R. Anandakrishnan. BiGPICC: a graph-based approach to
   identifying carcinogenic gene combinations from mutation data. *BMC
   Bioinformatics* 26(1):155, 2025. Code and data:
   <https://code.ornl.gov/vo0/bigpicc>
2. T. Uno, M. Kiyomi and H. Arimura. LCM ver.3: collaboration of array, bitmap and
   prefix tree for frequent itemset mining. *OSDM*, 77-86, 2005. Code (version
   5.3): <https://research.nii.ac.jp/~uno/code/lcm.html>
3. J. Han, J. Pei and Y. Yin. Mining frequent patterns without candidate
   generation. *SIGMOD*, 1-12, 2000.
4. M. J. Zaki. Scalable algorithms for association mining. *IEEE Transactions on
   Knowledge and Data Engineering* 12(3):372-390, 2000.
5. C. Borgelt. Frequent item set mining. *Wiley Interdisciplinary Reviews: Data
   Mining and Knowledge Discovery* 2(6):437-456, 2012. Code:
   <https://borgelt.net/fpm.html>
6. Z. Bai, E. Vatai, R. Prabhu, B. Moussad, C. Zhuang, W. Feng and M. Wahib. Robust
   score-bounded search for multi-hit carcinogenic gene combination
   identification. *SC*, 1149-1161, 2026. Code:
   <https://github.com/simon2/genome-cancer-detection>
7. R. S. H. Willemsen, T. Abeywickrama and R. Anandakrishnan. Identifying multi-hit
   cancer drivers without massive parallelization: a CP, MIP, and column generation
   framework. *CP*, 57:1-57:21, 2026.
   <https://doi.org/10.4230/LIPIcs.CP.2026.57>. Code (MHCDSCP):
   <https://github.com/rickwillemsen/MHCDSCP>
