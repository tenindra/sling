# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
"""Build a synthetic dataset on which the GPU method's 7- and 9-hit scripts fail.

At 7 (9) hits, the GPU scripts truncate each chunk's 6- (8-)gene candidates to
the top 10,000 by TP. As published, the stopping check then compares against 0
instead of the highest cut TP, printing "globally optimal" regardless. With that
bound restored the check fails and prints a warning, but the round still returns
the wrong combination.

Gene groups over disjoint tumour blocks (plus `n_noise` sparse random genes):
  decoys   `n_decoy` genes in `t_decoy` tumours and `f_decoy` normals (negative
           score at default sizes and w=10); C(30,6)=593,775 fills the 10k cut.
  winners  `n_winner` (>= 9 for 9-hit) genes in `t_winner < t_decoy` tumours,
           0 normals: true optimum `t_winner`, but 6-/8-gene subsets get cut.
  BAIT     1 gene in `t_bait` decoy tumours, 0 normals (0 < t_bait < t_winner):
           6 decoys + BAIT score `t_bait`, yielding a wrong positive answer.

With n <= 224 genes (56 default), C(n,2) <= 24,976 fits inside the 25,000-pair
list so the pair check passes trivially and `bruteforce` runs easily.

Usage:
    .venv/bin/python scripts/gpu_counterexample.py scratch/syn-gpu7
    .venv-gpu/bin/python scripts/gpu_set_cover.py --data scratch/syn-gpu7 --hits 7 > c7.cover
    .venv/bin/python scripts/verify.py cover c7.cover --data scratch/syn-gpu7
"""

import argparse
import random
from pathlib import Path


def build(out, n_decoy, t_decoy, f_decoy, n_winner, t_winner, t_bait, n_clean_normal,
          n_noise, noise_rate, seed):
    rng = random.Random(seed)
    genes = ([f"DECOY{i}" for i in range(n_decoy)] + [f"WIN{i}" for i in range(n_winner)]
             + ["BAIT"] + [f"NOISE{i}" for i in range(n_noise)])
    decoy = list(range(n_decoy))
    winner = list(range(n_decoy, n_decoy + n_winner))
    bait = n_decoy + n_winner
    noise = list(range(bait + 1, bait + 1 + n_noise))

    tumours = [list(decoy) for _ in range(t_decoy)] + [list(winner) for _ in range(t_winner)]
    for i in rng.sample(range(t_decoy), t_bait):
        tumours[i].append(bait)
    normals = [list(decoy) for _ in range(f_decoy)] + [[] for _ in range(n_clean_normal)]
    for rows in (tumours, normals):
        for row in rows:
            row.extend(g for g in noise if rng.random() < noise_rate)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "genes.txt").write_text("".join(g + "\n" for g in genes))
    for name, rows in (("tumour", tumours), ("normal", normals)):
        (out / f"{name}.txt").write_text(
            "".join(" ".join(str(g) for g in sorted(row)) + "\n" for row in rows))
    return len(genes), len(tumours), len(normals)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="dataset directory to write")
    parser.add_argument("--n-decoy", type=int, default=30)
    parser.add_argument("--t-decoy", type=int, default=200)
    parser.add_argument("--f-decoy", type=int, default=50)
    parser.add_argument("--n-winner", type=int, default=9)
    parser.add_argument("--t-winner", type=int, default=100)
    parser.add_argument("--t-bait", type=int, default=30)
    parser.add_argument("--n-clean-normal", type=int, default=50)
    parser.add_argument("--n-noise", type=int, default=16)
    parser.add_argument("--noise-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    for name in ("n_decoy", "t_decoy", "f_decoy", "n_winner", "t_winner", "t_bait",
                 "n_clean_normal", "n_noise"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    if args.t_bait > args.t_decoy:
        parser.error(f"--t-bait ({args.t_bait}) must be <= --t-decoy ({args.t_decoy})")
    if not (0.0 <= args.noise_rate <= 1.0):
        parser.error("--noise-rate must be between 0 and 1")
    n_genes, n_tumour, n_normal = build(args.out, args.n_decoy, args.t_decoy, args.f_decoy,
                                        args.n_winner, args.t_winner, args.t_bait,
                                        args.n_clean_normal, args.n_noise, args.noise_rate, args.seed)
    print(f"wrote {args.out}: {n_genes} genes, {n_tumour} tumour, {n_normal} normal; at every hit "
          f"size up to {args.n_winner} the best score is {args.t_winner} ({args.t_winner},0), on WIN "
          f"genes, and a script that cuts its candidates by TP returns DECOY genes and BAIT, scoring "
          f"{args.t_bait}")


if __name__ == "__main__":
    main()
