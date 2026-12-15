"""Validate the metric engine against simulated players with known traits.

1. Convergent validity: players with uniform trait level t in {0.1..0.9};
   every metric should rise monotonically with t.
2. Discriminant validity: vary ONE trait at a time (others held at 0.5);
   the matching metric should move far more than the other six.
"""
from __future__ import annotations

import sys

import numpy as np

from football_iq.metrics import LABELS
from football_iq.scoring import evaluate_player
from football_iq.synth import TRAIT_TO_METRIC, TRAITS, Traits, simulate_player

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    print(f"== Convergent validity ({N} plays/player) ==")
    reps = [evaluate_player(simulate_player(f"P{int(t*10)}", Traits.uniform(t), N, seed=i), f"P{int(t*10)}")
            for i, t in enumerate(levels)]
    print(f"{'metric':26s}" + "".join(f"  t={t:.1f}" for t in levels) + "   rho")
    for m in LABELS:
        s = [r.grades[m].raw for r in reps]
        print(f"{LABELS[m]:26s}" + "".join(f"{x:7.1f}" for x in s) + f"  {spearman(levels, s):+.2f}")
    print(f"{'Composite':26s}" + "".join(f"{r.composite:7.1f}" for r in reps))

    print("\n== Discriminant validity: score change low(0.1) -> high(0.9) when only one trait varies ==")
    hdr = "".join(f"{LABELS[m][:10]:>11s}" for m in LABELS)
    print(f"{'varied trait':14s}{hdr}")
    for i, trait in enumerate(TRAITS):
        lo = Traits(); setattr(lo, trait, 0.1)
        hi = Traits(); setattr(hi, trait, 0.9)
        rl = evaluate_player(simulate_player("LO", lo, N, seed=100 + i), "LO")
        rh = evaluate_player(simulate_player("HI", hi, N, seed=100 + i), "HI")
        row = ""
        for m in LABELS:
            d = rh.grades[m].raw - rl.grades[m].raw
            mark = "*" if m == TRAIT_TO_METRIC[trait] else " "
            row += f"{d:+10.1f}{mark}"
        print(f"{trait:14s}{row}")
    print("(* = the metric that should respond)")


if __name__ == "__main__":
    main()
