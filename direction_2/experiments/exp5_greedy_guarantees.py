"""EXPERIMENT 5 -- the theoretical grounding, measured.

WHY THIS EXISTS
    At the November meeting our supervisors asked for objective functions and
    guarantees, not just benchmark numbers. This is that, checked rather than
    claimed.

WHAT IS BEING CLAIMED
    Every greedy rule in selectors.py maximises a function that is MONOTONE
    SUBMODULAR:

      monotone   adding a photo never makes the objective worse
      submodular adding a photo to a small set helps at least as much as
                 adding it to a bigger set -- diminishing returns

    For such functions, plain greedy selection is guaranteed to reach at least
    (1 - 1/e) = 63.2% of the value of the best possible subset, and finding
    that best subset is NP-hard. So greedy is not a heuristic here, it is an
    approximation algorithm with a bound.

    Two things follow, and both are checked below:
      1. The bound holds in our implementation, not just on paper. Checked
         against brute force on small instances.
      2. Lazy greedy (the CELF trick) picks sets of the same value as naive
         greedy, while doing far fewer evaluations.

WHAT TO SAY ABOUT IT
    The guarantee is about the OBJECTIVE, not about accuracy. Greedy gets you
    within 63.2% of the best achievable value of whatever you chose to
    maximise. If you maximise the wrong thing -- coverage, say -- the
    guarantee is intact and the answer is still bad. exp2 is the experiment
    that says which objective to maximise. This one says the optimiser is
    sound.
"""
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from viewselect.selectors import (pick_greedy_saturated, pick_greedy_facility,
                                  _lazy_greedy)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp5_greedy_guarantees.json")

BOUND = 1 - 1 / np.e


def random_W(rng, n_views=12, n_objects=20, sparsity=0.6):
    """A random coverage matrix where most photos miss most objects."""
    W = rng.random((n_views, n_objects))
    W[rng.random((n_views, n_objects)) < sparsity] = 0.0
    return W


def objective(kind, W):
    if kind == "facility":
        return lambda S: float(W[list(S)].max(0).sum()) if S else 0.0
    tau = 3.0 * W.max(0)
    return lambda S: (float(np.minimum(W[list(S)].sum(0), tau).sum())
                      if S else 0.0)


def check_submodular(n_trials=400):
    """f(A + e) - f(A)  >=  f(B + e) - f(B)  whenever A is inside B."""
    rng = np.random.default_rng(0)
    worst = np.inf
    for kind in ("facility", "saturated"):
        for _ in range(n_trials // 2):
            W = random_W(rng, 10, 15)
            f = objective(kind, W)
            idx = rng.permutation(10)
            A, B, e = list(idx[:2]), list(idx[:5]), int(idx[7])
            slack = (f(A + [e]) - f(A)) - (f(B + [e]) - f(B))
            worst = min(worst, slack)
    return {"trials": n_trials, "worst_slack": float(worst),
            "holds": bool(worst >= -1e-9)}


def check_monotone(n_trials=200):
    rng = np.random.default_rng(1)
    worst = np.inf
    for _ in range(n_trials):
        W = random_W(rng, 10, 15)
        f = objective("saturated", W)
        S, prev = [], 0.0
        for i in rng.permutation(10):
            S.append(int(i))
            v = f(S)
            worst = min(worst, v - prev)
            prev = v
    return {"trials": n_trials, "worst_step": float(worst),
            "holds": bool(worst >= -1e-9)}


def check_approximation_bound(n_trials=60):
    """Compare greedy against the brute-force best subset."""
    rng = np.random.default_rng(2)
    ratios = []
    for _ in range(n_trials):
        n_views, n_objects, k = 10, 14, 4
        W = random_W(rng, n_views, n_objects)
        f = objective("saturated", W)
        best = max(f(list(c)) for c in itertools.combinations(range(n_views), k))
        got = f(list(pick_greedy_saturated(W, k)))
        if best > 1e-9:
            ratios.append(got / best)
    r = np.array(ratios)
    return {"trials": len(r), "bound": float(BOUND),
            "worst_ratio": float(r.min()), "mean_ratio": float(r.mean()),
            "frac_exactly_optimal": float((r > 0.9999).mean()),
            "holds": bool(r.min() >= BOUND - 1e-6)}


def check_lazy_equals_naive(n_trials=50):
    """Lazy greedy must reach the same objective value as naive greedy."""
    rng = np.random.default_rng(3)
    worst_gap = 0.0
    naive_evals, lazy_evals = 0, 0
    for _ in range(n_trials):
        W = random_W(rng, 14, 18)
        f = objective("saturated", W)
        k = 5

        calls = [0]
        def counted(S):
            calls[0] += 1
            return f(S)

        naive = []
        for _ in range(k):
            gains = [(counted(naive + [i]) - counted(naive), i)
                     for i in range(14) if i not in naive]
            naive.append(max(gains)[1])
        naive_evals += calls[0]

        calls[0] = 0
        lazy = list(_lazy_greedy(counted, 14, k))
        lazy_evals += calls[0]

        worst_gap = max(worst_gap, abs(f(naive) - f(lazy)))
    return {"trials": n_trials, "worst_value_gap": float(worst_gap),
            "naive_evaluations": naive_evals, "lazy_evaluations": lazy_evals,
            "speedup": float(naive_evals / max(lazy_evals, 1)),
            "holds": bool(worst_gap < 1e-9)}


def main():
    t0 = time.time()
    results = {
        "submodularity": check_submodular(),
        "monotonicity": check_monotone(),
        "approximation_bound": check_approximation_bound(),
        "lazy_equals_naive": check_lazy_equals_naive(),
    }

    print("=" * 76)
    print("GREEDY GUARANTEES, CHECKED")
    print("=" * 76)

    r = results["submodularity"]
    print(f"  submodularity        {r['trials']} random instances, "
          f"worst slack {r['worst_slack']:+.2e}   "
          f"{'HOLDS' if r['holds'] else 'VIOLATED'}")

    r = results["monotonicity"]
    print(f"  monotonicity         {r['trials']} random instances, "
          f"worst step {r['worst_step']:+.2e}    "
          f"{'HOLDS' if r['holds'] else 'VIOLATED'}")

    r = results["approximation_bound"]
    print(f"  (1 - 1/e) bound      needs >= {r['bound']:.4f}, "
          f"worst {r['worst_ratio']:.4f}, mean {r['mean_ratio']:.4f}")
    print(f"                       exactly optimal in "
          f"{r['frac_exactly_optimal']:.0%} of {r['trials']} cases vs brute "
          f"force    {'HOLDS' if r['holds'] else 'VIOLATED'}")

    r = results["lazy_equals_naive"]
    print(f"  lazy == naive greedy worst value gap {r['worst_value_gap']:.2e}, "
          f"{r['speedup']:.1f}x fewer evaluations   "
          f"{'HOLDS' if r['holds'] else 'VIOLATED'}")

    all_hold = all(v["holds"] for v in results.values())
    print()
    print("ALL GUARANTEES HOLD" if all_hold else "*** A GUARANTEE FAILED ***")
    print()
    print("Remember what this does and does not say: the bound is about the")
    print("objective, not about accuracy. Maximise the wrong objective and the")
    print("bound still holds while the answer is still wrong. exp2 picks the")
    print("objective. This checks the optimiser.")
    print(f"\n[{time.time() - t0:.1f}s]")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"all_hold": all_hold, "checks": results},
              open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")
    return 0 if all_hold else 1


if __name__ == "__main__":
    print(__doc__.split("WHY THIS EXISTS")[0].strip())
    print()
    sys.exit(main())
