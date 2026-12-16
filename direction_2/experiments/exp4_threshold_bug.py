"""EXPERIMENT 4 -- the bug, reproduced on purpose.

WHAT THE BUG WAS
    Our saturated coverage rule caps how much coverage of any one object can
    count:

        F(S) = sum_j  min( sum_{i in S} W[i, j],  tau_j )

    The cap tau_j is the whole point. Without it the rule just piles coverage
    onto whatever is easiest to see.

    We first set the cap as a fraction of what ALL the photos together give:

        tau_j = 0.5 * sum_i W[i, j]            <-- wrong

    At a small budget, the coverage you can accumulate is nowhere near half of
    what 120 photos give. So the cap never binds, min() never clips anything,
    and the objective silently becomes "maximise total coverage mass" -- which
    is pick_most_coverage, the worst rule in the table.

    The fix is to set the cap per object, relative to the best single photo of
    that object:

        tau_j = n_enough * max_i W[i, j]       <-- right

WHY IT IS WORTH KEEPING IN THE REPO
    Two reasons.

    First, a reviewer will ask whether the worst row in our table is really
    the coverage rule or just our own bug. This experiment answers that: the
    0.125 row is the correctly-implemented coverage rule, and the buggy
    saturated rule is a separate thing that happened to collapse onto it.

    Second, the failure is invisible unless you look at the budget range where
    the cap is supposed to bite. Any published method that sets a saturation
    threshold as a fraction of a full-data total has the same latent problem,
    and nobody would see it from the numbers alone.

WHAT TO LOOK FOR IN THE OUTPUT
    At small budgets the buggy rule picks the same photos as the plain
    coverage rule, so the overlap is high and the accuracy matches. As the
    budget grows the cap starts to bind and the two separate.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import SURVEY_SCENE, N_SEEDS, SEED_BASE_TABLE
from viewselect import RingScene, contamination_rate, evaluate, select

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp4_threshold_bug.json")

BUDGETS = [2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 90]


def main():
    scene = RingScene(**SURVEY_SCENE)
    print(f"scene          {scene}")
    print(f"wrong readings {contamination_rate(scene):.0%}")
    print()

    print("=" * 92)
    print("THE BUGGY RULE COLLAPSES ONTO PLAIN COVERAGE AT SMALL BUDGETS")
    print("=" * 92)
    print(f"{'k':>4}  {'buggy acc':>10} {'fixed acc':>10} {'coverage acc':>13}"
          f"   {'buggy vs coverage':>18}  {'buggy spread':>13}")
    print("-" * 92)

    rows = {}
    for k in BUDGETS:
        buggy = evaluate("saturated_buggy", scene, k, n_seeds=N_SEEDS,
                         seed_base=SEED_BASE_TABLE)
        fixed = evaluate("greedy_saturated", scene, k, n_seeds=N_SEEDS,
                         seed_base=SEED_BASE_TABLE)
        cover = evaluate("most_coverage", scene, k, n_seeds=N_SEEDS,
                         seed_base=SEED_BASE_TABLE)

        set_buggy = set(select("saturated_buggy", scene, k).tolist())
        set_cover = set(select("most_coverage", scene, k).tolist())
        overlap = len(set_buggy & set_cover) / max(len(set_cover), 1)

        rows[k] = {
            "buggy_accuracy": buggy["accuracy"],
            "fixed_accuracy": fixed["accuracy"],
            "coverage_accuracy": cover["accuracy"],
            "buggy_spread": buggy["spread"],
            "fixed_spread": fixed["spread"],
            "overlap_with_coverage": overlap,
            "identical_choice": set_buggy == set_cover,
        }
        print(f"{k:>4}  {buggy['accuracy']:10.3f} {fixed['accuracy']:10.3f} "
              f"{cover['accuracy']:13.3f}   {overlap:17.0%}  "
              f"{buggy['spread']:13.3f}")

    # ---- does the cap ever bind? ------------------------------------------
    print()
    print("=" * 92)
    print("WHY: HOW MUCH COVERAGE IS AVAILABLE VERSUS WHERE THE CAP SITS")
    print("=" * 92)
    W = scene.W
    tau_buggy = 0.5 * W.sum(0)
    tau_fixed = 3.0 * W.max(0)
    print(f"  median cap, buggy version (0.5 x all-photo total) : "
          f"{np.median(tau_buggy):.2f}")
    print(f"  median cap, fixed version (3 x best single photo) : "
          f"{np.median(tau_fixed):.2f}")
    print()
    print(f"{'k':>4}  {'median coverage reached':>24}  "
          f"{'binds? buggy':>13}  {'binds? fixed':>13}")
    print("-" * 92)
    binding = {}
    for k in BUDGETS:
        views = select("most_coverage", scene, k)
        reached = W[np.asarray(views, int)].sum(0)
        b_buggy = float((reached >= tau_buggy).mean())
        b_fixed = float((reached >= tau_fixed).mean())
        binding[k] = {"median_reached": float(np.median(reached)),
                      "frac_objects_capped_buggy": b_buggy,
                      "frac_objects_capped_fixed": b_fixed}
        print(f"{k:>4}  {np.median(reached):24.2f}  {b_buggy:12.0%}  "
              f"{b_fixed:12.0%}")

    small = [k for k in BUDGETS if k <= 8]
    collapsed = all(rows[k]["identical_choice"] for k in small)
    print()
    print("=" * 92)
    if collapsed:
        print("CONFIRMED  At budgets up to 8 the buggy rule picks exactly the")
        print("           same photos as plain coverage. The cap never binds,")
        print("           so the objective is not the one we thought we wrote.")
    else:
        print("NOTE       The buggy rule did not exactly match plain coverage")
        print("           at every small budget. The collapse is partial here.")
    print()
    print("           The survey's 0.125 row is the plain coverage rule, which")
    print("           is implemented correctly. The bug is a separate thing and")
    print("           it is recorded so nobody has to wonder which is which.")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "scene": SURVEY_SCENE,
        "budgets": BUDGETS,
        "rows": rows,
        "cap_binding": binding,
        "collapses_at_small_budgets": bool(collapsed),
    }, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    print(__doc__.split("WHAT THE BUG WAS")[0].strip())
    print()
    sys.exit(main())
