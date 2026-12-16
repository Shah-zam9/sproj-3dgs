"""EXPERIMENT 2 -- the result we kept.

QUESTION
    At a fixed, small number of labelled photos, which rule for choosing them
    gives the best labels?

WHY IT MATTERS
    Every training-free 3DGS labelling method runs a 2D model on every photo,
    at about 23 seconds each. If you can only afford a handful, the rule you
    use to pick them is the whole ballgame.

ANSWER
    Picking the photos that cover the most of the scene -- the obvious rule,
    and the one the literature's only published heuristic amounts to -- is the
    WORST rule we tested. Four times worse than picking by direction, and
    worse than picking at random.

    Picking by spread of viewing directions also beats a rule that was told
    the right answers in advance.

WHY
    Look at the spread column. Coverage picks photos that are all bunched in
    one place, so they look at every object from nearly the same side. When
    they are wrong they are wrong together, and averaging cannot repair errors
    that agree with each other. The oracle loses for the same reason: photos
    that each read an object well sit next to each other, so they repeat the
    same information instead of adding new information.

    That sentence is the project. It says the job is not "find the reliable
    photos", it is "find photos that disagree about where they are standing".

This reproduces Table 2 of the SOA survey, Section 5.2.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (SURVEY_SCENE, SURVEY_SCENE_CONTAMINATION,
                    SURVEY_SCENE_ACC_ALL_PHOTOS, HEADLINE_BUDGET, N_SEEDS,
                    SEED_BASE_TABLE)
from viewselect import (RingScene, contamination_rate, retrieval_accuracy,
                        evaluate, DISPLAY_NAMES)
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp2_selector_comparison.json")

# The four rows that appear in the survey, in the survey's order.
SURVEY_ROWS = ["most_coverage", "oracle", "random", "most_spread"]

# Everything else we ran, for completeness.
EXTRA_ROWS = ["evenly_spaced", "greedy_facility", "greedy_saturated", "sharpest"]

# What the survey printed. exp2 checks itself against these.
SURVEY_TABLE = {
    "most_coverage": (0.125,              0.017724524502627736),
    "oracle":        (0.4166666666666667, 0.018918881412706035),
    "random":        (0.3836805555555555, 0.5726136981359836),
    "most_spread":   (0.5,                0.6404961088946757),
}


def main():
    scene = RingScene(**SURVEY_SCENE)
    contam = contamination_rate(scene)
    acc_all = retrieval_accuracy(scene, np.arange(scene.n_views), "mean")

    print(__doc__.split("QUESTION")[0].strip())
    print()
    print(f"scene            {scene}")
    print(f"wrong readings   {contam:.1%} of all visible (photo, object) pairs")
    print(f"accuracy using   all {scene.n_views} photos: {acc_all:.3f}")
    print(f"budget           {HEADLINE_BUDGET} photos out of {scene.n_views}")
    print()

    rows = {}
    for name in SURVEY_ROWS + EXTRA_ROWS:
        rows[name] = evaluate(name, scene, HEADLINE_BUDGET,
                              aggregator="mean", n_seeds=N_SEEDS,
                              seed_base=SEED_BASE_TABLE)

    # ---- the survey's table ------------------------------------------------
    print("=" * 74)
    print(f"TABLE 2 OF THE SURVEY  (budget {HEADLINE_BUDGET}, "
          f"{contam:.0%} of readings wrong)")
    print("=" * 74)
    print(f"{'Rule for picking photos':38s} {'Accuracy':>9} {'Spread':>8}")
    print("-" * 74)
    for name in SURVEY_ROWS:
        r = rows[name]
        print(f"{DISPLAY_NAMES[name]:38s} {r['accuracy']:9.3f} "
              f"{r['spread_first_draw']:8.3f}")
    print()

    # ---- the other rules ---------------------------------------------------
    print("=" * 74)
    print("EVERY RULE WE RAN, BEST FIRST")
    print("=" * 74)
    print(f"{'Rule':38s} {'Accuracy':>9} {'Spread':>8} {'repeats':>8}")
    print("-" * 74)
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["accuracy"]):
        print(f"{DISPLAY_NAMES[name]:38s} {r['accuracy']:9.3f} "
              f"{r['spread']:8.3f} {r['n_runs']:8d}")
    print()

    # ---- replication check -------------------------------------------------
    print("=" * 74)
    print("REPLICATION CHECK AGAINST THE SUBMITTED SURVEY")
    print("=" * 74)
    ok = True
    ok &= _check("contamination rate", contam, SURVEY_SCENE_CONTAMINATION)
    ok &= _check("accuracy, all photos", acc_all, SURVEY_SCENE_ACC_ALL_PHOTOS)
    for name, (want_acc, want_spread) in SURVEY_TABLE.items():
        ok &= _check(f"{name} accuracy", rows[name]["accuracy"], want_acc)
        ok &= _check(f"{name} spread", rows[name]["spread_first_draw"],
                     want_spread)
    print()
    print("ALL NUMBERS REPRODUCE" if ok else "*** SOMETHING CHANGED ***")

    # ---- the explanation, stated as a number -------------------------------
    cov, spr = rows["most_coverage"], rows["most_spread"]
    print()
    print(f"coverage rule is {spr['accuracy'] / max(cov['accuracy'], 1e-9):.1f}x "
          f"worse than the spread rule, and its chosen photos are "
          f"{spr['spread'] / max(cov['spread'], 1e-9):.0f}x less spread out.")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "scene": SURVEY_SCENE,
        "contamination": float(contam),
        "accuracy_all_photos": float(acc_all),
        "budget": HEADLINE_BUDGET,
        "n_seeds": N_SEEDS,
        "seed_base": SEED_BASE_TABLE,
        "rows": rows,
        "replicates_survey": bool(ok),
    }, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0 if ok else 1


def _check(label, got, want, tol=1e-12):
    ok = abs(got - want) < tol
    print(f"  {'OK  ' if ok else 'FAIL'}  {label:28s} got {got!r:22s} "
          f"want {want!r}")
    return ok


if __name__ == "__main__":
    sys.exit(main())
