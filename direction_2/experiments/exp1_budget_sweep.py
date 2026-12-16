"""EXPERIMENT 1 -- the hypothesis we started with, and gave up.

QUESTION
    Does a small, well-chosen set of photos give BETTER labels than using all
    of them?

WHY WE THOUGHT YES
    Three findings in the literature pointed that way:
      - LaGa measured that about half of the lifted 2D features cannot even
        retrieve the object they came from.
      - OVO-SLAM swept 1 to 51 views per object and reported that using all of
        them was less reliable than using about ten.
      - TrackRef3D found that changing only which single photo an object is
        described from moved accuracy by 26 mIoU.
    If some photos actively make the answer worse, then throwing them away
    should make it better, and accuracy should PEAK at some number below all.

ANSWER
    No. Accuracy rises with the number of photos and then flattens. There is
    no peak, in any regime, under any rule -- including a rule that was told
    in advance which photos read each object correctly.

WHY NOT
    If you are not ORDERING the photos, the fraction of bad ones among your
    pick stays the same as you add more. So extra photos only steady the
    answer, they never move it. A peak would need each newly added photo to be
    worse than the average of the ones already picked, and under unordered
    selection that never happens.

    The oracle is the important row. If even a perfect reliability signal
    produces no peak, no amount of feature engineering was going to produce
    one, and the hypothesis is dead rather than merely unproven.

WHAT IT COST
    About twenty minutes of CPU. The alternative was weeks of GPU time
    chasing a peak that does not exist.

Three regimes are swept, controlled by face_offset -- how far an object's
readable face sits from where the cameras are:
    aligned    coverage mostly predicts whether a reading is correct
    realistic  matches LaGa's measured error rate. This is the survey's scene
    decoupled  coverage predicts nothing
and two kinds of wrong reading:
    bias 1.0   a wrong reading names another real object (what LaGa describes)
    bias 0.0   a wrong reading is random noise (the control)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import (SURVEY_SCENE, BUDGET_LADDER, N_SEEDS, SEED_BASE_SWEEP,
                    REGIMES)
from viewselect import RingScene, contamination_rate, budget_curve

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp1_budget_sweep.json")

RULES = ["random", "evenly_spaced", "most_coverage", "greedy_facility",
         "greedy_saturated", "most_spread", "oracle"]
AGGREGATORS = ["mean", "spherical_median"]


def main():
    results = {}
    t0 = time.time()

    for regime, overrides in REGIMES.items():
        for bias in (1.0, 0.0):
            cfg = dict(SURVEY_SCENE)
            cfg.update(overrides)
            cfg["bias_strength"] = bias
            scene = RingScene(**cfg)

            key = f"{regime}|bias{bias:.0f}"
            results[key] = {
                "regime": regime,
                "bias_strength": bias,
                "overrides": overrides,
                "contamination": float(contamination_rate(scene)),
                "budgets": BUDGET_LADDER,
                "curves": {},
            }

            for agg in AGGREGATORS:
                for rule in RULES:
                    mu, sd = budget_curve(
                        rule, scene, BUDGET_LADDER, aggregator=agg,
                        n_seeds=N_SEEDS, seed_base=SEED_BASE_SWEEP)
                    results[key]["curves"][f"{rule}|{agg}"] = {
                        "mean": mu.tolist(), "std": sd.tolist()}

            print(f"  {key:22s} wrong readings {contamination_rate(scene):.0%}"
                  f"   [{time.time() - t0:.0f}s]")

    # ---- single-scene readout, for the figure and for inspection ----------
    print()
    print("=" * 86)
    print("PART A -- ONE SCENE, FOR THE CURVES. Best budget vs using everything.")
    print("=" * 86)
    print(f"{'regime':22s} {'rule':18s} {'wrong':>6} {'all':>7} "
          f"{'best':>7} {'at k':>6} {'gain':>8}")
    print("-" * 86)
    for key, r in results.items():
        for rule in ("random", "oracle"):
            mu = np.array(r["curves"][f"{rule}|mean"]["mean"])
            ks = np.array(r["budgets"])
            best = int(np.argmax(mu))
            print(f"{key:22s} {rule:18s} {r['contamination']:6.0%} "
                  f"{mu[-1]:7.3f} {mu[best]:7.3f} {ks[best]:6d} "
                  f"{mu[best] - mu[-1]:+8.3f}")
    print()
    print("Do NOT read a peak off that table. With 24 objects, accuracy only")
    print("moves in steps of 1/24 = 0.042, and the deterministic rules are run")
    print("once, so a two-object wobble looks like a gain of 0.083 and means")
    print("nothing. Part B is the actual test.")

    # ---- the real test: repeat the whole thing over many scenes -----------
    peak_test = peak_test_across_scenes()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "base_scene": SURVEY_SCENE,
        "rules": RULES,
        "aggregators": AGGREGATORS,
        "n_seeds": N_SEEDS,
        "seed_base": SEED_BASE_SWEEP,
        "part_a_single_scene": results,
        "part_b_peak_test": peak_test,
    }, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


# ===========================================================================
# Part B: the peak test done properly
# ===========================================================================

PEAK_TEST_SCENE_SEEDS = list(range(1, 17))   # 16 independent scenes
PEAK_TEST_RULES = ["random", "oracle", "most_spread", "evenly_spaced"]


def peak_test_across_scenes():
    """Is any budget below "all photos" genuinely better, with error bars?

    The flaw in Part A: one scene, and the deterministic rules are evaluated
    once, so accuracy is a single value quantised to 1/n_objects. A wobble of
    two objects is indistinguishable from a real effect.

    The fix: build many independent scenes, run the whole budget ladder on
    each, and compare the best budget against using everything ACROSS scenes.
    Now there is a standard error, and "better" has to mean better than that.

    This is the test the claim actually rests on.
    """
    print()
    print("=" * 86)
    print(f"PART B -- THE PEAK TEST. {len(PEAK_TEST_SCENE_SEEDS)} independent "
          f"scenes, paired per scene.")
    print("=" * 86)

    out = {}
    for regime, overrides in REGIMES.items():
        for bias in (1.0, 0.0):
            cfg = dict(SURVEY_SCENE)
            cfg.update(overrides)
            cfg["bias_strength"] = bias
            key = f"{regime}|bias{bias:.0f}"
            out[key] = {}

            for rule in PEAK_TEST_RULES:
                # Per scene: accuracy at every budget, so the comparison
                # between "best budget" and "all photos" is paired.
                per_scene = []
                for s in PEAK_TEST_SCENE_SEEDS:
                    scene = RingScene(**{**cfg, "seed": s})
                    mu, _ = budget_curve(rule, scene, BUDGET_LADDER,
                                         aggregator="mean", n_seeds=4,
                                         seed_base=SEED_BASE_SWEEP)
                    per_scene.append(mu)
                M = np.array(per_scene)              # (scenes, budgets)

                acc_all = M[:, -1]
                # The honest question: at the budget that is best ON AVERAGE,
                # is accuracy higher than at all-photos? Choosing the budget
                # per scene would be fitting the noise.
                best_k_idx = int(np.argmax(M.mean(0)))
                acc_best = M[:, best_k_idx]

                diff = acc_best - acc_all
                sem = diff.std(ddof=1) / np.sqrt(len(diff))
                significant = bool(diff.mean() > 2 * sem and sem > 0)

                out[key][rule] = {
                    "budgets": BUDGET_LADDER,
                    "mean_curve": M.mean(0).tolist(),
                    "sem_curve": (M.std(0, ddof=1)
                                  / np.sqrt(M.shape[0])).tolist(),
                    "best_budget": BUDGET_LADDER[best_k_idx],
                    "acc_at_best": float(acc_best.mean()),
                    "acc_at_all": float(acc_all.mean()),
                    "gain": float(diff.mean()),
                    "sem_of_gain": float(sem),
                    "peak_significant": significant,
                }

    print(f"{'regime':22s} {'rule':16s} {'all':>7} {'best':>7} {'at k':>6} "
          f"{'gain':>8} {'+/- 1 s.e.':>11}  verdict")
    print("-" * 94)
    n_peaks = 0
    for key, rules in out.items():
        for rule, r in rules.items():
            n_peaks += int(r["peak_significant"])
            verdict = "PEAK" if r["peak_significant"] else "no peak"
            print(f"{key:22s} {rule:16s} {r['acc_at_all']:7.3f} "
                  f"{r['acc_at_best']:7.3f} {r['best_budget']:6d} "
                  f"{r['gain']:+8.3f} {r['sem_of_gain']:11.3f}  {verdict}")

    total = sum(len(v) for v in out.values())
    print("-" * 94)
    print(f"significant peaks: {n_peaks} out of {total} "
          f"(a peak needs gain > 2 standard errors)")
    print()
    if n_peaks == 0:
        print("CONCLUSION  No peak survives error bars, in any regime, under")
        print("            any rule, including the oracle. The hypothesis that")
        print("            a small well-chosen subset beats using everything is")
        print("            FALSIFIED. The apparent peak in Part A was")
        print("            quantisation noise from a single scene.")
        print()
        print("            This is why the budget-efficiency numbers are not")
        print("            quoted in the survey. Experiment 2 is what we kept.")
    else:
        print("CONCLUSION  A peak survived error bars. Before claiming")
        print("            anything, check it holds with more objects per")
        print("            scene, since 1/24 quantisation is the known weak")
        print("            point of this setup.")

    return {
        "scene_seeds": PEAK_TEST_SCENE_SEEDS,
        "rules": PEAK_TEST_RULES,
        "n_significant_peaks": n_peaks,
        "results": out,
    }


if __name__ == "__main__":
    print(__doc__.split("QUESTION")[0].strip())
    print()
    sys.exit(main())
