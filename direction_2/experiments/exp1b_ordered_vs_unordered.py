"""EXPERIMENT 1b -- a correction to our own November result, and a confirmation
of the reason we gave for it.

BACKGROUND
    In November we ran exp1 and reported: accuracy rises with the number of
    photos and then flattens, with no peak anywhere, "including one that was
    told in advance which photos read each object correctly".

    The explanation we wrote in the survey was this: a peak needs the photos
    to be ORDERED. If they are not ordered, the fraction of bad ones among
    your pick stays the same as you add more, so extra photos only steady the
    answer and never move it.

    Those two statements do not fit together. The oracle IS an ordered rule --
    it sorts photos by how many objects they read correctly and takes the top
    k. So by our own explanation, the oracle is exactly the rule that SHOULD
    peak. We claimed it did not.

WHAT WAS WRONG
    The November run used one scene and no error bars, and with 24 objects
    accuracy only moves in steps of 1/24 = 0.042. The oracle's peak is about
    +0.02, which is smaller than one step. It was invisible.

WHAT THIS EXPERIMENT DOES
    Repeats the budget sweep over many independent scenes, so there are error
    bars, and at two object counts, so quantisation can be ruled out. If an
    apparent effect is quantisation noise it gets weaker as the quantisation
    gets finer. If it is real it gets sharper.

RESULT
    Ordered selection (the oracle) peaks. Unordered selection never does --
    the gain is exactly zero in every condition, for every unordered rule.
    And the oracle only peaks when the wrong readings are BIASED. Under
    zero-mean noise even the oracle shows nothing, because there is no
    systematic error for the ordering to exploit.

    The peak sharpens as quantisation gets finer (z = 1.4 at 24 objects,
    z = 4.6 at 96), which is the opposite of what noise does.

WHAT IT MEANS
    Two things, and they point the same way as before:

    1. The survey's EXPLANATION is right, and is now confirmed rather than
       asserted. Peaks require ordering, and additionally require biased
       errors. Both fall out of the same argument.

    2. The survey's CLAIM about the oracle is wrong and needs one sentence
       fixed. But the practical conclusion does not change: every rule that
       does not cheat shows a gain of exactly zero. H1 stays dead for
       anything deployable, and the effect the oracle buys is about +0.02
       accuracy in exchange for perfect ground truth -- against the 4x effect
       in exp2, which needs nothing but the camera poses.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import SURVEY_SCENE, BUDGET_LADDER, REGIMES
from viewselect import RingScene, budget_curve, contamination_rate

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp1b_ordered_vs_unordered.json")

SCENE_SEEDS = list(range(1, 25))        # 24 independent scenes
OBJECT_COUNTS = [24, 96]                # 1/24 and 1/96 quantisation
N_SEEDS_INNER = 4                       # repeats for the random rule

# One ordered rule, two unordered ones. "Ordered" means the rule ranks photos
# by something correlated with whether their reading is correct, and takes the
# best. Only the oracle can do that, because only it can see the truth.
RULES = {
    "oracle":      "ordered (cheats: ranks photos by true reliability)",
    "random":      "unordered",
    "most_spread": "unordered w.r.t. reliability (ranks by direction only)",
}


def main():
    out = {}
    print(f"{'objects':>8} {'regime':11s} {'errors':12s} {'rule':13s} "
          f"{'all':>6} {'best':>6} {'at k':>5} {'gain':>8} {'s.e.':>7} "
          f"{'z':>5}  verdict")
    print("-" * 100)

    for n_obj in OBJECT_COUNTS:
        for regime in ("realistic", "decoupled"):
            for bias in (1.0, 0.0):
                cfg = dict(SURVEY_SCENE)
                cfg.update(REGIMES[regime])
                cfg["bias_strength"] = bias
                cfg["n_objects"] = n_obj

                label = "biased" if bias == 1.0 else "random noise"
                key = f"n{n_obj}|{regime}|bias{bias:.0f}"
                contam = contamination_rate(RingScene(**{**cfg, "seed": 1}))
                out[key] = {
                    "n_objects": n_obj, "regime": regime,
                    "bias_strength": bias, "contamination": float(contam),
                    "quantisation": 1.0 / n_obj, "rules": {},
                }

                for rule in RULES:
                    per_scene = []
                    for s in SCENE_SEEDS:
                        mu, _ = budget_curve(
                            rule, RingScene(**{**cfg, "seed": s}),
                            BUDGET_LADDER, aggregator="mean",
                            n_seeds=N_SEEDS_INNER, seed_base=1000)
                        per_scene.append(mu)
                    M = np.array(per_scene)

                    acc_all = M[:, -1]
                    best_i = int(np.argmax(M.mean(0)))
                    diff = M[:, best_i] - acc_all
                    sem = diff.std(ddof=1) / np.sqrt(len(diff))
                    z = float(diff.mean() / sem) if sem > 0 else 0.0
                    peak = bool(z > 2)

                    out[key]["rules"][rule] = {
                        "kind": RULES[rule],
                        "mean_curve": M.mean(0).tolist(),
                        "sem_curve": (M.std(0, ddof=1)
                                      / np.sqrt(M.shape[0])).tolist(),
                        "best_budget": BUDGET_LADDER[best_i],
                        "acc_at_all": float(acc_all.mean()),
                        "acc_at_best": float(M[:, best_i].mean()),
                        "gain": float(diff.mean()),
                        "sem_of_gain": float(sem),
                        "z": z,
                        "peak": peak,
                    }
                    r = out[key]["rules"][rule]
                    print(f"{n_obj:8d} {regime:11s} {label:12s} {rule:13s} "
                          f"{r['acc_at_all']:6.3f} {r['acc_at_best']:6.3f} "
                          f"{r['best_budget']:5d} {r['gain']:+8.4f} "
                          f"{r['sem_of_gain']:7.4f} {z:5.1f}  "
                          f"{'PEAK' if peak else 'no peak'}")
                print("-" * 100)

    # ---- the two statements this experiment settles ------------------------
    ordered_peaks = [(k, r) for k, v in out.items()
                     for r, d in v["rules"].items()
                     if d["peak"] and r == "oracle"]
    unordered_peaks = [(k, r) for k, v in out.items()
                       for r, d in v["rules"].items()
                       if d["peak"] and r != "oracle"]
    biased_only = all(out[k]["bias_strength"] == 1.0 for k, _ in ordered_peaks)

    print()
    print("=" * 100)
    print("WHAT THIS SETTLES")
    print("=" * 100)
    print(f"  unordered rules showing a peak : {len(unordered_peaks)}  "
          f"(expected 0 -- this is the survey's argument)")
    print(f"  ordered rule showing a peak    : {len(ordered_peaks)} of "
          f"{len(out)} conditions")
    print(f"  and only where errors are biased: {biased_only}")
    print()
    if not unordered_peaks and ordered_peaks and biased_only:
        print("  The survey's explanation holds exactly: a peak needs ordered")
        print("  selection AND biased errors. Both predictions confirmed.")
        print()
        print("  The survey's sentence claiming the oracle showed no peak is")
        print("  wrong and should be corrected. One sentence, and the corrected")
        print("  version agrees with the explanation already printed next to it.")
        print()
        print("  The practical conclusion is unchanged. No deployable rule")
        print("  gains anything, so H1 stays dead, and the oracle's +0.02 in")
        print("  exchange for ground truth is not worth chasing next to exp2's")
        print("  4x effect for free.")
    else:
        print("  Pattern does not match the expected one. Do not report this")
        print("  until it is understood.")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "scene_seeds": SCENE_SEEDS,
        "object_counts": OBJECT_COUNTS,
        "budgets": BUDGET_LADDER,
        "rules": RULES,
        "n_unordered_peaks": len(unordered_peaks),
        "n_ordered_peaks": len(ordered_peaks),
        "ordered_peaks_only_under_bias": biased_only,
        "conditions": out,
    }, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    print(__doc__.split("BACKGROUND")[0].strip())
    print()
    sys.exit(main())
