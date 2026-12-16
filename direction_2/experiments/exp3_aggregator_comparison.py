"""EXPERIMENT 3 -- does a robust average help?

QUESTION
    Once you have picked your photos, each one reports a feature for an object
    and you have to combine them into a single answer. Everyone uses a
    weighted mean. VALA uses a median on the sphere instead, so that odd
    readings get ignored rather than dragging the answer. Does it help?

TWO DIFFERENT QUESTIONS, AND THE SURVEY ONLY ANSWERS ONE
    There are two things "help" can mean, and they do not give the same
    answer:

    Part A -- FEATURE QUALITY. Is the combined feature closer to the truth?
              This is what the survey's +4% and -0.4% figures measure.
              Answer: yes under biased errors, nothing under plain noise.

    Part B -- RETRIEVAL ACCURACY. Does it actually label more objects right?
              Answer: no, essentially nothing either way on this scene.

    Both are reproduced below. The gap between them is the interesting part:
    a better feature does not automatically mean a better label, because
    retrieval only cares which object comes out on top, and nudging a feature
    4% closer to the truth usually does not flip that.

    This is worth saying out loud because the survey's sentence -- "the median
    only helped when the wrong readings pointed at a particular other object
    (+4%)" -- reads as though accuracy improved. It did not. The feature
    improved. That is a fair thing to fix in the wording.

WHY IT STILL MATTERS
    It is a boundary condition, not a tuning result. A mean is the right
    estimator for zero-mean noise and the wrong one for a systematic shift, so
    whether a robust average can help AT ALL depends on which kind of error
    the 2D model makes. LaGa's measurement says the errors are biased. If that
    holds on real features, robust averaging has something to work with. We
    have not checked it on real photos, which is the honest limit here.

    It also says something about our own direction: choosing photos and
    averaging them are two separate fixes for the same problem, so they might
    combine. We have not tested that, which is why the survey says the two
    "could be combined" rather than "should".
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import (SURVEY_SCENE, N_SEEDS, SEED_BASE_TABLE, REGIMES)
from viewselect import RingScene, contamination_rate, evaluate, DISPLAY_NAMES
from viewselect.aggregators import weighted_mean, spherical_median, trimmed_mean

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp3_aggregator_comparison.json")

RULES = ["random", "most_spread", "evenly_spaced", "most_coverage"]
AGGREGATORS = ["mean", "spherical_median", "trimmed_mean"]
BUDGETS = [5, 12, 25, 120]

# What the survey quotes for Part A.
SURVEY_PART_A = {"biased": +0.04, "noise": -0.004}


# ===========================================================================
# Part A -- feature quality. This is what the survey's numbers measure.
# ===========================================================================

def part_a_feature_quality(n_trials=300, dim=64, n_views=20, n_bad=9,
                           noise=0.25, seed=4):
    """How close is the combined feature to the truth?

    Set up directly rather than through the ring scene, so the contamination
    rate and its kind are both exact. 9 of 20 readings wrong is 45%, in the
    range LaGa measured.

    Reported as the reduction in cosine distance to the truth relative to the
    plain mean, which is the +4% / -0.4% in the survey.
    """
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=dim)
    truth /= np.linalg.norm(truth)
    confuser = rng.normal(size=dim)
    confuser /= np.linalg.norm(confuser)

    out = {}
    for kind in ("biased", "noise"):
        errs = {a: [] for a in AGGREGATORS}
        for _ in range(n_trials):
            if kind == "biased":
                good = truth + noise * rng.normal(size=(n_views - n_bad, dim))
                bad = confuser + noise * rng.normal(size=(n_bad, dim))
                X = np.vstack([good, bad])
            else:
                X = truth + 0.6 * rng.normal(size=(n_views, dim))
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            w = np.ones(n_views)
            errs["mean"].append(1 - weighted_mean(X, w) @ truth)
            errs["spherical_median"].append(1 - spherical_median(X, w) @ truth)
            errs["trimmed_mean"].append(
                1 - trimmed_mean(X, w, trim=0.45) @ truth)

        base = float(np.mean(errs["mean"]))
        out[kind] = {
            "cosine_distance": {a: float(np.mean(v)) for a, v in errs.items()},
            "improvement_over_mean": {
                a: float(1 - np.mean(v) / base) for a, v in errs.items()},
            "n_trials": n_trials,
            "contamination": n_bad / n_views if kind == "biased" else None,
        }
    return out


# ===========================================================================
# Part B -- retrieval accuracy on the ring scene.
# ===========================================================================

def part_b_retrieval_accuracy():
    """Does a robust average label more objects correctly? Measured
    end-to-end on the ring scene, across rules and budgets."""
    out = {}
    for bias, label in ((1.0, "biased (names another object)"),
                        (0.0, "random noise (zero mean)")):
        cfg = dict(SURVEY_SCENE)
        cfg.update(REGIMES["realistic"])
        cfg["bias_strength"] = bias
        scene = RingScene(**cfg)

        key = "biased" if bias == 1.0 else "noise"
        out[key] = {"bias_strength": bias, "label": label,
                    "contamination": float(contamination_rate(scene)),
                    "cells": {}}

        print("=" * 88)
        print(f"  WRONG READINGS ARE {label.upper()}   "
              f"({contamination_rate(scene):.0%} wrong)")
        print("=" * 88)
        print(f"{'rule':30s} {'k':>4}  "
              + "  ".join(f"{a:>17s}" for a in AGGREGATORS))
        print("-" * 88)

        for rule in RULES:
            for k in BUDGETS:
                vals = {}
                for agg in AGGREGATORS:
                    vals[agg] = evaluate(rule, scene, k, aggregator=agg,
                                         n_seeds=N_SEEDS,
                                         seed_base=SEED_BASE_TABLE)["accuracy"]
                out[key]["cells"][f"{rule}|{k}"] = vals
                base = vals["mean"]
                print(f"{DISPLAY_NAMES[rule]:30s} {k:>4}  "
                      + "  ".join(f"{vals[a]:7.3f} ({vals[a] - base:+6.3f})"
                                  for a in AGGREGATORS))
        print()
    return out


def main():
    # ---- Part A ------------------------------------------------------------
    print("=" * 88)
    print("PART A -- FEATURE QUALITY. Is the combined feature nearer the truth?")
    print("         This is what the survey's +4% / -0.4% measure.")
    print("=" * 88)
    a = part_a_feature_quality()
    print(f"{'errors are':34s} {'mean':>9} {'median':>9} {'trimmed':>9}   "
          f"{'median vs mean':>15}")
    print("-" * 88)
    for kind in ("biased", "noise"):
        d = a[kind]["cosine_distance"]
        imp = a[kind]["improvement_over_mean"]["spherical_median"]
        print(f"{kind:34s} {d['mean']:9.4f} {d['spherical_median']:9.4f} "
              f"{d['trimmed_mean']:9.4f}   {imp:+15.1%}")
    print()
    for kind, want in (("biased", SURVEY_PART_A["biased"]),
                       ("noise", SURVEY_PART_A["noise"])):
        got = a[kind]["improvement_over_mean"]["spherical_median"]
        ok = abs(got - want) < 0.015
        print(f"  {'OK  ' if ok else 'NOTE'}  survey quotes {want:+.1%} for "
              f"{kind}, we get {got:+.1%}")
    print()

    # ---- Part B ------------------------------------------------------------
    print("=" * 88)
    print("PART B -- RETRIEVAL ACCURACY. Does it label more objects right?")
    print("=" * 88)
    b = part_b_retrieval_accuracy()

    print("=" * 88)
    print("MEDIAN MINUS MEAN IN ACCURACY, AVERAGED OVER EVERY RULE AND BUDGET")
    print("=" * 88)
    summary = {}
    for key, blk in b.items():
        for agg in AGGREGATORS:
            if agg == "mean":
                continue
            deltas = [c[agg] - c["mean"] for c in blk["cells"].values()]
            summary[f"{key}|{agg}"] = float(np.mean(deltas))
            print(f"  {blk['label']:32s} {agg:18s} {np.mean(deltas):+.4f}")
    print()

    # ---- what the two parts together say -----------------------------------
    feat_gain = a["biased"]["improvement_over_mean"]["spherical_median"]
    acc_gain = summary["biased|spherical_median"]
    print("=" * 88)
    print("CONCLUSION")
    print("=" * 88)
    print(f"  Under biased errors the median makes the combined feature "
          f"{feat_gain:+.1%} closer")
    print(f"  to the truth, and changes retrieval accuracy by {acc_gain:+.4f}.")
    print()
    print("  Both are real. A better feature is not a better label, because")
    print("  retrieval only cares which object comes out on top, and a few")
    print("  percent of extra alignment rarely flips that.")
    print()
    print("  So: the survey's +4% is a feature-quality result and should be")
    print("  described as one. Robust averaging is worth keeping as a")
    print("  component, but on this scene it is not where the accuracy is.")
    print("  The accuracy is in which photos you pick (exp2).")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "scene": {**SURVEY_SCENE, **REGIMES["realistic"]},
        "rules": RULES, "aggregators": AGGREGATORS, "budgets": BUDGETS,
        "n_seeds": N_SEEDS,
        "part_a_feature_quality": a,
        "part_b_retrieval_accuracy": b,
        "part_b_median_minus_mean": summary,
        "survey_part_a_reference": SURVEY_PART_A,
    }, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    print(__doc__.split("QUESTION")[0].strip())
    print()
    sys.exit(main())
