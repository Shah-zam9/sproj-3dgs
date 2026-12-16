"""One function that runs any selection rule on any scene.

Why this exists: the rules need different information. Most need only W.
pick_most_spread needs the camera angles. pick_oracle needs the ground truth.
pick_sharpest needs the per-photo quality.

Rather than make every rule take every argument, this module wires the right
information to the right rule. So experiment scripts can say

    select("most_spread", scene, k=5)

and not care what each rule happens to need.
"""
import numpy as np

from .selectors import SELECTORS, DETERMINISTIC
from .metrics import retrieval_accuracy, angular_spread


def select(name, scene, k, rng=None, use_quality=True):
    """Run selection rule `name` on `scene` and return k photo indices."""
    if name not in SELECTORS:
        raise KeyError(f"unknown rule {name!r}. "
                       f"Available: {sorted(SELECTORS)}")
    rule = SELECTORS[name]
    return rule(
        scene.W, int(k),
        rng=rng,
        quality=scene.quality if use_quality else None,
        view_dirs=scene.view_ang,     # from COLMAP on real data
        good=scene.good,              # oracle only
    )


def evaluate(name, scene, k, aggregator="mean", n_seeds=24, seed_base=1000,
             use_quality=True):
    """Run a rule at budget k and report accuracy, spread, and the spread.

    Rules with no randomness are run once. Random ones are averaged over
    n_seeds repeats, with fixed seeds so the result is reproducible.

    Returns a dict with:
        accuracy          mean retrieval accuracy
        accuracy_std      spread across seeds (0 for deterministic rules)
        spread            angular spread of the chosen photos, averaged over
                          the same repeats as the accuracy. Use this one.
        spread_first_draw angular spread of the FIRST repeat only.

    Why both spreads: the script that produced the survey's table averaged the
    accuracy over 24 repeats but took the spread from the first repeat only.
    For the random rule that is 0.573 instead of 0.613. It does not change any
    conclusion -- random is around 0.6 either way, against 0.018 for coverage
    -- but the survey quotes the first-draw value, so we keep both so the
    submitted table stays reproducible and the discrepancy stays visible.
    Deterministic rules run once, so for them the two are identical.
    """
    repeats = 1 if name in DETERMINISTIC else n_seeds
    accuracies, spreads, first_views = [], [], None

    for r in range(repeats):
        rng = np.random.default_rng(seed_base + r)
        views = select(name, scene, k, rng=rng, use_quality=use_quality)
        if first_views is None:
            first_views = np.asarray(views)
        accuracies.append(retrieval_accuracy(scene, views, aggregator))
        spreads.append(angular_spread(scene.view_ang[np.asarray(views, int)]))

    return {
        "accuracy": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "spread": float(np.mean(spreads)),
        "spread_first_draw": float(spreads[0]),
        "n_runs": repeats,
        "views": first_views.tolist(),
    }


def budget_curve(name, scene, budgets, aggregator="mean", n_seeds=24,
                 seed_base=1000, use_quality=True):
    """Accuracy at each budget in `budgets`. Returns (means, stds)."""
    means, stds = [], []
    for k in budgets:
        r = evaluate(name, scene, k, aggregator=aggregator, n_seeds=n_seeds,
                     seed_base=seed_base, use_quality=use_quality)
        means.append(r["accuracy"])
        stds.append(r["accuracy_std"])
    return np.array(means), np.array(stds)
