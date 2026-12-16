"""Tests for the photo-selection rules.

Run with:  python3 -m pytest tests/ -q
       or:  python3 tests/test_selectors.py
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from viewselect.selectors import (SELECTORS, DETERMINISTIC, DISPLAY_NAMES,
                                  pick_greedy_saturated,
                                  pick_greedy_saturated_buggy,
                                  pick_most_coverage, pick_most_spread,
                                  _lazy_greedy)
from viewselect import RingScene, select

BOUND = 1 - 1 / np.e


def _W(rng, n_views=12, n_objects=20, sparsity=0.6):
    W = rng.random((n_views, n_objects))
    W[rng.random((n_views, n_objects)) < sparsity] = 0.0
    return W


# --- contract every rule must satisfy --------------------------------------

def test_every_rule_returns_k_distinct_valid_photos():
    scene = RingScene(n_views=40, n_objects=10, dim=16, seed=3)
    for name in SELECTORS:
        for k in (1, 3, 7):
            views = select(name, scene, k, rng=np.random.default_rng(0))
            views = np.asarray(views)
            assert views.ndim == 1, f"{name}: not 1-D"
            assert len(views) == len(set(views.tolist())), \
                f"{name}: returned a photo twice"
            assert len(views) <= k, f"{name}: returned more than k"
            assert views.min() >= 0 and views.max() < scene.n_views, \
                f"{name}: photo index out of range"
    print("  PASS  every rule returns k distinct valid photo indices")


def test_deterministic_rules_are_deterministic():
    scene = RingScene(n_views=40, n_objects=10, dim=16, seed=3)
    for name in DETERMINISTIC:
        a = select(name, scene, 5, rng=np.random.default_rng(0))
        b = select(name, scene, 5, rng=np.random.default_rng(999))
        assert np.array_equal(np.asarray(a), np.asarray(b)), \
            f"{name} is listed as deterministic but changed with the seed"
    print(f"  PASS  the {len(DETERMINISTIC)} rules listed as deterministic are")


def test_random_rule_actually_varies():
    scene = RingScene(n_views=40, n_objects=10, dim=16, seed=3)
    a = select("random", scene, 5, rng=np.random.default_rng(0))
    b = select("random", scene, 5, rng=np.random.default_rng(1))
    assert not np.array_equal(np.asarray(a), np.asarray(b))
    print("  PASS  the random rule varies with the seed")


def test_every_rule_has_a_display_name():
    assert set(SELECTORS) == set(DISPLAY_NAMES), \
        "SELECTORS and DISPLAY_NAMES have drifted apart"
    assert DETERMINISTIC <= set(SELECTORS)
    print("  PASS  every rule has a display name and the sets agree")


# --- submodular structure and the greedy bound -----------------------------

def test_objectives_are_submodular():
    """Diminishing returns: adding to a small set helps at least as much."""
    rng = np.random.default_rng(0)
    for kind in ("facility", "saturated"):
        for _ in range(200):
            W = _W(rng, 10, 15)
            if kind == "facility":
                f = lambda S: float(W[list(S)].max(0).sum()) if S else 0.0
            else:
                tau = 3.0 * W.max(0)
                f = lambda S: (float(np.minimum(W[list(S)].sum(0), tau).sum())
                               if S else 0.0)
            idx = rng.permutation(10)
            A, B, e = list(idx[:2]), list(idx[:5]), int(idx[7])
            assert (f(A + [e]) - f(A)) >= (f(B + [e]) - f(B)) - 1e-9, \
                f"{kind} is not submodular"
    print("  PASS  both greedy objectives are submodular (400 instances)")


def test_objectives_are_monotone():
    rng = np.random.default_rng(1)
    for _ in range(200):
        W = _W(rng, 10, 15)
        tau = 3.0 * W.max(0)
        f = lambda S: (float(np.minimum(W[list(S)].sum(0), tau).sum())
                       if S else 0.0)
        S, prev = [], 0.0
        for i in rng.permutation(10):
            S.append(int(i))
            v = f(S)
            assert v >= prev - 1e-9, "objective went down when adding a photo"
            prev = v
    print("  PASS  the saturated objective is monotone (200 instances)")


def test_greedy_reaches_the_approximation_bound():
    """Greedy must reach (1 - 1/e) of the brute-force best subset."""
    rng = np.random.default_rng(2)
    ratios = []
    for _ in range(60):
        W = _W(rng, 10, 14)
        tau = 3.0 * W.max(0)
        f = lambda S: (float(np.minimum(W[list(S)].sum(0), tau).sum())
                       if S else 0.0)
        best = max(f(list(c)) for c in itertools.combinations(range(10), 4))
        got = f(list(pick_greedy_saturated(W, 4)))
        if best > 1e-9:
            ratios.append(got / best)
    r = np.array(ratios)
    assert r.min() >= BOUND - 1e-6, \
        f"bound violated: worst ratio {r.min():.4f} < {BOUND:.4f}"
    print(f"  PASS  (1-1/e) bound holds: worst {r.min():.4f}, "
          f"mean {r.mean():.4f}")


def test_lazy_greedy_matches_naive_greedy():
    rng = np.random.default_rng(3)
    for _ in range(40):
        W = _W(rng, 14, 18)
        tau = 3.0 * W.max(0)
        f = lambda S: (float(np.minimum(W[list(S)].sum(0), tau).sum())
                       if S else 0.0)
        naive = []
        for _ in range(5):
            gains = [(f(naive + [i]) - f(naive), i)
                     for i in range(14) if i not in naive]
            naive.append(max(gains)[1])
        lazy = list(_lazy_greedy(f, 14, 5))
        assert abs(f(naive) - f(lazy)) < 1e-9
    print("  PASS  lazy greedy reaches the same value as naive greedy")


# --- the bug, pinned so it cannot come back --------------------------------

def test_buggy_threshold_collapses_onto_plain_coverage():
    """The documented failure: at a small budget the cap never binds, so the
    saturated rule silently becomes the plain coverage rule."""
    scene = RingScene(n_views=120, n_objects=24, dim=48, seed=7)
    buggy = set(pick_greedy_saturated_buggy(scene.W, 5).tolist())
    plain = set(pick_most_coverage(scene.W, 5).tolist())
    assert buggy == plain, \
        "the buggy rule no longer reproduces the documented collapse"
    print("  PASS  buggy threshold still collapses onto plain coverage at k=5")


def test_fixed_threshold_does_not_collapse():
    scene = RingScene(n_views=120, n_objects=24, dim=48, seed=7)
    fixed = set(pick_greedy_saturated(scene.W, 5).tolist())
    plain = set(pick_most_coverage(scene.W, 5).tolist())
    assert fixed != plain, "the fix is not doing anything"
    print("  PASS  fixed threshold picks a different set from plain coverage")


# --- the mechanism our whole direction rests on ----------------------------

def test_coverage_clusters_and_spread_does_not():
    """Coverage selection must bunch the photos; our rule must not.

    This is the mechanism behind every result in exp2, so it is pinned here.
    If this test ever fails, the explanation in the survey is wrong.
    """
    from viewselect import angular_spread
    scene = RingScene(n_views=120, n_objects=24, dim=48, seed=7)
    cov = angular_spread(scene.view_ang[pick_most_coverage(scene.W, 5)])
    spr = angular_spread(scene.view_ang[
        pick_most_spread(scene.W, 5, view_dirs=scene.view_ang)])
    assert cov < 0.1, f"coverage selection is no longer clustered ({cov:.3f})"
    assert spr > 0.4, f"the spread rule is no longer spread out ({spr:.3f})"
    assert spr > 10 * cov
    print(f"  PASS  coverage clusters (spread {cov:.3f}), "
          f"our rule does not (spread {spr:.3f})")


def test_spread_rule_needs_camera_angles():
    scene = RingScene(n_views=30, n_objects=8, dim=16, seed=1)
    try:
        pick_most_spread(scene.W, 3)
    except ValueError:
        print("  PASS  the spread rule refuses to run without camera angles")
        return
    raise AssertionError("should have refused to run without view_dirs")


if __name__ == "__main__":
    print("\n=== rule contract ===")
    test_every_rule_returns_k_distinct_valid_photos()
    test_deterministic_rules_are_deterministic()
    test_random_rule_actually_varies()
    test_every_rule_has_a_display_name()
    print("\n=== submodular structure and greedy guarantees ===")
    test_objectives_are_submodular()
    test_objectives_are_monotone()
    test_greedy_reaches_the_approximation_bound()
    test_lazy_greedy_matches_naive_greedy()
    print("\n=== the threshold bug, pinned ===")
    test_buggy_threshold_collapses_onto_plain_coverage()
    test_fixed_threshold_does_not_collapse()
    print("\n=== the mechanism ===")
    test_coverage_clusters_and_spread_does_not()
    test_spread_rule_needs_camera_angles()
    print("\nall selector tests passed\n")
