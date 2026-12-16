"""Tests for the synthetic scene.

The point of these is that the scene has to be HARD in the specific way real
data is hard. Two earlier versions of it were accidentally easy, and both
times every selection rule scored near 1.000 and the experiment said nothing.
These tests pin the properties that stop that happening again.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import (SURVEY_SCENE, SURVEY_SCENE_CONTAMINATION,
                    SURVEY_SCENE_ACC_ALL_PHOTOS)
from viewselect import RingScene, contamination_rate, retrieval_accuracy


# --- the survey's scene must not drift -------------------------------------

def test_survey_scene_reproduces_exactly():
    """If a refactor changes the random stream, this fails loudly."""
    scene = RingScene(**SURVEY_SCENE)
    c = contamination_rate(scene)
    a = retrieval_accuracy(scene, np.arange(scene.n_views), "mean")
    assert abs(c - SURVEY_SCENE_CONTAMINATION) < 1e-12, \
        f"contamination drifted: {c!r} vs {SURVEY_SCENE_CONTAMINATION!r}"
    assert abs(a - SURVEY_SCENE_ACC_ALL_PHOTOS) < 1e-12, \
        f"all-photo accuracy drifted: {a!r} vs {SURVEY_SCENE_ACC_ALL_PHOTOS!r}"
    print(f"  PASS  the survey's scene still gives {c:.1%} wrong readings "
          f"and {a:.3f} accuracy")


def test_same_seed_gives_the_same_scene():
    a = RingScene(n_views=30, n_objects=8, dim=16, seed=11)
    b = RingScene(n_views=30, n_objects=8, dim=16, seed=11)
    assert np.array_equal(a.W, b.W)
    assert np.array_equal(a.F, b.F)
    assert np.array_equal(a.good, b.good)
    print("  PASS  the same seed gives the same scene")


def test_different_seeds_give_different_scenes():
    a = RingScene(n_views=30, n_objects=8, dim=16, seed=1)
    b = RingScene(n_views=30, n_objects=8, dim=16, seed=2)
    assert not np.array_equal(a.W, b.W)
    print("  PASS  different seeds give different scenes")


# --- the scene must be hard in the right way -------------------------------

def test_contamination_lands_near_what_laga_measured():
    """LaGa measured about 50% wrong, 61.9% on a cluttered scene. If our scene
    is much easier than that, the experiment is not about anything."""
    c = contamination_rate(RingScene(**SURVEY_SCENE))
    assert 0.45 < c < 0.70, f"contamination {c:.1%} is outside LaGa's range"
    print(f"  PASS  contamination {c:.1%} sits in LaGa's measured range")


def test_wrong_readings_point_at_another_real_object():
    """The modelling choice the whole study depends on.

    A wrong reading must name another object in the scene, not emit noise.
    Random noise averages away; a consistent wrong answer does not.
    """
    scene = RingScene(**SURVEY_SCENE)
    # Every object's confuser is a different, real object.
    assert (scene.confuser != np.arange(scene.n_objects)).all(), \
        "an object is its own confuser"
    assert scene.confuser.min() >= 0
    assert scene.confuser.max() < scene.n_objects

    # A wrong direction must be closer to its confuser than to the truth.
    sim_to_confuser = np.einsum(
        "od,od->o", scene.wrong, scene.truth[scene.confuser])
    sim_to_truth = np.einsum("od,od->o", scene.wrong, scene.truth)
    assert (sim_to_confuser > sim_to_truth).all(), \
        "wrong readings do not point at the confuser"
    print("  PASS  wrong readings name another real object, not noise")


def test_semantics_are_decoupled_from_geometry():
    """A photo can have the highest possible coverage weight and still read
    the object wrong. If coverage predicted correctness, coverage-based
    selection would win and there would be no project."""
    scene = RingScene(**SURVEY_SCENE)
    vis = scene.visible
    # Correlation between how much a photo contributes and whether it is right
    w = scene.W[vis].ravel()
    g = scene.good[vis].ravel().astype(float)
    r = float(np.corrcoef(w, g)[0, 1])
    assert abs(r) < 0.6, \
        f"coverage weight predicts correctness too well (r={r:.2f}); " \
        f"the scene is accidentally easy"

    # And concretely: some of the very best-covered photos are still wrong.
    top = np.argsort(-w)[: max(1, len(w) // 20)]     # best 5% by coverage
    frac_wrong = 1.0 - g[top].mean()
    assert frac_wrong > 0.1, \
        f"only {frac_wrong:.0%} of the best-covered readings are wrong; " \
        f"coverage is too good a proxy"
    print(f"  PASS  coverage and correctness are decoupled (r={r:+.2f}, "
          f"{frac_wrong:.0%} of the best-covered readings still wrong)")


def test_bias_knob_changes_the_kind_of_error():
    """bias_strength=0 must give zero-mean noise, =1 a systematic shift.

    On the size of the numbers: the alignment under bias is about +0.16, not
    something near +1. Two layers of noise dilute it. The wrong direction is
    built as unit(truth[confuser] + 0.3 * randn(dim)), and at dim=48 that
    noise term has norm 0.3 * sqrt(48) = 2.08 against a signal of norm 1, so
    wrong[j] only aligns with its confuser at about 0.44. Then each realised
    feature adds noise of norm 0.35 * sqrt(48) = 2.4 on top, which brings it
    to 0.16.

    So the contamination here is biased but noisy, not a clean swap of one
    label for another. That is deliberate and arguably the realistic case.
    What the test pins is the DIRECTION of the effect: under bias the wrong
    readings lean towards the confuser, and without bias they lean nowhere.
    """
    biased = RingScene(**{**SURVEY_SCENE, "bias_strength": 1.0})
    noisy = RingScene(**{**SURVEY_SCENE, "bias_strength": 0.0})

    def mean_wrong_alignment(scene):
        """How much the wrong readings agree with the confuser, on average."""
        bad = scene.visible & ~scene.good
        if bad.sum() == 0:
            return 0.0
        sims = []
        for j in range(scene.n_objects):
            m = bad[:, j]
            if m.sum() == 0:
                continue
            sims.append((scene.F[m, j] @ scene.truth[scene.confuser[j]]).mean())
        return float(np.mean(sims))

    a, b = mean_wrong_alignment(biased), mean_wrong_alignment(noisy)
    assert a > 0.10, f"biased errors do not lean towards the confuser ({a:+.3f})"
    assert abs(b) < 0.05, f"unbiased errors are not zero-mean ({b:+.3f})"
    assert a > 5 * abs(b), "the two conditions are not clearly different"
    print(f"  PASS  bias knob works (leans {a:+.3f} towards the confuser "
          f"under bias, {b:+.3f} without)")


# --- shapes and invariants -------------------------------------------------

def test_shapes_and_ranges():
    scene = RingScene(n_views=25, n_objects=7, dim=12, seed=4)
    assert scene.W.shape == (25, 7)
    assert scene.F.shape == (25, 7, 12)
    assert scene.good.shape == (25, 7)
    assert scene.visible.shape == (25, 7)
    assert scene.view_ang.shape == (25,)
    assert scene.quality.shape == (25,)
    assert (scene.W >= 0).all(), "coverage weights must be non-negative"
    assert (scene.quality >= 0).all() and (scene.quality <= 1).all()
    norms = np.linalg.norm(scene.F, axis=-1)
    assert np.allclose(norms[scene.visible], 1.0), \
        "visible features must be unit length"
    assert np.allclose(norms[~scene.visible], 0.0), \
        "invisible features must be zero"
    print("  PASS  shapes, ranges and feature norms are right")


def test_good_implies_visible():
    scene = RingScene(n_views=40, n_objects=10, dim=16, seed=5)
    assert not (scene.good & ~scene.visible).any(), \
        "a photo reads an object it cannot see"
    assert not (scene.good & scene.blurred[:, None]).any(), \
        "a blurred photo reads something correctly"
    print("  PASS  a correct reading implies the object was visible and sharp")


def test_view_angles_are_sorted_and_in_range():
    scene = RingScene(n_views=50, n_objects=10, dim=16, seed=6)
    assert (np.diff(scene.view_ang) >= 0).all(), "camera angles not sorted"
    assert scene.view_ang.min() >= 0
    assert scene.view_ang.max() <= 2 * np.pi
    print("  PASS  camera angles are sorted and within one turn")


if __name__ == "__main__":
    print("\n=== the survey's scene must not drift ===")
    test_survey_scene_reproduces_exactly()
    test_same_seed_gives_the_same_scene()
    test_different_seeds_give_different_scenes()
    print("\n=== the scene must be hard in the right way ===")
    test_contamination_lands_near_what_laga_measured()
    test_wrong_readings_point_at_another_real_object()
    test_semantics_are_decoupled_from_geometry()
    test_bias_knob_changes_the_kind_of_error()
    print("\n=== shapes and invariants ===")
    test_shapes_and_ranges()
    test_good_implies_visible()
    test_view_angles_are_sorted_and_in_range()
    print("\nall scene tests passed\n")
