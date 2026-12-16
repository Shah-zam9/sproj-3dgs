"""Tests for the measures.

angular_spread is the one that matters. It is the number that explains every
result in exp2, so its definition is pinned here against hand-worked cases.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from viewselect import (RingScene, angular_spread, contamination_rate,
                        retrieval_accuracy)


# --- angular spread --------------------------------------------------------

def test_spread_is_zero_when_all_photos_are_from_one_spot():
    assert angular_spread([1.0] * 10) < 1e-12
    assert angular_spread([0.0]) < 1e-12
    print("  PASS  spread is 0 when every photo comes from the same direction")


def test_spread_is_one_for_opposite_and_evenly_spread_directions():
    # Two opposite directions cancel exactly.
    assert abs(angular_spread([0.0, np.pi]) - 1.0) < 1e-12
    # Four directions at the compass points cancel exactly.
    assert abs(angular_spread([0, np.pi / 2, np.pi, 3 * np.pi / 2]) - 1.0) < 1e-12
    # So does a full even ring.
    ring = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    assert abs(angular_spread(ring) - 1.0) < 1e-10
    print("  PASS  spread is 1 for opposite and evenly spread directions")


def test_spread_is_between_zero_and_one():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.uniform(0, 2 * np.pi, rng.integers(1, 40))
        s = angular_spread(a)
        assert -1e-12 <= s <= 1 + 1e-12, f"spread out of range: {s}"
    print("  PASS  spread always lands in [0, 1]")


def test_spread_increases_as_photos_fan_out():
    """A tight cluster must score lower than a wide one."""
    prev = -1.0
    for half_width in (0.01, 0.1, 0.5, 1.0, 2.0, np.pi):
        a = np.linspace(-half_width, half_width, 21)
        s = angular_spread(a)
        assert s > prev, f"spread did not increase at half_width={half_width}"
        prev = s
    print("  PASS  spread rises monotonically as the photos fan out")


def test_spread_does_not_care_where_the_cluster_is():
    """Rotating every camera by the same amount must not change the spread."""
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 1.0, 12)
    base = angular_spread(a)
    for shift in (0.3, 2.0, np.pi, 5.5, 2 * np.pi):
        assert abs(angular_spread(a + shift) - base) < 1e-10
    print("  PASS  spread is unchanged by rotating the whole capture")


def test_spread_handles_the_wrap_point():
    """Photos either side of 0 are close together, not far apart."""
    a = np.array([0.05, 6.23, 0.02, 6.26])      # all within ~0.1 rad of 0
    assert angular_spread(a) < 0.01, "the wrap at 2*pi was mishandled"
    print("  PASS  directions either side of zero count as close together")


def test_spread_of_empty_is_zero():
    assert angular_spread([]) == 0.0
    print("  PASS  an empty selection has spread 0 rather than crashing")


# --- contamination rate ----------------------------------------------------

def test_contamination_is_a_fraction():
    for seed in range(5):
        c = contamination_rate(RingScene(n_views=40, n_objects=10, dim=16,
                                         seed=seed))
        assert 0.0 <= c <= 1.0
    print("  PASS  contamination is always a fraction")


def test_a_wide_window_means_few_wrong_readings():
    """good_window controls how forgiving the scene is, so it must move the
    contamination rate in the expected direction."""
    easy = contamination_rate(RingScene(n_views=60, n_objects=12, dim=16,
                                        good_window=3.0, face_offset=0.0,
                                        blur_frac=0.0, seed=2))
    hard = contamination_rate(RingScene(n_views=60, n_objects=12, dim=16,
                                        good_window=0.3, face_offset=2.0,
                                        blur_frac=0.0, seed=2))
    assert easy < 0.05, f"a very wide window still gives {easy:.0%} wrong"
    assert hard > 0.7, f"a very narrow window only gives {hard:.0%} wrong"
    print(f"  PASS  the window knob works ({easy:.0%} wrong when wide, "
          f"{hard:.0%} when narrow)")


# --- retrieval accuracy ----------------------------------------------------

def test_accuracy_is_a_fraction():
    scene = RingScene(n_views=40, n_objects=10, dim=16, seed=3)
    for k in (1, 5, 40):
        a = retrieval_accuracy(scene, np.arange(k), "mean")
        assert 0.0 <= a <= 1.0
    print("  PASS  accuracy is always a fraction")


def test_a_clean_scene_is_labelled_perfectly():
    """Sanity floor: if no reading is wrong, accuracy must be 1."""
    scene = RingScene(n_views=60, n_objects=12, dim=32, good_window=3.2,
                      face_offset=0.0, blur_frac=0.0, noise=0.02, seed=4)
    assert contamination_rate(scene) < 1e-9, "scene is not actually clean"
    a = retrieval_accuracy(scene, np.arange(scene.n_views), "mean")
    assert a == 1.0, f"a clean scene scored {a:.3f} instead of 1.0"
    print("  PASS  a scene with no wrong readings is labelled perfectly")


def test_unseen_objects_count_against_you():
    """A rule that picks photos covering nothing must be punished, otherwise
    it could score well by abstaining."""
    scene = RingScene(n_views=60, n_objects=12, dim=16, seed=5)
    one = retrieval_accuracy(scene, [0], "mean")
    # A single photo cannot see every object, so it cannot score 1.
    assert one < 1.0
    n_visible = scene.visible[0].sum()
    assert one <= n_visible / scene.n_objects + 1e-12, \
        "objects that were never seen were not counted as misses"
    print(f"  PASS  objects no chosen photo can see count as misses "
          f"(1 photo sees {n_visible}/{scene.n_objects}, scored {one:.3f})")


if __name__ == "__main__":
    print("\n=== angular spread ===")
    test_spread_is_zero_when_all_photos_are_from_one_spot()
    test_spread_is_one_for_opposite_and_evenly_spread_directions()
    test_spread_is_between_zero_and_one()
    test_spread_increases_as_photos_fan_out()
    test_spread_does_not_care_where_the_cluster_is()
    test_spread_handles_the_wrap_point()
    test_spread_of_empty_is_zero()
    print("\n=== contamination rate ===")
    test_contamination_is_a_fraction()
    test_a_wide_window_means_few_wrong_readings()
    print("\n=== retrieval accuracy ===")
    test_accuracy_is_a_fraction()
    test_a_clean_scene_is_labelled_perfectly()
    test_unseen_objects_count_against_you()
    print("\nall metric tests passed\n")
