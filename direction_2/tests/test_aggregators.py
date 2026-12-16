"""Tests for the ways of combining several photos' readings into one answer.

The interesting one is test_median_beats_mean_only_under_bias. That is the
research claim in miniature: if the wrong readings were plain noise, a mean
would be fine and there would be nothing to fix.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from viewselect.aggregators import (AGGREGATORS, weighted_mean,
                                    spherical_median, trimmed_mean)


def _unit(x):
    return x / np.linalg.norm(x)


# --- basic contract --------------------------------------------------------

def test_all_return_unit_vectors():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 32))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = rng.random(10)
    for name, agg in AGGREGATORS.items():
        out = agg(X, w)
        assert out.shape == (32,), f"{name}: wrong shape"
        assert abs(np.linalg.norm(out) - 1.0) < 1e-9, f"{name}: not unit length"
    print("  PASS  every aggregator returns a unit vector")


def test_zero_weights_give_zero():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5, 16))
    w = np.zeros(5)
    for name, agg in AGGREGATORS.items():
        out = agg(X, w)
        assert np.allclose(out, 0), f"{name}: should return zero, got {out[:3]}"
    print("  PASS  zero weights give a zero vector rather than a crash")


def test_single_input_is_returned_unchanged():
    rng = np.random.default_rng(2)
    x = _unit(rng.normal(size=24))
    for name, agg in AGGREGATORS.items():
        out = agg(x[None, :], np.ones(1))
        assert np.allclose(out, x, atol=1e-7), f"{name}: changed a lone input"
    print("  PASS  a single reading comes back unchanged")


def test_identical_inputs_are_returned_unchanged():
    rng = np.random.default_rng(3)
    x = _unit(rng.normal(size=24))
    X = np.repeat(x[None, :], 7, axis=0)
    for name, agg in AGGREGATORS.items():
        out = agg(X, np.ones(7))
        assert np.allclose(out, x, atol=1e-7), f"{name}: moved off consensus"
    print("  PASS  seven identical readings come back unchanged")


def test_weights_are_respected():
    """A reading with almost all the weight should dominate the mean."""
    a, b = np.zeros(8), np.zeros(8)
    a[0], b[1] = 1.0, 1.0
    out = weighted_mean(np.vstack([a, b]), np.array([1000.0, 1.0]))
    assert out[0] > 0.99, "the heavily weighted reading did not dominate"
    print("  PASS  the weights actually change the answer")


# --- the research claim ----------------------------------------------------

def test_median_beats_mean_only_under_bias():
    """With BIASED wrong readings the median survives. With noise it gains
    nothing. That boundary is the whole reason robust averaging is or is not
    worth using, and it depends on which kind of error the 2D model makes."""
    rng = np.random.default_rng(4)
    D, V, n_bad = 64, 20, 9        # 45% wrong, in LaGa's ballpark
    truth = _unit(rng.normal(size=D))
    confuser = _unit(rng.normal(size=D))

    # (a) biased: every wrong reading points at the same other object
    mean_err, med_err = [], []
    for _ in range(300):
        good = truth + 0.25 * rng.normal(size=(V - n_bad, D))
        bad = confuser + 0.25 * rng.normal(size=(n_bad, D))
        X = np.vstack([good, bad])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        w = np.ones(V)
        mean_err.append(1 - weighted_mean(X, w) @ truth)
        med_err.append(1 - spherical_median(X, w) @ truth)
    m_bias, md_bias = np.mean(mean_err), np.mean(med_err)

    # (b) noise: wrong readings have no preferred direction
    mean_err, med_err = [], []
    for _ in range(300):
        X = truth + 0.6 * rng.normal(size=(V, D))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        w = np.ones(V)
        mean_err.append(1 - weighted_mean(X, w) @ truth)
        med_err.append(1 - spherical_median(X, w) @ truth)
    m_noise, md_noise = np.mean(mean_err), np.mean(med_err)

    gain_bias = 1 - md_bias / m_bias
    gain_noise = 1 - md_noise / m_noise
    print(f"  biased errors : mean {m_bias:.4f}  median {md_bias:.4f}  "
          f"({gain_bias:+.0%})")
    print(f"  random noise  : mean {m_noise:.4f}  median {md_noise:.4f}  "
          f"({gain_noise:+.1%})")
    assert md_bias < m_bias, "median should beat mean under biased errors"
    assert abs(gain_noise) < 0.25, "median should gain little under pure noise"
    assert gain_bias > gain_noise, "the boundary condition has inverted"
    print("  PASS  the median helps under bias and not under noise")


def test_trimmed_mean_also_helps_under_bias():
    """Included so we can say whether the median's advantage is about the
    median specifically, or just about discarding outliers."""
    rng = np.random.default_rng(5)
    D, V, n_bad = 64, 20, 9
    truth = _unit(rng.normal(size=D))
    confuser = _unit(rng.normal(size=D))
    m, t = [], []
    for _ in range(200):
        good = truth + 0.25 * rng.normal(size=(V - n_bad, D))
        bad = confuser + 0.25 * rng.normal(size=(n_bad, D))
        X = np.vstack([good, bad])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        w = np.ones(V)
        m.append(1 - weighted_mean(X, w) @ truth)
        t.append(1 - trimmed_mean(X, w, trim=0.45) @ truth)
    assert np.mean(t) < np.mean(m)
    print(f"  PASS  trimming also beats the mean under bias "
          f"({1 - np.mean(t) / np.mean(m):+.0%}), so the gain is about "
          f"discarding outliers")


def test_median_converges():
    """The Weiszfeld iteration must settle, not oscillate."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(30, 48))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = rng.random(30)
    a = spherical_median(X, w, iters=16)
    b = spherical_median(X, w, iters=256)
    assert np.allclose(a, b, atol=1e-5), "more iterations changed the answer"
    print("  PASS  the median converges well before the iteration cap")


if __name__ == "__main__":
    print("\n=== contract ===")
    test_all_return_unit_vectors()
    test_zero_weights_give_zero()
    test_single_input_is_returned_unchanged()
    test_identical_inputs_are_returned_unchanged()
    test_weights_are_respected()
    print("\n=== the research claim ===")
    test_median_beats_mean_only_under_bias()
    test_trimmed_mean_also_helps_under_bias()
    test_median_converges()
    print("\nall aggregator tests passed\n")
