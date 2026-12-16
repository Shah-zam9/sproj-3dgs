"""Step 2 of the pipeline: combine the chosen photos' readings into one answer.

Once you have picked which photos to label, each of them reports a feature
vector for an object. You have to turn those several vectors into one. That is
what an aggregator does.

Two of these matter for us:

  weighted_mean   -- what Occam's LGS and LUDVIG do. Average the features,
                     weighted by how much each photo contributed.
  spherical_median -- what VALA does. Take a median on the sphere instead, so
                     a few odd readings get ignored rather than dragging the
                     answer.

Our result on these: the median only helps when the wrong readings are BIASED
(pointing at a particular other object). Under plain random noise it makes no
difference. See experiments/exp3_aggregator_comparison.py.
"""
import numpy as np


def _unit(x, axis=-1, eps=1e-12):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def weighted_mean(feats, weights):
    """Plain weighted average, then rescale to length 1.

    feats   (V, D)  one feature vector per chosen photo
    weights (V,)    how much each photo contributed (the blending weight)
    returns (D,)    unit length
    """
    w = np.asarray(weights, float)
    if w.sum() <= 0:
        return np.zeros(feats.shape[-1])
    return _unit((feats * w[:, None]).sum(0) / w.sum())


def spherical_median(feats, weights, iters=64, eps=1e-9):
    """Weighted geometric median on the unit sphere (the VALA approach).

    Works by Weiszfeld iteration: start at the mean, then repeatedly reweight
    each point by one over its distance to the current estimate. Points far
    away get less say, so a minority of wrong readings cannot drag the answer
    the way they can with a mean.
    """
    X = _unit(np.atleast_2d(feats))
    w = np.asarray(weights, float)
    if w.sum() <= 0:
        return np.zeros(X.shape[-1])
    m = _unit(weighted_mean(X, w))                   # start from the mean
    for _ in range(iters):
        d = np.sqrt(np.maximum(2 - 2 * (X @ m), 0))  # chordal distance
        ww = w / np.maximum(d, eps)
        m_new = _unit((X * ww[:, None]).sum(0) / ww.sum())
        if np.linalg.norm(m_new - m) < 1e-10:
            m = m_new
            break
        m = m_new
    return m


def trimmed_mean(feats, weights, trim=0.25):
    """Throw away the `trim` fraction furthest from the mean, then average.

    A cruder robust estimator than the median. Included so we can say whether
    the median's advantage is about the median specifically or just about
    discarding outliers.
    """
    X = _unit(np.atleast_2d(feats))
    w = np.asarray(weights, float)
    if len(X) < 3 or w.sum() <= 0:
        return weighted_mean(X, w)
    c = weighted_mean(X, w)
    keep = np.argsort(-(X @ c))[: max(1, int(round(len(X) * (1 - trim))))]
    return weighted_mean(X[keep], w[keep])


AGGREGATORS = {
    "mean":              weighted_mean,
    "spherical_median":  spherical_median,
    "trimmed_mean":      trimmed_mean,
}
