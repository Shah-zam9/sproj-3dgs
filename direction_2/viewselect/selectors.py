"""Step 1 of the pipeline: rules for choosing which photos to label.

This is the module the whole project is about. Every rule answers the same
question -- "given a capture of N photos, which k of them should I spend the
2D model on?" -- and they all have the same shape:

    rule(W, k, **extras) -> array of k photo indices

W[i, j] is how much photo i contributes to object j. It is the renderer's own
blending weight, so any rule that uses only W is free to run.

THE RULES, GROUPED BY WHERE THEY COME FROM
------------------------------------------
What the literature actually does:
    pick_evenly_spaced      every Nth photo. Most papers, unstated.
    pick_most_coverage      photos whose objects fill the most area.
                            OVO-SLAM's mask-area heuristic, generalised.
    pick_sharpest           photos that are least blurry.

Standard subset-selection machinery:
    pick_greedy_facility    classic facility location. Used in video frame
                            selection.
    pick_greedy_saturated   saturated coverage: past "enough" views of an
                            object, more views of it add nothing.

Ours:
    pick_most_spread        maximise the number of distinct directions each
                            object is seen from.

Not a real rule, an upper bound:
    pick_oracle             cheats by reading the ground truth. Only there to
                            check whether a perfect reliability signal would
                            even help.

Kept on purpose for the record:
    pick_greedy_saturated_buggy  our first version, with the threshold set
                            wrong. See exp4_threshold_bug.py.
"""
import heapq

import numpy as np


# ===========================================================================
# What the literature does
# ===========================================================================

def pick_evenly_spaced(W, k, **_):
    """Every Nth photo along the capture. What most papers do without saying so."""
    n_views = W.shape[0]
    return np.unique(np.linspace(0, n_views - 1, k).round().astype(int))


def pick_at_random(W, k, rng=None, **_):
    """Uniformly at random, without replacement. The honest baseline."""
    rng = np.random.default_rng() if rng is None else rng
    return rng.choice(W.shape[0], size=k, replace=False)


def pick_most_coverage(W, k, **_):
    """The photos that see the most of the scene.

    OVO-SLAM scored views by 2D mask area and kept the top ones. This is that
    idea generalised: total contribution per photo, summed over all objects.

    This is the obvious rule, and in our test it is the WORST rule. It is the
    0.125 row of the survey's table. The reason is in exp2: it picks photos
    that are all bunched in one place.
    """
    return np.argsort(-W.sum(1))[:k]


def pick_sharpest(W, k, quality=None, rng=None, **_):
    """The least blurry photos. Falls back to random if no quality is given."""
    if quality is None:
        return pick_at_random(W, k, rng=rng)
    return np.argsort(-np.asarray(quality))[:k]


# ===========================================================================
# Greedy machinery
# ===========================================================================

def _lazy_greedy(value_fn, n_views, k):
    """Greedy selection with lazy evaluation (the CELF trick).

    All the objectives below are monotone submodular, which means adding a
    photo to a bigger set can never help more than adding it to a smaller one.
    Two consequences:

      1. Plain greedy is guaranteed to reach at least (1 - 1/e) = 63.2% of the
         best possible subset. That is the theoretical grounding our
         supervisors asked for, and tests/test_selectors.py checks it against
         brute force.

      2. A photo's gain can only ever shrink as the set grows, so a stale
         score that is still the best score is provably still the best choice.
         That lets us skip most re-evaluations, which is 10-100x faster.
    """
    selected, current_value = [], 0.0
    heap = []
    for i in range(n_views):
        heapq.heappush(heap, (-value_fn([i]), i, 0))

    while len(selected) < k and heap:
        neg_gain, i, stamp = heapq.heappop(heap)
        if stamp == len(selected):          # score is fresh -> it is the best
            selected.append(i)
            current_value = value_fn(selected)
        else:                               # stale -> recompute and requeue
            gain = value_fn(selected + [i]) - current_value
            heapq.heappush(heap, (-gain, i, len(selected)))
    return np.array(selected, dtype=int)


def pick_greedy_facility(W, k, **_):
    """Facility location: maximise sum over objects of the best single photo.

    F(S) = sum_j  max_{i in S} W[i, j]

    Standard in video frame selection. Rewards having at least one good photo
    of everything.
    """
    def value(S):
        return W[list(S)].max(0).sum() if S else 0.0
    return _lazy_greedy(value, W.shape[0], k)


def pick_greedy_saturated(W, k, n_enough=3.0, **_):
    """Saturated coverage: past "enough" coverage of an object, stop caring.

    F(S) = sum_j  min( sum_{i in S} W[i, j],  tau_j )

    The cap tau_j is what makes this different from plain coverage. Without it
    the rule just piles up coverage on whatever is easiest to see.

    tau_j = n_enough * max_i W[i, j]

    i.e. "roughly n_enough photos as good as the single best photo of this
    object is enough". Setting the cap PER OBJECT is the fix described in the
    survey. The broken version is below.
    """
    tau = n_enough * W.max(0)

    def value(S):
        return float(np.minimum(W[list(S)].sum(0), tau).sum()) if S else 0.0
    return _lazy_greedy(value, W.shape[0], k)


def pick_greedy_saturated_buggy(W, k, tau_frac=0.5, **_):
    """Our first version of the saturated rule, kept so the bug is on record.

    The cap was set as a fraction of what ALL the photos together give:

        tau_j = tau_frac * sum_i W[i, j]        <-- wrong

    At a small budget that total is never approached, so the cap never binds,
    min() never clips anything, and the objective quietly collapses into
    "maximise total coverage mass" -- i.e. it becomes pick_most_coverage, the
    worst rule in the table.

    It is worth knowing beyond our own code: any published method that sets a
    saturation threshold as a fraction of the full-data total has the same
    latent failure, and it is invisible unless you check the budget range
    where the cap is supposed to bite.

    exp4_threshold_bug.py demonstrates this.
    """
    tau = tau_frac * W.sum(0)

    def value(S):
        return float(np.minimum(W[list(S)].sum(0), tau).sum()) if S else 0.0
    return _lazy_greedy(value, W.shape[0], k)


# ===========================================================================
# Ours
# ===========================================================================

def fibonacci_directions(n):
    """n roughly evenly spaced directions on the unit sphere.

    The Fibonacci spiral. Used as reference directions for binning 3-D
    viewing directions, because it has no privileged axis -- unlike
    latitude/longitude bins, which crowd at the poles and need an "up".
    """
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)              # polar angle
    theta = np.pi * (1 + 5 ** 0.5) * i          # golden-angle azimuth
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def sphere_bins(dirs, n_bins):
    """Assign each 3-D direction to its nearest reference direction.

    What this does and does not guarantee. The reference directions are
    spread evenly over the sphere, so NO AXIS IS PRIVILEGED -- unlike
    latitude/longitude bins, which crowd at the poles and need someone to
    declare which way is up. It is not exactly rotation invariant: with a
    fixed reference set, rotating the capture moves some directions across a
    bin boundary (measured at about 85% of pairs keeping their grouping under
    a random rotation). Exact invariance would need an objective that is not
    submodular, which would cost the (1 - 1/e) guarantee, so this is the
    trade we take. Bin count is a knob; exp6 reports sensitivity to it.
    """
    d = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    refs = fibonacci_directions(n_bins)
    return np.argmax(d @ refs.T, axis=1)


def pick_most_spread(W, k, view_dirs=None, n_bins=8, **_):
    """Maximise the number of distinct DIRECTIONS each object is seen from.

    The idea, which came out of exp2: an object only reads correctly from a
    limited range of angles. Photos chosen for coverage end up bunched in one
    place, so they all look at every object from nearly the same side. When
    they are wrong, they are wrong TOGETHER -- and averaging cannot repair
    errors that agree with each other.

    So instead of rewarding how much an object is covered, reward covering it
    from directions we have not used yet.

    Implementation: chop the circle into n_bins directions and count distinct
    (object, direction-bin) pairs covered. That is a coverage function over
    pairs, so it is still monotone submodular and greedy keeps the (1 - 1/e)
    guarantee.

    view_dirs : (N,) camera angles in radians for a 2-D ring, or (N, 3) unit
                forward vectors for real poses. On real data these come
                straight out of COLMAP, which is the point -- no classifier,
                no training, no per-site tuning.

    On binning in 3-D: an earlier version flattened (N, 3) directions to an
    azimuth with arctan2(y, x), which silently assumes the world's up-axis is
    Z. Real captures do not agree on that, and on a handheld orbit it put
    "looking up" in the same bin as "looking sideways" and made this rule pick
    WORSE than random. Directions are now binned on the sphere against
    roughly-uniform reference directions, which has no privileged axis. The
    1-D path is untouched, so the synthetic ring's numbers do not move.
    """
    n_views, n_objects = W.shape
    if view_dirs is None:
        raise ValueError("pick_most_spread needs view_dirs (the camera angles)")

    a = np.asarray(view_dirs, float)
    if a.ndim == 2:
        bin_of = sphere_bins(a, n_bins)
    else:
        bin_of = ((a % (2 * np.pi)) / (2 * np.pi) * n_bins).astype(int) % n_bins

    visible = W > 0

    def value(S):
        if not S:
            return 0.0
        seen = np.zeros((n_objects, n_bins), bool)
        for i in S:
            seen[visible[i], bin_of[i]] = True
        return float(seen.sum())
    return _lazy_greedy(value, n_views, k)


# ===========================================================================
# Upper bound, not a usable rule
# ===========================================================================

def pick_oracle(W, k, good=None, **_):
    """Cheats: picks the photos that genuinely read the most objects correctly.

    Not deployable, and not meant to be. It answers one question: if you had a
    perfect signal for which photos are individually reliable, would that be
    enough?

    Our answer was no. The oracle loses to pick_most_spread, because photos
    that each read an object well sit next to each other and therefore repeat
    the same information. That single comparison is the strongest result we
    have, because it says the problem is not "find the good photos" but "find
    photos that disagree about where they are standing".
    """
    if good is None:
        raise ValueError("pick_oracle needs the ground-truth `good` mask")
    return np.argsort(-good.sum(1))[:k]


# ===========================================================================
# Name -> function. Used by registry.select().
# ===========================================================================

SELECTORS = {
    "evenly_spaced":    pick_evenly_spaced,
    "random":           pick_at_random,
    "most_coverage":    pick_most_coverage,
    "sharpest":         pick_sharpest,
    "greedy_facility":  pick_greedy_facility,
    "greedy_saturated": pick_greedy_saturated,
    "saturated_buggy":  pick_greedy_saturated_buggy,
    "most_spread":      pick_most_spread,
    "oracle":           pick_oracle,
}

# Rules whose answer never changes, so running them once is enough.
DETERMINISTIC = {
    "evenly_spaced", "most_coverage", "sharpest", "greedy_facility",
    "greedy_saturated", "saturated_buggy", "most_spread", "oracle",
}

# How each rule is labelled in the survey's table and in the figures.
DISPLAY_NAMES = {
    "evenly_spaced":    "Every Nth photo",
    "random":           "Picked at random",
    "most_coverage":    "Most of the scene covered",
    "sharpest":         "Sharpest photos",
    "greedy_facility":  "Facility location (greedy)",
    "greedy_saturated": "Saturated coverage (greedy)",
    "saturated_buggy":  "Saturated coverage, buggy threshold",
    "most_spread":      "Spread of viewing directions",
    "oracle":           "Told the right answer in advance",
}
