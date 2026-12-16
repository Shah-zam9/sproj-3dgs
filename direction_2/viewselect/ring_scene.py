"""The synthetic scene: a ring of cameras looking at a ring of objects.

WHY A SYNTHETIC SCENE AT ALL
----------------------------
We wanted to know whether picking a small set of photos could beat using all
of them. On real data we cannot answer that, because we cannot control how
often the 2D model reads an object wrong. Here we set that error rate on
purpose, so the answer is about the idea and not about one dataset.

WHAT IT MODELS
--------------
Objects sit at angles around a scene. Cameras sit at angles too. Each object
has a "readable face" pointing in some direction, and a camera only reads the
object correctly if it is looking at that face. Outside that window the
reading is wrong.

The passport example from LaGa: photographed from the front it is clearly a
passport. From the back it is a dark rectangle, and the 2D model calls it
something else.

THE ONE MODELLING CHOICE THAT MATTERS
-------------------------------------
A wrong reading is NOT random noise. It points at ANOTHER REAL OBJECT in the
same scene (`self.confuser`). This matters because random noise averages away
and a consistent wrong answer does not. If we had modelled wrong readings as
noise, every selection rule would have looked fine and there would be no
project here.

The second choice that matters: an object's readable face is decoupled from
where the cameras are (`face_offset`). So a camera can be close, sharp and
dead-on, and still read the object wrong. That decoupling is the reason
coverage alone cannot tell you whether a photo is useful.
"""
import numpy as np


def _unit(x, axis=-1, eps=1e-12):
    """Scale vectors to length 1. CLIP features live on the unit sphere."""
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


class RingScene:
    """A capture of `n_objects` objects from `n_views` camera positions.

    Parameters
    ----------
    n_views : int
        How many photos the capture contains.
    n_objects : int
        How many objects we will try to retrieve.
    dim : int
        Length of a feature vector. Stands in for a CLIP embedding.
    good_window : float
        Half-width in radians of the angular window inside which a camera
        reads an object correctly. Smaller window -> more wrong readings.
    noise : float
        Isotropic noise added to every feature.
    bias_strength : float in [0, 1]
        1.0 -> a wrong reading names another real object in the scene (biased).
        0.0 -> a wrong reading is pure random noise (zero-mean).
        This is the knob that decides whether robust averaging can help.
    blur_frac : float
        Fraction of photos that are globally bad, wrong for every object.
    face_offset : float
        Standard deviation, in radians, of how far an object's readable face
        sits from the object's own position. 0 means coverage fully predicts
        whether a reading is correct. Large means it predicts nothing.
    seed : int

    Attributes you will actually use
    --------------------------------
    W : (n_views, n_objects)
        How much each photo contributes to each object. This is the quantity
        the 3DGS renderer already produces for free (the blending weight), so
        a selection rule that uses only W costs nothing extra to run.
    F : (n_views, n_objects, dim)
        The feature each photo reports for each object.
    good : (n_views, n_objects) bool
        Ground truth: is this photo's reading of this object correct? Only the
        oracle rule is allowed to look at this.
    view_ang : (n_views,)
        Camera angles. On real data this comes out of COLMAP.
    visible : (n_views, n_objects) bool
        Is the object in frame at all.
    quality : (n_views,)
        Per-photo sharpness in [0, 1].
    """

    def __init__(self, n_views=120, n_objects=24, dim=48, good_window=0.9,
                 noise=0.35, bias_strength=1.0, blur_frac=0.15,
                 face_offset=1.0, seed=7):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.n_views, self.n_objects, self.dim = n_views, n_objects, dim
        self.bias_strength = bias_strength
        self.good_window = good_window
        self.face_offset = face_offset

        # --- geometry: where the objects and cameras are -------------------
        self.obj_ang = rng.uniform(0, 2 * np.pi, n_objects)
        self.view_ang = np.sort(rng.uniform(0, 2 * np.pi, n_views))

        # --- semantics: what each object truly is --------------------------
        self.truth = _unit(rng.normal(size=(n_objects, dim)))

        # Each object has a confuser: the other object it gets mistaken for
        # when read from the wrong side. Not noise, another real thing.
        self.confuser = np.array(
            [rng.choice([x for x in range(n_objects) if x != j])
             for j in range(n_objects)])
        self.wrong = _unit(self.truth[self.confuser]
                           + 0.3 * rng.normal(size=(n_objects, dim)))

        # --- capture quality: some photos are just bad ---------------------
        self.quality = np.ones(n_views)
        bad = rng.choice(n_views, int(blur_frac * n_views), replace=False)
        self.quality[bad] = rng.uniform(0.05, 0.35, len(bad))
        self.blurred = np.zeros(n_views, bool)
        self.blurred[bad] = True

        # --- who can see what, and how strongly ---------------------------
        d = np.abs(self.view_ang[:, None] - self.obj_ang[None, :])
        d = np.minimum(d, 2 * np.pi - d)              # wrap around the ring
        self.ang_dist = d
        self.visible = d < (np.pi / 2)                # in frame at all

        # W is the renderer's blending weight: how much this photo contributes
        # to this object. Blur reduces the contribution.
        self.W = np.where(self.visible, np.cos(d).clip(0, None), 0.0)
        self.W *= self.quality[:, None]

        # --- which readings are correct, decoupled from the geometry -------
        # The readable face does NOT point at the cameras. A photo can have
        # the highest possible W and still be looking at the back of the
        # passport.
        self.face_ang = self.obj_ang + rng.normal(0, face_offset, n_objects)
        s = np.abs(self.view_ang[:, None] - self.face_ang[None, :])
        s = np.minimum(s, 2 * np.pi - s)
        self.sem_dist = s

        self.good = (self.visible
                     & (s < good_window)
                     & (~self.blurred[:, None]))

        # --- realise the features -----------------------------------------
        F = np.zeros((n_views, n_objects, dim))
        for i in range(n_views):
            for j in range(n_objects):
                if not self.visible[i, j]:
                    continue
                if self.good[i, j]:
                    base = self.truth[j]
                else:
                    # NOTE: the rng.normal call is evaluated even when
                    # bias_strength == 1.0 and its coefficient is zero. Keep
                    # it that way -- removing it changes the random stream and
                    # the saved survey numbers stop reproducing.
                    base = (bias_strength * self.wrong[j]
                            + (1 - bias_strength) * _unit(rng.normal(size=dim)))
                F[i, j] = _unit(base + noise * rng.normal(size=dim))
        self.F = F

    def __repr__(self):
        return (f"RingScene({self.n_views} photos, {self.n_objects} objects, "
                f"face_offset={self.face_offset}, "
                f"good_window={self.good_window})")
