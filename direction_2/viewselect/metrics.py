"""How we score things.

Three measures, and it is worth being clear about what each one is for:

  contamination_rate  -- how broken the scene is. A property of the scene, not
                         of any method. We tune it to match what LaGa measured
                         on real data (~50%, 61.9% on a cluttered scene).

  retrieval_accuracy  -- how good a chosen set of photos is. This is the thing
                         selection rules compete on.

  angular_spread      -- how spread out the chosen photos are. This is the
                         EXPLANATION, not the score. It is what lets us say
                         *why* one rule beat another instead of just noting
                         that it did.
"""
import numpy as np

from .aggregators import AGGREGATORS


def contamination_rate(scene):
    """Fraction of visible (photo, object) readings that are wrong.

    LaGa measured about 50% on real scenes and 61.9% on a cluttered one. We
    set our scene to land in that range so the test is about something real.
    """
    visible = scene.visible.sum()
    return 1.0 - (scene.good.sum() / max(visible, 1))


def retrieval_accuracy(scene, views, aggregator="mean"):
    """Label every object using only `views`, and count how many come out right.

    For each object: take the feature each chosen photo reports, combine them
    with the aggregator, then ask which object that combined feature is
    closest to. Correct if it is closest to the object we were actually
    looking at.

    This stands in for "does a text query retrieve the right object".

    An object that none of the chosen photos can see counts as a miss, which
    is deliberate -- a rule that picks photos covering nothing should be
    punished for it.
    """
    agg = AGGREGATORS[aggregator]
    views = np.asarray(views, int)
    correct = 0
    n_eval = 0
    for j in range(scene.n_objects):
        m = scene.visible[views, j]
        if m.sum() == 0:
            n_eval += 1                   # never seen -> a miss
            continue
        f = agg(scene.F[views[m], j], scene.W[views[m], j])
        if np.allclose(f, 0):
            n_eval += 1
            continue
        pred = int(np.argmax(scene.truth @ f))
        correct += (pred == j)
        n_eval += 1
    return correct / max(n_eval, 1)


def angular_spread(angles):
    """How spread out a set of camera directions is, on a 0-to-1 scale.

    Defined as one minus the length of the average direction vector:

        spread = 1 - | mean( e^{i*theta} ) |

      0  -> every photo was taken from the same spot
      1  -> the photos are spread all the way round

    This is the number in the "Spread" column of the survey's table, and it is
    the whole reason we can explain the result. Camera angles come straight out
    of COLMAP on real data, so this costs nothing to compute.
    """
    a = np.asarray(angles, float)
    if a.size == 0:
        return 0.0
    resultant = np.abs(np.mean(np.exp(1j * a)))
    return float(1.0 - resultant)
