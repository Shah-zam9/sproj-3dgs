"""viewselect -- choosing which photos to label in a 3DGS pipeline.

SPROJ direction 2, Muhammad Mohib Waqar (27100331).
CVGL x Kodifly, 2026-27.

The four jobs, one module each:

    ring_scene    builds a synthetic capture where we control the error rate
    selectors     rules for choosing which k photos to label
    aggregators   combining the chosen photos' readings into one answer
    metrics       accuracy, contamination rate, angular spread

    registry      wires a rule to a scene, so experiments stay short

The literature says "view". We say "photo". Same thing: one frame of the
capture, with a known camera pose.
"""

from .ring_scene import RingScene
from .selectors import SELECTORS, DETERMINISTIC, DISPLAY_NAMES
from .aggregators import AGGREGATORS
from .metrics import contamination_rate, retrieval_accuracy, angular_spread
from .registry import select, evaluate, budget_curve

__all__ = [
    "RingScene",
    "SELECTORS", "DETERMINISTIC", "DISPLAY_NAMES",
    "AGGREGATORS",
    "contamination_rate", "retrieval_accuracy", "angular_spread",
    "select", "evaluate", "budget_curve",
]
