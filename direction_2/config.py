"""The one place where experiment settings live.

Everything in experiments/ imports from here, so there is exactly one
definition of "the scene we ran our tests on". If you change a number here,
every experiment changes with it and the results stay comparable.

SURVEY_SCENE is the exact configuration that produced the numbers printed in
the SOA survey (Section 5.2). It was recovered by matching the saved
contamination rate and all-photos accuracy to 15 decimal places, so running
exp2 reproduces the survey's table row for row.
"""

# ---------------------------------------------------------------------------
# The scene used for every result in the SOA survey, Section 5.2.
# ---------------------------------------------------------------------------
SURVEY_SCENE = dict(
    n_views=120,        # 120 photos in the capture
    n_objects=24,       # 24 objects to retrieve
    dim=48,             # length of a pretend CLIP feature vector
    good_window=0.9,    # an object reads correctly within +/- 0.9 rad of its face
    face_offset=1.0,    # how far an object's readable face sits from the cameras
    bias_strength=1.0,  # 1.0 = a wrong reading names another real object
    blur_frac=0.15,     # 15% of photos are globally bad (blur / exposure)
    noise=0.35,         # isotropic noise on every feature
    seed=7,
)

# Sanity values this scene must produce. exp2 asserts against these, so if a
# refactor silently changes the numerics the experiment fails loudly instead
# of quietly reporting different results.
SURVEY_SCENE_CONTAMINATION = 0.6236786469344608   # 62.4% of readings are wrong
SURVEY_SCENE_ACC_ALL_PHOTOS = 0.7916666666666666  # 19/24 with all 120 photos

# ---------------------------------------------------------------------------
# Budget sweep (exp1): the question "does a small subset beat using everything?"
# ---------------------------------------------------------------------------
BUDGET_LADDER = [2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 90, 120]
N_SEEDS = 24            # repeats for the rules that involve randomness

# Seeds are SEED_BASE .. SEED_BASE + N_SEEDS - 1. The two experiments use
# different bases because in November they were two separate scripts, and
# these are the values that reproduce the numbers in the submitted survey.
# Nothing depends on the particular base -- the conclusions are the same for
# any of them -- but changing these changes the printed digits, so they are
# pinned here rather than left to drift.
SEED_BASE_SWEEP = 1000  # exp1, the budget sweep
SEED_BASE_TABLE = 0     # exp2, the comparison table in the survey

# The headline budget used for the survey's comparison table.
HEADLINE_BUDGET = 5

# ---------------------------------------------------------------------------
# Three regimes for exp1, spanning "coverage predicts quality" to "coverage
# tells you nothing". face_offset is the knob that decides which one you are in.
# ---------------------------------------------------------------------------
REGIMES = {
    "aligned":   dict(face_offset=0.3, good_window=1.1),
    "realistic": dict(face_offset=1.0, good_window=0.9),
    "decoupled": dict(face_offset=1.8, good_window=0.8),
}
