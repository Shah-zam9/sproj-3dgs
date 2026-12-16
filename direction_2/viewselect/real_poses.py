"""Loading real camera paths, and building a coverage matrix from them.

WHY THIS MODULE EXISTS
    Everything in ring_scene.py is a scene we invented. The claim we actually
    want to test is about REAL camera paths: when you pick photos by how much
    of the scene they cover, do those photos end up bunched in one place?

    That question needs only the camera poses. No images, no 2D model, no
    labels, no GPU. So it is the cheapest possible test of the mechanism, and
    it is the go/no-go our SOA survey names.

WHAT COUNTS AS A REAL CAMERA PATH HERE
    Four public captures, in three shapes:

    fox      67 poses from a handheld capture circling an object, recovered by
             COLMAP. Shipped with instant-ngp. This is the ORBIT case, the one
             most like our synthetic ring.

    kitti00  4541 poses from a car driving through a town. Ground truth from
             the KITTI odometry benchmark. This is the LINE case -- a camera
             moving forward and looking forward, which is the closest public
             stand-in for a site walkthrough, and the case our survey names as
             the main risk.

    tum_xyz  Handheld indoor camera, small motion.
    tum_desk Handheld indoor camera circling a desk.
             Both from the TUM RGB-D benchmark. These sit in between.

    The three pose formats are different and so are their camera conventions.
    Getting a sign wrong here would silently invert every result, so
    `check_convention` verifies each loader against something we know must be
    true about the capture rather than trusting the documentation.

WHAT WE DO NOT HAVE
    No 2D masks and no object labels, so we cannot measure labelling accuracy
    on these scenes. That needs the full pipeline and is the step after this
    one. What we CAN measure is the geometry: which photos a coverage rule
    picks, and how spread out they are. That is the mechanism, and if the
    mechanism does not appear here it does not transfer.
"""
import json
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "camera_poses")


def _unit(x, axis=-1, eps=1e-12):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


# ===========================================================================
# Loaders. Each returns (positions (N,3), forward directions (N,3) unit)
# ===========================================================================

def load_fox(path=None):
    """instant-ngp transforms.json, from COLMAP on a handheld capture.

    Convention: NeRF / OpenGL. The 4x4 is camera-to-world and the camera
    looks down its own -Z axis, so forward = -R[:, 2].
    """
    path = path or os.path.join(DATA_DIR, "fox_transforms.json")
    with open(path) as f:
        d = json.load(f)
    frames = d["frames"]
    M = np.array([f["transform_matrix"] for f in frames], float)   # (N,4,4)
    positions = M[:, :3, 3]
    forwards = _unit(-M[:, :3, 2])                                  # -Z
    sharpness = np.array([f.get("sharpness", 1.0) for f in frames], float)
    return positions, forwards, {"sharpness": sharpness}


def load_kitti(path=None):
    """KITTI odometry ground truth: 12 numbers per line, a 3x4 row-major
    camera-to-world matrix.

    Convention: OpenCV. The camera looks down its own +Z axis, so
    forward = R[:, 2].
    """
    path = path or os.path.join(DATA_DIR, "KITTI_00_gt.txt")
    rows = np.loadtxt(path)
    M = rows.reshape(-1, 3, 4)
    positions = M[:, :3, 3]
    forwards = _unit(M[:, :3, 2])                                   # +Z
    return positions, forwards, {}


def load_tum(path):
    """TUM RGB-D ground truth: timestamp tx ty tz qx qy qz qw.

    Convention: OpenCV, camera looks down +Z, so forward = R[:, 2].
    """
    rows = np.loadtxt(path, comments="#")
    positions = rows[:, 1:4]
    qx, qy, qz, qw = rows[:, 4], rows[:, 5], rows[:, 6], rows[:, 7]
    # quaternion -> third column of the rotation matrix
    forwards = _unit(np.stack([
        2 * (qx * qz + qw * qy),
        2 * (qy * qz - qw * qx),
        1 - 2 * (qx * qx + qy * qy),
    ], axis=1))
    return positions, forwards, {}


def load_scene(name):
    """Load one named capture. Returns (positions, forwards, extras)."""
    if name == "fox":
        return load_fox()
    if name == "kitti00":
        return load_kitti()
    if name == "tum_xyz":
        return load_tum(os.path.join(DATA_DIR,
                                     "freiburg1_xyz-groundtruth.txt"))
    if name == "tum_desk":
        return load_tum(os.path.join(DATA_DIR, "fr2_desk_groundtruth.txt"))
    raise KeyError(f"unknown scene {name!r}")


SCENES = {
    "fox":      "handheld, circling an object (COLMAP, instant-ngp)",
    "kitti00":  "car driving forward through a town (KITTI odometry)",
    "tum_xyz":  "handheld indoor, small motion (TUM RGB-D)",
    "tum_desk": "handheld indoor, circling a desk (TUM RGB-D)",
}

# What shape of capture each one is. This is the thing that should decide
# whether our rule has anything to work with.
SCENE_SHAPE = {
    "fox":      "orbit",
    "kitti00":  "line",
    "tum_xyz":  "handheld",
    "tum_desk": "orbit-ish",
}


# ===========================================================================
# Checking we read the format right
# ===========================================================================

def check_convention(positions, forwards):
    """Sanity numbers that catch a wrong camera axis or a transposed matrix.

    `inward` is the useful one: the average agreement between a camera's
    forward direction and the direction from that camera to the centre of all
    the cameras. For a capture that circles an object the cameras look inward,
    so this must be clearly positive. If a loader has the sign flipped it
    comes out clearly negative, which is why this is checked rather than
    assumed.

    For a camera driving in a straight line the value means little, because
    "the centre of the path" is ahead of you for the first half and behind
    you for the second. So it is reported, not asserted, for those.
    """
    centre = positions.mean(0)
    to_centre = _unit(centre - positions)
    inward = float(np.mean(np.einsum("ij,ij->i", forwards, to_centre)))

    norms = np.linalg.norm(forwards, axis=1)
    extent = positions.max(0) - positions.min(0)

    # How much the viewing direction changes from one frame to the next.
    if len(forwards) > 1:
        step = np.einsum("ij,ij->i", forwards[:-1], forwards[1:])
        turn = float(np.degrees(np.arccos(np.clip(step, -1, 1))).mean())
    else:
        turn = 0.0

    return {
        "n_poses": int(len(positions)),
        "inward": inward,
        "forward_norm_min": float(norms.min()),
        "forward_norm_max": float(norms.max()),
        "extent": extent.tolist(),
        "path_length": float(np.linalg.norm(np.diff(positions, axis=0),
                                            axis=1).sum()),
        "mean_turn_per_frame_deg": turn,
        "direction_spread_all": direction_spread(forwards),
    }


# ===========================================================================
# The measure. Same definition as the ring, lifted to 3D.
# ===========================================================================

def direction_spread(forwards):
    """How spread out a set of viewing directions is, on a 0-to-1 scale.

        spread = 1 - || mean of the unit forward vectors ||

      0 -> every camera points the same way
      1 -> the directions cancel out completely

    On the ring this was 1 - |mean(e^{i*theta})| over camera angles. This is
    the same quantity with the unit circle replaced by the unit sphere, so the
    numbers are directly comparable to the ones in the survey's table.
    """
    f = np.atleast_2d(np.asarray(forwards, float))
    if len(f) == 0:
        return 0.0
    return float(1.0 - np.linalg.norm(f.mean(0)))


# ===========================================================================
# Building a coverage matrix from a real camera path
# ===========================================================================

def sample_targets(positions, forwards, n_targets=24, depth=None, seed=0,
                   fov_deg=90.0, n_candidates=3000, min_cameras=2):
    """Place targets where the scene content actually is.

    We have no object labels for these captures, so we have to decide where
    the targets are -- and that decision must not be ours to make freely,
    because "coverage" means whatever the target layout makes it mean. An
    earlier version of this function put one target in front of a randomly
    chosen camera, which made target density follow camera density and quietly
    decided the answer.

    So targets are placed by the same criterion COLMAP uses to keep a 3D
    point: it has to be seen by at least two cameras. The method:

      1. Generate candidate points along camera viewing rays at several
         depths, since scene content can only be somewhere a camera looked.
      2. Score each candidate by how many cameras have it in frame.
      3. Throw away anything seen by fewer than `min_cameras`. What is left is
         roughly what a reconstruction would contain.
      4. Choose `n_targets` of those by farthest-point sampling, so they cover
         the structure instead of clumping in one corner.

    Nothing here looks at viewing DIRECTION spread, so this cannot
    manufacture the effect the experiment is testing for.
    """
    rng = np.random.default_rng(seed)
    n = len(positions)
    extent = np.linalg.norm(positions.max(0) - positions.min(0))
    if depth is None:
        depth = max(extent * 0.15, 1e-6)

    # 1. candidates along viewing rays, at a spread of depths
    cam_idx = rng.integers(0, n, size=n_candidates)
    depths = depth * rng.uniform(0.25, 2.0, size=n_candidates)
    jitter = rng.normal(0, depth * 0.25, size=(n_candidates, 3))
    cand = positions[cam_idx] + forwards[cam_idx] * depths[:, None] + jitter

    # 2. how many cameras see each candidate
    d = cand[None, :, :] - positions[:, None, :]
    dist = np.linalg.norm(d, axis=2)
    cos_angle = np.einsum("nd,nmd->nm", forwards, d / np.maximum(
        dist[:, :, None], 1e-12))
    seen_by = (cos_angle > np.cos(np.radians(fov_deg / 2.0))).sum(0)

    # 3. keep what a reconstruction could triangulate
    keep = np.flatnonzero(seen_by >= min_cameras)
    if len(keep) < n_targets:                     # fall back to best-seen
        keep = np.argsort(-seen_by)[:max(n_targets, 1)]
    cand = cand[keep]

    # 4. farthest-point sampling so the targets span the structure
    chosen = [int(rng.integers(0, len(cand)))]
    if len(cand) > 1:
        d2 = np.sum((cand - cand[chosen[0]]) ** 2, axis=1)
        while len(chosen) < min(n_targets, len(cand)):
            nxt = int(np.argmax(d2))
            chosen.append(nxt)
            d2 = np.minimum(d2, np.sum((cand - cand[nxt]) ** 2, axis=1))
    return cand[chosen]


def subsample(positions, forwards, n_frames):
    """Take n_frames evenly spanning the whole capture.

    This is what a real 3DGS pipeline does with a video: you do not feed it
    every frame of a 30fps recording, you take a few hundred spread across the
    capture. Taking 120 CONSECUTIVE frames of a 30fps handheld video is four
    seconds of footage, which is not a capture at all -- it is one viewpoint
    with camera shake. Several of these sequences are long videos, so
    subsampling is the honest way to turn them into a capture.
    """
    n = len(positions)
    if n <= n_frames:
        return positions, forwards
    idx = np.linspace(0, n - 1, n_frames).round().astype(int)
    return positions[idx], forwards[idx]


def coverage_matrix(positions, forwards, targets, fov_deg=90.0,
                    distance_falloff=True):
    """W[i, j]: how much photo i contributes to target j.

    Built to mirror the ring as closely as the extra dimension allows:

      in frame   the target is inside the camera's field of view
      weight     cosine of the angle between the camera's forward direction
                 and the direction to the target, which is what the renderer's
                 blending weight behaves like
      distance   divided by (1 + d^2). On the ring every object was the same
                 distance away so there was no such term. On a real path
                 distances vary by orders of magnitude, and without this a
                 camera far away but pointing the right way would count as
                 much as one standing in front of the target.

    `distance_falloff=False` turns that term off, so the experiment can report
    the result both ways and the term is not a hidden knob.
    """
    d = targets[None, :, :] - positions[:, None, :]          # (N, M, 3)
    dist = np.linalg.norm(d, axis=2)
    direction = d / np.maximum(dist[:, :, None], 1e-12)

    cos_angle = np.einsum("nd,nmd->nm", forwards, direction)
    in_frame = cos_angle > np.cos(np.radians(fov_deg / 2.0))

    W = np.where(in_frame, np.clip(cos_angle, 0, None), 0.0)
    if distance_falloff:
        W = W / (1.0 + dist ** 2)
    return W


def window(positions, forwards, start, length):
    """A consecutive stretch of the capture -- one 'photo shoot'.

    A real capture is a short run of frames, not a whole driving session, so
    the honest unit of analysis is a window. Taking many windows from one long
    sequence also gives error bars.
    """
    s = int(start)
    e = s + int(length)
    return positions[s:e], forwards[s:e]
