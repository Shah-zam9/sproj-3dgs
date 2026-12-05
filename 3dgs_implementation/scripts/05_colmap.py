"""Phase 5: turn a video (or a folder of photos) into a scene we can train on.

Run:  .venv\\Scripts\\python scripts\\05_colmap.py --video my_video.mp4 --out data\\my_scene
      .venv\\Scripts\\python scripts\\05_colmap.py --images my_photos --out data\\my_scene
Then: .venv\\Scripts\\python scripts\\03_train.py --backend gsplat --scene data\\my_scene ^
          --iters 30000 --out outputs\\05_my_scene

3DGS needs to know exactly where each photo was taken from. A phone doesn't
record that, so we recover it with COLMAP's structure from motion:

  1. frames      pick ~150 sharp frames spread evenly through the video
  2. features    find SIFT keypoints (distinctive corners/blobs) in every frame
  3. matching    find the same keypoints in pairs of frames (by default every
                 pair: matching only neighbours in time is faster but less robust)
  4. mapping     solve for every camera's pose and each matched keypoint's 3D
                 position at once (incremental SfM + bundle adjustment)
  5. undistort   remove lens distortion, so plain pinhole cameras fit the
                 photos (our renderer only does pinhole)

Output (the layout 03_train.py expects):
  <out>/images/            undistorted photos
  <out>/sparse/0/*.bin     cameras, poses, sparse point cloud
  <out>/overview.png       top view of the camera path and points, to sanity-check
  <out>/work/              intermediate files (raw frames, feature database)
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigs.colmap import read_images, read_points3d  # noqa: E402
from minigs.gaussians import quat_to_rotmat  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="a video walking around the scene")
    src.add_argument("--images", type=Path, help="a folder of photos")
    p.add_argument("--out", type=Path, required=True, help="scene folder to create")
    p.add_argument("--frames", type=int, default=150, help="how many video frames to use")
    p.add_argument("--max-size", type=int, default=1600, help="shrink so the long side is at most this")
    p.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive",
                   help="exhaustive: every pair of frames (robust; ~8 min for 150 frames on CPU); "
                        "sequential: only neighbours in time (faster, for long videos, but on the "
                        "truck test it broke the model into misplaced pieces)")
    return p.parse_args()


def resize(img, max_size):
    h, w = img.shape[:2]
    s = max_size / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def sharpness(img):
    """Variance of the Laplacian: high for crisp frames, low for motion blur."""
    gray = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def frames_from_video(video, out_dir, count, max_size):
    """Split the video into `count` equal chunks and keep the sharpest frame of each."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"could not read {video}")
    bounds = np.linspace(0, total, count + 1).astype(int)
    best = {}  # chunk -> (sharpness, frame index)
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        chunk = int(np.searchsorted(bounds, i, side="right") - 1)
        s = sharpness(frame)
        if chunk not in best or s > best[chunk][0]:
            best[chunk] = (s, i)
    keep = {i for _, i in best.values()}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n = 0
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        if i in keep:
            cv2.imwrite(str(out_dir / f"frame_{n:04d}.jpg"), resize(frame, max_size),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
    cap.release()
    print(f"Kept {n} of {total} video frames (sharpest in each of {count} chunks)")


def frames_from_folder(folder, out_dir, max_size):
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            print(f"  skipping unreadable {f.name}")
            continue
        cv2.imwrite(str(out_dir / f"frame_{i:04d}.jpg"), resize(img, max_size),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Copied {len(files)} photos")


def overview(scene_dir):
    """Top-down plot of the recovered camera positions and sparse points."""
    sparse = scene_dir / "sparse" / "0"
    pts, rgb = read_points3d(sparse / "points3D.bin")
    images = sorted(read_images(sparse / "images.bin").values(), key=lambda e: e["name"])
    # Camera centre = -Rᵀ t, from each world -> camera pose.
    R = quat_to_rotmat(torch.tensor(np.array([e["qvec"] for e in images]), dtype=torch.float32))
    t = torch.tensor(np.array([e["tvec"] for e in images]), dtype=torch.float32)
    cams = -(R.transpose(1, 2) @ t[:, :, None])[:, :, 0].numpy()
    # Look down the axis the cameras vary least along (roughly "up" for a walk-around).
    up = np.argmin(cams.std(0))
    a, b = [i for i in range(3) if i != up]
    lo, hi = np.percentile(pts, 5, 0), np.percentile(pts, 95, 0)  # skip far-away background
    inside = ((pts >= lo) & (pts <= hi)).all(1)
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
    ax.scatter(pts[inside, a], pts[inside, b], s=0.3, c=rgb[inside] / 255)
    ax.plot(cams[:, a], cams[:, b], "-o", color="tab:red", ms=2, lw=0.8, label="cameras (in order)")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"{len(cams)} cameras, {len(pts)} points (top view)")
    fig.tight_layout()
    fig.savefig(scene_dir / "overview.png")
    plt.close(fig)


def main():
    args = parse_args()
    out = args.out
    work = out / "work"
    raw = work / "frames"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    start = time.perf_counter()

    # 1. Frames
    if args.video:
        frames_from_video(args.video, raw, args.frames, args.max_size)
    else:
        frames_from_folder(args.images, raw, args.max_size)
    matcher = args.matcher

    # 2. Features. All frames share one camera (same phone, same zoom), with
    #    the OPENCV model: focal lengths, centre and 4 lens-distortion terms.
    database = work / "database.db"
    database.unlink(missing_ok=True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    print("Extracting SIFT features...")
    pycolmap.extract_features(database, raw, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader)

    # 3. Matching
    print(f"Matching features ({matcher})...")
    if matcher == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 10           # each frame vs the next 10...
        pairing.quadratic_overlap = True  # ...plus frames 2, 4, 8, 16... ahead
        pycolmap.match_sequential(database, pairing_options=pairing)
    else:
        pycolmap.match_exhaustive(database)

    # 4. Structure from motion
    print("Solving camera poses and 3D points (incremental mapping)...")
    sparse = work / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir()
    models = pycolmap.incremental_mapping(database, raw, sparse)
    if not models:
        raise RuntimeError("COLMAP could not reconstruct anything; see the tips in notes/05_real_scenes.md")
    best_id, best = max(models.items(), key=lambda kv: kv[1].num_reg_images())
    n_frames = len(list(raw.iterdir()))
    print(f"Reconstruction: {best.num_reg_images()} of {n_frames} frames placed, "
          f"{best.num_points3D()} points, mean reprojection error "
          f"{best.compute_mean_reprojection_error():.2f} px"
          + (f" ({len(models)} separate pieces; keeping the largest)" if len(models) > 1 else ""))

    # 5. Undistort into the layout 03_train.py reads.
    for d in ("images", "sparse"):
        if (out / d).exists():
            shutil.rmtree(out / d)
    pycolmap.undistort_images(out, sparse / str(best_id), raw)
    (out / "sparse" / "0").mkdir()
    for f in (out / "sparse").glob("*.bin"):
        f.rename(out / "sparse" / "0" / f.name)

    overview(out)
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min. Scene ready in {out}")
    print(f"Check {out / 'overview.png'}, then train with:\n  .venv\\Scripts\\python scripts\\03_train.py "
          f"--backend gsplat --scene {out} --iters 30000 --out outputs\\05_{out.name}")


if __name__ == "__main__":
    main()
