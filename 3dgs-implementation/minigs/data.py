"""Loading datasets: images plus the camera that took each one (Phases 3, 5).

Two formats, picked automatically by load_scene():

NeRF-Synthetic ("Blender"), used by the Lego scene:
    transforms_{train,val,test}.json   camera_angle_x and, per frame,
                                       file_path and a 4x4 transform_matrix
    train/r_0.png ...                  800x800 RGBA renders
  transform_matrix is camera-to-world in the OpenGL/Blender convention
  (x right, y up, z pointing *backwards*). We use OpenCV's (x right, y down,
  z forwards), so the camera's y and z axes are flipped, then the matrix is
  inverted to get world-to-camera.

COLMAP, used for real photos (see colmap.py):
    images/            the photos (or images_2/ etc.: a shrunk copy)
    sparse/0/*.bin     cameras, poses and a sparse point cloud (or sparse/*.bin)

Images are kept as 8-bit (H,W,3) tensors, 4x smaller than floats, and
converted with to_float() when used.
"""
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .camera import Camera
from .colmap import find_sparse, read_cameras, read_images, read_points3d
from .download import download
from .gaussians import quat_to_rotmat


@dataclass
class Scene:
    train_images: list      # uint8 (H,W,3) tensors
    train_cams: list
    test_images: list
    test_cams: list
    background: tuple       # colour behind everything
    kind: str               # "blender" or "colmap"
    points: torch.Tensor = None   # (N,3) sparse point cloud, if the format has one
    colors: torch.Tensor = None   # (N,3) its colours, 0..1


def to_float(image):
    return image.float() / 255


def load_scene(path, downscale=1, test_every=8, test_prefix=None):
    """Load a Blender or COLMAP scene. Every `test_every`-th view is for testing
    (COLMAP: or the photos named `test_prefix`...)."""
    path = Path(path)
    if (path / "transforms_train.json").exists():
        bg = (1.0, 1.0, 1.0)  # renders are composited on white, so render on white too
        train = load_blender(path, "train", downscale, bg)
        test = load_blender(path, "test", downscale, bg, every=test_every)
        return Scene(*train, *test, bg, "blender")
    if find_sparse(path):
        return load_colmap(path, downscale, test_every, test_prefix)
    raise FileNotFoundError(f"{path} has neither transforms_train.json nor sparse/0/cameras.bin")

LEGO_URL = "https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/blender/lego.zip"


def download_lego(data_dir):
    """Fetch the NeRF-Synthetic Lego scene (180 MB) into data_dir/nerf_synthetic/lego."""
    scene = Path(data_dir) / "nerf_synthetic" / "lego"
    if (scene / "transforms_train.json").exists():
        return scene
    zip_path = Path(data_dir) / "downloads" / "lego.zip"
    if not zip_path.exists():
        print(f"Downloading Lego (180 MB) to {zip_path}")
        download(LEGO_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        if any(n.startswith(("/", "\\")) or ".." in n for n in z.namelist()):
            raise RuntimeError(f"{zip_path} contains unsafe paths, not extracting")
        z.extractall(scene.parent)
    return scene


def load_blender(scene, split, downscale=1, background=(1.0, 1.0, 1.0), every=1):
    """Load one split. Returns (list of uint8 (H,W,3) images, list of Camera).

    Transparent pixels are filled with `background` *before* resizing, so
    object edges don't pick up a dark fringe. `every` keeps every n-th frame.
    """
    scene = Path(scene)
    meta = json.loads((scene / f"transforms_{split}.json").read_text())
    bg = np.asarray(background, dtype=np.float32)
    images, cameras = [], []
    for frame in meta["frames"][::every]:
        rgba = np.asarray(Image.open(scene / (frame["file_path"] + ".png")).convert("RGBA"),
                          dtype=np.float32) / 255
        rgb = rgba[..., :3] * rgba[..., 3:] + bg * (1 - rgba[..., 3:])
        img = Image.fromarray((rgb * 255).round().astype(np.uint8))
        if downscale > 1:
            img = img.resize((img.width // downscale, img.height // downscale), Image.LANCZOS)
        images.append(torch.from_numpy(np.asarray(img).copy()))

        c2w = np.array(frame["transform_matrix"], dtype=np.float32)
        c2w[:3, 1:3] *= -1                      # OpenGL camera axes -> OpenCV
        viewmat = torch.from_numpy(np.linalg.inv(c2w))
        w, h = img.width, img.height
        focal = 0.5 * w / math.tan(0.5 * meta["camera_angle_x"])
        cameras.append(Camera(viewmat, focal, focal, w / 2, h / 2, w, h))
    return images, cameras


def load_colmap(scene, downscale=1, test_every=8, test_prefix=None):
    """Load a COLMAP scene: photos in images/, model in sparse/0/.

    Photos sorted by name; every test_every-th one (0, 8, 16, ...) is held
    out for testing, the protocol used to evaluate 3DGS. With test_prefix,
    the photos whose names start with it are the test set instead.
    """
    scene = Path(scene)
    sparse = find_sparse(scene)
    # Photos are in images/, or a pre-shrunk copy such as images_2/ (half size).
    folder = next(scene / d for d in ("images", "images_2", "images_4", "images_8") if (scene / d).is_dir())
    cameras_info = read_cameras(sparse / "cameras.bin")
    entries = sorted(read_images(sparse / "images.bin").values(), key=lambda e: e["name"])
    xyz, rgb = read_points3d(sparse / "points3D.bin")

    images, cameras = [], []
    for e in entries:
        info = cameras_info[e["camera_id"]]
        p = info["params"]
        if info["model"] == "PINHOLE":
            fx, fy, cx, cy = p
        elif info["model"] == "SIMPLE_PINHOLE":
            fx, fy, cx, cy = p[0], p[0], p[1], p[2]
        else:
            raise ValueError(f"camera model {info['model']} has lens distortion, which our pinhole "
                             "renderer can't model; undistort the photos first (05_colmap.py does)")
        img = Image.open(folder / e["name"]).convert("RGB")
        if downscale > 1:
            img = img.resize((img.width // downscale, img.height // downscale), Image.LANCZOS)
        images.append(torch.from_numpy(np.asarray(img).copy()))

        # Intrinsics are in the original photo's pixels; rescale to the loaded size.
        sx, sy = img.width / info["width"], img.height / info["height"]
        viewmat = torch.eye(4)
        viewmat[:3, :3] = quat_to_rotmat(torch.tensor(e["qvec"], dtype=torch.float32)[None])[0]
        viewmat[:3, 3] = torch.tensor(e["tvec"], dtype=torch.float32)
        cameras.append(Camera(viewmat, float(fx * sx), float(fy * sy), float(cx * sx), float(cy * sy),
                              img.width, img.height))

    if test_prefix:  # a dataset's own test split, e.g. LERF-Mask's test_0.jpg ...
        test = [i for i, e in enumerate(entries) if e["name"].startswith(test_prefix)]
    else:
        test = [i for i in range(len(entries)) if i % test_every == 0]
    train = [i for i in range(len(entries)) if i not in set(test)]
    return Scene([images[i] for i in train], [cameras[i] for i in train],
                 [images[i] for i in test], [cameras[i] for i in test],
                 (0.0, 0.0, 0.0), "colmap", torch.from_numpy(xyz), torch.from_numpy(rgb).float() / 255)


def scene_extent(cameras):
    """3DGS's scene size: radius of the sphere around all camera centres, x1.1.

    Learning rates and size thresholds are scaled by this, so the same
    settings work for small and large scenes.
    """
    centres = torch.stack([c.position for c in cameras])
    return 1.1 * (centres - centres.mean(0)).norm(dim=-1).max().item()
