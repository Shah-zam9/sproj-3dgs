"""Reading COLMAP's output (Phase 5).

COLMAP ("structure from motion") takes a pile of photos and works out where
each camera was and a sparse 3D point cloud of the scene. It writes three
binary files, usually in <scene>/sparse/0/:

    cameras.bin    intrinsics: camera model, width, height, focal lengths, centre, distortion
    images.bin     per photo: file name, which camera, and its pose
                   (world -> camera rotation as a quaternion qw qx qy qz, then translation)
    points3D.bin   per 3D point: position, colour, reprojection error, and
                   which photos saw it

COLMAP's camera convention (x right, y down, z forward, world -> camera) is
the same as ours, so poses need no flipping, unlike Blender's.
"""
import struct
from pathlib import Path

import numpy as np

# COLMAP camera model id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras(path):
    """{camera_id: {"model", "width", "height", "params"}}"""
    cameras = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cam_id, model_id, width, height = _read(f, "iiQQ")
            name, k = CAMERA_MODELS[model_id]
            cameras[cam_id] = {"model": name, "width": width, "height": height,
                               "params": np.array(_read(f, f"{k}d"))}
    return cameras


def read_images(path):
    """{image_id: {"name", "camera_id", "qvec" (w,x,y,z), "tvec"}}; 2D keypoints are skipped."""
    images = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            image_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (num_points2d,) = _read(f, "Q")
            f.seek(num_points2d * 24, 1)  # x, y (doubles) + point3D id (int64) each
            images[image_id] = {"name": name.decode(), "camera_id": cam_id,
                                "qvec": np.array([qw, qx, qy, qz]), "tvec": np.array([tx, ty, tz])}
    return images


def read_points3d(path):
    """(xyz (N,3) float32, rgb (N,3) uint8)"""
    xyz, rgb = [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            _, x, y, z, r, g, b, _ = _read(f, "QdddBBBd")
            (track_len,) = _read(f, "Q")
            f.seek(track_len * 8, 1)  # (image id, point2D index) int32 pairs
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return np.array(xyz, dtype=np.float32), np.array(rgb, dtype=np.uint8)


def find_sparse(scene):
    """The folder holding cameras.bin: sparse/0 (COLMAP's layout) or sparse/."""
    for d in (Path(scene) / "sparse" / "0", Path(scene) / "sparse"):
        if (d / "cameras.bin").exists():
            return d
    return None
