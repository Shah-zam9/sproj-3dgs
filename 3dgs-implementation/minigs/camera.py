"""Pinhole cameras (Phase 2).

Conventions (the same as COLMAP, OpenCV and gsplat):
  * camera space: x right, y down, z forward (into the scene)
  * world space: z up
  * viewmat is the 4x4 world -> camera transform [R t; 0 1], so a world
    point p lands at  R p + t  in camera space
  * a camera-space point (x, y, z) lands on pixel  (fx x/z + cx, fy y/z + cy)
"""
import math
from dataclasses import dataclass

import torch

from .gaussians import quat_to_rotmat


@dataclass
class Camera:
    viewmat: torch.Tensor  # (4,4) world -> camera
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self):
        """3x3 intrinsics matrix."""
        return torch.tensor([[self.fx, 0.0, self.cx],
                             [0.0, self.fy, self.cy],
                             [0.0, 0.0, 1.0]], dtype=torch.float32, device=self.viewmat.device)

    @property
    def position(self):
        """Camera centre in world space: the point that R p + t sends to 0."""
        R, t = self.viewmat[:3, :3], self.viewmat[:3, 3]
        return -R.T @ t

    def to(self, device):
        return Camera(self.viewmat.to(device), self.fx, self.fy, self.cx, self.cy,
                      self.width, self.height)


def look_at(eye, target, width, height, fov_deg=50.0, up=(0.0, 0.0, 1.0)):
    """A camera at `eye` looking at `target`, with a horizontal field of view."""
    eye = torch.as_tensor(eye, dtype=torch.float32)
    target = torch.as_tensor(target, dtype=torch.float32)
    up = torch.as_tensor(up, dtype=torch.float32)
    forward = torch.nn.functional.normalize(target - eye, dim=0)          # camera +z
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=0)  # camera +x
    down = torch.linalg.cross(forward, right)                             # camera +y
    R = torch.stack([right, down, forward])  # rows: camera axes written in world coords
    viewmat = torch.eye(4)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ eye
    f = 0.5 * width / math.tan(math.radians(fov_deg) / 2)
    return Camera(viewmat, f, f, width / 2, height / 2, width, height)


def rotmat_to_quat(R):
    """3x3 rotation matrix -> unit quaternion (w, x, y, z)."""
    m = R.double()
    t = m.trace()
    if t > 0:
        s = 2 * torch.sqrt(t + 1)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * torch.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * torch.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * torch.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return torch.stack(q).float()


def slerp(q0, q1, t):
    """Rotate smoothly from quaternion q0 to q1 as t goes 0 -> 1."""
    dot = torch.dot(q0, q1)
    if dot < 0:  # q and -q are the same rotation; take the short way round
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return torch.nn.functional.normalize(q0 + t * (q1 - q0), dim=0)
    theta = torch.acos(dot)
    return (torch.sin((1 - t) * theta) * q0 + torch.sin(t * theta) * q1) / torch.sin(theta)


def interpolate_path(cameras, n_between):
    """A smooth path through `cameras`, with n_between new views between each pair.

    Positions move in straight lines and rotations by slerp, so the in-between
    views are new viewpoints that no photo was taken from.
    """
    path = []
    for a, b in zip(cameras[:-1], cameras[1:]):
        qa, qb = rotmat_to_quat(a.viewmat[:3, :3].cpu()), rotmat_to_quat(b.viewmat[:3, :3].cpu())
        pa, pb = a.position.cpu(), b.position.cpu()
        for t in torch.arange(n_between + 1) / (n_between + 1):
            R = quat_to_rotmat(slerp(qa, qb, t)[None])[0]
            viewmat = torch.eye(4)
            viewmat[:3, :3] = R
            viewmat[:3, 3] = -R @ (pa + t * (pb - pa))
            path.append(Camera(viewmat.to(a.viewmat.device), a.fx, a.fy, a.cx, a.cy, a.width, a.height))
    return path


def orbit(n, radius, elevation_deg, width, height, target=(0.0, 0.0, 0.0), fov_deg=50.0):
    """n cameras evenly spaced on a circle around `target`, all looking at it."""
    cams = []
    el = math.radians(elevation_deg)
    for i in range(n):
        az = 2 * math.pi * i / n
        eye = (target[0] + radius * math.cos(el) * math.cos(az),
               target[1] + radius * math.cos(el) * math.sin(az),
               target[2] + radius * math.sin(el))
        cams.append(look_at(eye, target, width, height, fov_deg))
    return cams
