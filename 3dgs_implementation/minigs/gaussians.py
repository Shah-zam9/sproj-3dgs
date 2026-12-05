"""A set of learnable 3D Gaussians (Phase 2).

Same idea as Gaussians2D in splat2d.py, one dimension up. Each parameter is
stored raw and activated when used:

    name       shape      activation                meaning
    means      (N,3)      none                      centre, world coords
    log_scales (N,3)      scale = exp(.)            std-dev along the 3 axes
    quats      (N,4)      q / |q|                   rotation, (w, x, y, z)
    opacities  (N,)       sigmoid(.)                peak opacity
    sh0        (N,1,3)    see sh.py                 base colour (degree-0 SH)
    shN        (N,K-1,3)  see sh.py                 view-dependent colour
"""
import torch
from torch import nn

from . import sh as sh_lib


def quat_to_rotmat(q):
    """Unit quaternions (w, x, y, z) -> rotation matrices (N,3,3)."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(-1, 3, 3)


def covariance_3d(scales, quats):
    """Σ = R S Sᵀ Rᵀ, exactly as in 2D but with 3 scales and a quaternion."""
    M = quat_to_rotmat(quats) * scales[:, None, :]   # R @ diag(scales)
    return M @ M.transpose(-1, -2)


def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


def nearest_neighbour_distance(points, k=3, chunk=1024):
    """Root-mean-square distance from each point to its k nearest others."""
    out = []
    for i in range(0, points.shape[0], chunk):
        d2 = torch.cdist(points[i:i + chunk], points).pow(2)
        d2 = d2.topk(k + 1, largest=False).values[:, 1:]  # drop the point itself
        out.append(d2.mean(-1).sqrt())
    return torch.cat(out).clamp_min(1e-7)


class Gaussians3D(nn.Module):
    def __init__(self, means, scales, rgb, opacities, quats=None, sh_degree=3):
        """Build from plain (activated) values: scales > 0, rgb and opacities in (0,1)."""
        super().__init__()
        n = means.shape[0]
        if quats is None:
            quats = torch.zeros(n, 4)
            quats[:, 0] = 1.0  # identity rotation
        self.sh_degree = sh_degree
        self.means = nn.Parameter(means.float().clone())
        self.log_scales = nn.Parameter(torch.log(scales.float()))
        self.quats = nn.Parameter(quats.float().clone())
        self.opacities_raw = nn.Parameter(inverse_sigmoid(opacities.float()))
        self.sh0 = nn.Parameter(sh_lib.rgb_to_sh(rgb.float())[:, None, :])
        self.shN = nn.Parameter(torch.zeros(n, sh_lib.num_coeffs(sh_degree) - 1, 3))

    def __len__(self):
        return self.means.shape[0]

    @property
    def scales(self):
        return self.log_scales.exp()

    @property
    def opacities(self):
        return torch.sigmoid(self.opacities_raw)

    @property
    def sh(self):
        return torch.cat([self.sh0, self.shN], dim=1)

    def covariance(self):
        return covariance_3d(self.scales, self.quats)

    @classmethod
    def from_points(cls, points, rgb, sh_degree=3, opacity=0.1):
        """3DGS's starting point: one round Gaussian per point.

        Each is as wide as the typical gap to its 3 nearest neighbours, so the
        cloud covers space without big holes or heavy overlap. Low opacity
        (0.1) so no single Gaussian dominates early on.
        """
        scales = nearest_neighbour_distance(points, k=3)[:, None].repeat(1, 3)
        return cls(points, scales, rgb, torch.full((points.shape[0],), opacity),
                   sh_degree=sh_degree)

    @classmethod
    def random(cls, n, extent=1.0, scale=0.05, sh_degree=3, seed=0):
        """n random Gaussians in a cube of half-size `extent`."""
        g = torch.Generator().manual_seed(seed)
        means = (torch.rand(n, 3, generator=g) * 2 - 1) * extent
        scales = torch.full((n, 3), scale) * torch.exp(torch.randn(n, 3, generator=g) * 0.3)
        quats = torch.randn(n, 4, generator=g)
        rgb = torch.rand(n, 3, generator=g)
        opacities = torch.rand(n, generator=g) * 0.8 + 0.1
        model = cls(means, scales, rgb, opacities, quats, sh_degree)
        with torch.no_grad():
            model.shN.copy_(torch.randn(model.shN.shape, generator=g) * 0.2)
        return model

    def extra_repr(self):
        return f"{len(self)} Gaussians, SH degree {self.sh_degree}"
