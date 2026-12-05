"""2D Gaussian splatting (Phase 1).

A picture is approximated by N flat, coloured, semi-transparent ellipses
("2D Gaussians") blended on top of each other. Nearly everything here is
reused by real 3DGS. In Phase 2 only two things change:
  * a Gaussian's 2D shape comes from projecting a 3D Gaussian through a camera
  * the blending order comes from sorting by depth

Shape names used below:  N = number of Gaussians, P = number of pixels (H*W).
Coordinates are in pixels: x to the right, y down, pixel (i, j) has its
centre at (j + 0.5, i + 0.5).
"""
import math

import torch
from torch import nn

# 3DGS adds this to every projected covariance so each Gaussian is at least
# ~1 pixel wide. Without it, tiny Gaussians fall between pixel centres,
# flicker in and out, and get no useful gradient.
LOW_PASS = 0.3
# Contributions below 1/255 would not change an 8-bit pixel, so 3DGS skips them.
MIN_ALPHA = 1.0 / 255.0
# Never let one Gaussian be fully opaque, so the ones behind still get gradient.
MAX_ALPHA = 0.99


def inverse_sigmoid(x):
    return math.log(x / (1 - x))


class Gaussians2D(nn.Module):
    """N learnable 2D Gaussians.

    Each parameter is stored "raw" and passed through an activation when
    used, so the optimiser can push it anywhere without making it invalid:

        name        shape   activation              meaning
        mean        (N,2)   none                    centre, in pixels
        log_scale   (N,2)   scale = exp(.)          std-dev along the 2 axes (> 0)
        rotation    (N,)    none                    angle of the first axis, radians
        color       (N,3)   rgb = sigmoid(.)        colour in (0, 1)
        opacity     (N,)    o = sigmoid(.)          peak opacity in (0, 1)
    """

    def __init__(self, num, height, width, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # Scatter the Gaussians uniformly over the image, each about as wide as
        # the average gap between neighbours, with random colours.
        spacing = math.sqrt(height * width / num)
        self.mean = nn.Parameter(torch.rand(num, 2, generator=g) * torch.tensor([width, height]))
        self.log_scale = nn.Parameter(torch.full((num, 2), math.log(0.5 * spacing)))
        self.rotation = nn.Parameter(torch.rand(num, generator=g) * math.pi)
        self.color = nn.Parameter(torch.randn(num, 3, generator=g))
        self.opacity = nn.Parameter(torch.full((num,), inverse_sigmoid(0.5)))

    def __len__(self):
        return self.mean.shape[0]

    @property
    def scale(self):
        return self.log_scale.exp()

    @property
    def rgb(self):
        return torch.sigmoid(self.color)

    @property
    def alpha(self):
        return torch.sigmoid(self.opacity)

    def covariance(self):
        return covariance_2d(self.scale, self.rotation)

    def render(self, height, width, background):
        return render(self.mean, self.covariance(), self.rgb, self.alpha,
                      height, width, background)


def covariance_2d(scale, rotation):
    """Build each Gaussian's covariance matrix Σ = R S Sᵀ Rᵀ  -> (N,2,2).

    S = diag(scale) stretches a round blob into an axis-aligned ellipse,
    R rotates it. Learning (scale, rotation) instead of Σ's 4 numbers directly
    guarantees Σ is always a valid covariance (symmetric, positive definite)
    no matter what the optimiser does. 3DGS does exactly this in 3D, with a
    quaternion for R.
    """
    c, s = torch.cos(rotation), torch.sin(rotation)
    R = torch.stack([torch.stack([c, -s], -1),
                     torch.stack([s, c], -1)], -2)
    M = R * scale[:, None, :]          # same as R @ diag(scale)
    return M @ M.transpose(-1, -2)


def conic(cov):
    """Invert 2x2 covariances, returned packed as (A, B, C) for [[A, B], [B, C]].

    The renderer only ever needs Σ⁻¹ (the "conic"), so 3DGS computes it once
    per Gaussian rather than once per pixel.
    """
    a, b, d = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    det = a * d - b * b
    return torch.stack([d / det, -b / det, a / det], -1)


def gaussian_alpha(pixels, mean, conic_abc, opacity, max_alpha=MAX_ALPHA):
    """How opaque each Gaussian is at each pixel  -> (..., P, N).

        alpha = opacity * exp(-1/2 (x-μ)ᵀ Σ⁻¹ (x-μ))

    pixels: (..., P, 2)  mean: (..., N, 2)  conic_abc: (..., N, 3)  opacity: (..., N)
    The leading "..." lets the 3D renderer run many tiles at once.
    """
    A, B, C = conic_abc[..., None, :, :].unbind(-1)
    dx = pixels[..., :, None, 0] - mean[..., None, :, 0]
    dy = pixels[..., :, None, 1] - mean[..., None, :, 1]
    power = -0.5 * (A * dx * dx + 2 * B * dx * dy + C * dy * dy)
    alpha = (opacity[..., None, :] * torch.exp(power)).clamp(max=max_alpha)
    return torch.where(alpha < MIN_ALPHA, 0.0, alpha)


def composite(alpha, color, background, min_transmittance=0.0):
    """Blend Gaussians front to back  -> colour (..., P, 3), transmittance (..., P).

    alpha: (..., P, N), index 0 along N is the front-most Gaussian.
    color: (N, 3), or (..., N, 3) when each tile has its own list.

    Each pixel's colour is
        C = Σ_i  c_i · α_i · T_i  +  T_end · background,
        T_i = Π_{j<i} (1 - α_j)
    T_i is the "transmittance": how much light still gets through everything
    in front of Gaussian i. This is the same equation NeRF uses along a ray.

    min_transmittance > 0 enables 3DGS's early stop: once T would drop to
    that value the pixel counts as fully covered, and that Gaussian and every
    one behind it are skipped.
    """
    through = torch.cumprod(1 - alpha, dim=-1)     # T after each Gaussian
    if min_transmittance > 0:
        alive = (through > min_transmittance).detach()
        alpha = alpha * alive
        through = torch.cumprod(1 - alpha, dim=-1)
    T = torch.cat([torch.ones_like(through[..., :1]), through[..., :-1]], dim=-1)
    weights = alpha * T                             # (..., P, N)
    T_end = through[..., -1]
    return weights @ color + T_end[..., None] * background, T_end


def pixel_centres(height, width, device):
    ys, xs = torch.meshgrid(torch.arange(height, device=device) + 0.5,
                            torch.arange(width, device=device) + 0.5, indexing="ij")
    return torch.stack([xs, ys], -1).reshape(-1, 2)


def render(mean, cov, color, opacity, height, width, background):
    """Render Gaussians (index 0 in front) into an (H,W,3) image.

    This dense version evaluates every Gaussian at every pixel: memory grows
    Real 3DGS avoids that by splitting the image into 16x16 tiles and only
    touching the Gaussians that overlap each tile; we build that in Phase 2.
    """
    pixels = pixel_centres(height, width, mean.device)
    cov = cov + LOW_PASS * torch.eye(2, device=cov.device)
    alpha = gaussian_alpha(pixels, mean, conic(cov), opacity)
    image, _ = composite(alpha, color, background)
    return image.reshape(height, width, 3)
