"""Phase 2: render a hand-built 3D Gaussian scene with our PyTorch renderer.

Run:  .venv\\Scripts\\python scripts\\02_render_scene.py

The scene (no training, every Gaussian placed by code):
  * a torus knot of long, thin Gaussians, each rotated to follow the curve
  * a floor of flat discs (one scale nearly 0)
  * a "chameleon" ball whose colour depends on where you look from
    (degree-1 spherical harmonics)

Writes to outputs/02_render_3d/:
  orbit.gif      the camera circling the scene
  pipeline.png   one view, step by step: render | projected 2D Gaussians |
                 depth | how many Gaussians each 16x16 tile has to blend
  sh_ball.png    the ball seen from 4 sides
"""
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import EllipseCollection
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigs.camera import look_at, orbit  # noqa: E402
from minigs.gaussians import Gaussians3D  # noqa: E402
from minigs.rasterize import TILE  # noqa: E402
from minigs.render import render, render_depth  # noqa: E402

OUT = ROOT / "outputs" / "02_render_3d"
W, H = 320, 240
BACKGROUND = (0.96, 0.96, 0.94)
BALL_CENTRE = (0.0, 0.0, 1.05)


def quat_from_x_to(t):
    """Shortest rotation taking the x axis onto unit vectors t: q = (1 + x·t, x × t)."""
    q = torch.stack([1 + t[:, 0], torch.zeros_like(t[:, 0]), -t[:, 2], t[:, 1]], -1)
    return torch.nn.functional.normalize(q, dim=-1)


def torus_knot(n=700, p=2, q=3, R=1.0, r=0.4):
    s = torch.linspace(0, 2 * math.pi, n + 1)[:-1]
    pts = torch.stack([(R + r * torch.cos(q * s)) * torch.cos(p * s),
                       (R + r * torch.cos(q * s)) * torch.sin(p * s),
                       -r * torch.sin(q * s)], -1)
    tangent = torch.nn.functional.normalize(pts.roll(-1, 0) - pts.roll(1, 0), dim=-1)
    spacing = (pts.roll(-1, 0) - pts).norm(dim=-1).mean()
    rgb = torch.tensor(plt.get_cmap("turbo")(np.linspace(0.05, 0.95, n))[:, :3], dtype=torch.float32)
    return {"means": pts,
            "scales": torch.tensor([float(spacing), 0.07, 0.07]).repeat(n, 1),  # long along x...
            "quats": quat_from_x_to(tangent),                                   # ...turned onto the curve
            "rgb": rgb,
            "opacities": torch.full((n,), 0.9)}


def floor(n=32, size=2.0, z=-0.75):
    xs = torch.linspace(-size, size, n)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    pts = torch.stack([gx.flatten(), gy.flatten(), torch.full((n * n,), z)], -1)
    checker = ((torch.arange(n)[:, None] // 4 + torch.arange(n)[None] // 4) % 2).flatten()
    return {"means": pts,
            "scales": torch.tensor([0.075, 0.075, 0.003]).repeat(n * n, 1),  # flat: almost no thickness
            "quats": torch.tensor([1.0, 0, 0, 0]).repeat(n * n, 1),
            "rgb": torch.where(checker[:, None] == 1, torch.tensor([0.25, 0.45, 0.5]),
                               torch.tensor([0.85, 0.82, 0.75])),
            "opacities": torch.full((n * n,), 0.95)}


def ball(n=300, radius=0.3):
    i = torch.arange(n) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    theta = math.pi * (1 + 5**0.5) * i
    pts = torch.stack([torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi),
                       torch.cos(phi)], -1) * radius + torch.tensor(BALL_CENTRE)
    return {"means": pts,
            "scales": torch.full((n, 3), 0.06),
            "quats": torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),
            "rgb": torch.full((n, 3), 0.5),  # grey base colour; SH adds the rest
            "opacities": torch.full((n,), 0.9)}


def build_scene():
    parts = [torus_knot(), floor(), ball()]
    n_ball = len(parts[-1]["means"])
    cat = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    model = Gaussians3D(cat["means"], cat["scales"], cat["rgb"], cat["opacities"], cat["quats"])
    # Degree-1 SH for the ball only (it is last). Seen along direction
    # d = (x, y, z), colour = 0.5 + C0·sh[0] + C1·(-y·sh[1] + z·sh[2] - x·sh[3]).
    # So a camera on the +x side (looking along -x) adds C1·sh[3], one on the
    # -x side subtracts it. shN holds sh[1:], so shN[:, 0] is sh[1].
    with torch.no_grad():
        model.shN[-n_ball:, 2] = torch.tensor([0.9, -0.3, -0.9])   # sh[3]: +x orange, -x blue
        model.shN[-n_ball:, 0] = torch.tensor([-0.6, 0.6, -0.6])   # sh[1]: +y green, -y magenta
    return model


def to_image(t):
    return Image.fromarray((t.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def pipeline_figure(model, cam, bg):
    with torch.no_grad():
        out = render(model, cam, bg)
        depth = render_depth(model, cam)
    proj = out["projected"]
    vis = proj["visible"]
    order = torch.argsort(proj["depth"][vis], descending=True)  # draw far ones first
    cov = proj["cov2d"][vis][order].cpu()
    centre = proj["mean2d"][vis][order].cpu().numpy()
    rgb = out["color"][vis][order].clamp(0, 1).cpu().numpy()
    evals, evecs = torch.linalg.eigh(cov)
    major = evecs[:, :, 1]
    angle = torch.rad2deg(torch.atan2(major[:, 1], major[:, 0])).numpy()
    size = 2 * evals.clamp_min(0).sqrt().numpy()  # 1σ ellipse, as in Phase 1

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9), dpi=100)
    axes[0].imshow(out["image"].clamp(0, 1).cpu().numpy())
    axes[0].set_title("1. final render")
    axes[1].imshow(np.full((H, W, 3), 0.12))
    axes[1].add_collection(EllipseCollection(
        size[:, 1], size[:, 0], angle, units="xy", offsets=centre,
        offset_transform=axes[1].transData, facecolors="none", edgecolors=rgb, linewidths=0.6))
    axes[1].set_title("2. each Gaussian projected to 2D (1σ)")
    d = depth.cpu().numpy()
    d[out["alpha"].cpu().numpy() < 0.5] = np.nan
    im = axes[2].imshow(d, cmap="viridis_r")
    fig.colorbar(im, ax=axes[2], fraction=0.035, label="distance")
    axes[2].set_title("3. depth (same blend, depth as colour)")
    counts = out["per_tile"].cpu().numpy()
    im = axes[3].imshow(counts, cmap="magma", extent=(0, counts.shape[1] * TILE, counts.shape[0] * TILE, 0))
    axes[3].set_xlim(0, W)
    axes[3].set_ylim(H, 0)
    for x in range(0, W, TILE):
        axes[3].axvline(x, color="white", lw=0.2, alpha=0.4)
    for y in range(0, H, TILE):
        axes[3].axhline(y, color="white", lw=0.2, alpha=0.4)
    fig.colorbar(im, ax=axes[3], fraction=0.035, label="Gaussians")
    axes[3].set_title("4. Gaussians blended per 16×16 tile")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{len(model)} Gaussians, {int(vis.sum())} visible, {out['num_pairs']} "
                 f"(Gaussian, tile) pairs, busiest tile {int(counts.max())}  "
                 f"vs  {int(vis.sum()) * counts.size} pairs without tiles")
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png")
    plt.close(fig)


def sh_figure(model, bg, device):
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), dpi=100)
    for ax, (az, label) in zip(axes, [(0, "from +x"), (90, "from +y"), (180, "from −x"), (270, "from −y")]):
        a = math.radians(az)
        eye = (BALL_CENTRE[0] + 1.6 * math.cos(a), BALL_CENTRE[1] + 1.6 * math.sin(a), BALL_CENTRE[2] + 0.2)
        cam = look_at(eye, BALL_CENTRE, 200, 200, fov_deg=40).to(device)
        with torch.no_grad():
            ax.imshow(render(model, cam, bg)["image"].clamp(0, 1).cpu().numpy())
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("The same Gaussians seen from 4 sides: colour comes from spherical harmonics")
    fig.tight_layout()
    fig.savefig(OUT / "sh_ball.png")
    plt.close(fig)


def main():
    device = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    model = build_scene().to(device)
    bg = torch.tensor(BACKGROUND, device=device)
    print(f"Scene: {len(model)} Gaussians")

    cams = [c.to(device) for c in orbit(72, radius=4.2, elevation_deg=22, width=W, height=H,
                                         target=(0.0, 0.0, 0.1), fov_deg=55)]
    frames = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        for cam in cams:
            frames.append(to_image(render(model, cam, bg)["image"]))
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t) / len(cams)
    frames[0].save(OUT / "orbit.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
    print(f"Orbit: {len(cams)} frames at {W}x{H}, {ms:.1f} ms per frame (our PyTorch renderer)")

    with torch.no_grad():
        ours = render(model, cams[5], bg)["image"]
        theirs = render(model, cams[5], bg, backend="gsplat")["image"]
    print(f"Same view with gsplat: max pixel difference {(ours - theirs).abs().max():.1e}")

    pipeline_figure(model, cams[5], bg)
    sh_figure(model, bg, device)
    print(f"Outputs in {OUT}")


if __name__ == "__main__":
    main()
