"""Write the synthetic site as COLMAP scene folders, one per capture quality.

Run:  3dgs-implementation\\.venv\\Scripts\\python direction_1\\make_scenes.py

Each scene folder has what a real scene would have, so the same code runs
on both:
    images/                  the photos
    sparse/0/*.bin           cameras, poses and starting points (COLMAP format)
    masks/<query>/*.png      one mask per photo per query (perfect here; SAM 3 on real photos)
Shared by all levels, in data/:
    ground_truth.pt          the site's Gaussians with object labels, for 3D scoring
    eval_views.pt            test cameras with true masks: on the path and off to the side

Capture levels:
    orbit         120 photos on two rings round the excavator     (well covered)
    walk          120 photos walking straight at it               (forward only)
    walk_sparse   the same walk, every 4th photo (30)             (fewer photos)
    walk_noisy    the walk, with poses off by ~0.3 deg and ~3 cm  (camera-pose errors)
    walk_sfm      the walk, starting points with COLMAP-like depth errors
    walk_random   the walk, random starting points (no COLMAP at all)

Starting points ("surface"): points on true surfaces seen by at least two
photos, moved by 3 cm noise, plus 2% random outliers. That is kinder than
real COLMAP, whose points are worse where viewing angles are narrow.
walk_sfm adds that: each point also slides along its viewing ray by
    1 px * distance / (focal length * sin(widest angle between its rays)),
and points seen within less than 1.5 degrees are dropped, as COLMAP does.
That error grows exactly where G is low, so walk_sfm is a best case for G;
walk_random has no such link.
"""
import argparse
import math
import shutil
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3dgs-implementation"))  # for minigs
from lifting import render_features  # noqa: E402
from minigs.camera import Camera, rotmat_to_quat  # noqa: E402
from site_scene import OBJECTS, QUERIES, build_site, eval_cameras, orbit_capture, sky, walk  # noqa: E402

DATA = HERE / "data"
OUTPUTS = HERE / "outputs"
LEVELS = {  # level: (cameras, starting points, poses written with errors?)
    "orbit": (lambda: orbit_capture(120), "surface", False),
    "walk": (lambda: walk(120), "surface", False),
    "walk_sparse": (lambda: walk(120)[::4], "surface", False),
    "walk_noisy": (lambda: walk(120), "surface", True),
    "walk_sfm": (lambda: walk(120), "sfm", False),
    "walk_random": (lambda: walk(120), "random", False),
}
INIT_POINTS = 30000
BOX = (torch.tensor([-14.0, -6.0, 0.0]), torch.tensor([14.0, 34.0, 8.0]))  # the site, up to 8 m high


@torch.no_grad()
def render_truth(gt, cam):
    """Photo (H,W,3) with sky, masks (H,W,Q) bool and depth (H,W) of the true site."""
    onehot = torch.stack([gt["labels"] == OBJECTS[q] for q in QUERIES], 1).float()
    out, alpha = render_features(gt, cam, torch.cat([gt["rgb"], onehot], 1), render_mode="RGB+ED")
    image = out[..., :3] + (1 - alpha[..., None]) * sky(cam).to(alpha.device)
    return image.clamp(0, 1), out[..., 3:3 + len(QUERIES)] > 0.5, out[..., -1]


def visibility(points, cams, depths):
    """(N, V) bool: point n is visible in photo v (in frame and not hidden)."""
    vis = torch.zeros(points.shape[0], len(cams), dtype=torch.bool, device=points.device)
    for k, (cam, depth) in enumerate(zip(cams, depths)):
        p = points @ cam.viewmat[:3, :3].T + cam.viewmat[:3, 3]
        z = p[:, 2].clamp_min(1e-6)
        u, v = cam.fx * p[:, 0] / z + cam.cx, cam.fy * p[:, 1] / z + cam.cy
        ok = (p[:, 2] > 0.1) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        idx = ok.nonzero()[:, 0]
        vis[idx, k] = p[idx, 2] < depth[v[idx].long(), u[idx].long()] * 1.02 + 0.05
    return vis


def viewing_spread(points, cams, vis):
    """Per point: widest angle between its viewing rays (about twice the widest angle
    from their mean), mean distance to those cameras, and the mean ray direction."""
    ray_sum, dist_sum = torch.zeros_like(points), torch.zeros(len(points), device=points.device)
    for k, cam in enumerate(cams):
        d = cam.position - points
        r = d.norm(dim=1)
        ray_sum += vis[:, k, None] * d / r[:, None]
        dist_sum += vis[:, k] * r
    mean_ray = F.normalize(ray_sum, dim=1)
    half = torch.zeros(len(points), device=points.device)
    for k, cam in enumerate(cams):
        a = torch.acos((F.normalize(cam.position - points, dim=1) * mean_ray).sum(1).clamp(-1, 1))
        half = torch.where(vis[:, k], torch.maximum(half, a), half)
    return 2 * half, dist_sum / vis.sum(1).clamp_min(1), mean_ray


def starting_points(gt, cams, depths, g, mode):
    """Fake COLMAP points (see the top of this file). Returns xyz (N,3) and uint8 colours."""
    lo, hi = BOX
    if mode == "random":
        points = lo + (hi - lo) * torch.rand(INIT_POINTS, 3, generator=g)
        return points, torch.full((INIT_POINTS, 3), 128, dtype=torch.uint8)
    vis = visibility(gt["means"], cams, depths)
    keep = vis.sum(1) >= 2
    if mode == "sfm":
        angle, dist, ray = viewing_spread(gt["means"], cams, vis)
        keep &= angle > math.radians(1.5)
    idx = keep.nonzero()[:, 0].cpu()
    idx = idx[torch.randperm(len(idx), generator=g)[:INIT_POINTS]]
    points = gt["means"][idx].cpu() + 0.03 * torch.randn(len(idx), 3, generator=g)
    if mode == "sfm":
        sigma = (dist[idx] / (cams[0].fx * angle[idx].sin())).clamp(max=1.0).cpu()  # 1 px of error
        points += ray[idx].cpu() * (sigma * torch.randn(len(idx), generator=g))[:, None]
    colors = gt["rgb"][idx].cpu() + 0.05 * torch.randn(len(idx), 3, generator=g)
    n_out = len(idx) // 50
    points = torch.cat([points, lo + (hi - lo) * torch.rand(n_out, 3, generator=g)])
    colors = torch.cat([colors, torch.rand(n_out, 3, generator=g)])
    return points, (colors.clamp(0, 1) * 255).round().to(torch.uint8)


def perturb(cam, g, rot_deg=0.2, trans_m=0.02):
    """The same camera with its pose a little off (noise per axis: rot_deg degrees, trans_m metres)."""
    w = torch.randn(3, generator=g) * math.radians(rot_deg)
    skew = torch.tensor([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    R = torch.linalg.matrix_exp(skew) @ cam.viewmat[:3, :3].cpu()
    centre = cam.position.cpu() + torch.randn(3, generator=g) * trans_m
    viewmat = torch.eye(4)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ centre
    return Camera(viewmat, cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height)


def write_colmap(sparse, cams, names, points, colors):
    """cameras.bin, images.bin, points3D.bin in COLMAP's binary format (see minigs/colmap.py)."""
    sparse.mkdir(parents=True, exist_ok=True)
    c = cams[0]
    with open(sparse / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 1, c.width, c.height))  # camera 1, model 1 = PINHOLE
        f.write(struct.pack("<4d", c.fx, c.fy, c.cx, c.cy))
    with open(sparse / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for i, (cam, name) in enumerate(zip(cams, names), 1):
            q = rotmat_to_quat(cam.viewmat[:3, :3].cpu()).tolist()
            t = cam.viewmat[:3, 3].cpu().tolist()
            f.write(struct.pack("<i7di", i, *q, *t, 1))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", 0))  # no 2D keypoints
    with open(sparse / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for i, (p, rgb) in enumerate(zip(points.tolist(), colors.tolist()), 1):
            f.write(struct.pack("<Q3d3Bd", i, *p, *rgb, 0.0))
            f.write(struct.pack("<Q", 0))  # no track


def save_png(array, path):
    Image.fromarray(array).save(path)


def write_level(gt, level, folder, device="cuda"):
    """One capture level of a site as a COLMAP scene folder. Returns the first and last photo."""
    make, init, noisy = LEVELS[level]
    g = torch.Generator().manual_seed(list(LEVELS).index(level))  # same scene whichever levels are built
    cams = [c.to(device) for c in make()]
    for sub in ("images", "masks", "sparse"):
        shutil.rmtree(folder / sub, ignore_errors=True)
    (folder / "images").mkdir(parents=True)
    for q in QUERIES:
        (folder / "masks" / q).mkdir(parents=True)
    names, depths, examples = [], [], []
    for i, cam in enumerate(cams):
        image, masks, depth = render_truth(gt, cam)
        name = f"{i:04d}.png"
        names.append(name)
        depths.append(depth)
        save_png((image.cpu().numpy() * 255).round().astype(np.uint8), folder / "images" / name)
        for k, q in enumerate(QUERIES):
            save_png(masks[..., k].cpu().numpy().astype(np.uint8) * 255, folder / "masks" / q / name)
        if i in (0, len(cams) - 1):
            examples.append((f"{level}, photo {i}", image.cpu(), masks.cpu()))
    points, colors = starting_points(gt, cams, depths, g, init)
    written = [perturb(c, g) for c in cams] if noisy else cams
    write_colmap(folder / "sparse" / "0", written, names, points, colors)
    print(f"  {level}: {len(cams)} photos, {len(points)} starting points -> {folder}")
    return examples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", choices=list(LEVELS), default=list(LEVELS))
    args = p.parse_args()
    device = "cuda"
    gt = {k: v.to(device) for k, v in build_site().items()}
    DATA.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in gt.items()} | {"objects": OBJECTS}, DATA / "ground_truth.pt")
    counts = {name: int((gt["labels"] == i).sum()) for name, i in OBJECTS.items()}
    print(f"Site: {len(gt['means'])} Gaussians " + ", ".join(f"{k} {v}" for k, v in counts.items()))

    examples = []
    for level in args.levels:
        shots = write_level(gt, level, DATA / level, device)
        if level in ("walk", "orbit"):
            examples += shots

    views = {}
    for q in QUERIES:
        views[q] = {}
        for set_name, cams in eval_cameras(q).items():
            masks = [render_truth(gt, c.to(device))[1][..., QUERIES.index(q)].cpu() for c in cams]
            views[q][set_name] = {"viewmats": torch.stack([c.viewmat for c in cams]), "masks": torch.stack(masks)}
    c = eval_cameras(QUERIES[0])["path"][0]
    torch.save({"queries": QUERIES, "views": views, "fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy,
                "width": c.width, "height": c.height}, DATA / "eval_views.pt")
    print(f"  test views: {', '.join(f'{len(v)} {s}' for s, v in eval_cameras(QUERIES[0]).items())} per query")

    # Overview: top view of the site and camera paths, and some photos with their masks.
    OUTPUTS.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(15, 6.5), dpi=100)
    ax = fig.add_subplot(1, 3, 1)
    sub = torch.randperm(len(gt["means"]), generator=torch.Generator().manual_seed(0))[:80000]
    xyz, rgb = gt["means"][sub].cpu(), gt["rgb"][sub].cpu()
    order = xyz[:, 2].argsort()  # draw higher points last
    ax.scatter(xyz[order, 0], xyz[order, 1], s=0.5, c=rgb[order])
    for name, colour in (("walk", "tab:red"), ("orbit", "tab:blue")):
        pos = torch.stack([cam.position for cam in LEVELS[name][0]()])
        ax.plot(pos[:, 0], pos[:, 1], ".", color=colour, ms=3, label=f"{name} photos")
    for q, marker in zip(QUERIES, ("^", "s")):
        pos = torch.stack([cam.position for cam in eval_cameras(q)["side"]])
        ax.plot(pos[:, 0], pos[:, 1], marker, color="tab:green", ms=4, mfc="none", label=f"side test views ({q})")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("site from above")
    grid = fig.add_gridspec(2, 2, left=0.36, right=0.99, wspace=0.05, hspace=0.15)
    for k, (title, image, masks) in enumerate(examples[:4]):
        a = fig.add_subplot(grid[k // 2, k % 2])
        tint = image.clone()
        tint[masks[..., 0]] = tint[masks[..., 0]] * 0.4 + torch.tensor([1.0, 0.0, 0.0]) * 0.6
        tint[masks[..., 1]] = tint[masks[..., 1]] * 0.4 + torch.tensor([0.0, 1.0, 1.0]) * 0.6
        a.imshow(tint.numpy())
        a.set_title(f"{title}: excavator mask red, pipes cyan", fontsize=8)
        a.axis("off")
    fig.savefig(OUTPUTS / "site_overview.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Overview: {OUTPUTS / 'site_overview.png'}")


if __name__ == "__main__":
    main()
