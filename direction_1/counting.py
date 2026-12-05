"""Counting test: how many rebar piles are on the site, read off a frozen splat?

The counting site is the test site with 7 smaller piles instead of one
(site_scene.COUNT_PILES). Counting = lifting the "pipe_pile" masks onto the
splat (lifting.py), then grouping the selected Gaussians in 3D:
    clusters   Gaussians closer than EPS are linked (through their K nearest
               neighbours); each connected group of at least MIN_CLUSTER
               Gaussians is one pile. The count is the number of groups.
Each group is then matched to the true piles:
    real       mostly on a true pile (by opacity)
    spurious   mostly ghosts or other surfaces: an extra pile that isn't there
    merged     a real group covering two or more piles
    missed     a pile no group covers
The 2D baseline counts blobs in each training photo's mask: the max over
photos misses piles that are never in view together, the sum counts every
pile many times.

Run (run_counting.ps1 does all of it, with training in between):
    3dgs-implementation\\.venv\\Scripts\\python direction_1\\counting.py make
    3dgs-implementation\\.venv\\Scripts\\python direction_1\\counting.py score
Writes data/count_<level>/, outputs/counting/<level>/ and outputs/counting/summary.md.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3dgs-implementation"))  # for minigs
from lifting import accumulate_votes, decide, knn, load_splat, trust_scores  # noqa: E402
from make_scenes import DATA, write_level  # noqa: E402
from minigs.data import load_scene  # noqa: E402
from site_scene import COUNT_PILES, OBJECTS, QUERIES, build_site, walk  # noqa: E402
from test_method import K_NEIGHBOURS, MIN_OPACITY, SURFACE_TOL, TEST_EVERY, load_masks, training_names  # noqa: E402

OUT = HERE / "outputs" / "counting"
SCENES = ("orbit", "walk", "walk_sparse", "walk_noisy", "walk_sfm", "walk_random")
RUNS = {  # level: (scene folder in data/, description)
    "orbit": ("count_orbit", "two rings round the excavator"),
    "walk": ("count_walk", "forward walk, 120 photos"),
    "walk_sparse": ("count_walk_sparse", "forward walk, 30 photos"),
    "walk_noisy": ("count_walk_noisy", "forward walk, camera-pose errors"),
    "walk_short": ("count_walk", "forward walk, only 1,500 training steps"),
    "walk_sfm": ("count_walk_sfm", "forward walk, COLMAP-like depth errors"),
    "walk_random": ("count_walk_random", "forward walk, random starting points"),
}
METHODS = {"oracle": "true pile Gaussians", "plain": "plain voting", "R": "trust = R", "RxG": "trust = R x G"}
EPS = 0.25          # m: Gaussians closer than this are linked into one group
MIN_CLUSTER = 30    # groups with fewer Gaussians are noise, not piles
MIN_PIXELS = 30     # 2D baseline: mask blobs smaller than this are ignored
PILE = OBJECTS["pipe_pile"]
N_PILES = len(COUNT_PILES)


# ---- Grouping and matching ---------------------------------------------------------

def connected_groups(points, eps=EPS, k=K_NEIGHBOURS):
    """Group id per point (-1 for groups under MIN_CLUSTER): points within eps are linked."""
    n = len(points)
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=points.device)
    everyone = torch.arange(n, device=points.device)
    nb = knn(points, everyone, everyone, min(k, n - 1)) if n > 1 else everyone[:, None]
    close = (points[nb] - points[:, None]).norm(dim=-1) < eps
    a, b = everyone[:, None].expand_as(nb)[close], nb[close]
    label = everyone.clone()
    while True:  # every point takes the smallest label among its links, until nothing changes
        new = label.clone()
        new.scatter_reduce_(0, a, label[b], "amin")
        new.scatter_reduce_(0, b, label[a], "amin")
        new = new[new]  # jump to the label's own label: converges in a few rounds
        if torch.equal(new, label):
            break
        label = new
    _, group, size = torch.unique(label, return_inverse=True, return_counts=True)
    return torch.where(size[group] >= MIN_CLUSTER, group, torch.full_like(group, -1))


def match(group, points, pile_id, weight, G):
    """Compare groups with the true piles. pile_id: the true pile each Gaussian sits on, or -1."""
    ids = group.unique()
    ids = ids[ids >= 0]
    found = torch.zeros(N_PILES, dtype=torch.bool)
    groups, real_per_pile = [], torch.zeros(N_PILES, dtype=torch.long)
    for gid in ids.tolist():
        m = group == gid
        w = weight[m]
        on = torch.bincount(pile_id[m][pile_id[m] >= 0], w[pile_id[m] >= 0], minlength=N_PILES).cpu()
        real = bool(on.sum() >= 0.5 * w.sum())
        covers = (on >= 0.1 * on.sum().clamp_min(1e-9)) & (on > 0) if real else torch.zeros(N_PILES, dtype=torch.bool)
        found |= covers
        if real:
            real_per_pile[on.argmax()] += 1
        groups.append({"size": int(m.sum()), "real": real, "piles": covers.nonzero()[:, 0].tolist(),
                       "median_G": float(G[m].median()), "centre": points[m].mean(0).tolist()})
    real = [g for g in groups if g["real"]]
    return {"count": len(groups), "error": len(groups) - N_PILES,
            "spurious": len(groups) - len(real),
            "merged": sum(len(g["piles"]) >= 2 for g in real),
            "missed": int((~found).sum()),
            "split": int((real_per_pile - 1).clamp_min(0).sum()),
            "median_G_real": float(np.median([g["median_G"] for g in real])) if real else float("nan"),
            "median_G_spurious": float(np.median([g["median_G"] for g in groups if not g["real"]]))
            if len(real) < len(groups) else float("nan"),
            "groups": groups}


def count_2d(masks, qi):
    """Mask blobs per training photo (perfect masks: the best a 2D counter could do per photo)."""
    per_photo = []
    for mask in masks:
        m = mask[..., qi].cpu().numpy().astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        per_photo.append(int((stats[1:, cv2.CC_STAT_AREA] >= MIN_PIXELS).sum()))
    return {"max": max(per_photo), "median": float(np.median(per_photo)), "sum": sum(per_photo)}


# ---- One level -----------------------------------------------------------------------

def nearest_truth_index(points, gt, budget=2 ** 26):
    chunk = max(1, budget // len(gt["means"]))
    dist, idx = [], []
    for i in range(0, len(points), chunk):
        d, j = torch.cdist(points[i:i + chunk], gt["means"]).min(1)
        dist.append(d)
        idx.append(j)
    return torch.cat(dist), torch.cat(idx)


def score_level(level, gt, device):
    scene_name, description = RUNS[level]
    scene_dir, splat_dir = DATA / scene_name, OUT / level / "splat"
    if not (splat_dir / "model.pt").exists():
        print(f"{level}: no trained splat in {splat_dir}, skipping")
        return None
    scene = load_scene(scene_dir, 1, TEST_EVERY)
    cams = [c.to(device) for c in scene.train_cams]
    masks = load_masks(scene_dir, training_names(scene_dir), device)
    splat = load_splat(splat_dir / "model.pt", device)
    means, opacity = splat["means"], splat["opacities"]
    n = len(means)

    qi = QUERIES.index("pipe_pile")
    votes = accumulate_votes(splat, cams, masks)
    trust = trust_scores(votes)
    f, R, G = trust["f"][:, qi], trust["R"][:, qi], trust["G"]
    seen = votes["total"] > 0
    cand = seen & (votes["yes"][:, qi] > 0)
    cand_idx = cand.nonzero()[:, 0]
    nb = knn(means, cand_idx, seen.nonzero()[:, 0], K_NEIGHBOURS)

    dist = torch.full((n,), float("inf"), device=device)
    pile_id = torch.full((n,), -1, dtype=torch.long, device=device)
    d, j = nearest_truth_index(means[seen], gt)
    dist[seen] = d
    on_pile = (gt["labels"][j] == PILE) & (d < SURFACE_TOL)
    pile_id[seen] = torch.where(on_pile, gt["instances"][j], torch.full_like(j, -1))

    selections = {"oracle": pile_id >= 0, "plain": cand & (f > 0),
                  "R": decide(f, R, cand_idx, nb), "RxG": decide(f, R * G, cand_idx, nb)}
    metrics = json.loads((splat_dir / "metrics.json").read_text())
    result = {"level": level, "description": description, "test_psnr": metrics["test_psnr"], "gaussians": n,
              "true_count": N_PILES, "count_2d": count_2d(masks, qi), "methods": {}, "groups": {}}
    keep_all = {}
    for name, sel in selections.items():
        keep = sel & (opacity >= MIN_OPACITY)
        group = connected_groups(means[keep])
        idx = keep.nonzero()[:, 0]
        res = match(group, means[idx], pile_id[idx], opacity[idx], G[idx])
        result["groups"][name] = res.pop("groups")
        result["methods"][name] = res
        keep_all[name] = (idx, group)
        # How sensitive is the count to the linking distance?
        result["methods"][name]["count_by_eps"] = {
            str(e): int((connected_groups(means[keep], e).unique() >= 0).sum()) for e in (0.15, 0.25, 0.4, 0.6)}

    out = OUT / level
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    figure_top_view(out / "top_view.png", means, keep_all, result, level)
    m, c2 = result["methods"], result["count_2d"]
    print(f"== {level} ({description}): PSNR {metrics['test_psnr']:.1f} dB | true {N_PILES} piles | "
          f"2D blobs per photo: max {c2['max']}, sum {c2['sum']}")
    for name, r in m.items():
        print(f"   {METHODS[name]:20s} count {r['count']:2d} (spurious {r['spurious']}, merged {r['merged']}, "
              f"missed {r['missed']}, split {r['split']}) | by eps {r['count_by_eps']} | "
              f"median G real {r['median_G_real']:.2e} spurious {r['median_G_spurious']:.2e}")
    return result


# ---- Figures and summary --------------------------------------------------------------

def figure_top_view(path, means, keep_all, result, level):
    """Selected Gaussians from above, coloured by group, with the true piles and the walk."""
    fig, axes = plt.subplots(1, len(keep_all), figsize=(4.2 * len(keep_all), 6.2), dpi=100, squeeze=False)
    walk_xy = torch.stack([c.position for c in walk(120)])[:, :2].numpy()
    cmap = plt.get_cmap("tab20")
    for ax, (name, (idx, group)) in zip(axes[0], keep_all.items()):
        xy = means[idx, :2].cpu().numpy()
        g = group.cpu().numpy()
        ax.scatter(xy[g < 0, 0], xy[g < 0, 1], s=0.3, c="lightgray")
        for k, gid in enumerate(np.unique(g[g >= 0])):
            ax.scatter(xy[g == gid, 0], xy[g == gid, 1], s=0.3, color=cmap(k % 20))
        for px, py in COUNT_PILES:
            ax.add_patch(plt.Rectangle((px - 0.45, py - 1.25), 0.9, 2.5, fill=False, ec="black", lw=0.8))
        if level != "orbit":
            ax.plot(walk_xy[:, 0], walk_xy[:, 1], "-", color="tab:red", lw=1)
        r = result["methods"][name]
        ax.set_title(f"{METHODS[name]}\ncount {r['count']} (true {N_PILES}): "
                     f"{r['spurious']} spurious, {r['merged']} merged, {r['missed']} missed", fontsize=8)
        ax.set_xlim(-7, 8)
        ax.set_ylim(-3, 27)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    fig.suptitle(f"{level}: selected 'pipe pile' Gaussians from above, one colour per group "
                 f"(boxes = true piles, red = walk)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_summary(results):
    rows = [r for r in results.values() if r]
    lines = ["# Counting results (synthetic site, 7 rebar piles)", "",
             f"Count = groups of selected Gaussians linked within {EPS} m, at least {MIN_CLUSTER} Gaussians "
             "each. Spurious = a group that is mostly ghosts or other surfaces; merged = one group covering "
             "2+ piles; missed = a pile no group covers. 2D: blobs per training photo with perfect masks.", "",
             "| level | PSNR | 2D max / sum | oracle | plain | R | R x G | plain: spurious / merged / missed |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["methods"]
        p = m["plain"]
        lines.append(f"| {r['level']} | {r['test_psnr']:.1f} | {r['count_2d']['max']} / {r['count_2d']['sum']} | "
                     + " | ".join(str(m[k]["count"]) for k in METHODS)
                     + f" | {p['spurious']} / {p['merged']} / {p['missed']} |")
    lines += ["", "Median G of real vs spurious groups (plain voting): does a whole ghost group have low G?", "",
              "| level | real groups | spurious groups |", "|---|---|---|"]
    for r in rows:
        p = r["methods"]["plain"]
        lines.append(f"| {r['level']} | {p['median_G_real']:.2e} | {p['median_G_spurious']:.2e} |")
    lines += ["", "Plain-voting count by linking distance (m):", "",
              "| level | " + " | ".join(rows[0]["methods"]["plain"]["count_by_eps"]) + " |",
              "|---|" + "---|" * len(rows[0]["methods"]["plain"]["count_by_eps"])]
    for r in rows:
        lines.append(f"| {r['level']} | " + " | ".join(str(v) for v in r["methods"]["plain"]["count_by_eps"].values())
                     + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


# ---- Entry points ---------------------------------------------------------------------

def make():
    device = "cuda"
    gt = {k: v.to(device) for k, v in build_site(piles=COUNT_PILES).items()}
    torch.save({k: v.cpu() for k, v in gt.items()} | {"objects": OBJECTS}, DATA / "count_ground_truth.pt")
    print(f"Counting site: {len(gt['means'])} Gaussians, {N_PILES} piles "
          f"({int((gt['labels'] == PILE).sum())} pile Gaussians)")
    shots = []
    for level in SCENES:
        shots += write_level(gt, level, DATA / f"count_{level}", device)
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=100)
    for ax, (title, image, masks) in zip(axes, [s for s in shots if s[0].startswith("walk,")]):
        tint = image.clone()
        tint[masks[..., 1]] = tint[masks[..., 1]] * 0.4 + torch.tensor([0.0, 1.0, 1.0]) * 0.6
        ax.imshow(tint.numpy())
        ax.set_title(f"{title}: pile masks in cyan", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "count_site_photos.png")
    plt.close(fig)


def score(levels):
    device = "cuda"
    gt = {k: v.to(device) for k, v in torch.load(DATA / "count_ground_truth.pt", weights_only=True).items()
          if torch.is_tensor(v)}
    results = {lv: score_level(lv, gt, device) for lv in levels}
    write_summary(results)
    print(f"\nSummary: {OUT / 'summary.md'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("make", "score"))
    p.add_argument("--levels", nargs="+", choices=list(RUNS), default=list(RUNS))
    args = p.parse_args()
    make() if args.stage == "make" else score(args.levels)
