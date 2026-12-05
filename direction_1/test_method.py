"""The go/no-go test: among the Gaussians that NormLift-style R trusts, does a
low viewing-direction spread G mark the ones plain voting gets wrong?

Run after make_scenes.py and training (run_all.ps1 does all three):
    3dgs-implementation\\.venv\\Scripts\\python direction_1\\test_method.py [--levels walk orbit ...]

For each capture level and query ("excavator", "pipe_pile"):
  1. votes, R and G for every Gaussian of the frozen splat (lifting.py)
  2. three selections: plain voting, trust = R, trust = R x G
  3. scores against the truth:
       3D IoU      selected vs truly-on-the-object Gaussians, weighted by opacity
       ghost share how much of the selection (by opacity) is ghosts: Gaussians
                   more than 25 cm from every true surface
       2D IoU      rendered selection vs true mask, at test views on the walking
                   path and off to the side
  4. go/no-go numbers. "Mislabelled" = plain voting disagrees with the truth.
       AUROC: the chance that a random mislabelled Gaussian has lower G than a
       random correct one. 0.5 = G knows nothing, 1 = G separates them perfectly.
       "same distance": the same AUROC computed within groups of Gaussians at
       similar distance from the cameras, so G can't score just by knowing
       what is far away.
Writes outputs/<level>/<query>/ (figures, results.json) and outputs/summary.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3dgs-implementation"))  # for minigs
from lifting import accumulate_votes, decide, knn, load_splat, render_features, render_rgb, trust_scores  # noqa: E402
from minigs.camera import Camera  # noqa: E402
from minigs.colmap import find_sparse, read_images  # noqa: E402
from minigs.data import load_scene  # noqa: E402
from site_scene import OBJECTS, QUERIES, sky  # noqa: E402

DATA = HERE / "data"
OUTPUTS = HERE / "outputs"
LEVELS = {  # level: (scene folder in data/, description)
    "orbit": ("orbit", "all-round capture, 120 photos"),
    "walk": ("walk", "forward walk, 120 photos"),
    "walk_sparse": ("walk_sparse", "forward walk, 30 photos"),
    "walk_noisy": ("walk_noisy", "forward walk, camera-pose errors"),
    "walk_short": ("walk", "forward walk, only 1,500 training steps"),
    "walk_sfm": ("walk_sfm", "forward walk, COLMAP-like depth errors in the starting points"),
    "walk_random": ("walk_random", "forward walk, random starting points"),
}
METHODS = {"plain": "plain voting", "R": "trust = R", "RxG": "trust = R x G"}
TEST_EVERY = 8        # the split 03_train.py used: every 8th photo was held out
SURFACE_TOL = 0.25    # m: further than this from every true surface = a ghost
MIN_OPACITY = 0.1     # leave nearly invisible Gaussians out of the statistics
TRUSTED_R = 0.5       # "R trusts it"
K_NEIGHBOURS = 16
COLOURS = {"object": (0.95, 0.60, 0.10), "ghost": (0.90, 0.10, 0.10), "other": (0.20, 0.40, 0.90)}


# ---- Statistics ------------------------------------------------------------------

def _ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inv]  # ties share their average rank


def auroc(score, positive):
    """Chance that a random positive scores higher than a random negative (ties count half)."""
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((_ranks(score)[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binned_auroc(score, positive, by, bins=5, min_each=5):
    """AUROC within equal-count bins of `by`, averaged (weighted by bin size)."""
    if len(by) < bins:
        return float("nan")
    edges = np.quantile(by, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, by, side="right") - 1, 0, bins - 1)
    values, weights = [], []
    for b in range(bins):
        m = which == b
        if positive[m].sum() >= min_each and (~positive[m]).sum() >= min_each:
            values.append(auroc(score[m], positive[m]))
            weights.append(m.sum())
    return float(np.average(values, weights=weights)) if values else float("nan")


def spearman(a, b):
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1]) if len(a) > 2 else float("nan")


# ---- Loading -----------------------------------------------------------------------

def training_names(scene):
    """Photo names, in the order load_scene returns the training cameras."""
    names = sorted(e["name"] for e in read_images(find_sparse(scene) / "images.bin").values())
    return [n for i, n in enumerate(names) if i % TEST_EVERY != 0]


def load_masks(scene, names, device):
    """One (H, W, Q) float tensor per photo, a channel per query."""
    return [torch.stack([torch.from_numpy(np.asarray(Image.open(scene / "masks" / q / n)) > 127)
                         for q in QUERIES], -1).float().to(device) for n in names]


def load_eval_views(device):
    """{query: {"path" | "side": (cameras, true masks (V, H, W))}}"""
    ev = torch.load(DATA / "eval_views.pt", weights_only=True)

    def camera(viewmat):
        return Camera(viewmat.to(device), ev["fx"], ev["fy"], ev["cx"], ev["cy"], ev["width"], ev["height"])

    return {q: {s: ([camera(v) for v in d["viewmats"]], d["masks"].to(device)) for s, d in sets.items()}
            for q, sets in ev["views"].items()}


def nearest_truth(points, gt, budget=2 ** 26):
    """Distance from each point to the nearest true Gaussian, and that Gaussian's label."""
    chunk = max(1, budget // len(gt["means"]))
    dist, label = [], []
    for i in range(0, len(points), chunk):
        d, j = torch.cdist(points[i:i + chunk], gt["means"]).min(1)
        dist.append(d)
        label.append(gt["labels"][j])
    return torch.cat(dist), torch.cat(label)


# ---- Scoring -----------------------------------------------------------------------

def score_3d(sel, truth, ghost, weight):
    def w(m):
        return float((weight * m).sum())
    return {"iou_3d": w(sel & truth) / max(w(sel | truth), 1e-9),
            "ghost_share": w(sel & ghost) / max(w(sel), 1e-9),
            "other_surface_share": w(sel & ~truth & ~ghost) / max(w(sel), 1e-9),
            "selected": int(sel.sum())}


@torch.no_grad()
def score_2d(splat, selections, views, min_pixels=50):
    """Mean IoU of the rendered selections against the true masks, per test-view set."""
    feats = torch.stack(list(selections.values()), 1).float()
    out = {m: {} for m in selections}
    for set_name, (cams, true_masks) in views.items():
        ious = []
        for cam, true in zip(cams, true_masks):
            if true.sum() < min_pixels:  # object not in this view
                continue
            pred = render_features(splat, cam, feats)[0] > 0.5
            inter = (pred & true[..., None]).sum((0, 1))
            union = (pred | true[..., None]).sum((0, 1))
            ious.append((inter / union.clamp_min(1)).cpu())
        mean = torch.stack(ious).mean(0) if ious else torch.full((len(selections),), float("nan"))
        for k, m in enumerate(selections):
            out[m][f"iou_2d_{set_name}"] = float(mean[k])
    return out


DROP_FRACTIONS = torch.linspace(0, 0.6, 31)


def pruning_curve(score, sel, truth, ghost, weight):
    """3D IoU and ghost share after dropping the lowest-scoring part of a selection.

    For each fraction in DROP_FRACTIONS, that share of the selected Gaussians
    (by count, lowest score first) is removed.
    """
    order = sel.nonzero()[:, 0]
    order = order[score[order].argsort()]
    w, t, gh = weight[order], weight[order] * truth[order], weight[order] * ghost[order]

    def left(x):  # sum over what is kept after dropping the first k, for every k
        return x.sum() - torch.cat([x.new_zeros(1), x.cumsum(0)])

    k = (DROP_FRACTIONS.to(w.device) * len(order)).long()
    mass, inter, ghosts = left(w)[k], left(t)[k], left(gh)[k]
    iou = inter / (mass + (weight * truth).sum() - inter).clamp_min(1e-9)
    return iou.cpu().numpy(), (ghosts / mass.clamp_min(1e-9)).cpu().numpy()


def go_no_go(wrong, R, G, dist):
    """The numbers that decide whether G is worth pursuing (all inputs numpy, one row per Gaussian)."""
    trusted = R >= TRUSTED_R
    tw, tc = trusted & wrong, trusted & ~wrong
    return {
        "considered": int(len(wrong)),
        "mislabelled": int(wrong.sum()),
        "mislabelled_share": float(wrong.mean()) if len(wrong) else float("nan"),
        "mislabelled_trusted_by_R": float(trusted[wrong].mean()) if wrong.any() else float("nan"),
        "auroc_G_among_R_trusted": auroc(-G[trusted], wrong[trusted]),
        "auroc_G_among_R_trusted_same_distance": binned_auroc(-G[trusted], wrong[trusted], dist[trusted]),
        "auroc_R": auroc(-R, wrong),
        "auroc_G": auroc(-G, wrong),
        "auroc_RxG": auroc(-(R * G), wrong),
        "spearman_G_vs_camera_distance": spearman(G, dist),
        "median_G_trusted_correct": float(np.median(G[tc])) if tc.any() else float("nan"),
        "median_G_trusted_mislabelled": float(np.median(G[tw])) if tw.any() else float("nan"),
    }


# ---- Figures -----------------------------------------------------------------------

def _show(ax, img, title):
    ax.imshow(img.clamp(0, 1).cpu().numpy() if torch.is_tensor(img) else img)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


@torch.no_grad()
def figure_selection(path, splat, gt, selections, kind, views, q):
    """Selected Gaussians alone, coloured by what they really are, from test views."""
    side_cams, side_true = views["side"]
    path_cams, path_true = views["path"]
    picks = [("side", side_cams[2]), ("side", side_cams[13]),
             ("path", path_cams[int(path_true.sum((1, 2)).argmax())])]
    colours = torch.zeros(len(kind), 3, device=kind.device)
    for k, name in enumerate(("object", "ghost", "other")):
        colours[kind == k] = torch.tensor(COLOURS[name], device=kind.device)
    white = torch.ones(3, device=kind.device)
    columns = [("true photo", None), ("on-object Gaussians\n(best possible)", kind == 0)] + \
              [(METHODS[m], s) for m, s in selections.items()]
    fig, axes = plt.subplots(len(picks), len(columns), figsize=(3 * len(columns), 2.4 * len(picks)), dpi=100)
    for row, (set_name, cam) in enumerate(picks):
        for col, (title, sel) in enumerate(columns):
            if sel is None:
                img = render_rgb(gt, cam, sky(cam).to(white.device))
            else:
                feats, alpha = render_features(splat, cam, colours, opacities=splat["opacities"] * sel)
                img = feats + (1 - alpha[..., None]) * white
            _show(axes[row, col], img, f"{title} ({set_name} view)" if row == 0 else f"{set_name} view")
    fig.suptitle(f"{q}: selected Gaussians alone. Orange = on the object, red = ghost "
                 f"(> {SURFACE_TOL * 100:.0f} cm from any surface), blue = another surface", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def figure_trust_maps(path, splat, f, R, G, views, q):
    """Own vote, R and G blended into images, like colour, from a path view and a side view."""
    side_cams, _ = views["side"]
    path_cams, path_true = views["path"]
    cams = [("path", path_cams[int(path_true.sum((1, 2)).argmax())]), ("side", side_cams[13])]
    feats = torch.stack([f, R, G.clamp_min(1e-5).log10()], 1)
    fig, axes = plt.subplots(len(cams), 4, figsize=(13, 2.5 * len(cams)), dpi=100)
    for row, (name, cam) in enumerate(cams):
        _show(axes[row, 0], render_rgb(splat, cam, torch.zeros(3, device=f.device)), f"splat ({name} view)")
        img, alpha = render_features(splat, cam, feats)
        img = (img / alpha.clamp_min(1e-6)[..., None]).cpu().numpy()
        for col, (k, title, cmap, lo, hi) in enumerate([(0, "own vote f", "coolwarm", -1, 1),
                                                        (1, "R (NormLift-style)", "viridis", 0, 1),
                                                        (2, "log10 G (direction spread)", "magma", -4, 0)], 1):
            im = axes[row, col].imshow(img[..., k], cmap=cmap, vmin=lo, vmax=hi)
            axes[row, col].set_title(title, fontsize=8)
            axes[row, col].axis("off")
            fig.colorbar(im, ax=axes[row, col], fraction=0.035)
    fig.suptitle(f"{q}: per-Gaussian scores blended into images", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_pruning(path, curves, q, level):
    x = DROP_FRACTIONS.numpy() * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=100)
    for name, (iou, ghost) in curves.items():
        axes[0].plot(x, iou, label=f"lowest {name} first")
        axes[1].plot(x, ghost * 100, label=f"lowest {name} first")
    axes[0].set_ylabel("3D IoU")
    axes[1].set_ylabel("ghost share of selection (%)")
    for ax in axes:
        ax.set_xlabel("% of plain-voting selection dropped")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{level}, {q}: dropping the least-trusted selected Gaussians", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_go_no_go(path, wrong, R, G, dist, stats, q, level):
    trusted = R >= TRUSTED_R
    logG = np.log10(np.clip(G, 1e-6, None))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=100)
    bins = np.linspace(-6, 0, 50)
    for m, name, colour in ((~wrong, "correct", "tab:gray"), (wrong, "mislabelled", "tab:red")):
        sel = trusted & m
        if sel.any():
            axes[0].hist(logG[sel], bins=bins, density=True, alpha=0.6, color=colour, label=f"{name} ({sel.sum()})")
    axes[0].set_xlabel("log10 G")
    axes[0].set_title(f"Gaussians R trusts: AUROC of G {stats['auroc_G_among_R_trusted']:.2f}", fontsize=9)
    axes[0].legend(fontsize=8)
    rng = np.random.default_rng(0)
    for m, name, colour in ((~wrong, "correct", "tab:gray"), (wrong, "mislabelled", "tab:red")):
        idx = np.flatnonzero(trusted & m)
        idx = rng.permutation(idx)[:5000]
        axes[1].scatter(dist[idx], logG[idx], s=2, alpha=0.4, color=colour, label=name)
    axes[1].set_xlabel("distance to nearest training camera (m)")
    axes[1].set_ylabel("log10 G")
    axes[1].set_title(f"same-distance AUROC {stats['auroc_G_among_R_trusted_same_distance']:.2f}, "
                      f"Spearman(G, distance) {stats['spearman_G_vs_camera_distance']:.2f}", fontsize=9)
    axes[1].legend(fontsize=8, markerscale=4)
    fig.suptitle(f"{level}, {q}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---- One capture level ---------------------------------------------------------------

def analyse(level, scene_name, gt, views, device):
    scene_dir = DATA / scene_name
    splat_dir = OUTPUTS / level / "splat"
    if not (splat_dir / "model.pt").exists():
        print(f"{level}: no trained splat in {splat_dir}, skipping")
        return None
    scene = load_scene(scene_dir, 1, TEST_EVERY)
    cams = [c.to(device) for c in scene.train_cams]
    masks = load_masks(scene_dir, training_names(scene_dir), device)
    splat = load_splat(splat_dir / "model.pt", device)
    means, opacity = splat["means"], splat["opacities"]
    n = len(means)

    start = time.perf_counter()
    votes = accumulate_votes(splat, cams, masks)
    trust = trust_scores(votes)
    seen = votes["total"] > 0
    seen_idx = seen.nonzero()[:, 0]
    cand_any = seen & (votes["yes"] > 0).any(1)
    cand_any_idx = cand_any.nonzero()[:, 0]
    neighbours = knn(means, cand_any_idx, seen_idx, K_NEIGHBOURS)
    row = torch.full((n,), -1, dtype=torch.long, device=device)
    row[cand_any_idx] = torch.arange(len(cand_any_idx), device=device)
    torch.cuda.synchronize()
    lift_seconds = time.perf_counter() - start

    # What each Gaussian really is: near which true surface, or a ghost.
    dist = torch.full((n,), float("inf"), device=device)
    label = torch.full((n,), -1, dtype=torch.long, device=device)
    dist[seen_idx], label[seen_idx] = nearest_truth(means[seen_idx], gt)
    ghost = seen & (dist >= SURFACE_TOL)
    cam_dist = torch.cdist(means, torch.stack([c.position for c in cams])).min(1).values

    metrics = json.loads((splat_dir / "metrics.json").read_text())
    print(f"\n== {level}: {LEVELS[level][1]} | splat: {n} Gaussians, test PSNR {metrics['test_psnr']:.2f} dB | "
          f"votes + R + G + neighbours for {len(cams)} views: {lift_seconds:.1f} s")
    results = {}
    for qi, q in enumerate(QUERIES):
        f, R, G = trust["f"][:, qi], trust["R"][:, qi], trust["G"]
        cand = seen & (votes["yes"][:, qi] > 0)
        cand_idx = cand.nonzero()[:, 0]
        nb = neighbours[row[cand_idx]]
        selections = {"plain": cand & (f > 0),
                      "R": decide(f, R, cand_idx, nb),
                      "RxG": decide(f, R * G, cand_idx, nb)}
        truth = seen & (label == OBJECTS[q]) & ~ghost
        kind = torch.full((n,), 2, device=device)  # 0 on this object, 1 ghost, 2 another surface
        kind[truth] = 0
        kind[ghost] = 1

        scores = score_2d(splat, selections, views[q])
        for m, sel in selections.items():
            scores[m].update(score_3d(sel, truth, ghost, opacity))

        pop = seen & (cand | truth) & (opacity >= MIN_OPACITY)
        arrays = [x[pop].cpu().numpy() for x in ((selections["plain"] != truth), R, G, cam_dist)]
        stats = go_no_go(*arrays)

        # Would G help with a different rule? Drop the lowest-scoring selected
        # Gaussians and see what happens (random order as the baseline).
        random_score = torch.rand(n, generator=torch.Generator().manual_seed(0)).to(device)
        curves = {name: pruning_curve(score, selections["plain"], truth, ghost, opacity)
                  for name, score in (("G", G), ("R", R), ("R x G", R * G), ("random", random_score))}
        best = {name: {"iou_3d": float(iou.max()), "drop": float(DROP_FRACTIONS[iou.argmax()]),
                       "iou_3d_drop_10": float(iou[5])} for name, (iou, _) in curves.items()}

        out = OUTPUTS / level / q
        out.mkdir(parents=True, exist_ok=True)
        figure_selection(out / "selection.png", splat, gt, selections, kind, views[q], q)
        figure_trust_maps(out / "trust_maps.png", splat, f, R, G, views[q], q)
        figure_go_no_go(out / "go_no_go.png", *arrays, stats, q, level)
        figure_pruning(out / "pruning.png", curves, q, level)
        results[q] = {"level": level, "query": q, "test_psnr": metrics["test_psnr"], "gaussians": n,
                      "lift_seconds": lift_seconds, "methods": scores, "go_no_go": stats, "pruning": best}
        (out / "results.json").write_text(json.dumps(results[q], indent=2))

        print(f"  {q}: {stats['considered']} Gaussians considered, {stats['mislabelled']} mislabelled by plain "
              f"voting ({stats['mislabelled_share']:.1%}), {stats['mislabelled_trusted_by_R']:.0%} of those "
              f"trusted by R")
        print(f"     AUROC of G among R-trusted: {stats['auroc_G_among_R_trusted']:.3f} "
              f"(same distance: {stats['auroc_G_among_R_trusted_same_distance']:.3f}); "
              f"AUROC R {stats['auroc_R']:.3f}, G {stats['auroc_G']:.3f}, RxG {stats['auroc_RxG']:.3f}")
        for m, s in scores.items():
            print(f"     {METHODS[m]:14s} 3D IoU {s['iou_3d']:.3f}  ghosts {s['ghost_share']:6.1%}  "
                  f"2D IoU path {s['iou_2d_path']:.3f} side {s['iou_2d_side']:.3f}")
        print("     dropping lowest-scored selected Gaussians, best 3D IoU (share dropped): "
              + ", ".join(f"{k} {v['iou_3d']:.3f} ({v['drop']:.0%})" for k, v in best.items()))
    return results


# ---- Summary ---------------------------------------------------------------------------

def write_summary(all_results):
    lines = ["# Go/no-go results (synthetic site)", "",
             "AUROC: chance a mislabelled Gaussian has lower G than a correct one, among Gaussians "
             f"R trusts (R >= {TRUSTED_R}). 0.5 = no signal. 'same dist.' controls for distance to "
             "the cameras.", ""]
    for q in QUERIES:
        rows = [r[q] for r in all_results.values() if r and q in r]
        if not rows:
            continue
        lines += [f"## {q}", "",
                  "| level | PSNR | mislabelled | of those R-trusted | AUROC G | same dist. | "
                  "3D IoU plain / R / RxG | side 2D IoU plain / R / RxG | ghost share plain / RxG |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            s, m = r["go_no_go"], r["methods"]
            lines.append(
                f"| {r['level']} | {r['test_psnr']:.1f} | {s['mislabelled_share']:.1%} | "
                f"{s['mislabelled_trusted_by_R']:.0%} | {s['auroc_G_among_R_trusted']:.2f} | "
                f"{s['auroc_G_among_R_trusted_same_distance']:.2f} | "
                + " / ".join(f"{m[k]['iou_3d']:.3f}" for k in METHODS) + " | "
                + " / ".join(f"{m[k]['iou_2d_side']:.3f}" for k in METHODS) + " | "
                + f"{m['plain']['ghost_share']:.1%} / {m['RxG']['ghost_share']:.1%} |")
        lines += ["", "Dropping the lowest-scored part of the plain-voting selection: best 3D IoU "
                  "(share dropped). An upper bound: the share is picked using the truth.", "",
                  "| level | plain | lowest G dropped | lowest R dropped | lowest R x G dropped | random |",
                  "|---|---|---|---|---|---|"]
        for r in rows:
            p = r["pruning"]
            lines.append(f"| {r['level']} | {r['methods']['plain']['iou_3d']:.3f} | "
                         + " | ".join(f"{p[k]['iou_3d']:.3f} ({p[k]['drop']:.0%})"
                                      for k in ("G", "R", "R x G", "random")) + " |")
        lines.append("")
    (OUTPUTS / "summary.md").write_text("\n".join(lines))

    levels = [lv for lv, r in all_results.items() if r]
    fig, axes = plt.subplots(len(QUERIES), 3, figsize=(15, 3.6 * len(QUERIES)), dpi=100, squeeze=False)
    x = np.arange(len(levels))
    for i, q in enumerate(QUERIES):
        for j, (key, title) in enumerate((("iou_3d", "3D IoU"), ("iou_2d_side", "2D IoU, side views"))):
            for k, m in enumerate(METHODS):
                axes[i, j].bar(x + (k - 1) * 0.27, [all_results[lv][q]["methods"][m][key] for lv in levels],
                               0.27, label=METHODS[m])
            axes[i, j].set_title(f"{q}: {title}", fontsize=10)
        for key, label in (("auroc_G_among_R_trusted", "all"), ("auroc_G_among_R_trusted_same_distance",
                                                                 "same distance")):
            axes[i, 2].plot(x, [all_results[lv][q]["go_no_go"][key] for lv in levels], "o-", label=label)
        axes[i, 2].axhline(0.5, color="gray", ls="--", lw=1)
        axes[i, 2].set_ylim(0.0, 1.0)
        axes[i, 2].set_title(f"{q}: AUROC of G among R-trusted (0.5 = chance)", fontsize=10)
        for ax in axes[i]:
            ax.set_xticks(x, levels, fontsize=8)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "summary.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", nargs="+", choices=list(LEVELS), default=list(LEVELS))
    args = p.parse_args()
    device = "cuda"
    gt = {k: v.to(device) for k, v in torch.load(DATA / "ground_truth.pt", weights_only=True).items()
          if torch.is_tensor(v)}
    views = load_eval_views(device)
    all_results = {lv: analyse(lv, LEVELS[lv][0], gt, views, device) for lv in args.levels}
    write_summary(all_results)
    print(f"\nSummary: {OUTPUTS / 'summary.md'}")


if __name__ == "__main__":
    main()
