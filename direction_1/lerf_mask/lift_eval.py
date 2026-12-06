"""LERF-Mask with training-free lifting: how good is plain voting on real scenes?

Data: the three LERF-Mask scenes as packed by Gaussian Grouping
(https://huggingface.co/mqye/Gaussian-Grouping/tree/main/data/lerf_mask),
unzipped into direction_1/data/lerf_mask/<scene>/.

Splats, trained from the 3dgs-implementation folder (30-45 min each):
    .venv\\Scripts\\python scripts\\03_train.py --backend gsplat --test-prefix test_
        --scene ..\\direction_1\\data\\lerf_mask\\figurines --iters 30000 --eval-every 5000
        --out ..\\direction_1\\outputs\\lerf_mask\\figurines\\splat

For each scene we have a trained splat (scripts/03_train.py --test-prefix test_),
SAM masks on every training photo that DEVA tracked across the video so each
object keeps one ID (object_mask/), and hand-drawn masks for 7 or so text
prompts on 2-4 test photos (test_mask/<view>/<prompt>.png).

Steps
  1. Votes. One backward pass per photo gives, for every Gaussian and every
     object ID, its blending weight alpha*T inside that ID's pixels
     (the same trick as direction 1's lifting.py, with one channel per ID).
  2. Which IDs does a prompt mean? Here: oracle choice. Each Gaussian takes
     the ID with the most weight, and these labels are rendered at the test
     photo (the test photos have no SAM masks of their own). An ID is taken
     if more than half of its rendered area lies inside the hand mask.
     This uses the answer, so it is an upper bound: it removes the "text ->
     ID" step and leaves only lifting and splat quality. (Gaussian Grouping
     uses Grounding DINO for this step; clip_pick.py does it from the text.)
  3. Selection = plain voting on the chosen IDs: keep a Gaussian if more of
     its weight lands inside those IDs than outside (f > 0).
  4. Render the selection at the test photo (kept if coverage > 0.5) and
     compare with the hand mask: IoU and boundary IoU, scored like Gaussian
     Grouping's script (mean over views per prompt, then mean over prompts).

Versions scored per prompt:
  ids       the rendered ID map itself, restricted to the oracle IDs (argmax
            labels, no voting threshold).
  vote      plain voting (f > 0) on the oracle IDs from the same test photo.
  vote_loo  plain voting on the oracle IDs from the other test photos only
            (prompts annotated on 2+ photos).
  clip      plain voting on the one ID that CLIP picks from the prompt text
            (clip_pick.py). No hand mask at all: the fair comparison.

Run:  .venv\\Scripts\\python direction_1\\lerf_mask\\lift_eval.py figurines [ramen teatime]
Writes direction_1/outputs/lerf_mask/<scene>/results.json and .../lerf_mask/summary.md.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
D1 = HERE.parent                                              # direction_1: lifting.py, data/, outputs/
sys.path.insert(0, str(D1.parent / "3dgs-implementation"))    # for minigs
sys.path.insert(0, str(D1))

from minigs.colmap import find_sparse, read_images  # noqa: E402
from minigs.data import load_scene  # noqa: E402
from lifting import load_splat, render_features  # noqa: E402

DATA = D1 / "data" / "lerf_mask"
OUT = D1 / "outputs" / "lerf_mask"
CHUNK = 48          # ID channels per backward pass (memory)
TAKE_ID = 0.5       # oracle: take an ID if more than this share of it is inside the hand mask
PUBLISHED = {       # mIoU / mBIoU from the papers (B3-Seg Table 1; GG Table 3)
    "Gaussian Grouping (trained)": {"figurines": (69.7, 67.9), "ramen": (77.0, 68.7), "teatime": (71.7, 66.1)},
    "FlashSplat, recon cams (training-free)": {"figurines": (71.6, 69.1), "ramen": (71.4, 66.3),
                                               "teatime": (86.6, 83.9)},
    "B3-Seg (training-free)": {"figurines": (88.3, 85.4), "ramen": (75.3, 69.7), "teatime": (89.8, 88.0)},
}


# ---- scoring, as in Gaussian Grouping's script/eval_lerf_mask.py ------------
def mask_to_boundary(mask, dilation_ratio=0.02):
    h, w = mask.shape
    dilation = max(1, int(round(dilation_ratio * np.sqrt(h ** 2 + w ** 2))))
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=dilation)[1:h + 1, 1:w + 1]
    return mask - eroded


def iou(gt, pred):
    return float(np.logical_and(gt, pred).sum() / max(1, np.logical_or(gt, pred).sum()))


def boundary_iou(gt, pred):
    g, p = mask_to_boundary(gt.astype(np.uint8)), mask_to_boundary(pred.astype(np.uint8))
    return float(((g * p) > 0).sum() / max(1, ((g + p) > 0).sum()))


# ---- data --------------------------------------------------------------------
def names(scene_dir):
    """Photo names in the order load_scene uses: sorted, test_* held out."""
    entries = sorted(e["name"] for e in read_images(find_sparse(scene_dir) / "images.bin").values())
    test = [n for n in entries if n.startswith("test_")]
    return [n for n in entries if n not in test], test


def id_map(scene_dir, name):
    return np.array(Image.open(scene_dir / "object_mask" / (Path(name).stem + ".png")))


@torch.no_grad()
def rendered_coverage(splat, cam, keep):
    cov, _ = render_features(splat, cam, keep.float()[:, None])
    return cov[..., 0].cpu().numpy()


def accumulate_id_votes(splat, cams, train_names, scene_dir, ids):
    """votes (N, K): each Gaussian's weight inside each ID's pixels, summed over photos."""
    n, k = splat["means"].shape[0], len(ids)
    lut = torch.full((256,), -1, dtype=torch.long)
    lut[torch.tensor(ids)] = torch.arange(k)
    votes = torch.zeros(n, k, device="cuda")
    for i, (cam, name) in enumerate(zip(cams, train_names)):
        idx = lut[torch.from_numpy(id_map(scene_dir, name).astype(np.int64))].cuda()  # (H, W) in 0..K-1
        for c0 in range(0, k, CHUNK):
            c1 = min(k, c0 + CHUNK)
            onehot = torch.zeros(*idx.shape, c1 - c0, device="cuda")
            inside = (idx >= c0) & (idx < c1)
            onehot[inside, idx[inside] - c0] = 1
            feats = torch.zeros(n, c1 - c0, device="cuda", requires_grad=True)
            img, _ = render_features(splat, cam, feats)
            (img * onehot).sum().backward()
            votes[:, c0:c1] += feats.grad
        if (i + 1) % 50 == 0:
            print(f"  votes: {i + 1}/{len(cams)} photos", flush=True)
    return votes


@torch.no_grad()
def rendered_id_map(splat, cam, label, k):
    """Per pixel, the ID whose Gaussians cover it most (label: (N,) column index, -1 = unseen)."""
    best = torch.zeros(cam.height, cam.width, device="cuda")
    arg = torch.full((cam.height, cam.width), -1, dtype=torch.long, device="cuda")
    for c0 in range(0, k, CHUNK):
        c1 = min(k, c0 + CHUNK)
        onehot = torch.zeros(len(label), c1 - c0, device="cuda")
        inside = (label >= c0) & (label < c1)
        onehot[inside, label[inside] - c0] = 1
        cov, _ = render_features(splat, cam, onehot)
        m, a = cov.max(-1)
        better = m > best
        best[better], arg[better] = m[better], a[better] + c0
    arg[best < 0.5] = -1   # nothing solid there
    return arg.cpu().numpy()


def oracle_ids(idmap, gt):
    """IDs (on this photo) with more than TAKE_ID of their area inside the hand mask."""
    out = []
    for v in np.unique(idmap):
        region = idmap == v
        if v >= 0 and (region & gt).sum() > TAKE_ID * region.sum():
            out.append(int(v))
    return out


def run(scene_name):
    scene_dir = DATA / scene_name
    out_dir = OUT / scene_name
    splat = load_splat(out_dir / "splat" / "model.pt")
    scene = load_scene(scene_dir, 1, test_prefix="test_")
    train_cams = [c.to("cuda") for c in scene.train_cams]
    test_cams = [c.to("cuda") for c in scene.test_cams]
    train_names, test_names = names(scene_dir)
    assert len(train_names) == len(train_cams) and len(test_names) == len(test_cams)

    ids = sorted({int(v) for n in train_names for v in np.unique(id_map(scene_dir, n))})
    print(f"{scene_name}: {splat['means'].shape[0]} Gaussians, {len(train_cams)} photos, {len(ids)} object IDs")
    votes = accumulate_id_votes(splat, train_cams, train_names, scene_dir, ids)
    total = votes.sum(1)
    label = votes.argmax(1)
    label[total <= 0] = -1
    if 0 in ids:
        label[label == ids.index(0)] = -1   # ID 0 is "no object": never a candidate

    # Pass 1: rendered ID map and hand masks for every annotated test photo.
    views = []   # (v, cam, idmap, {prompt: gt})
    for v, (cam, tname) in enumerate(zip(test_cams, test_names)):
        view_dir = scene_dir / "test_mask" / str(v)  # test_mask/<v>/ belongs to test_<v>.jpg
        assert tname == f"test_{v}.jpg", tname
        masks = sorted(view_dir.glob("*.png"))
        if masks:
            idmap = rendered_id_map(splat, cam, label, len(ids))   # column indices, -1 = none
            views.append((v, cam, idmap, {f.stem: np.array(Image.open(f).convert("L")) > 128 for f in masks}))
    picked = {(v, pr): oracle_ids(idmap, gt) for v, _, idmap, gts in views for pr, gt in gts.items()}
    # Text-based choice from clip_pick.py, if it has been run: no hand mask used.
    clip_file = out_dir / "clip_ids.json"
    clip = {pr: [ids.index(i) for i in c["ids"]] for pr, c in json.loads(clip_file.read_text()).items()}         if clip_file.exists() else {}

    def selection(cols, cam):
        if not cols:
            return None
        yes = votes[:, cols].sum(1)
        keep = (2 * yes > total) & (total > 0)   # f > 0: more yes than no
        return rendered_coverage(splat, cam, keep) > 0.5

    # Pass 2: score three versions per prompt and photo.
    per_prompt = {}
    for v, cam, idmap, gts in views:
        for prompt, gt in gts.items():
            same = picked[(v, prompt)]
            others = sorted({c for (u, pr), cs in picked.items() if pr == prompt and u != v for c in cs})
            preds = {"ids": np.isin(idmap, same),                # argmax labels, IDs from this photo
                     "vote": selection(same, cam)}                # f > 0, IDs from this photo
            if any(pr == prompt and u != v for (u, pr) in picked):  # needs another photo with this prompt
                preds["vote_loo"] = selection(others, cam)        # f > 0, IDs from the other photos only
            if prompt in clip:
                preds["clip"] = selection(clip[prompt], cam)      # f > 0, ID picked by CLIP from the text
                r_clip = [ids[c] for c in clip[prompt]]
            r = per_prompt.setdefault(prompt, {"ids_here": [], "ids_other": []})
            r["ids_here"].append([ids[c] for c in same])
            r["ids_other"].append([ids[c] for c in others])
            if prompt in clip:
                r["ids_clip"] = r_clip
            for key, pred in preds.items():
                pred = np.zeros_like(gt) if pred is None else pred
                r.setdefault("iou_" + key, []).append(iou(gt, pred))
                r.setdefault("biou_" + key, []).append(boundary_iou(gt, pred))
                if key == "vote":
                    Image.fromarray((pred * 255).astype(np.uint8)).save(out_dir / f"pred_{v}_{prompt}.png")

    keys = [m + k for k in KEYS for m in ("iou_", "biou_")]
    # vote_loo only exists for prompts annotated on 2+ test photos (teatime has 5 on one photo only).
    summary = {p: {k: float(np.mean(r[k])) for k in keys if k in r} | {k: r[k] for k in ("ids_here", "ids_other", "ids_clip") if k in r}
               for p, r in per_prompt.items()}
    means = {k: 100 * float(np.mean([s[k] for s in summary.values() if k in s])) for k in keys
             if any(k in s for s in summary.values())}
    means["loo_prompts"] = sum("iou_vote_loo" in s for s in summary.values())
    means["prompts"] = len(summary)
    result = {"scene": scene_name, "gaussians": int(splat["means"].shape[0]), "ids": len(ids),
              "prompts": summary, "mean": means}
    (out_dir / "results.json").write_text(json.dumps(result, indent=1))
    print("  mIoU  " + "   ".join(f"{k} {means['iou_' + k]:.1f}" for k in KEYS if 'iou_' + k in means))
    for p, s in summary.items():
        print(f"    {p:28s} " + "  ".join(f"{k} {100 * s['iou_' + k]:5.1f}" if 'iou_' + k in s else f"{k}   n/a"
                                             for k in KEYS))
    return result


KEYS = ("ids", "vote", "vote_loo", "clip")
LABELS = {"ids": "Ours: argmax ID labels, IDs picked on the same test photo",
          "vote": "Ours: plain voting (f > 0), IDs picked on the same test photo",
          "vote_loo": "Ours: plain voting (f > 0), IDs picked on the other test photos (prompts on 2+ photos only)",
          "clip": "Ours: plain voting (f > 0), one ID picked by CLIP from the prompt text (no hand mask)"}


def write_summary():
    rows = []
    results = {p.parent.name: json.loads(p.read_text()) for p in sorted(OUT.glob("*/results.json"))}
    scenes = [s for s in ("figurines", "ramen", "teatime") if s in results]
    head = "| Method | " + " | ".join(f"{s} mIoU / mBIoU" for s in scenes) + " | mean mIoU |"
    rows += [head, "|" + "---|" * (len(scenes) + 2)]
    for name, vals in PUBLISHED.items():
        cells = [f"{vals[s][0]:.1f} / {vals[s][1]:.1f}" for s in scenes]
        rows.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean([vals[s][0] for s in scenes]):.1f} |")
    for key in KEYS:
        if not all("iou_" + key in results[s]["mean"] for s in scenes):
            continue
        cells = [f"{results[s]['mean']['iou_' + key]:.1f} / {results[s]['mean']['biou_' + key]:.1f}" for s in scenes]
        rows.append(f"| {LABELS[key]} | " + " | ".join(cells) +
                    f" | {np.mean([results[s]['mean']['iou_' + key] for s in scenes]):.1f} |")
    text = "\n".join(rows) + "\n"
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", nargs="+", choices=["figurines", "ramen", "teatime"])
    args = p.parse_args()
    for s in args.scenes:
        run(s)
    write_summary()
