"""Pick a prompt's object ID from text with CLIP, so no hand mask is needed.

lift_eval.py picks IDs with the hand mask (oracle, an upper bound). Here the
choice uses only the training photos and the prompt text:

  1. For every DEVA object ID, take the 8 training photos where it covers the
     most pixels. In each, crop its bounding box (plus 10% margin, made
     square) twice: as it is, and with everything outside the ID greyed out.
  2. Encode all crops with CLIP (ViT-B-16, LAION-2B) and average them: one
     image embedding per ID.
  3. Encode the prompt ("a photo of a {prompt}." and a few other templates,
     averaged) and take the single ID with the highest cosine similarity.

The rule is fixed in advance (top-1, no thresholds), so nothing is tuned on
the test masks. Objects that DEVA split into several IDs will only get one
part; that is a known loss of top-1.

Run:  .venv\\Scripts\\python direction_1\\lerf_mask\\clip_pick.py figurines ramen teatime
Writes direction_1/outputs/lerf_mask/<scene>/clip_ids.json; lift_eval.py then scores it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lift_eval import DATA, OUT, id_map, names  # noqa: E402

MODEL, PRETRAINED = "ViT-B-16", "laion2b_s34b_b88k"
PHOTOS_PER_ID = 8
MARGIN = 0.1
TEMPLATES = ["a photo of a {}.", "a photo of the {}.", "a close-up photo of a {}.", "a cropped photo of a {}.", "{}"]
GREY = (124, 116, 104)   # CLIP's mean colour, so masked-out pixels carry no signal


def prompts(scene_dir):
    return sorted({p.stem for p in (scene_dir / "test_mask").glob("*/*.png")})


def square_box(ys, xs, h, w):
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    side = max(y1 - y0, x1 - x0) * (1 + 2 * MARGIN)
    side = max(side, 32)
    return [int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)]


@torch.no_grad()
def run(scene_name, model, preprocess, tokenizer):
    scene_dir = DATA / scene_name
    train_names, _ = names(scene_dir)
    masks = [id_map(scene_dir, n) for n in train_names]
    ids = sorted({int(v) for m in masks for v in np.unique(m)} - {0})   # 0 = no object
    area = np.stack([np.bincount(m.ravel(), minlength=256)[ids] for m in masks])   # (photos, K)

    # 1-2. One image embedding per ID.
    id_emb = []
    for k, obj in enumerate(ids):
        best = [i for i in np.argsort(-area[:, k])[:PHOTOS_PER_ID] if area[i, k] > 0]
        crops = []
        for i in best:
            img = np.array(Image.open(scene_dir / "images" / train_names[i]).convert("RGB"))
            region = masks[i] == obj
            assert region.shape == img.shape[:2], (region.shape, img.shape)
            ys, xs = np.nonzero(region)
            box = square_box(ys, xs, *region.shape)
            greyed = img.copy()
            greyed[~region] = GREY
            for arr in (img, greyed):
                # crop() pads outside the photo with black; fine for a margin.
                crops.append(preprocess(Image.fromarray(arr).crop(box)))
        e = model.encode_image(torch.stack(crops).cuda())
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(0)
        id_emb.append(e / e.norm())
    id_emb = torch.stack(id_emb)   # (K, D)

    # 3. Text embedding per prompt, top-1 ID.
    result = {}
    for prompt in prompts(scene_dir):
        t = model.encode_text(tokenizer([tpl.format(prompt) for tpl in TEMPLATES]).cuda())
        t = t / t.norm(dim=-1, keepdim=True)
        t = t.mean(0)
        t = t / t.norm()
        sim = (id_emb @ t).cpu().numpy()
        order = np.argsort(-sim)
        result[prompt] = {"ids": [ids[order[0]]],
                          "top5": [[ids[j], round(float(sim[j]), 4)] for j in order[:5]]}
        print(f"  {prompt:28s} -> ID {ids[order[0]]:3d}   top5 " +
              " ".join(f"{ids[j]}:{sim[j]:.3f}" for j in order[:5]))
    (OUT / scene_name / "clip_ids.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", nargs="+", choices=["figurines", "ramen", "teatime"])
    args = p.parse_args()
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model = model.cuda().eval()
    tokenizer = open_clip.get_tokenizer(MODEL)
    for s in args.scenes:
        print(s)
        run(s, model, preprocess, tokenizer)
