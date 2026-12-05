# Phase 3: training on Lego

Goal: learn a 3D scene from photos alone. Start from a random cloud of
Gaussians and adjust it until renders through each photo's camera match
that photo. This is the complete 3DGS method, still on our readable
PyTorch renderer.

```powershell
.venv\Scripts\python scripts\03_train.py                # 7000 steps
.venv\Scripts\python scripts\03_train.py --iters 2000   # quick version
```

Code: [`scripts/03_train.py`](../scripts/03_train.py) (training loop),
[`minigs/data.py`](../minigs/data.py), [`minigs/losses.py`](../minigs/losses.py),
[`minigs/densify.py`](../minigs/densify.py), [`minigs/ply.py`](../minigs/ply.py).

## The loop

```
start:  random Gaussians in a cube
repeat:
    pick a training photo and its camera
    render the Gaussians from that camera        (Phase 2)
    loss = 0.8·L1 + 0.2·(1 − SSIM)  vs the photo
    backward → gradients for every Gaussian
    Adam step
    every 100 steps (first half): grow / prune Gaussians
evaluate on test photos that were never trained on
```

## 1. Data

NeRF-Synthetic Lego: Blender renders of a Lego bulldozer, each with its
exact camera. There are 100 training views and 200 test views; we evaluate
on every 8th test view (25). Images are 800×800; we shrink them to 200×200
(`--downscale 4`) so the slow PyTorch renderer can cope.

- The images have a transparent background, filled with white **before**
  shrinking (otherwise edges pick up a dark fringe). The renderer uses the
  same white background, so empty space only has to be transparent.
- Blender stores cameras as camera-to-world matrices with y up and z
  pointing backwards. We flip y and z (to OpenCV's y down, z forward) and
  invert the matrix to get world-to-camera.

## 2. Starting Gaussians

Real photos come with a sparse point cloud from COLMAP (Phase 5), a great
starting point. Synthetic scenes have none, so, like 3DGS, we scatter
random points in a cube around the object (10,000 here; 3DGS uses 100,000):
- grey colour, opacity 0.1
- round, sized to the distance to their 3 nearest neighbours

Most of them are in empty space. At the first densification (step 500) about
9 in 10 have faded to transparent and get pruned.

## 3. The loss

    loss = 0.8 · mean |render − photo|  +  0.2 · (1 − SSIM(render, photo))

L1 compares pixel by pixel. SSIM (structural similarity) compares 11×11
patches: brightness, contrast, and structure. It penalises blur and lost
texture that L1 barely notices. SSIM is 1 for identical images.

## 4. The optimiser

Adam, with the original 3DGS learning rates:

| parameter | rate | note |
|---|---|---|
| positions | 1.6e-4 × scene size | decays 100× over training |
| log scales | 5e-3 | |
| quaternions | 1e-3 | |
| opacities | 5e-2 | the fastest, so they can switch on/off quickly |
| base colour (SH degree 0) | 2.5e-3 | |
| view-dependent colour (SH 1–3) | 2.5e-3 / 20 | slow, so it can't fake geometry |

"Scene size" (`scene_extent`) is 1.1 × the radius of the sphere through the
cameras: 5.2 for Lego. Scaling by it means the same settings work whether
a scene is 1 m or 100 m across.

**SH warm-up:** colour starts view-independent (degree 0) and gains one SH
degree every 1000 steps. Shape gets settled before shine is allowed to
explain anything.

## 5. Densification (adaptive density control)

The heart of 3DGS, in [`densify.py`](../minigs/densify.py). Gradient descent
can move Gaussians but never add or remove one, so every 100 steps (from
step 500 to half-way):

**Where to add.** For each Gaussian, average the length of the gradient of
its *2D screen position* over the views where it was visible. A large value
means the optimiser keeps tugging it around: the area is under-fitted. The
threshold is 0.0002 in normalised screen units (−1..1 across the image), as
in 3DGS.

**How to add:**
- *small* Gaussian (largest scale ≤ 1% of scene size) → **clone**: an
  identical copy. Both get pulled apart by later gradients. This fills gaps.
- *big* Gaussian → **split** into 2 at random points drawn from the
  original Gaussian itself, each with scales ÷ 1.6. This adds detail where
  one big blob was covering it.

**What to remove (prune):** Gaussians with opacity < 0.005, and (after the
first reset) ones larger than 10% of the scene.

**Opacity reset:** every tenth of training (3000 of 30,000 steps in the
paper), all opacities are cut to ≤ 0.01. Gaussians that matter regain
opacity within about a hundred steps. "Floaters" (stray blobs in empty space)
don't, and get pruned. The dips in `curves.png` are these resets.

**The fiddly part:** when the set of Gaussians changes, every parameter
tensor changes length. So do Adam's two running averages per parameter.
New Gaussians get zero momentum, and removed ones lose theirs. That's what
`append`, `keep` and `_replace` do.

## 6. Evaluation

Quality is measured only on **test views**, i.e. camera positions that were
never trained on. That checks that the model learned the 3D scene, not just
memorised 100 photos. `test_views.png` shows ground truth, render and the
error for 4 of them.

## Results (7000 steps, 200×200, RTX 4060 laptop)

| step | test PSNR | test SSIM | Gaussians |
|---|---|---|---|
| 1000 | 24.6 dB | 0.891 | 10,816 |
| 2000 | 28.1 dB | 0.951 | 46,165 |
| 3000 | 30.3 dB | 0.969 | 61,844 |
| 4000 | 32.2 dB | 0.979 | 68,009 |
| 7000 | **33.15 dB** | **0.984** | 68,009 |

- **Time:** 24.8 minutes. A step took 80 ms with a few thousand Gaussians
  and 212 ms with 68,000: our renderer slows down as the scene grows. Peak
  GPU memory was only 0.66 GB, thanks to checkpointing in `rasterize.py`.
- **How the set evolved:** 10,000 random Gaussians → 1,408 after the first
  prune (step 500) → 68,009 when densification stopped (step 3,400). Each
  opacity reset shows as a dip in the curves, and right after one up to
  4,600 faded Gaussians were pruned.
- **Training views reach 35.3 dB, test views 33.2 dB.** The 2 dB gap is
  the price of seeing each spot from only 100 angles.
- **What remains wrong** (error row of `test_views.png`): thin edges and
  the dark tracks, where small details sit next to big brightness changes.

For reference, the 3DGS paper reports 35.8 dB on Lego at full 800×800 after
30,000 steps. That's not directly comparable (different resolution and
length), but it's the right neighbourhood.

## Our setup vs the original 3DGS

| | 3DGS paper | here |
|---|---|---|
| resolution | 800×800 | 200×200 |
| steps | 30,000 | 7,000 |
| random starting points | 100,000 | 10,000 |
| densify | steps 500–15,000 | steps 500–3,500 |
| opacity reset | every 3,000 | every 700 |
| prune by screen size | yes (> 20 px) | no (gsplat's default) |
| renderer | CUDA | our PyTorch (Phase 2) |

Phase 4 swaps in gsplat's CUDA renderer to go to full resolution and 30,000
steps.

## Viewing the result in 3D

`outputs/03_lego/lego.ply` is in the standard 3DGS format. Drag it onto
[SuperSplat](https://superspl.at/editor) in a browser to fly around it.
Lego's world is z-up, so it may appear lying on its side; rotate it in the
viewer.

## Things to try

- `--init-points 2000` vs `--init-points 30000`: how much does the starting
  cloud matter when densification can fix it?
- Turn densification off: in `03_train.py`, set `DensifyConfig(start=10**9, ...)`.
  Without growing, 10,000 Gaussians can't hold the detail.
- `--sh-degree 0`: no view-dependent colour. Compare the test PSNR. Lego is
  mostly matte, so the difference may be small; shiny scenes need it more.
- `--downscale 8` (100×100, fast) or `--downscale 2` (400×400, slow).
