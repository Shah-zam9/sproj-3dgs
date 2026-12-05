# Phase 4: the same training, with gsplat's CUDA renderer

Goal: swap our readable-but-slow renderer for gsplat's fast one, show that
nothing else changes, then train Lego the way the paper does: full
800×800 images, 30,000 steps, 100,000 starting points.

```powershell
.venv\Scripts\python scripts\04_compare_backends.py    # same run, both renderers (~4 min)
.venv\Scripts\python scripts\03_train.py --backend gsplat --downscale 1 --iters 30000 --init-points 100000 --out outputs\04_lego_full
```

## What changed in the code

Almost nothing. That's the point.

- `render(..., backend="gsplat")` in [`render.py`](../minigs/render.py) calls
  `gsplat.rasterization` instead of our `project` + `rasterize`.
- Densification needs each Gaussian's 2D-position gradient. gsplat returns
  its projected centres as `meta["means2d"]`; we call `retain_grad()` on
  that exact tensor. With `packed=False` it has one row per Gaussian, the
  same layout as ours.
- `03_train.py` gained `--backend`.

The data loading, loss, optimiser, learning rates and densification
(`densify.py`) are all shared. gsplat also ships its own densification
(`gsplat.DefaultStrategy`) and other tools; we don't use them, so the
training is still entirely ours.

## Check: the same training with both renderers

`04_compare_backends.py` trains Lego at 200×200 for 2000 steps with the same
seed, once per renderer:

| renderer | test PSNR | test SSIM | Gaussians | per step | total |
|---|---|---|---|---|---|
| ours (PyTorch) | 27.06 dB | 0.9219 | 6,814 | 93 ms | 3.1 min |
| gsplat (CUDA) | 27.03 dB | 0.9217 | 6,859 | 13 ms | 0.4 min |

- **Up to step 500:** the runs are identical, including the first
  densification (8,949 pruned in both).
- **After that:** they drift by a hair. At step 600 one cloned 163
  Gaussians and the other 164, because one Gaussian sat right at the
  gradient threshold and float rounding put it on different sides. From
  then on the runs are no longer identical, only equivalent.
- **Speed:** gsplat is 7× faster here. At this tiny size much of each step
  is Python, the SSIM loss and the optimiser, not rendering. At full
  resolution the gap is far larger (below).

## Why the CUDA version is so much faster

Same algorithm, different execution:

| step | ours | gsplat |
|---|---|---|
| projection | batched tensor ops, many small kernels | one fused kernel, one thread per Gaussian |
| tile pairs + sort | `repeat_interleave` + `argsort` | same idea: 64-bit keys `tile << 32 \| depth`, one GPU radix sort |
| blending | pad every tile's list to the same length, build tiles × 256 pixels × list-length tensors | one thread per pixel walks its tile's list; a tile's 256 threads load Gaussians into shared memory together |
| early stop | computed, then masked out | the thread really stops; a whole tile stops when all its pixels are done |
| backward | autograd stores (or, with checkpointing, recomputes) all those big tensors | hand-written gradients; see below |

**The backward trick.** The forward pass stores just two numbers per
pixel: the final transmittance T and the index of the last Gaussian that
contributed. The backward pass walks the same list *back to front* and
rebuilds each earlier T by dividing by (1 − α), so it never needs per-pixel,
per-Gaussian memory. Our autograd version has to keep, or recompute, a value
for every (pixel, Gaussian) pair. That's why the same training needed 0.58 GB
with our renderer (even with checkpointing) and 0.08 GB with gsplat.

## Full resolution, paper settings

800×800 images, 30,000 steps, 100,000 random starting points, densify
until step 15,000, opacity reset every 3,000. These are the paper's settings.

| | result |
|---|---|
| test PSNR (25 held-out views) | **35.96 dB** |
| test SSIM | 0.983 |
| Gaussians | 320,660 |
| training time | 14.8 min (21–30 ms per step) |
| peak GPU memory | 1.4 GB |

The 3DGS paper reports 35.78 dB on Lego (averaged over all 200 test views;
we use every 8th), so this matches the original.

- **Starting cloud:** at step 500, 90,692 of the 100,000 random Gaussians
  had faded out and were pruned. Densification then grew the set to 320,660
  by step 15,000.
- **The four dips to ~11 dB in `curves.png`** are evaluations that landed
  on the same step as an opacity reset (both happen every 3,000 steps).
  With every opacity just cut to 0.01, the model is nearly invisible and
  renders almost pure white. A hundred steps later it's back above where it
  was.
- **After densification stops** (step 15,000), test PSNR climbs another
  0.7 dB as the fixed set of Gaussians is fine-tuned.

**Our renderer at this scale:** one forward + backward pass on the final
model (320,660 Gaussians, 800×800):

| renderer | time | peak memory |
|---|---|---|
| gsplat | 17.7 ms | 0.32 GB |
| ours | 1,310 ms | 1.72 GB |

That's 74× slower: 30,000 steps would spend about 11 hours on rendering
alone, against 15 minutes for the whole run with gsplat. That's why real
3DGS is written in CUDA, and why we wrote ours first: the maths is the
same.

## Things to try

- gsplat's `rasterize_mode="antialiased"`: a fix from Mip-Splatting that
  keeps thin Gaussians from aliasing when you zoom out.
- `gsplat.MCMCStrategy` instead of clone/split/prune: densification as
  random sampling, with a fixed budget of Gaussians.
- Train at 400×400 (`--downscale 2`) and compare quality and time with 800×800.
