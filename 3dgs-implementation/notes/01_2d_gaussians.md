# Phase 1: 2D Gaussians

Goal: understand the three ideas everything else is built on, in 2D where
you can see every Gaussian.

1. A **Gaussian** is a soft ellipse with a centre, a shape, a colour and an opacity.
2. Gaussians are **blended front to back** (alpha compositing).
3. Because every step is differentiable, **gradient descent** can move and
   reshape thousands of them until the picture matches a target.

Code: [`minigs/splat2d.py`](../minigs/splat2d.py) (renderer),
[`scripts/01_fit_2d.py`](../scripts/01_fit_2d.py) (training),
[`scripts/01a_one_gaussian.py`](../scripts/01a_one_gaussian.py) (parameter demo).

## 1. One Gaussian

Each Gaussian has these learnable parameters:

| parameter | stored as | used as | why the activation |
|---|---|---|---|
| centre μ | `mean` (x, y) in pixels | as is | — |
| size | `log_scale` | `scale = exp(log_scale)` | scale must stay > 0 |
| orientation | `rotation` (angle) | as is | — |
| colour | `color` | `sigmoid(color)` | colour must stay in 0–1 |
| opacity | `opacity` | `sigmoid(opacity)` | opacity must stay in 0–1 |

Its shape is the covariance matrix

    Σ = R S Sᵀ Rᵀ        S = diag(σx, σy),  R = rotation by θ

S stretches a round blob into an axis-aligned ellipse and R turns it. (Image y
points down, so a positive angle turns the ellipse clockwise on screen.) We learn
(σx, σy, θ) rather than the 4 numbers of Σ directly because any
(σx, σy, θ) gives a valid Σ, while a raw 2×2 matrix the optimiser has nudged
might not be a valid ellipse at all. 3DGS does the same in 3D: 3 scales plus a
quaternion for the rotation.

How opaque the Gaussian is at pixel x:

    α(x) = opacity · exp( -½ (x-μ)ᵀ Σ⁻¹ (x-μ) )

Σ⁻¹ is called the **conic** in 3DGS code. It is computed once per Gaussian,
not once per pixel.

Two small details copied from 3DGS:
- **Low-pass filter:** 0.3 is added to Σ's diagonal so no Gaussian is
  thinner than about a pixel. Otherwise tiny Gaussians slip between pixel
  centres and flicker.
- **Clamping:** α is capped at 0.99, and values below 1/255 are set to 0
  because they could not change an 8-bit pixel anyway.

Run `01a_one_gaussian.py` to see the effect of each parameter
(`outputs/01_fit_2d/one_gaussian.png`).

## 2. Blending many Gaussians (alpha compositing)

Gaussians are sorted front to back (in 2D we just say index 0 is the front).
For each pixel:

    C = Σᵢ cᵢ · αᵢ · Tᵢ  +  T_end · background
    Tᵢ = Π_{j<i} (1 − αⱼ)

Tᵢ is the **transmittance**, the fraction of light that still gets through
everything in front of Gaussian i. A Gaussian behind a nearly opaque one
barely contributes. This is the same equation NeRF uses along a ray. 3DGS just
replaces "samples along a ray" with "Gaussians sorted by depth".

The last row of `one_gaussian.png` shows the same two Gaussians in both
orders: the front one wins where they overlap.

In code (`composite` in `splat2d.py`) this is one `cumprod` over the Gaussians
for every pixel.

## 3. Learning by gradient descent

The training loop in `01_fit_2d.py`:

1. render the image from the current Gaussians
2. loss = mean |render − target| (L1, the main part of the 3DGS loss)
3. `loss.backward()`: PyTorch works out how each parameter of each Gaussian
   should change to lower the loss
4. Adam takes a step, then repeat

As in 3DGS, each parameter type has its own learning rate, and the position
learning rate decays (×0.01 over training): big moves at first, fine-tuning at
the end.

**PSNR** (peak signal-to-noise ratio) measures quality in dB, higher is better.
Around 25 dB is recognisable but soft, 30+ dB looks good, and 40 is nearly
perfect.

## Why it is slow (and how 3DGS fixes it)

On the RTX 4060 one step at 256×256 with 1000 Gaussians takes about 180 ms
and 3.8 GB of GPU memory, so 1000 steps is about 3 minutes. Profiling shows
120 ms of that goes on computing α for every (pixel, Gaussian) pair: 65
million of them. Yet a Gaussian is effectively zero beyond about 3σ, so each
one really touches about 1% of the image. Over 99% of the work multiplies by
zero.

Memory grows the same way (pixels × Gaussians), which is why 2000+
Gaussians at 256×256 will not fit in 8 GB.

3DGS fixes this with **tiles**: cut the image into 16×16-pixel tiles, work
out which tiles each Gaussian's 3σ box overlaps, and blend only those
Gaussians in each tile. We build that in Phase 2. It is also why the real
renderer is written in CUDA: one GPU thread per pixel, walking through only
its tile's Gaussians.

## What changes in 3D (Phase 2)

| 2D (here) | 3D Gaussian Splatting |
|---|---|
| mean (x, y) in pixels | mean (x, y, z) in the world |
| 2 scales + 1 angle | 3 scales + a quaternion → 3×3 Σ |
| Σ used directly | Σ projected to the screen: Σ' = J W Σ Wᵀ Jᵀ |
| fixed order | sorted by depth from the camera, per view |
| RGB colour | spherical harmonics: colour changes with viewing direction |
| every Gaussian × every pixel | 16×16 tiles: each tile only touches nearby Gaussians |
| fixed number of Gaussians | densification: split, clone and prune during training |

Everything after the projection (the α formula, the low-pass filter, the
compositing, the loss) stays exactly as it is here.

## Things to try

- `--num 200` vs the default 1000: how does the number of Gaussians limit
  detail? For more Gaussians, lower the resolution so it fits in memory:
  `--size 192 --num 2500`.
- `--image your_photo.jpg`
- In `LEARNING_RATES`, set `"mean": 0.0` so the Gaussians cannot move. How
  much worse is it? This shows why learnable positions matter.
- Make `MAX_ALPHA` 1.0, or `LOW_PASS` 0, and see if training gets less stable.
- Watch the ellipse panel in `progress.gif`: Gaussians along edges get long
  and thin and line up with the edge. Flat regions get a few big ones.
