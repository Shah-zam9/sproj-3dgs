# Phase 2: rendering 3D Gaussians

Goal: turn a set of 3D Gaussians plus a camera into an image, with the same
algorithm 3DGS uses, written so every step can be read. No training yet:
Phase 3 adds that.

Code, in pipeline order:

```
Gaussians3D (gaussians.py)      means, scales, quaternions, opacities, SH coefficients
   │
   ├─ sh.py          colour of each Gaussian as seen from this camera
   ├─ project.py     3D → 2D: screen centre, 2D covariance, depth, bounding box
   └─ rasterize.py   tiles → (Gaussian, tile) pairs → sort → blend each tile
                     (the blending is Phase 1's gaussian_alpha + composite)
   ▼
image
```

`render.py` chains them. Run:

```powershell
.venv\Scripts\python scripts\02_render_scene.py     # hand-built scene, figures, orbit GIF
.venv\Scripts\python scripts\02a_check_vs_gsplat.py # compare with gsplat's CUDA renderer
```

## 1. Cameras ([camera.py](../minigs/camera.py))

A camera has two parts:
- **Extrinsics** `viewmat` = [R t; 0 1]: moves world points into camera
  space, `p_cam = R p + t`. Camera space is x right, y down, z forward (the
  COLMAP/OpenCV convention, which gsplat also uses).
- **Intrinsics** fx, fy, cx, cy: a camera-space point (x, y, z) lands on
  pixel (fx·x/z + cx, fy·y/z + cy). fx is the focal length in pixels: bigger
  means more zoomed in.

The camera's position in the world is `-Rᵀ t`. `look_at` and `orbit` build
cameras for demos. In Phase 3 the cameras come from the dataset instead.

## 2. A 3D Gaussian ([gaussians.py](../minigs/gaussians.py))

Exactly Phase 1 plus one dimension: Σ = R S Sᵀ Rᵀ with 3 scales and a
rotation. The rotation is stored as a **quaternion** (4 numbers). Any 4
numbers, once normalised, give a valid rotation, so the optimiser can't
break it. Rotation angles would also work, but they have awkward
singularities, so 3DGS uses quaternions.

Flat Gaussians (one scale ≈ 0) are little discs; the floor in the demo is
made of them. Long thin ones are needles; the knot is made of them, each
rotated to follow the curve. Real 3DGS scenes are mostly discs lying on
surfaces.

## 3. Projection: 3D → 2D ([project.py](../minigs/project.py))

**Centre:** the pinhole formula above.

**Shape (EWA splatting):** perspective projection is not linear (it divides
by z), so a 3D Gaussian does not land as an exact 2D Gaussian. But near the
Gaussian's centre the projection is almost linear, and its best linear
approximation is the Jacobian

    J = ∂(screen x, screen y)/∂(x, y, z) = [ fx/z    0    −fx·x/z² ]
                                           [   0   fy/z   −fy·y/z² ]

A linear map of a Gaussian *is* a Gaussian, so

    Σ_cam = R Σ Rᵀ          (rotate into camera axes)
    Σ_2D  = J Σ_cam Jᵀ      (flatten onto the screen)

This is the one big approximation in 3DGS. It is very good for small
Gaussians and gets worse for big ones near the edges of a wide view.

Small details, all copied from 3DGS/gsplat:
- Gaussians closer than 0.01 (or behind the camera) are dropped.
- x/z and y/z are clamped to 1.3× the field of view when building J, so
  Gaussians far off to the side don't get absurd shapes.
- 0.3 is added to Σ_2D's diagonal: the same low-pass filter as Phase 1.

## 4. Tiles ([rasterize.py](../minigs/rasterize.py))

Phase 1 evaluated every Gaussian at every pixel. Now:

1. **Bounding box.** α = opacity·exp(−d²/2) drops below 1/255 once
   d > √(2 ln(255·opacity)) standard deviations (capped at 3.33). Along x the
   std-dev is √Σ_xx, so the box half-width is that times √Σ_xx. Outside the
   box, every pixel would skip this Gaussian anyway, so nothing is lost.
2. **Pairs.** Cut the image into 16×16 tiles and list every
   (Gaussian, tile) pair where the box overlaps the tile.
3. **Sort.** Sort all pairs by tile, then by depth. 3DGS packs
   `tile_id << 32 | depth` into one 64-bit number and does one big GPU sort.
   After it, each tile's Gaussians sit together, front to back.
4. **Blend.** Each pixel blends only its own tile's list, with Phase 1's
   formula. Two extras from 3DGS: α is capped at 0.999, and a pixel stops
   once less than 1/10000 of the light gets through (nothing behind it could
   show).

In the demo view this cuts the work from 571,500 pairs (every visible
Gaussian × every tile) to 14,370, about 40× less. Panel 4 of
`pipeline.png` shows how many Gaussians each tile blends.

Note that sorting uses each Gaussian's **centre** depth for the whole tile.
Where two Gaussians cross each other this order can be wrong for some
pixels, and turning the camera can make them "pop". It's a known 3DGS
artefact, accepted for speed.

**How the CUDA version differs.** gsplat runs one GPU thread per pixel, 256
threads per tile, all walking the tile's list together. We pad each tile's
list to the same length and process groups of tiles as one tensor. The maths
is identical. For the backward pass, gsplat has hand-derived gradient
kernels; we let PyTorch's autograd work them out.

## 5. View-dependent colour ([sh.py](../minigs/sh.py))

Each Gaussian stores 16 coefficients per colour channel (48 numbers) instead
of one RGB value. They weight the spherical-harmonic basis functions,
evaluated at the direction from the camera to the Gaussian:

    colour = clamp(Σ_k  sh_k · Y_k(direction)  +  0.5,  min 0)

Degree 0 (`sh0`) is a constant: the base colour. Degrees 1–3 (`shN`) add
variation with direction, from smooth to sharper. 3DGS uses this for shine
and reflections. In training it starts with degree 0 and switches the higher
degrees on gradually. `sh_ball.png` shows one ball of Gaussians with only
degree-1 terms, looking orange, green, blue or magenta depending on the side.

## 6. Checked against gsplat

`02a_check_vs_gsplat.py` renders 4000 random Gaussians (with random degree-3
SH) from a camera outside the cloud and one inside it, through both
renderers:

| what | result |
|---|---|
| SH colours | identical to ~1e-6 |
| visible set, 2D centres, conics, depths, boxes | identical (errors ~1e-7) |
| images | max difference 0.0036 (under one 8-bit step), PSNR 98 dB |
| gradients of every parameter | cosine similarity 1.000000 |
| speed (forward + backward, 250×190) | ours ~65 ms, gsplat ~5 ms |

The tiny image difference comes from Gaussians sitting exactly at the 1/255
cut-off: gsplat's fast `__expf` rounds them in, ours rounds them out.

So reading `minigs` is a faithful way to understand gsplat. gsplat is just
10–15× faster, and the gap grows with scene size.

(Found along the way: in gsplat 1.5.3, `rasterization(..., backgrounds=...)`
fails a shape check in its default packed mode, so `render_gsplat` adds the
background itself.)

## Things to try

- In `02_render_scene.py`, make the floor discs round: scale z `0.003` →
  `0.075`. The floor turns into a lumpy layer of balls. This is why flat
  Gaussians suit surfaces.
- Set the knot's scales to `[0.07, 0.07, 0.07]` (no stretching): you need
  far more Gaussians to draw the same curve.
- Move the orbit camera closer (`radius=2.5`) and watch the busiest tile's
  count in `pipeline.png` grow.
- Give the ball degree-2 coefficients (`shN[:, 3:8]`) and see the colour
  change faster with direction.
