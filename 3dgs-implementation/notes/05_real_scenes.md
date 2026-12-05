# Phase 5: real photos

Goal: 3DGS on real photos. First a standard benchmark scene (the Tanks &
Temples truck), then your own video, end to end:

```
video ──► frames ──► COLMAP (camera poses + sparse points) ──► 3DGS training ──► .ply / video
          05_colmap.py                                         03_train.py
```

```powershell
# Truck: photos + COLMAP model already provided
.venv\Scripts\python scripts\03_train.py --backend gsplat --scene data\tandt\truck --iters 30000 --out outputs\05_truck

# Your own video
.venv\Scripts\python scripts\05_colmap.py --video my_video.mp4 --out data\my_scene
.venv\Scripts\python scripts\03_train.py --backend gsplat --scene data\my_scene --iters 30000 --out outputs\05_my_scene
```

## What changes with real photos

| | synthetic (Lego) | real photos |
|---|---|---|
| camera poses | exact, from Blender | unknown: recovered by COLMAP |
| lens | perfect pinhole | distortion: removed first |
| background | transparent → white | the real world: sky, buildings, ground |
| starting Gaussians | random cube | COLMAP's sparse points, with their colours |
| test views | separate test renders | every 8th photo held out |

Nothing in the renderer, loss, optimiser or densification changes. The code
added in this phase is about *getting* cameras and points:
[`minigs/colmap.py`](../minigs/colmap.py) (reads COLMAP's files),
`load_colmap` in [`minigs/data.py`](../minigs/data.py), and
[`scripts/05_colmap.py`](../scripts/05_colmap.py) (runs COLMAP).

## How COLMAP finds the cameras (structure from motion)

1. **Features.** In every photo, find a few thousand SIFT keypoints:
   distinctive spots (corners, blobs). Each gets a 128-number descriptor
   that stays similar when the spot is seen from another angle or distance.
2. **Matching.** For pairs of photos, pair up keypoints with similar
   descriptors. Many pairings are wrong, so each photo pair is checked
   geometrically: the true matches must agree with one rigid camera motion
   (RANSAC on the essential matrix). Every photo is compared with every
   other (`exhaustive`); comparing only neighbours in time (`sequential`)
   is faster, but see the test below for how that can go wrong.
3. **Mapping** (incremental):
   - pick two photos with many good matches and work out their relative pose
   - triangulate their matches into 3D points
   - add the next photo by finding its pose from the 3D points it sees
     (PnP), then triangulate more points
   - every so often, run **bundle adjustment**: nudge all poses and points
     together to minimise the reprojection error (how far each 3D point
     lands from where it was actually seen, in pixels)
4. **Undistortion.** Phone lenses bend straight lines. COLMAP estimated the
   distortion (camera model `OPENCV`), so it can resample every photo into
   an ideal pinhole image. Our renderer, like 3DGS's, only does pinhole.

The result is `sparse/0/{cameras,images,points3D}.bin`. COLMAP uses the
same camera convention as us (x right, y down, z forward, world-to-camera),
so unlike Blender's poses these need no flipping. The sparse points become
the starting Gaussians: a far better start than a random cube.

`05_colmap.py` also saves `overview.png`, a top view of the recovered
camera path and points. If the path doesn't look like how you walked,
something went wrong before training even starts.

## Truck results

The 3DGS authors' own download server stalled part-way, so the truck comes
from the nerfbaselines mirror on Hugging Face (`truck_2down.tar.gz`, 149 MB).
It has 251 photos at 979×543 and a COLMAP model with an undistorted PINHOLE
camera and 137,414 points. Every 8th photo is held out: 219 for training,
32 for testing. Paper settings: 30,000 steps.

| | result |
|---|---|
| test PSNR (32 held-out photos) | **24.18 dB** |
| test SSIM | 0.854 |
| Gaussians | 2,529,265 (from 137,414 COLMAP points) |
| training time | 48.7 min (97 ms per step on average) |
| peak GPU memory | 3.7 GB |

- **Compared with the paper:** it reports about 25.2 dB on Truck, so we're
  roughly 1 dB below. It's not an exact comparison: the photos and COLMAP
  model come from a different preparation of the same scene. We also skip
  3DGS's pruning by on-screen size (as gsplat does by default).
- **Starting point matters:** starting from COLMAP's points, a quick
  600-step test run already rendered a recognisable truck (20.0 dB on held-out
  photos) before any densification.
- **Size:** 18× more Gaussians than points it started from. Real scenes need
  the whole surroundings, not just the object, so `truck.ply` is 627 MB.

## GPU memory on an 8 GB card

Real scenes grow far more Gaussians than Lego, because the whole
surroundings have to be modelled, not just one object. On the first truck
attempt, steps went from 80 ms to over 500 ms once the count passed about
1.1 million, with the card showing 7.4 of 8 GB used.

Only about 1.5 GB of that was real data. The rest was PyTorch's
**caching allocator** holding on to freed blocks. Every densification grows
each parameter tensor a little, so new allocations no longer fit in the old
blocks; the cache fills with leftovers it can't reuse. Near the limit,
Windows doesn't fail with "out of memory". It quietly pages GPU memory to
system RAM, and everything crawls.

The fix is one line in `03_train.py`: `torch.cuda.empty_cache()` after each
densification, which returns the unusable blocks. With it, the same point
in training ran at 65 ms per step using 3.5 GB in total. The training log now
prints GPU memory every 100 steps. If a scene still gets too big, cap it
with `--max-gaussians`.

## Testing 05_colmap.py (and a lesson in how SfM fails)

To test the script without a phone video, it was given every 3rd truck
photo (84 images) as if they were someone's own photos. The recovered
cameras were then compared with the official COLMAP model for the same
photos. Before comparing, the two were aligned with the best
rotation + translation + scale (Umeyama's method), since a reconstruction
can only be determined up to those.

| matching | photos placed | 3D points | camera error vs official | time |
|---|---|---|---|---|
| sequential (neighbours in time) | 71 / 84 | 8,420 | **72%** of scene radius | 1.8 min |
| sequential + global mapping (GLOMAP) | 84 / 84 | 8,535 | **101%** | — |
| **exhaustive (every pair)** | **84 / 84** | **17,494** | **0.10%** | 3.7 min |

The sequential result is worth understanding, because nothing looked wrong:
- **It looked fine.** The mean reprojection error was a healthy 0.39 px,
  and most photos were placed.
- **But it came apart in pieces.** The camera path fell into four
  stretches. Each one alone matched the official cameras to 0.1–0.3%, but
  they were placed and scaled wrongly relative to each other.
- **Likely cause.** The mapper lost track at a few frames, started new
  partial models, and later glued them together using too few shared
  points.
- **What fixed it.** Matching every pair adds links between photos far
  apart in time. That ties all the pieces together and drowns out wrong
  matches. The truck's repetitive planks and paving tiles are good at
  producing those; the global mapper flagged 101 photo pairs with wrong
  relative rotations.

Training on the exhaustive result (7,000 steps; 73 photos for training, 11
held out) reached **21.6 dB** test PSNR in 3.6 minutes: the whole
photos → COLMAP → 3DGS path works. It's lower than the full truck run
because it has a third of the photos (bigger gaps between viewpoints), a
seventh of the starting points, and a quarter of the steps.
`outputs/05_colmap_test/` has its `overview.png` and `test_views.png`.

So `05_colmap.py` matches exhaustively by default. It's slower: about 8
minutes for 150 frames on the CPU, since the work grows with the square of
the number of frames. `--matcher sequential` remains for long videos.

Also checked: our `colmap.py` reader gives the same camera centres as
pycolmap's own reader on COLMAP 4.2 output (difference 6e-15). COLMAP 4
adds `rigs.bin` and `frames.bin` for multi-camera rigs; for one ordinary
camera they're not needed.

**The lesson:** a low reprojection error only says the model is
self-consistent, not that it's right. Look at `overview.png`. The camera
path should look like how you walked.

## Recording your own video

COLMAP needs the same spots seen from several angles, and 3DGS needs every
part of the object seen from several angles. So:

- **Walk slowly all the way round** the object, keeping it in frame.
  1–2 minutes is plenty. A second lap at a different height (higher or lower)
  helps a lot.
- **Keep the camera steady and moving smoothly.** The script keeps the
  sharpest frame of each stretch, but it can't fix a video that's blurry
  throughout.
- **Don't zoom.** If your phone allows it, lock focus and exposure
  (long-press on iPhone/Android camera).
- **Good subjects:** textured, matte, not moving. A statue, a plant pot, a
  bike, a shoe on a table, a car.
- **Hard subjects:** glass, mirrors, shiny metal, plain white walls,
  anything that moves (people, leaves in wind, screens).
- Even, soft light (overcast outdoors, or a bright room) is best.
  Hard sun makes moving shadows as you walk round.

**If COLMAP struggles:**
- Few frames placed, or "separate pieces": consecutive frames don't
  overlap enough. Use more frames (`--frames 250`) or walk more slowly.
- Nothing reconstructed: the subject is too plain or shiny, or the video
  is too blurry.
- `overview.png` looks scrambled (the path jumps around): if you used
  `--matcher sequential`, go back to the default exhaustive matching; see
  above.

## Things to try

- Train truck at quarter resolution (`--downscale 2`) and compare quality and time.
- Start truck from random points instead of COLMAP's (needs a code change in
  `03_train.py`: use the random-cube branch). How much does the start matter
  for a real scene?
- Look at `flythrough.mp4`. Where do you see **floaters** (blobs hanging in
  the air)? Usually in the sky and the background, which few photos see
  well.
