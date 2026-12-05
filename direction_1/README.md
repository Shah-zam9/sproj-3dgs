# direction_1: does viewing-angle trust (G) catch what voting gets wrong?

This folder tests the lifting method from the SPROJ plan on a synthetic
construction site, where every answer is known exactly. It runs on the laptop
in about 15 minutes and needs no downloads.

```powershell
powershell -ExecutionPolicy Bypass -File direction_1\run_all.ps1
```

## What is being tested

The method, as planned. The splat is frozen; only labels are decided.

1. Train 3DGS once per scene (`3dgs-implementation/scripts/03_train.py`, gsplat).
2. One mask per training photo for the query. Here the masks are perfect; on
   real photos they would come from SAM 3 with a text prompt.
3. **Votes.** For every photo, each Gaussian's blending weight α·T is summed
   inside the mask (yes) and outside it (no). One backward pass per photo
   gives all of them (see `lifting.py`).
4. **Trust per Gaussian.**
   - **R** (NormLift-style) = |f| × N_eff / (N_eff + 1), where
     f = (yes − no) / (yes + no) and N_eff is Kish's effective number of views.
   - **G** (the new part) = λ_min(H) / λ_max(H), where
     H = Σ over views of (w / r²)(I − d dᵀ).
5. **Decide.** final = T × own vote + (1 − T) × trust-weighted neighbours' vote.
   A Gaussian is kept if final > 0. Three versions are compared: plain voting
   (f > 0), T = R, and T = R × G.

**The go/no-go question:** take the Gaussians that plain voting gets wrong but
R trusts. Is their G lower than for the correct ones? This is measured as an
AUROC (0.5 = G knows nothing, 1 = perfect separation), both overall and **at
the same distance from the cameras**. The second version matters: on a
forward walk G is low for everything far ahead, so G could look useful just
by knowing what is far away.

## The test site

![site](outputs/site_overview.png)

- **Ground truth.** A 28 × 40 m site made of 242k labelled Gaussians (`site_scene.py`).
- **Queries.** An excavator straight ahead of the walker, and a pile of 10
  pipes (rebar-like) that the walker passes.
- **Distractors.** A container, a sand mound, barriers, a textured ground and walls.
- **Test views.** Some lie on the walking path; others are on an arc round
  each object, off the path.

Each capture level is a COLMAP-format scene folder (`data/<level>/`), the same
layout as a real scene:

| level | photos | what is degraded |
|---|---|---|
| orbit | 120 on two rings round the excavator | nothing: the good case |
| walk | 120 walking straight at the excavator | forward-only capture |
| walk_sparse | 30 (every 4th of walk) | fewer photos |
| walk_noisy | 120 | camera poses off by ~0.3° and ~3 cm |
| walk_short | 120 | only 1,500 training steps instead of 7,000 |
| walk_sfm | 120 | starting points with COLMAP-like depth errors |
| walk_random | 120 | random starting points (no COLMAP at all) |

**How the starting points are made.** They come from true surfaces with 3 cm of noise. That is kinder than real COLMAP.
- **walk_sfm** adds the depth error real SfM has: points slide along their
  viewing ray, more when their viewing angles are narrow. That builds a link
  to G into the scene, so it is a best case for G.
- **walk_random** has no such link.

## Results

Splat quality is the test PSNR from training, on the held-out photos. For
the walks, those photos lie on the walking path.

| level | splat PSNR | excavator: mislabelled / R-trusted / AUROC G (same dist.) | pipes: mislabelled / R-trusted / AUROC G (same dist.) |
|---|---|---|---|
| orbit | 41.8 | 0.2% / 71% / 0.20 (0.30) | 1.2% / 30% / 0.25 (0.35) |
| walk | 44.6 | 2.3% / 72% / 0.49 (0.43) | 2.0% / 56% / 0.57 (0.52) |
| walk_sparse | 36.3 | 3.2% / 75% / 0.45 (0.46) | 2.1% / 42% / 0.50 (0.40) |
| walk_noisy | 27.4 | 5.8% / 53% / 0.53 (0.53) | 4.0% / 67% / 0.64 (0.63) |
| walk_short | 35.9 | 2.8% / 61% / 0.42 (0.36) | 2.1% / 62% / 0.49 (0.43) |
| walk_sfm | 44.4 | 6.2% / 82% / **0.64 (0.60)** | 9.2% / 92% / **0.84 (0.75)** |
| walk_random | 41.5 | 17.9% / 88% / **0.61 (0.61)** | 41.5% / 94% / **0.82 (0.81)** |

Segmentation quality (3D IoU, opacity-weighted; plain → R → R × G):

| level | excavator 3D IoU | pipes 3D IoU | pipes 2D IoU, path views vs side views (plain) |
|---|---|---|---|
| orbit | 0.985 → 0.986 → 0.985 | 0.975 → 0.981 → 0.976 | 0.96 vs 0.92 |
| walk | 0.966 → 0.971 → 0.972 | 0.982 → 0.985 → 0.981 | 1.00 vs 0.68 |
| walk_noisy | 0.892 → 0.920 → 0.922 | 0.933 → 0.946 → 0.950 | 0.95 vs 0.76 |
| walk_sfm | 0.911 → 0.918 → 0.919 | 0.891 → 0.895 → 0.892 | 0.99 vs 0.77 |
| walk_random | 0.692 → 0.681 → 0.676 | 0.342 → 0.344 → 0.346 | **0.98 vs 0.28** |

All numbers, per level and query, are in [outputs/summary.md](outputs/summary.md).
Figures are in `outputs/<level>/<query>/`:
- `selection.png`: the selected Gaussians alone, coloured by what they really are.
- `trust_maps.png`: f, R and G as images.
- `go_no_go.png`: G for correct vs mislabelled Gaussians.
- `pruning.png`: what happens if you drop the lowest-G ones.

### What it says

1. **G carries real signal, but only for depth ghosts.** This shows on the
   two walks whose splats have ghosts (walk_sfm, walk_random), among the
   Gaussians R trusts:
   - The AUROC is 0.61–0.84, and it holds at the same distance (0.60–0.81).
   - **Pipes:** the mislabelled Gaussians have a median G 15–20× lower than
     correct ones.
   - **Excavator:** the gap is much smaller (about 1.5× in median, AUROC about 0.6).

   walk_random has no built-in link to G, so this is not just the test's own
   assumption coming back out. See `outputs/walk_random/pipe_pile/go_no_go.png`.
2. **On clean splats, G has no signal.** The few errors on clean splats are
   mask-boundary Gaussians, not ghosts, and G knows nothing about them
   (AUROC ≈ 0.4–0.6). On the orbit it is even reversed (0.20): boundary
   Gaussians seen from all round have *high* G. So G detects badly placed
   Gaussians, not wrong labels in general.
3. **The decision rule, as specified, doesn't improve anything.** R × G
   stays within ±0.01 of plain voting in 3D IoU, and the ghost share is
   unchanged. There are two reasons:
   - **T is tiny.** T = R × G is about 0.001–0.01 on the walks (raw G is
     small), so 1 − T ≈ 1 and every Gaussian just copies its neighbours.
     That is smoothing, not trust. It also lowers on-path 2D IoU: 0.99 →
     0.95 on walk, and 0.98 → 0.83 on walk_short.
   - **Ghosts come in clusters.** They smear along viewing rays, so a
     ghost's neighbours are other ghosts with the same yes-votes. Copying
     neighbours can't fix them.
4. **Even dropping the lowest-G Gaussians directly helps only when ghosts are
   a big share.** This is an upper bound, because the amount to drop was
   picked using the truth. It raised walk_random pipes from 0.34 to 0.58; R
   reached 0.39 and random 0.34. Elsewhere it gave no gain. G removes ghosts
   faster than R or random (walk_sfm pipes: ghost share 7.7% → 0%). But
   correct Gaussians seen head-on also have low G, and they outnumber the
   ghosts, so they get dropped too.
5. **Path views hide the problem.** walk_random pipes score 0.98 2D IoU on
   path views but 0.28 on side views, with 3D IoU 0.34. Test frames from the
   same capture (as in LERF-OVS) would say everything is fine. The evaluation
   needs off-path views or 3D labels.
6. **G is confounded with distance.** The Spearman correlation between G and
   distance to the cameras is −0.58 to −0.73 for the excavator (walk,
   walk_sfm, walk_random, orbit), and for the pipes on the orbit. The same-distance AUROC is
   needed to report G honestly.

**Verdict: a qualified go.** G measures something real that R doesn't: on
ghost-heavy splats it separates ghosts from correct Gaussians, even at the
same distance. But step 6 needs a new design before G improves
segmentation. Ideas to try next:
- compare each Gaussian's G with its neighbours' or with what's normal at its
  depth, instead of with an absolute scale
- use G to veto a Gaussian rather than to copy its neighbours, since a
  ghost's neighbours are ghosts too
- rescale T (for example by rank within the scene) before mixing it with votes

**Caveats.** This is synthetic: perfect masks, no shiny surfaces, ghosts
made by my own degradations. Real COLMAP on real forward walks, with SAM 3
masks, is the real test.

## Counting: how many rebar piles?

```powershell
powershell -ExecutionPolicy Bypass -File direction_1\run_counting.ps1
```

`counting.py` swaps the one pipe pile for **7 smaller piles**:
- two next to the walking path
- a pair only 0.4 m apart
- three far ahead, seen only from narrow angles

It lifts the "pipe_pile" masks exactly as above. The count is then the number of groups of selected Gaussians, where Gaussians closer than 25 cm are linked and a group needs at least 30 Gaussians. Each group is checked against the true piles. The 2D baseline counts mask blobs in each training photo, with perfect masks.

| level | PSNR | 2D: max per photo / sum over photos | true pile Gaussians | plain | R | R × G | plain: spurious / merged / missed |
|---|---|---|---|---|---|---|---|
| orbit | 40.5 | 7 / 364 | 7 | 7 | 7 | 6 | 0 / 0 / 0 |
| walk | 44.1 | 6 / 438 | 7 | 7 | 7 | 7 | 0 / 0 / 0 |
| walk_sparse | 36.5 | 6 / 108 | 7 | 7 | 7 | 7 | 0 / 0 / 0 |
| walk_noisy | 26.8 | 6 / 438 | 6 | 6 | 6 | 6 | 0 / 1 / 0 |
| walk_short | 35.7 | 6 / 438 | 7 | 6 | 7 | 6 | 0 / 1 / 0 |
| walk_sfm | 44.3 | 6 / 438 | 7 | 6 | 6 | 6 | 0 / 1 / 0 |
| walk_random | 41.3 | 6 / 438 | 9 | **16** | 15 | 15 | 9 / 1 / 1 |

Figures are in `outputs/counting/<level>/top_view.png`: the selected Gaussians seen from above, one colour per group. All numbers are in `outputs/counting/summary.md`.

### What it says

1. **3D beats 2D.** No walk photo shows all 7 piles at once, so the best single photo says 6. Adding up the photos counts each pile about 60 times. The 3D count is exactly right on every clean capture.
2. **Lifting errors merge close piles.** On three degraded walks, plain voting fuses the 0.4 m pair into one pile, giving 6.
   - On walk_short and walk_sfm the splat itself still separates the pair: the true pile Gaussians form 7 groups. So the merge comes from the lifting step, which selects Gaussians in the gap.
   - On walk_noisy, even the true pile Gaussians merge: the pose errors blur the gap in the splat itself.
   - R fixes the merge on walk_short (7), but not on the other two.
3. **Ghosts become fake piles.** On walk_random, plain voting counts 16 piles for 7 real ones. 9 groups are ghosts, mostly smeared along viewing rays in front of and behind the real piles. The far pile is missed: its group sits 2 m behind it. R and R × G only bring this down to 15.
4. **G works better per group than per Gaussian.**
   - The 9 ghost groups have a median G of 2.3e-4, against 3.0e-3 for the real groups: **13× lower**. A ghost group has lower G than a real group 86% of the time (group-level AUROC 0.86).
   - 6 of the 9 ghost groups have lower G than every real group but one.
   - So for counting, judging whole groups by G (dropping a group, not copying neighbours' labels) looks like the right use of G. This hasn't been tested as a rule yet: it needs a threshold that isn't chosen using the truth.
5. **The count depends on the linking distance.** On walk_random it goes from 28 at 15 cm to 10 at 60 cm; on clean captures it is stable. Any counting result must report this sensitivity.

## What you need to test it on real data

| need | why | where from |
|---|---|---|
| photos + camera poses (COLMAP format) of a walkthrough-style capture | the case G is about | ScanNet++ iPhone video (apply), or your own walk via `3dgs-implementation/scripts/05_colmap.py` |
| a trained splat, kept frozen | what gets segmented | `3dgs-implementation/scripts/03_train.py --backend gsplat` |
| one mask per training photo per query | the votes | SAM 3 with a text prompt. The weights are gated on Hugging Face: request access with your own account. |
| **per-Gaussian truth** | to know which Gaussians are mislabelled: the whole go/no-go | 3D labels, e.g. ScanNet++'s labelled mesh, matched to Gaussians by nearest surface as `nearest_truth` does here. 2D masks alone can't give this. |
| **test views off the walking path**, with true masks | errors are invisible on the path (finding 5) | ScanNet++ DSLR photos (a separate capture of the same room; check their poses are in the same frame as the iPhone ones), or masks rendered from the labelled mesh at new cameras |
| a GPU | training and lifting | the laptop is enough here: each splat trains in under 2 min and lifting takes 1–3 s. Real scenes are bigger. |

To run on a real scene:
- put masks in `<scene>/masks/<query>/<photo name>.png` (the same layout as here)
- replace `ground_truth.pt` with labelled points
- replace `eval_views.pt` with off-path cameras and their masks

`lifting.py` needs no change.

## Files

| file | what |
|---|---|
| `site_scene.py` | the synthetic site (labelled Gaussians) and camera paths |
| `make_scenes.py` | writes `data/<level>/` scene folders, true masks, test views, ground truth |
| `lifting.py` | the method: votes, R, G, neighbour rule; works on any splat |
| `test_method.py` | scores every level and query, writes figures and `outputs/summary.md` |
| `run_all.ps1` | all of the above plus training, in order |
| `counting.py` | the 7-pile counting site: makes its scenes, then counts piles per level (`make`, `score`) |
| `run_counting.ps1` | the counting test end to end, with training |
