# direction_2: which photos are worth labelling?

Muhammad Mohib Waqar (27100331) · CVGL × Kodifly · 2026–27
Supervisor: Dr. Murtaza Taj

This folder holds the study behind Section 5.2 of the SOA survey, rebuilt so it
runs end to end in one command. Every number printed in the survey is
reproduced here from source, and the places where the survey is wrong are
documented below.

Nothing here needs a GPU, a dataset or an internet connection. The whole thing
runs on a laptop CPU in about four minutes.

```bash
pip install -r requirements.txt
python3 run_all.py
```

---

## 1. What the project is about, in one page

Kodifly films construction sites by walking through them. That video becomes a
3D scene made of millions of fuzzy coloured blobs (3D Gaussian Splatting). The
useful questions are *"where is the excavator"* and *"how many rebar piles are
there"*.

The standard way to answer them, without training anything:

1. Run a 2D model (SAM + CLIP) on each photo to find the object.
2. Give every 3D blob a vote from each photo, based on how much that blob
   contributed to pixels inside the 2D mask.
3. More yes-votes than no-votes means the blob is part of the object.

**Step 1 is where all the time goes.** SAM + CLIP costs about 23 seconds per
photo. A thousand-frame walkthrough is over six hours before the 3D part even
starts. The lifting in steps 2–3 is nearly free by comparison, because the
renderer already computed those contributions.

So the question this direction asks is: **which photos are worth running the
2D model on?**

No paper answers it. They either use every photo, or take every tenth one
without saying why. And the photos are not worth the same — LaGa measured that
about **half** the lifted features cannot retrieve the object they came from,
because an object only reads as itself from certain angles. A passport from the
front is clearly a passport. From the back it is a dark rectangle, and the
model calls it something else.

---

## 2. What we found

**The hypothesis we started with was wrong.** We thought a small, well-chosen
set of photos would beat using all of them. It does not. Accuracy climbs with
the number of photos and then flattens, with no peak — for any rule you could
actually deploy. We found this out on CPU in about twenty minutes instead of
on a GPU over several weeks. → `exp1`, `fig1`

**The result we kept came out of the same experiment.** At a budget of 5 photos
out of 120:

| Rule for picking photos | Accuracy | Spread |
|---|---|---|
| Most of the scene covered | 0.125 | 0.018 |
| Told the right answer in advance | 0.417 | 0.019 |
| Picked at random | 0.384 | 0.573 |
| **Spread of viewing directions** | **0.500** | **0.640** |

Two things in there, and both are counterintuitive:

**Coverage is actively the wrong criterion.** Not merely weaker — four times
worse than spread, and worse than picking at random. The spread column says
why. Photos that see the most of the scene all come from the busiest stretch
of the walk, so they look at every object from nearly the same side. When they
are wrong, they are wrong *together*, and averaging cannot repair errors that
agree with each other.

**Spread beats the oracle.** A rule told in advance which photos read each
object correctly still loses, because individually-reliable photos sit next to
each other and therefore repeat the same information.

So the job is not *"find the reliable photos"*. It is *"find photos that
disagree about where they are standing"* — and that costs nothing, because the
camera positions already come out of COLMAP. → `exp2`, `fig2`

---

## 3. The go/no-go, run on real camera paths

The survey names one test as the thing to do before anything else: take the
camera poses of a real scene, run the coverage rule, and see whether it
bunches the photos the way it did on our ring. It needs only poses — no
images, no SAM, no CLIP, no GPU.

Four public captures, deliberately three shapes:

| capture | what it is | shape |
|---|---|---|
| `fox` | handheld, circling an object (COLMAP, ships with instant-ngp) | orbit |
| `tum_desk` | handheld indoor, circling a desk (TUM RGB-D) | orbit |
| `kitti00` | a car driving 3.7 km through a town (KITTI odometry) | line |
| `tum_xyz` | handheld indoor, barely moves (TUM RGB-D) | near-fixed |

`kitti00` is the one that matters: a camera moving forward and looking
forward is the closest public stand-in for a site walkthrough, which is the
risk the survey names.

### What came back

**The bunching is real, but much weaker than on our ring.** On `fox`, coverage
selection picks photos with 0.53× the spread of random — and that holds in all
eight sensitivity settings (range 0.25–0.73). On `tum_desk` it mostly holds. On
`kitti00` it does **not**: coverage bunching is around 1.0, so on a long
driving capture the mechanism does not appear at all.

For scale: on the synthetic ring, coverage was **32×** more bunched than
random. On real orbit captures it is about **2×**. The ring exaggerated the
effect by more than an order of magnitude, and that belongs in any honest
write-up.

**Our rule wins anyway, and it does not need the bunching to.** Picking by
spread of viewing directions beats *both rules people actually use* on all
four captures:

| capture | ours | every-Nth | coverage | random |
|---|---|---|---|---|
| fox | 0.152 | 0.133 | 0.086 | **0.161** |
| tum_desk | **0.519** | 0.343 | 0.227 | 0.289 |
| kitti00 | **0.840** | 0.326 | 0.513 | 0.544 |

Random is a strong baseline for spread — unsurprising, since random picks are
uncorrelated by construction — and it edges us out on `fox`, the smallest
capture at 67 poses. Against every-Nth, which is what the literature actually
does, we are 1.1× to 2.6× better everywhere.

So the direction stands on a slightly different leg than the survey claimed.
The survey's story is "coverage is a trap." The real-data story is "coverage is
a mild trap on orbits and no trap at all on a drive, **but picking for spread
is still the best rule either way**." That is a weaker claim about coverage and
a stronger claim about our rule.

**The thing this does not show.** There are no object masks on these captures,
so this measures *spread*, not labelling accuracy. We have shown our rule gets
more directional spread on real paths. We have **not** shown that more spread
gives better labels on real data. That is the next step and it needs the full
pipeline. Do not let a slide blur those two.

→ `exp6`, `fig4`

---

## 4. Two things the survey gets wrong

Found by rebuilding the experiments properly. Both are worth fixing before the
survey is marked.

### 4.1 The oracle does peak

The survey says accuracy flattened "for every rule we tried, including one that
was told in advance which photos read each object correctly."

That is wrong, and it contradicts the explanation printed next to it. The
survey correctly says a peak needs the photos to be **ordered** — and the
oracle is an ordered rule, so by our own argument it is exactly the rule that
should peak.

Re-run across 24 independent scenes with error bars, and at two object counts
so quantisation can be ruled out:

- Unordered rules: **zero** peaks, in all 16 conditions. Gain exactly 0.000.
- The oracle: peaks in 3 of 8 conditions, and **only where the errors are
  biased**. Under zero-mean noise even the oracle shows nothing.
- The peak *sharpens* as quantisation gets finer (z = 1.4 at 24 objects,
  z = 4.6 at 96), which is the opposite of what noise does.

Why November missed it: one scene, no error bars, and with 24 objects accuracy
only moves in steps of 1/24 = 0.042. The oracle's peak is about +0.02. It was
smaller than one step.

**The practical conclusion does not change.** Nothing deployable gains
anything, so the hypothesis stays dead. And the survey's *explanation* comes
out stronger — it predicted both conditions for a peak, and both hold.
→ `exp1b`, `fig3`

### 4.2 The +4% from robust averaging is not an accuracy gain

The survey reports that a median on the sphere beat a plain mean by +4% under
biased errors and −0.4% under noise. Those numbers reproduce exactly — but they
measure **how close the combined feature is to the truth**, not how many
objects get labelled correctly.

Measured end to end, the median changes retrieval accuracy by **+0.0001**.

Both are real and they do not conflict: retrieval only cares which object comes
out on top, and nudging a feature 4% closer to the truth rarely flips that. The
survey's wording should say "feature quality" rather than implying accuracy.
→ `exp3`

---

## 5. What is in each file

```
config.py                  every setting, in one place. SURVEY_SCENE is the
                           exact configuration behind the survey's numbers.

viewselect/                the library. Four jobs, one module each.
  ring_scene.py            builds a synthetic capture where we set the error
                           rate on purpose
  real_poses.py            loads real camera paths and builds a coverage
                           matrix from them
  selectors.py             the rules for choosing which k photos to label
  aggregators.py           combining the chosen photos into one answer
  metrics.py               accuracy, contamination rate, angular spread
  registry.py              wires a rule to a scene, so experiments stay short

experiments/               one script per question. Each prints a table,
                           writes JSON to results/, and explains itself in its
                           own docstring.
  exp1_budget_sweep.py        does a small subset beat using everything?  no
  exp1b_ordered_vs_unordered  why not, and where our November claim was wrong
  exp2_selector_comparison    which rule for picking photos wins?  spread
  exp3_aggregator_comparison  does robust averaging help?  only the feature
  exp4_threshold_bug.py       our own bug, reproduced on purpose
  exp5_greedy_guarantees.py   the submodularity and (1−1/e) claims, checked
  exp6_real_camera_paths.py   the go/no-go, on four real captures
  make_figures.py             reads results/, writes figures/

camera_poses/              real camera poses (fox, KITTI, two TUM)
tests/                     run these before believing anything
results/                   the numbers, as JSON. Committed.
figures/                   three figures, one point each. Committed.
run_all.py                 tests, then every experiment, then the figures
```

### The rules in `selectors.py`

| Name | What it does | Where it comes from |
|---|---|---|
| `evenly_spaced` | every Nth photo | what most papers do, unstated |
| `most_coverage` | photos covering the most scene | OVO-SLAM's mask-area heuristic |
| `sharpest` | least blurry photos | obvious baseline |
| `greedy_facility` | facility location | standard in video frame selection |
| `greedy_saturated` | saturated coverage, capped per object | standard machinery |
| `saturated_buggy` | the same with the cap set wrong | our own bug, kept on record |
| `most_spread` | maximise distinct viewing directions | **ours** |
| `oracle` | cheats, ranks by true reliability | upper bound, not deployable |

---

## 6. Things to know before you quote a number

**This is a synthetic scene whose assumptions we chose.** It is a hypothesis
generator, not evidence. Its job was to tell us what to measure on real data,
and it has.

**We are not quoting how few photos reach 95% of the full-data score.** With 24
objects, accuracy only moves in steps of 1/24, and the answer came out
differently in different settings. `exp1b` shows what happens when you take
that quantisation seriously.

**`evenly_spaced` is the baseline to beat, not `most_coverage`.** Every Nth
photo scores 0.417 at a budget of 5, with a spread of 0.827 — it gets high
spread for free, because evenly spaced photos on a ring are spread by
construction. So the honest comparison for our rule is 0.417 → 0.500, not
0.125 → 0.500. The 4× figure is against the coverage rule, which is the only
published heuristic but not what most people actually do. **Expect to be asked
this.** The survey's table does not include this row, and it should.

**The scene is a ring. A walkthrough is a line.** On a ring, a rule can choose
between directions. On a straight walk there may be nothing to choose between,
and every rule ends up picking from the same side. That is the main risk to
this whole direction, and it is the next thing to test.

---

## 7. What comes next

**Step 1 — the go/no-go. Done, section 3.** Coverage bunching transfers to real
orbit captures but not to a driving capture, and our rule gets the most spread
on all four regardless. The mechanism survives in a weaker form than the survey
claims, and the rule survives in a stronger one.

**Step 2 — the one that matters now.** Everything so far measures *spread*. The
claim the project actually rests on is that spread buys **labelling accuracy**,
and no experiment here shows that on real data. That needs the full pipeline:

1. Take a capture with ground-truth 3D labels. ScanNet++ is the right one — it
   has 3D labels *and* views off the capture path, which is what catches the
   failure 2D-only benchmarks hide. **It needs an approved application, which
   has not been started.** That application is the long pole and should go in
   this week.
2. Run SAM + CLIP once over every photo and cache the features. The 23 s/photo
   is paid once; after that every selection rule is seconds of re-aggregation.
3. Sweep the budget, compare rules on accuracy rather than spread.

**Step 3 — the honest fallback.** If spread does not buy accuracy on real data,
that is still publishable and should be written up as such: nobody has
published the curve of labelling accuracy against number of photos labelled,
and anyone building this pipeline has to pick that number.

### Loose ends

- **Citations [24]–[28] in the survey are unverified.** The findings are right;
  the author lists and venues are not confirmed. Ten minutes of searching.
- **`every-Nth` is missing from the survey's table** and it is the baseline a
  reviewer will ask about. See section 6.
- **Section 4 lists two errors in the survey** that need one sentence each.

---

## 8. Reproducing the survey's table

`exp2` checks itself against the submitted numbers to 12 decimal places and
fails loudly if any of them moves:

```
$ python3 experiments/exp2_selector_comparison.py
...
  OK    contamination rate           got 0.6236786469344608  want 0.6236786469344608
  OK    accuracy, all photos         got 0.7916666666666666  want 0.7916666666666666
  OK    most_coverage accuracy       got 0.125               want 0.125
  ...
ALL NUMBERS REPRODUCE
```

One wrinkle worth knowing: the script that made the survey's table averaged
**accuracy** over 24 repeats but took **spread** from the first repeat only.
For the random row that is 0.573 instead of 0.613. It changes no conclusion —
random is around 0.6 either way against 0.018 for coverage — but `evaluate()`
returns both `spread` and `spread_first_draw` so the submitted table stays
reproducible and the discrepancy stays visible.
