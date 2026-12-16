# The next experiment

One experiment, three results, one cache of features. This is the one that
settles whether the direction works.

---

## Where we are

| | claim | status |
|---|---|---|
| Synthetic | choosing by spread gives better **labels** | shown (0.500 vs 0.125 coverage, 0.417 every-Nth) |
| Real poses | choosing by spread gives more **spread** | shown (2.6× every-Nth on KITTI) |
| Real scene | more spread gives better **labels** | **not shown — this is the gap** |

Everything we have on real data is geometry. We have never run the actual
labelling pipeline and measured accuracy. Until we do, the project rests on a
synthetic scene whose rules we wrote ourselves.

---

## The experiment

Take one real scene that has ground-truth 3D labels. Run SAM + CLIP **once**
over every photo and cache the features. Then, for each selection rule, pick k
photos, lift labels using only those, and score against ground truth. Sweep k.

The caching is what makes this affordable. The 2D model costs about 23 s per
photo, so N photos is N × 23 s — paid **once**. After that, every budget and
every rule is seconds of re-aggregation against the cache. Without caching this
is weeks of GPU; with it, one overnight run and then everything is free.

### Rules to compare

| rule | why it is in |
|---|---|
| every Nth photo | what the field actually does. **The baseline that matters.** |
| most scene covered | the only published heuristic (OVO-SLAM's mask area) |
| picked at random | the honest control — it beat us on fox, so it stays |
| **spread of viewing directions** | ours |
| all photos | the ceiling |

### What it produces

**1. The headline.** Accuracy against number of photos labelled, one curve per
rule. This answers the project's actual question: at a fixed budget, does
picking by direction give better 3D labels on real data?

**2. The mechanism.** From the same cache, for each object, check whether the
wrong readings agree with each other or scatter — and whether that agreement
grows as two cameras get closer together.

This is the assumption everything rests on. Our simulation assumes errors
**drag** (wrong readings all point the same way, so averaging cannot repair
them) rather than **cancel**. LaGa measured the error *rate* on real scenes but
not its *structure*, and we did not find anyone who has. It costs nothing extra
here, and if errors turn out to cancel, the mechanism is not there and we need
to know early.

**3. A contribution either way.** The curve of labelling accuracy against number
of photos labelled is not published anywhere, and every person building this
pipeline has to pick that number. OVO-SLAM swept it and left the answer in an
appendix. Even if our rule ties, this curve is worth writing up.

---

## Why it is definitive

Every outcome is informative, and we can say in advance what each one means.

| result | what it means | what we do |
|---|---|---|
| spread beats every-Nth on accuracy | the direction works on real data | write it up, this is the paper |
| spread ties every-Nth | extra spread does not convert into accuracy | fall back to the budget curve; the mechanism result says why |
| spread loses | our mechanism does not hold on real features | report the negative result with the curve and the correlation measurement |

An experiment where every outcome teaches you something is the kind worth
running. There is no result here that wastes the time.

---

## Data

**Primary: ScanNet++.** The only option with 3D labels *and* views off the
capture path. That second part matters — benchmarks that test on frames from
the training video cannot see the failure we care about. **It needs an approved
application, and that application has not been started. It is the long pole and
should go in this week.**

**Immediate: a scene we can get today**, so the pipeline is working and
debugged before ScanNet++ access lands. LERF-Mask is what B3-Seg and VCAR
evaluate on, so it is the field's own benchmark for this task, and the results
are directly comparable to published numbers.

Run the immediate one to build and debug the pipeline. Run ScanNet++ for the
result that goes in the paper.

---

## Steps

1. **Start the ScanNet++ application.** Today. Everything downstream waits on it.
2. Get the LERF-Mask scenes and a working SAM + CLIP pass.
3. Cache features for every photo in one scene. One overnight run.
4. Implement lifting: blending weights are already what `viewselect` consumes,
   so the selection rules carry over unchanged.
5. Sweep budgets × rules against the cache. Minutes.
6. Measure error correlation against camera angle from the same cache.
7. Repeat on ScanNet++ when access lands.

Steps 4 and 5 are the cheap ones because `selectors.py` already works on
exactly this input. The work is steps 2 and 3, which is plumbing.

---

## What to say in the meeting

> Everything we have on real data so far is geometry — which photos get picked
> and how spread out they are. We have not shown that this gives better labels,
> because those captures have no object labels.
>
> So the next experiment runs the real pipeline. One scene with ground-truth 3D
> labels, SAM and CLIP cached once over every photo, then every selection rule
> and every budget scored against that cache. That gives us the accuracy curve
> we actually need, plus a measurement nobody has published — whether lifting
> errors are correlated across nearby views, which is the assumption our whole
> simulation rests on.
>
> It is one GPU night for the cache and then everything else is seconds. The
> blocker is data access: ScanNet++ is the only set with both 3D labels and
> off-path views, and the application should go in this week.
