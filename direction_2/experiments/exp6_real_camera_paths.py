"""EXPERIMENT 6 -- the go/no-go, on real camera paths.

THE QUESTION
    Our direction rests on one mechanism, found on a synthetic ring: picking
    photos by how much of the scene they cover makes those photos BUNCH UP in
    one place, so they all look at every object from the same side, so their
    errors agree and averaging cannot repair them.

    Does that bunching happen on real camera paths?

WHY RUN THIS FIRST
    It needs only camera poses. No images, no SAM, no CLIP, no labels, no GPU.
    Our SOA survey names it as the go/no-go: "take the camera poses of a real
    scene, run the coverage rule, and see whether it bunches the photos the
    way it did on our ring. If it does not bunch, the mechanism does not carry
    over and we stop there."

THE CAPTURES, AND WHY THESE ONES
    fox       67 poses, handheld, circling an object. COLMAP output shipped
              with instant-ngp. The ORBIT case, closest to our ring.
    kitti00   4541 poses, a car driving forward through a town. KITTI odometry
              ground truth. The LINE case -- a camera moving forward and
              looking forward, the closest public stand-in for a site
              walkthrough, and the risk our survey names.
    tum_xyz   handheld indoor, small motion. Almost no directional freedom.
    tum_desk  handheld indoor, circling a desk.

TWO WAYS OF TURNING A VIDEO INTO A CAPTURE
    capture   120 frames spread evenly across the whole sequence. This is what
              a real 3DGS pipeline does with video.
    segment   120 consecutive frames. On a 30fps handheld video that is four
              seconds of footage -- effectively one viewpoint with camera
              shake. Reported as a stress test, not as the main result.

HOW THE TARGETS ARE CHOSEN
    These captures have no object labels, so we have to place targets, and
    that choice must not decide the answer. Targets go where a reconstruction
    could actually put 3D points: generated along viewing rays, kept only if
    at least two cameras see them (COLMAP's own criterion), then spread out by
    farthest-point sampling. Nothing in that procedure looks at viewing
    direction, so it cannot manufacture the effect being tested.

WHAT THIS DOES NOT SHOW
    No labelling accuracy. There are no masks here, so we cannot show that
    better spread gives better labels. That needs the full pipeline and is the
    next step. This tests the geometric half of the mechanism -- the half that
    can fail cheaply.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from viewselect.real_poses import (SCENES, SCENE_SHAPE, load_scene,
                                   check_convention, coverage_matrix,
                                   direction_spread, sample_targets,
                                   subsample, window)
from viewselect.selectors import (pick_most_coverage, pick_at_random,
                                  pick_most_spread, pick_evenly_spaced,
                                  pick_greedy_facility)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "exp6_real_camera_paths.json")

N_FRAMES = 120        # frames per capture, matching the synthetic ring
N_TRIALS = 24         # target layouts per capture, for error bars
N_TARGETS = 24        # targets per trial, matching the ring
BUDGET = 5            # photos we can afford to label
FOV_DEG = 90.0
N_SEGMENTS = 8        # consecutive-frame windows for the stress test

# A capture whose cameras all point within a few degrees of each other offers
# no rule anything to choose between. Below this, ratios are meaningless.
HEADROOM_FLOOR = 0.02

RULES = ["most_spread", "evenly_spaced", "random", "greedy_facility",
         "most_coverage"]

# The synthetic ring, for comparison.
RING = {"random": 0.5726136981359836, "most_coverage": 0.017724524502627736,
        "most_spread": 0.6404961088946757}


def one_trial(positions, forwards, seed):
    """Pick photos by every rule on this capture, return the spread of each."""
    targets = sample_targets(positions, forwards, n_targets=N_TARGETS,
                             seed=seed, fov_deg=FOV_DEG)
    W = coverage_matrix(positions, forwards, targets, fov_deg=FOV_DEG)
    if (W > 0).sum() < N_TARGETS:
        return None

    rng = np.random.default_rng(seed)
    picks = {
        "most_coverage":   pick_most_coverage(W, BUDGET),
        "greedy_facility": pick_greedy_facility(W, BUDGET),
        "evenly_spaced":   pick_evenly_spaced(W, BUDGET),
        "random":          pick_at_random(W, BUDGET, rng=rng),
        "most_spread":     pick_most_spread(W, BUDGET, view_dirs=forwards),
    }
    return {name: direction_spread(forwards[np.asarray(i, int)])
            for name, i in picks.items()}


def evaluate_capture(positions, forwards):
    """Run N_TRIALS target layouts and summarise."""
    trials = [t for t in (one_trial(positions, forwards, 1000 + i)
                          for i in range(N_TRIALS)) if t is not None]
    if not trials:
        return None

    headroom = direction_spread(forwards)
    out = {"headroom": headroom, "n_trials": len(trials), "rules": {}}
    for rule in RULES:
        v = np.array([t[rule] for t in trials])
        out["rules"][rule] = {
            "spread_mean": float(v.mean()),
            "spread_sem": float(v.std(ddof=1) / np.sqrt(len(v)))
            if len(v) > 1 else 0.0,
        }

    # Ratios from the MEANS, not the mean of per-trial ratios. A per-trial
    # ratio explodes whenever the denominator lands near zero, which is
    # exactly what happens on a capture with little directional freedom.
    base = out["rules"]["random"]["spread_mean"]
    for rule in RULES:
        m = out["rules"][rule]["spread_mean"]
        out["rules"][rule]["vs_random"] = (float(m / base) if base > 1e-9
                                           else None)
    out["degenerate"] = bool(headroom < HEADROOM_FLOOR)
    return out


def run_scene(name):
    positions, forwards, _ = load_scene(name)
    conv = check_convention(positions, forwards)

    # Primary: frames spread across the whole sequence.
    cp, cf = subsample(positions, forwards, N_FRAMES)
    capture = evaluate_capture(cp, cf)

    # Stress test: consecutive frames.
    segments = []
    n = len(positions)
    if n > N_FRAMES:
        for s in np.linspace(0, n - N_FRAMES, N_SEGMENTS).round().astype(int):
            sp, sf = window(positions, forwards, int(s), N_FRAMES)
            r = evaluate_capture(sp, sf)
            if r:
                r["start"] = int(s)
                segments.append(r)

    return {"description": SCENES[name], "shape": SCENE_SHAPE[name],
            "convention_check": conv, "n_poses_total": int(n),
            "capture": capture, "segments": segments}


def main():
    print(__doc__.split("THE QUESTION")[0].strip())
    print()
    print(f"{N_FRAMES} frames per capture, {N_TARGETS} targets, "
          f"budget {BUDGET} photos, {N_TRIALS} target layouts")
    print()

    results = {name: run_scene(name) for name in SCENES}

    # ---- primary table -----------------------------------------------------
    print("=" * 100)
    print("CAPTURE = 120 FRAMES SPREAD ACROSS THE SEQUENCE  (the realistic case)")
    print("=" * 100)
    print(f"{'capture':10s} {'shape':10s} {'headroom':>9} {'random':>15} "
          f"{'coverage':>15} {'bunching':>9}  verdict")
    print("-" * 100)
    for name, r in results.items():
        c = r["capture"]
        if c is None:
            print(f"{name:10s} no usable trial")
            continue
        rnd, cov = c["rules"]["random"], c["rules"]["most_coverage"]
        b = cov["vs_random"]
        if c["degenerate"]:
            verdict = "no headroom"
        elif b is None:
            verdict = "undefined"
        elif b < 0.75:
            verdict = "BUNCHES"
        elif b > 0.95:
            verdict = "no bunching"
        else:
            verdict = "partial"
        bs = "    n/a" if b is None else f"{b:9.3f}"
        print(f"{name:10s} {r['shape']:10s} {c['headroom']:9.3f} "
              f"{rnd['spread_mean']:9.3f}+-{rnd['spread_sem']:<4.3f} "
              f"{cov['spread_mean']:9.3f}+-{cov['spread_sem']:<4.3f} "
              f"{bs}  {verdict}")
    print("-" * 100)
    print(f"{'synthetic ring':10s} {'ring':10s} {1.000:9.3f} "
          f"{RING['random']:9.3f}      {RING['most_coverage']:9.3f}      "
          f"{RING['most_coverage'] / RING['random']:9.3f}  BUNCHES")
    print()

    # ---- does our rule find spread random does not? ------------------------
    print("=" * 100)
    print("DOES PICKING BY DIRECTION BEAT RANDOM, AND BEAT EVERY-NTH?")
    print("=" * 100)
    print(f"{'capture':10s} {'headroom':>9} {'random':>9} {'every-Nth':>10} "
          f"{'ours':>9} {'ours/random':>12} {'ours/everyNth':>14}")
    print("-" * 100)
    for name, r in results.items():
        c = r["capture"]
        if c is None:
            continue
        rl = c["rules"]
        nth = rl["evenly_spaced"]["spread_mean"]
        ours = rl["most_spread"]["spread_mean"]
        flag = "   (no headroom)" if c["degenerate"] else ""
        print(f"{name:10s} {c['headroom']:9.3f} "
              f"{rl['random']['spread_mean']:9.3f} {nth:10.3f} "
              f"{ours:9.3f} "
              f"{(rl['most_spread']['vs_random'] or float('nan')):11.2f}x "
              f"{(ours / nth if nth > 1e-9 else float('nan')):13.2f}x{flag}")
    print("-" * 100)
    print(f"{'synthetic ring':10s} {1.000:9.3f} {RING['random']:9.3f} "
          f"{0.8273:10.3f} {RING['most_spread']:9.3f} "
          f"{RING['most_spread'] / RING['random']:11.2f}x "
          f"{RING['most_spread'] / 0.8273:13.2f}x")
    print()

    # ---- stress test -------------------------------------------------------
    print("=" * 100)
    print("STRESS TEST: 120 CONSECUTIVE FRAMES (a short segment, not a capture)")
    print("=" * 100)
    print(f"{'capture':10s} {'segments':>9} {'headroom':>9} {'bunching':>9}  note")
    print("-" * 100)
    for name, r in results.items():
        segs = r["segments"]
        if not segs:
            print(f"{name:10s} {'-':>9}  sequence too short to segment")
            continue
        hr = np.mean([s["headroom"] for s in segs])
        bs = [s["rules"]["most_coverage"]["vs_random"] for s in segs
              if s["rules"]["most_coverage"]["vs_random"] is not None
              and not s["degenerate"]]
        if not bs:
            print(f"{name:10s} {len(segs):9d} {hr:9.3f} {'n/a':>9}  "
                  f"every segment below the headroom floor")
        else:
            print(f"{name:10s} {len(segs):9d} {hr:9.3f} {np.mean(bs):9.3f}  "
                  f"{len(bs)} of {len(segs)} segments had headroom")
    print()

    sens = sensitivity(results)
    verdict = write_verdict(results)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "n_frames": N_FRAMES, "n_trials": N_TRIALS, "n_targets": N_TARGETS,
        "budget": BUDGET, "fov_deg": FOV_DEG,
        "headroom_floor": HEADROOM_FLOOR, "ring_reference": RING,
        "sensitivity": sens,
        "verdict": verdict, "scenes": results,
    }, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


def sensitivity(results):
    """Did our own setup choices decide the answer?

    Four knobs we picked by hand: how many targets, the field of view, the
    distance falloff in the coverage weight, and how many direction bins our
    rule uses. A reviewer will ask whether the result survives changing them,
    and they are right to. Anything that flips here is not a finding.
    """
    print("=" * 100)
    print("SENSITIVITY: DOES THE ANSWER SURVIVE OUR SETUP CHOICES?")
    print("=" * 100)

    scenes = [n for n, r in results.items()
              if r["capture"] and not r["capture"]["degenerate"]]
    out = {}

    settings = [
        ("baseline",          dict()),
        ("12 targets",        dict(n_targets=12)),
        ("48 targets",        dict(n_targets=48)),
        ("fov 60",            dict(fov_deg=60.0)),
        ("fov 120",           dict(fov_deg=120.0)),
        ("no distance term",  dict(distance_falloff=False)),
        ("4 direction bins",  dict(n_bins=4)),
        ("16 direction bins", dict(n_bins=16)),
    ]

    print(f"{'setting':20s} " + "".join(f"{s[:16]:>18s}" for s in scenes))
    print(f"{'':20s} " + "".join(f"{'bunch   ours':>18s}" for _ in scenes))
    print("-" * 100)
    for label, kw in settings:
        row, cells = {}, ""
        for name in scenes:
            b, g = _one_setting(name, **kw)
            row[name] = {"bunching": b, "our_gain": g}
            cells += f"{b:9.2f}{g:9.2f}"
        out[label] = row
        print(f"{label:20s} {cells}")
    print("-" * 100)
    print("  bunch = coverage spread / random spread   (below 1 means bunching)")
    print("  ours  = our spread / random spread        (above 1 means we gain)")
    print()
    return out


def _one_setting(scene_name, n_targets=N_TARGETS, fov_deg=FOV_DEG,
                 distance_falloff=True, n_bins=8, n_trials=12):
    positions, forwards, _ = load_scene(scene_name)
    p, f = subsample(positions, forwards, N_FRAMES)

    cov_s, rnd_s, our_s = [], [], []
    for i in range(n_trials):
        targets = sample_targets(p, f, n_targets=n_targets, seed=1000 + i,
                                 fov_deg=fov_deg)
        W = coverage_matrix(p, f, targets, fov_deg=fov_deg,
                            distance_falloff=distance_falloff)
        if (W > 0).sum() < n_targets:
            continue
        rng = np.random.default_rng(1000 + i)
        cov_s.append(direction_spread(f[pick_most_coverage(W, BUDGET)]))
        rnd_s.append(direction_spread(f[pick_at_random(W, BUDGET, rng=rng)]))
        our_s.append(direction_spread(
            f[pick_most_spread(W, BUDGET, view_dirs=f, n_bins=n_bins)]))

    if not rnd_s:
        return float("nan"), float("nan")
    base = float(np.mean(rnd_s))
    if base <= 1e-9:
        return float("nan"), float("nan")
    return float(np.mean(cov_s) / base), float(np.mean(our_s) / base)


def write_verdict(results):
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)

    usable, bunches, helps = [], [], []
    for name, r in results.items():
        c = r["capture"]
        if c is None or c["degenerate"]:
            continue
        usable.append(name)
        b = c["rules"]["most_coverage"]["vs_random"]
        g = c["rules"]["most_spread"]["vs_random"]
        if b is not None and b < 0.75:
            bunches.append(name)
        if g is not None and g > 1.05:
            helps.append(name)

    skipped = [n for n in results if n not in usable]
    print(f"  captures with enough directional freedom to test : "
          f"{', '.join(usable) if usable else 'none'}")
    if skipped:
        print(f"  skipped, every camera points much the same way   : "
              f"{', '.join(skipped)}")
    print(f"  coverage selection bunches the photos on         : "
          f"{', '.join(bunches) if bunches else 'none'}")
    print(f"  our rule beats random spread on                  : "
          f"{', '.join(helps) if helps else 'none'}")
    print()

    if bunches and len(bunches) == len(usable):
        print("  GO. The mechanism appears on every real camera path that had")
        print("  the freedom to show it. Coverage selection picks photos that")
        print("  point the same way, exactly as it did on the synthetic ring.")
    elif bunches:
        print("  MIXED. Coverage bunches on some real paths and not others.")
        print("  The shape of the capture decides it, so the next question is")
        print("  which shapes, not whether.")
    else:
        print("  NO-GO on these captures. Coverage selection did not bunch the")
        print("  photos on any path with headroom. That is a negative result")
        print("  for the direction and should be reported as one.")
    print()
    print("  Caveat that belongs in any slide made from this: there are no")
    print("  object masks here, so this tests the geometry only. It shows")
    print("  which photos a coverage rule picks and how spread out they are.")
    print("  It does not yet show that this changes labelling accuracy.")

    return {"usable": usable, "skipped": skipped,
            "bunches_on": bunches, "helps_on": helps}


if __name__ == "__main__":
    sys.exit(main())
