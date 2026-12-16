"""Run everything, in order, and say whether it all still works.

    python3 run_all.py              tests, then every experiment, then figures
    python3 run_all.py --tests      just the tests
    python3 run_all.py --quick      skip exp1 and exp1b (the slow sweeps)

Takes about four minutes on a laptop CPU. No GPU, no downloads, no data.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

TESTS = [
    "tests/test_ring_scene.py",
    "tests/test_selectors.py",
    "tests/test_aggregators.py",
    "tests/test_metrics.py",
]

EXPERIMENTS = [
    ("experiments/exp2_selector_comparison.py", "the result we kept", False),
    ("experiments/exp3_aggregator_comparison.py", "robust averaging", False),
    ("experiments/exp4_threshold_bug.py", "the threshold bug", False),
    ("experiments/exp5_greedy_guarantees.py", "greedy guarantees", False),
    ("experiments/exp6_real_camera_paths.py",
     "the go/no-go, on real camera paths", True),
    ("experiments/exp1_budget_sweep.py", "the hypothesis we dropped", True),
    ("experiments/exp1b_ordered_vs_unordered.py",
     "why that hypothesis failed", True),
]


def run(path, label=""):
    print()
    print("#" * 78)
    print(f"# {path}" + (f"   -- {label}" if label else ""))
    print("#" * 78)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, path)], cwd=ROOT)
    dt = time.time() - t0
    status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
    print(f"\n[{path}: {status}, {dt:.1f}s]")
    return r.returncode


def main():
    quick = "--quick" in sys.argv
    tests_only = "--tests" in sys.argv

    failures = []
    for t in TESTS:
        if run(t):
            failures.append(t)

    if not tests_only:
        for path, label, slow in EXPERIMENTS:
            if quick and slow:
                print(f"\n[skipping {path} (--quick)]")
                continue
            if run(path, label):
                failures.append(path)

        if not quick:
            if run("experiments/make_figures.py", "figures"):
                failures.append("experiments/make_figures.py")

    print()
    print("=" * 78)
    if failures:
        print(f"{len(failures)} FAILED:")
        for f in failures:
            print(f"  {f}")
    else:
        print("everything passed")
        print()
        print("  results/   the numbers, as JSON")
        print("  figures/   four figures, one point each")
    print("=" * 78)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
