"""Phase 4: the same training run with our PyTorch renderer and with gsplat.

Run:  .venv\\Scripts\\python scripts\\04_compare_backends.py
      .venv\\Scripts\\python scripts\\04_compare_backends.py --reuse   (redraw only)

Runs scripts/03_train.py twice with identical settings (Lego at 200x200,
2000 steps, same seed), once per renderer, then compares quality and speed.
Phase 2 showed the two renderers agree image-by-image and gradient-by-gradient;
this checks the whole training loop. Exact equality is not expected: tiny
float differences change which Gaussians cross a densification threshold,
after which the two runs drift apart a little.

Writes outputs/04_compare/{torch,gsplat}/ (full training outputs) and
outputs/04_compare/comparison.png.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "04_compare"
SETTINGS = ["--iters", "2000", "--eval-every", "250", "--downscale", "4", "--seed", "0"]


def main():
    reuse = "--reuse" in sys.argv  # only redraw the figure from earlier runs
    metrics = {}
    for backend in ("torch", "gsplat"):
        out = OUT / backend
        if not (reuse and (out / "metrics.json").exists()):
            print(f"=== Training with the {backend} renderer ===", flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "03_train.py"), "--backend", backend,
                            "--out", str(out), *SETTINGS], check=True)
        metrics[backend] = json.loads((out / "metrics.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), dpi=100)
    for backend, m in metrics.items():
        axes[0].plot([e["step"] for e in m["evals"]], [e["test_psnr"] for e in m["evals"]], "o-",
                     label=backend)
        axes[1].plot([r["step"] for r in m["log"]], [r["gaussians"] for r in m["log"]], label=backend)
    axes[0].set_title("test PSNR (dB)")
    axes[1].set_title("number of Gaussians")
    for ax in axes[:2]:
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.legend()
    names = list(metrics)
    bars = axes[2].bar(names, [metrics[b]["ms_per_step"] for b in names], color=["tab:blue", "tab:orange"])
    axes[2].bar_label(bars, fmt="%.0f ms")
    axes[2].set_ylim(0, 1.15 * max(m["ms_per_step"] for m in metrics.values()))
    axes[2].set_title("time per training step")
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png")

    print("\n             test PSNR  test SSIM  Gaussians  ms/step  minutes")
    for b, m in metrics.items():
        print(f"  {b:8s}   {m['test_psnr']:8.2f}  {m['test_ssim']:9.4f}  {m['gaussians']:9d}  "
              f"{m['ms_per_step']:7.1f}  {m['train_minutes']:7.1f}")
    speedup = metrics["torch"]["ms_per_step"] / metrics["gsplat"]["ms_per_step"]
    gap = abs(metrics["torch"]["test_psnr"] - metrics["gsplat"]["test_psnr"])
    print(f"\ngsplat is {speedup:.1f}x faster per step; final test PSNR differs by {gap:.2f} dB")
    print(f"Saved {OUT / 'comparison.png'}")


if __name__ == "__main__":
    main()
