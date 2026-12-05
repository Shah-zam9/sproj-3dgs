"""Phase 1 (warm-up): what each Gaussian parameter does, and why order matters.

Run:  .venv\\Scripts\\python scripts\\01a_one_gaussian.py
Writes outputs/01_fit_2d/one_gaussian.png
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigs.splat2d import (LOW_PASS, composite, conic, covariance_2d,  # noqa: E402
                            gaussian_alpha, pixel_centres, render)

SIZE = 128
WHITE = torch.ones(3)
TEAL = torch.tensor([0.1, 0.5, 0.6])


def one(scale=(16, 16), angle_deg=0.0, opacity=0.99, centre=(64, 64), color=TEAL):
    """Render a single Gaussian on white."""
    mean = torch.tensor([centre], dtype=torch.float32)
    cov = covariance_2d(torch.tensor([scale], dtype=torch.float32),
                        torch.tensor([math.radians(angle_deg)]))
    return render(mean, cov, color[None], torch.tensor([opacity]), SIZE, SIZE, WHITE)


def main():
    rows = [
        ("scale (σx, σy)", [one(scale=s) for s in [(8, 8), (24, 8), (8, 24), (24, 24)]],
         ["(8, 8)", "(24, 8)", "(8, 24)", "(24, 24)"]),
        ("rotation", [one(scale=(28, 7), angle_deg=a) for a in [0, 30, 60, 90]],
         ["0°", "30°", "60°", "90°"]),
        ("opacity", [one(opacity=o) for o in [0.99, 0.7, 0.4, 0.1]],
         ["0.99", "0.7", "0.4", "0.1"]),
    ]

    # Two overlapping Gaussians: the same pair, blended in both orders.
    means = torch.tensor([[50.0, 64.0], [78.0, 64.0]])
    cov = covariance_2d(torch.tensor([[20.0, 20.0], [20.0, 20.0]]), torch.zeros(2))
    colors = torch.tensor([[0.85, 0.2, 0.2], [0.2, 0.3, 0.85]])
    opac = torch.tensor([0.8, 0.8])
    red_front = render(means, cov, colors, opac, SIZE, SIZE, WHITE)
    blue_front = render(means.flip(0), cov, colors.flip(0), opac, SIZE, SIZE, WHITE)
    alpha = gaussian_alpha(pixel_centres(SIZE, SIZE, "cpu"), means,
                           conic(cov + LOW_PASS * torch.eye(2)), opac)
    left_over = (1 - alpha[:, 0]) * (1 - alpha[:, 1])  # T after both Gaussians
    rows.append(("blending order", [red_front, blue_front,
                                    alpha[:, 0].reshape(SIZE, SIZE), left_over.reshape(SIZE, SIZE)],
                 ["red in front", "blue in front", "α of red alone", "light left over (T)"]))

    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2.25 * len(rows)), dpi=110)
    for r, (label, images, titles) in enumerate(rows):
        for c, (img, title) in enumerate(zip(images, titles)):
            ax = axes[r, c]
            if img.ndim == 2:
                ax.imshow(img, cmap="magma", vmin=0, vmax=1)
            else:
                ax.imshow(img.clamp(0, 1))
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    out = ROOT / "outputs" / "01_fit_2d" / "one_gaussian.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")

    # Sanity check: blending by hand matches the renderer.
    #   C = c_red·α_red + c_blue·α_blue·(1-α_red) + white·T
    by_hand = (colors[0] * alpha[:, :1] + colors[1] * alpha[:, 1:] * (1 - alpha[:, :1])
               + WHITE * left_over[:, None])
    assert torch.allclose(by_hand.reshape(SIZE, SIZE, 3), red_front, atol=1e-6)
    assert torch.allclose(composite(alpha, colors, WHITE)[0].reshape(SIZE, SIZE, 3), red_front)


if __name__ == "__main__":
    main()
