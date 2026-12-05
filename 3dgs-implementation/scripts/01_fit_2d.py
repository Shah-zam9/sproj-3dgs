"""Phase 1: approximate a picture with N 2D Gaussians.

Run:  .venv\\Scripts\\python scripts\\01_fit_2d.py
      .venv\\Scripts\\python scripts\\01_fit_2d.py --image my_photo.jpg --num 2000

Writes to outputs/01_fit_2d/:
  progress.gif      target | render | the Gaussians drawn as ellipses, over training
  final.png         the last frame of that
  final_render.png  just the rendered image
  psnr.png          image quality over training
  gaussians.pt      the learned parameters
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import EllipseCollection
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigs.splat2d import Gaussians2D  # noqa: E402

# Public-domain NASA photo, from imageio's standard test images.
DEFAULT_IMAGE_URL = "https://github.com/imageio/imageio-binaries/raw/master/images/astronaut.png"
DEFAULT_IMAGE = ROOT / "data" / "images" / "astronaut.png"

# Each parameter type gets its own learning rate, as in 3DGS.
LEARNING_RATES = {
    "mean": 0.5,        # pixels per step at the start (decays 100x, see below)
    "log_scale": 0.01,
    "rotation": 0.02,
    "color": 0.02,
    "opacity": 0.02,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="picture to fit")
    p.add_argument("--size", type=int, default=256, help="resize so the long side is at most this")
    p.add_argument("--num", type=int, default=1000, help="number of Gaussians")
    p.add_argument("--iters", type=int, default=1000, help="optimisation steps")
    p.add_argument("--frames", type=int, default=60, help="frames in progress.gif")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "01_fit_2d")
    return p.parse_args()


def load_image(path, size):
    if path == DEFAULT_IMAGE and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading test image to {path}")
        urllib.request.urlretrieve(DEFAULT_IMAGE_URL, path)
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img).copy()).float() / 255


def psnr(a, b):
    """Peak signal-to-noise ratio in dB; higher is better. ~30 dB looks good."""
    return (-10 * torch.log10(torch.mean((a - b) ** 2))).item()


class ProgressFigure:
    """Draws target | render | ellipses side by side, reusing one figure."""

    def __init__(self, target):
        h, w = target.shape[:2]
        self.fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2 * h / w + 0.5), dpi=100)
        titles = ["target", "render", "each Gaussian (1σ outline)"]
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].imshow(target)
        self.render_im = axes[1].imshow(target * 0)
        axes[2].imshow(np.full((h, w, 3), 0.12))
        self.ellipse_ax = axes[2]
        self.ellipses = None
        self.fig.tight_layout(rect=(0, 0, 1, 0.92))

    def draw(self, image, model, step, quality):
        self.render_im.set_data(image.clamp(0, 1).cpu().numpy())
        if self.ellipses is not None:
            self.ellipses.remove()
        with torch.no_grad():
            # Reverse so Gaussian 0 (the front one) is drawn last, on top.
            mean = model.mean.cpu().numpy()[::-1]
            scale = model.scale.cpu().numpy()[::-1]
            angle = np.degrees(model.rotation.cpu().numpy())[::-1]
            rgb = model.rgb.cpu().numpy()[::-1]
        self.ellipses = EllipseCollection(
            widths=2 * scale[:, 0], heights=2 * scale[:, 1], angles=angle, units="xy",
            offsets=mean, offset_transform=self.ellipse_ax.transData,
            facecolors="none", edgecolors=rgb, linewidths=0.6)
        self.ellipse_ax.add_collection(self.ellipses)
        self.fig.suptitle(f"step {step}    {len(model)} Gaussians    PSNR {quality:.1f} dB", fontsize=11)
        self.fig.canvas.draw()
        return Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found, this will be slow")
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    target = load_image(args.image, args.size).to(device)
    H, W = target.shape[:2]
    background = torch.zeros(3, device=device)
    model = Gaussians2D(args.num, H, W, seed=args.seed).to(device)
    print(f"Fitting a {W}x{H} image with {args.num} Gaussians for {args.iters} steps on {device}")

    optimizer = torch.optim.Adam(
        [{"params": [getattr(model, name)], "lr": lr, "name": name}
         for name, lr in LEARNING_RATES.items()])
    mean_group = next(g for g in optimizer.param_groups if g["name"] == "mean")

    # Save frames often at the start (things change fast) and rarely later.
    frame_steps = set(np.unique(np.geomspace(1, args.iters, args.frames).astype(int)).tolist()) | {0}
    figure = ProgressFigure(target.cpu().numpy())
    frames, history = [], []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    drawing = 0.0  # time spent on the GIF, left out of the speed report
    for step in range(args.iters + 1):
        image = model.render(H, W, background)
        quality = psnr(image.detach(), target)
        history.append(quality)
        if step in frame_steps:
            t = time.perf_counter()
            frames.append(figure.draw(image.detach(), model, step, quality))
            drawing += time.perf_counter() - t
        if step % 200 == 0:
            print(f"  step {step:5d}   PSNR {quality:5.2f} dB")
        if step == args.iters:
            break

        # Like 3DGS, positions take big steps at first and fine steps at the end.
        mean_group["lr"] = LEARNING_RATES["mean"] * 0.01 ** (step / args.iters)

        loss = (image - target).abs().mean()  # L1, the main term of the 3DGS loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - start - drawing

    # Hold the last frame for 2 s so the result is easy to look at.
    durations = [80] * (len(frames) - 1) + [2000]
    frames[0].save(args.out / "progress.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0)
    frames[-1].save(args.out / "final.png")
    Image.fromarray((image.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(
        args.out / "final_render.png")

    fig, ax = plt.subplots(figsize=(5, 3), dpi=100)
    ax.plot(history)
    ax.set_xlabel("step")
    ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / "psnr.png")

    torch.save({"state_dict": model.state_dict(), "height": H, "width": W}, args.out / "gaussians.pt")

    print(f"\nDone in {seconds:.1f} s ({1000 * seconds / args.iters:.1f} ms/step), "
          f"final PSNR {history[-1]:.2f} dB")
    if device == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"Outputs in {args.out}")


if __name__ == "__main__":
    main()
