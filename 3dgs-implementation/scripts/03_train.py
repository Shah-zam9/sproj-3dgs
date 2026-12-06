"""Train 3D Gaussians on a scene (Phases 3, 4 and 5).

Phase 3, Lego at 200x200 with our PyTorch renderer:
      .venv\\Scripts\\python scripts\\03_train.py
      .venv\\Scripts\\python scripts\\03_train.py --iters 2000      (quick try)

Phase 4, the same with gsplat's CUDA renderer at full resolution and the
paper's 30k steps / 100k starting points:
      .venv\\Scripts\\python scripts\\03_train.py --backend gsplat --downscale 1 ^
          --iters 30000 --init-points 100000 --out outputs\\04_lego_full

Phase 5, real photos with COLMAP cameras (images/ + sparse/0/):
      .venv\\Scripts\\python scripts\\03_train.py --backend gsplat --scene data\\tandt\\truck ^
          --iters 30000 --out outputs\\05_truck

--scene accepts a NeRF-Synthetic folder (transforms_*.json) or a COLMAP one.
Without --scene it trains Lego, downloading it (180 MB) on first run.

Writes to --out:
  progress.gif     one held-out view, re-rendered as training goes
  test_views.png   held-out views: ground truth | render | error
  turntable.gif    (synthetic) the model from a circling camera
  flythrough.mp4   (real photos) a smooth path through the training cameras
  curves.png       loss, PSNR and number of Gaussians over training
  <scene>.ply      the trained Gaussians (open in a 3DGS viewer, e.g. SuperSplat)
  model.pt         PyTorch checkpoint
  metrics.json     final test PSNR / SSIM, timings
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigs.camera import interpolate_path, orbit  # noqa: E402
from minigs.data import download_lego, load_scene, scene_extent, to_float  # noqa: E402
from minigs.densify import DensifyConfig, DensityControl  # noqa: E402
from minigs.gaussians import Gaussians3D  # noqa: E402
from minigs.losses import gs_loss, psnr, ssim  # noqa: E402
from minigs.ply import save_ply  # noqa: E402
from minigs.render import render  # noqa: E402

# The learning rates of the original 3DGS. Positions are scaled by the scene
# size and decay 100x over training; every parameter type has its own rate.
LEARNING_RATES = {
    "means": 1.6e-4,          # x scene extent
    "log_scales": 5e-3,
    "quats": 1e-3,
    "opacities_raw": 5e-2,
    "sh0": 2.5e-3,
    "shN": 2.5e-3 / 20,       # view-dependent colour learns more slowly
}
GIF_SIZE = 400  # px, longest side of GIF frames


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", type=Path, default=None,
                   help="NeRF-Synthetic or COLMAP scene folder (default: Lego)")
    p.add_argument("--backend", choices=["torch", "gsplat"], default="torch",
                   help="renderer: our PyTorch one (Phase 2) or gsplat's CUDA one")
    p.add_argument("--downscale", type=int, default=None,
                   help="shrink images by this (default: 4 for synthetic, 800 -> 200 px; 1 for photos)")
    p.add_argument("--iters", type=int, default=7000)
    p.add_argument("--init-points", type=int, default=10000,
                   help="random starting Gaussians (synthetic scenes; photos start from COLMAP's points)")
    p.add_argument("--max-gaussians", type=int, default=3_000_000, help="stop densifying beyond this")
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--test-every", type=int, default=8, help="every n-th view is held out for testing")
    p.add_argument("--test-prefix", default=None,
                   help="COLMAP scenes: hold out the photos whose names start with this instead (LERF-Mask: test_)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "03_lego")
    return p.parse_args()


def to_image(t, max_size=None):
    img = Image.fromarray((t.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    if max_size and max(img.size) > max_size:  # keep GIFs small at full resolution
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return img


@torch.no_grad()
def evaluate(model, cameras, images, background, sh_degree, backend):
    p, s = [], []
    for cam, gt in zip(cameras, images):
        img = render(model, cam, background, backend, sh_degree)["image"]
        p.append(psnr(img, to_float(gt)))
        s.append(ssim(img, to_float(gt)).item())
    return float(np.mean(p)), float(np.mean(s))


def main():
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress live even when logged to a file
    torch.manual_seed(args.seed)
    device = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- Data -------------------------------------------------------------
    scene_path = Path(args.scene or download_lego(ROOT / "data"))
    synthetic = (scene_path / "transforms_train.json").exists()
    downscale = args.downscale or (4 if synthetic else 1)
    scene = load_scene(scene_path, downscale, args.test_every, args.test_prefix)
    background = torch.tensor(scene.background, device=device)
    train_images = [im.to(device) for im in scene.train_images]
    test_images = [im.to(device) for im in scene.test_images]
    train_cams = [c.to(device) for c in scene.train_cams]
    test_cams = [c.to(device) for c in scene.test_cams]
    H, W = train_images[0].shape[:2]
    extent = scene_extent(train_cams)
    print(f"{scene_path.name}: {len(train_cams)} training and {len(test_cams)} test views at {W}x{H}, "
          f"scene extent {extent:.2f}, renderer: {args.backend}")

    # ---- Starting Gaussians --------------------------------------------------
    if scene.points is not None:
        # Real photos: one Gaussian per point of COLMAP's sparse cloud, in its colour.
        model = Gaussians3D.from_points(scene.points.to(device), scene.colors.to(device), args.sh_degree)
        print(f"Starting from COLMAP's {len(scene.points)} points")
    else:
        # Synthetic scenes have no point cloud, so (like 3DGS) we scatter
        # random grey points in a cube that contains the object.
        points = ((torch.rand(args.init_points, 3) * 2 - 1) * 1.3).to(device)
        model = Gaussians3D.from_points(points, torch.full_like(points, 0.5), args.sh_degree)
    model = model.to(device)

    optimizer = torch.optim.Adam(
        [{"params": [getattr(model, name)], "lr": lr * (extent if name == "means" else 1), "name": name}
         for name, lr in LEARNING_RATES.items()], eps=1e-15)
    means_group = optimizer.param_groups[0]

    # 3DGS (30k steps) densifies until step 15k and resets opacities every
    # 3k: the first half of training, a reset every tenth. Scaled to --iters.
    half = args.iters // 2
    densify = DensityControl(DensifyConfig(start=500, stop=half, every=100,
                                           reset_every=max(args.iters // 10, 200),
                                           max_gaussians=args.max_gaussians), extent)

    # ---- Training loop -----------------------------------------------------
    watch_cam, watch_gt = test_cams[0], to_float(test_images[0])
    frames, log, evals = [], [], []
    frame_steps = set(np.unique(np.geomspace(1, args.iters, 50).astype(int)).tolist())
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    window = []
    for step in range(1, args.iters + 1):
        # View-dependent colour is switched on one SH degree at a time.
        sh_degree = min(args.sh_degree, step // 1000)
        # Visit every training view once per pass, in a new random order each pass.
        k = (step - 1) % len(train_cams)
        if k == 0:
            order = torch.randperm(len(train_cams))
        cam, gt = train_cams[order[k]], to_float(train_images[order[k]])

        out = render(model, cam, background, args.backend, sh_degree)
        mean2d = out["projected"]["mean2d"]
        mean2d.retain_grad()   # densification needs the gradient of each 2D centre
        loss = gs_loss(out["image"], gt)
        loss.backward()
        densify.accumulate(mean2d, out["projected"]["visible"], cam.width, cam.height)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        means_group["lr"] = LEARNING_RATES["means"] * extent * 0.01 ** (step / args.iters)
        change = densify.step(step, model, optimizer)

        window.append((loss.item(), psnr(out["image"].detach(), gt)))
        if change:
            print(f"    step {step}: {change}")
            # Densifying resizes every tensor a little, leaving PyTorch's cache
            # full of old blocks too small to reuse. Hand them back, or on an
            # 8 GB card Windows starts paging GPU memory and steps get 5x slower.
            torch.cuda.empty_cache()
        if step % 100 == 0:
            elapsed = time.perf_counter() - start
            l, p = np.mean(window, axis=0)
            gb = torch.cuda.memory_allocated() / 2**30
            log.append({"step": step, "loss": float(l), "train_psnr": float(p), "gaussians": len(model),
                        "gpu_gb": gb})
            print(f"step {step:5d}  loss {l:.4f}  train PSNR {p:5.2f}  {len(model):7d} Gaussians  "
                  f"{elapsed / step * 1000:5.0f} ms/step  {gb:.1f} GB")
            window = []
        if step in frame_steps:
            with torch.no_grad():
                img = render(model, watch_cam, background, args.backend, sh_degree)["image"]
                frames.append(to_image(img, GIF_SIZE))
        if step % args.eval_every == 0 or step == args.iters:
            p, s = evaluate(model, test_cams, test_images, background, sh_degree, args.backend)
            evals.append({"step": step, "test_psnr": p, "test_ssim": s})
            print(f"  == test PSNR {p:.2f} dB, SSIM {s:.3f}")
    train_seconds = time.perf_counter() - start

    # ---- Outputs -------------------------------------------------------------
    final = evals[-1]
    gt_frame = to_image(watch_gt, GIF_SIZE)
    frames = [Image.fromarray(np.concatenate([np.asarray(gt_frame), np.asarray(f)], 1)) for f in frames]
    frames[0].save(args.out / "progress.gif", save_all=True, append_images=frames[1:],
                   duration=[100] * (len(frames) - 1) + [2000], loop=0)

    fig, axes = plt.subplots(3, 4, figsize=(10, 3 * (2.3 * H / W + 0.3)), dpi=100)
    with torch.no_grad():
        for col, k in enumerate(np.linspace(0, len(test_cams) - 1, 4).astype(int)):
            img = render(model, test_cams[k], background, args.backend)["image"]
            gt = to_float(test_images[k])
            err = (img - gt).abs().mean(-1)
            for row, (pic, title) in enumerate([(gt, "ground truth"),
                                                (img, f"render, {psnr(img, gt):.1f} dB"),
                                                (err, "error ×5")]):
                ax = axes[row, col]
                if pic.dim() == 2:
                    ax.imshow((pic * 5).clamp(0, 1).cpu().numpy(), cmap="magma", vmin=0, vmax=1)
                else:
                    ax.imshow(pic.clamp(0, 1).cpu().numpy())
                ax.set_title(title, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle(f"Held-out test views (never trained on): PSNR {final['test_psnr']:.2f} dB, "
                 f"SSIM {final['test_ssim']:.3f}")
    fig.tight_layout()
    fig.savefig(args.out / "test_views.png")
    plt.close(fig)

    with torch.no_grad():
        if synthetic:
            fov = math.degrees(2 * math.atan(0.5 * W / train_cams[0].fx))
            turn = [to_image(render(model, cam.to(device), background, args.backend)["image"], GIF_SIZE)
                    for cam in orbit(60, radius=4.03, elevation_deg=30, width=W, height=H, fov_deg=fov)]
            turn[0].save(args.out / "turntable.gif", save_all=True, append_images=turn[1:],
                         duration=60, loop=0)
        else:
            # Every few training cameras as keyframes, with new views in between.
            keys = train_cams[::max(1, len(train_cams) // 40)]
            w2, h2 = W - W % 2, H - H % 2  # video encoders want even sizes
            video = cv2.VideoWriter(str(args.out / "flythrough.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                    30, (w2, h2))
            for cam in interpolate_path(keys, n_between=7):
                img = render(model, cam, background, args.backend)["image"]
                rgb = (img[:h2, :w2].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            video.release()

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), dpi=100)
    steps = [r["step"] for r in log]
    axes[0].plot(steps, [r["loss"] for r in log])
    axes[0].set_title("training loss")
    axes[1].plot(steps, [r["train_psnr"] for r in log], label="training views")
    axes[1].plot([e["step"] for e in evals], [e["test_psnr"] for e in evals], "o-", label="test views")
    axes[1].set_title("PSNR (dB)")
    axes[1].legend()
    axes[2].plot(steps, [r["gaussians"] for r in log])
    axes[2].set_title("number of Gaussians")
    for ax in axes:
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.axvspan(500, half, color="tab:orange", alpha=0.08)
    fig.tight_layout()
    fig.savefig(args.out / "curves.png")
    plt.close(fig)

    save_ply(model, args.out / f"{scene_path.name}.ply")
    torch.save({"state_dict": model.state_dict(), "sh_degree": model.sh_degree}, args.out / "model.pt")
    metrics = {**final, "gaussians": len(model), "train_minutes": train_seconds / 60,
               "ms_per_step": 1000 * train_seconds / args.iters,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
               "resolution": [W, H], "iters": args.iters, "backend": args.backend,
               "scene": scene_path.name, "evals": evals, "log": log}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nDone in {train_seconds / 60:.1f} min. Test PSNR {final['test_psnr']:.2f} dB, "
          f"SSIM {final['test_ssim']:.3f}, {len(model)} Gaussians, "
          f"peak GPU memory {metrics['peak_gpu_gb']:.2f} GB")
    print(f"Outputs in {args.out}")


if __name__ == "__main__":
    main()
