"""Phase 2: check our PyTorch renderer against gsplat's CUDA renderer, step by step.

Run:  .venv\\Scripts\\python scripts\\02a_check_vs_gsplat.py

If our readable version matches gsplat (images and gradients), then reading
our code is a faithful way to understand what the fast CUDA code does.
"""
import sys
import time
from pathlib import Path

import gsplat
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigs.camera import look_at  # noqa: E402
from minigs.gaussians import Gaussians3D  # noqa: E402
from minigs.project import project  # noqa: E402
from minigs.render import render  # noqa: E402
from minigs.sh import eval_sh  # noqa: E402

device = "cuda"
results = []


def report(name, ok, info):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} {info}")


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def check_sh():
    print("Spherical harmonics")
    dirs = torch.nn.functional.normalize(torch.randn(10000, 3, device=device), dim=-1)
    coeffs = torch.randn(10000, 16, 3, device=device)
    for degree in range(4):
        diff = (eval_sh(degree, coeffs, dirs) - gsplat.spherical_harmonics(degree, dirs, coeffs)).abs().max()
        report(f"degree {degree}", diff < 1e-5, f"max diff {diff:.1e}")


def check_projection(model, cam, label):
    print(f"Projection, {label}")
    with torch.no_grad():
        ours = project(model.means, model.covariance(), model.opacities, cam)
        radii, means2d, depths, conics, _ = gsplat.fully_fused_projection(
            model.means, None, model.quats, model.scales, cam.viewmat[None], cam.K[None],
            cam.width, cam.height, opacities=model.opacities)
    theirs_visible = (radii[0] > 0).all(-1)
    same = (ours["visible"] == theirs_visible).float().mean().item()
    report("same Gaussians visible", same > 0.999,
           f"{int(ours['visible'].sum())} vs {int(theirs_visible.sum())} of {len(model)} ({100 * same:.2f}% agree)")
    both = ours["visible"] & theirs_visible
    e_mean = rel(ours["mean2d"][both], means2d[0][both])
    e_conic = rel(ours["conic"][both], conics[0][both])
    e_depth = rel(ours["depth"][both], depths[0][both])
    report("2D centres", e_mean < 1e-5, f"relative error {e_mean:.1e}")
    report("2D shapes (conics)", e_conic < 1e-4, f"relative error {e_conic:.1e}")
    report("depths", e_depth < 1e-5, f"relative error {e_depth:.1e}")
    same_r = (ours["radius"][both] == radii[0][both].float()).all(-1).float().mean().item()
    report("bounding boxes", same_r > 0.999, f"{100 * same_r:.2f}% identical")


def check_render(model, cam, background, label):
    print(f"Rendering + gradients, {label}")
    weights = torch.rand(cam.height, cam.width, 3, device=device)  # a fixed random "loss"
    outputs, grads = {}, {}
    for backend in ("torch", "gsplat"):
        model.zero_grad()
        out = render(model, cam, background, backend=backend)
        (out["image"] * weights).sum().backward()
        outputs[backend] = out["image"].detach()
        grads[backend] = {n: p.grad.clone() for n, p in model.named_parameters()}

    # Allow one 8-bit step (1/255): a Gaussian whose alpha sits right at the
    # 1/255 cut-off can round in or out, since gsplat uses a faster, slightly
    # less exact exp(). Anything bigger would mean a real difference.
    diff = (outputs["torch"] - outputs["gsplat"]).abs()
    psnr = -10 * torch.log10((diff**2).mean().clamp_min(1e-20))
    report("image", diff.max() <= 1 / 255 and psnr > 60,
           f"max diff {diff.max():.1e}, PSNR between them {psnr:.0f} dB")
    for name in grads["torch"]:
        g1, g2 = grads["torch"][name].flatten(), grads["gsplat"][name].flatten()
        cos = torch.nn.functional.cosine_similarity(g1, g2, dim=0).item()
        report(f"gradient of {name}", cos > 0.999, f"cosine {cos:.6f}, relative error {rel(g1, g2):.1e}")


def time_both(model, cam, background):
    print("Speed (forward + backward)")
    for backend in ("torch", "gsplat"):
        for i in range(4):  # first run warms up
            if i == 1:
                torch.cuda.synchronize()
                t = time.perf_counter()
            render(model, cam, background, backend=backend)["image"].sum().backward()
        torch.cuda.synchronize()
        print(f"  {backend:7s} {1000 * (time.perf_counter() - t) / 3:8.1f} ms")


def main():
    torch.manual_seed(0)
    model = Gaussians3D.random(4000, extent=1.0, scale=0.04, sh_degree=3).to(device)
    white = torch.ones(3, device=device)
    outside = look_at((3.0, 0.5, 1.0), (0, 0, 0), 250, 190, fov_deg=60).to(device)
    # Camera inside the cloud: Gaussians behind it, beside it and very close.
    inside = look_at((0.3, -0.2, 0.1), (1.0, 1.0, 0.0), 200, 200, fov_deg=90).to(device)

    check_sh()
    for cam, label in [(outside, "camera outside the cloud"), (inside, "camera inside the cloud")]:
        check_projection(model, cam, label)
        check_render(model, cam, white, label)
    time_both(model, outside, white)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
