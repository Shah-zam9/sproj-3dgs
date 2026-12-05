"""Phase 0: check that the GPU, PyTorch and gsplat all work.

Run:  .venv\\Scripts\\python scripts\\00_check_env.py
"""
import sys
import time

results = []


def check(name, fn):
    try:
        info = fn()
        results.append((name, True, info))
    except Exception as e:  # report every failure, keep going
        results.append((name, False, f"{type(e).__name__}: {e}"))


def python_version():
    v = sys.version_info
    if (v.major, v.minor) != (3, 10):
        raise RuntimeError(f"Python {v.major}.{v.minor}; gsplat's Windows build needs 3.10")
    return sys.version.split()[0]


def torch_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} cannot see a CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    return (f"torch {torch.__version__}, CUDA {torch.version.cuda}, {props.name}, "
            f"{props.total_memory / 2**30:.1f} GB, compute {props.major}.{props.minor}")


def gpu_speed():
    import torch
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        x @ x
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    tflops = 20 * 2 * 4096**3 / dt / 1e12
    return f"{tflops:.1f} TFLOPS (fp32 matmul)"


def gsplat_render():
    """Render 100 random 3D Gaussians with gsplat and backprop through it."""
    import torch
    import gsplat

    n, w, h = 100, 64, 48
    means = (torch.randn(n, 3, device="cuda") * 0.5 + torch.tensor([0, 0, 3.0], device="cuda"))
    means.requires_grad_(True)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
    scales = torch.full((n, 3), 0.05, device="cuda")
    opacities = torch.full((n,), 0.8, device="cuda")
    colors = torch.rand(n, 3, device="cuda")
    viewmat = torch.eye(4, device="cuda")[None]  # camera at the origin looking down +z
    K = torch.tensor([[50.0, 0, w / 2], [0, 50.0, h / 2], [0, 0, 1]], device="cuda")[None]

    img, alpha, _ = gsplat.rasterization(means, quats, scales, opacities, colors,
                                         viewmat, K, w, h)
    img.sum().backward()
    if img.shape != (1, h, w, 3):
        raise RuntimeError(f"unexpected output shape {tuple(img.shape)}")
    if alpha.max() <= 0:
        raise RuntimeError("rendered image is empty")
    if means.grad is None or means.grad.abs().sum() == 0:
        raise RuntimeError("no gradient reached the Gaussian positions")
    return f"gsplat {gsplat.__version__}: rendered {w}x{h}, gradients OK"


check("Python 3.10", python_version)
check("PyTorch sees the GPU", torch_cuda)
check("GPU compute", gpu_speed)
check("gsplat CUDA renderer", gsplat_render)

print()
for name, ok, info in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name:24s} {info}")
print()
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
