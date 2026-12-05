"""The full renderer: 3D Gaussians + camera -> image (Phase 2).

    colour from SH (sh.py)  ->  project to 2D (project.py)  ->  tiles + blend (rasterize.py)

backend="torch" runs our readable version; backend="gsplat" runs the same
algorithm as gsplat's CUDA kernels, which is much faster (used from Phase 4).
"""
import torch

from .project import project
from .rasterize import rasterize
from .sh import sh_to_rgb


def render(gaussians, camera, background, backend="torch", sh_degree=None):
    """Render a Gaussians3D model.

    background: (3,) colour. Returns dict with image (H,W,3) and alpha (H,W);
    the torch backend also returns its intermediate results for inspection.
    """
    if sh_degree is None:
        sh_degree = gaussians.sh_degree
    if backend == "gsplat":
        return render_gsplat(gaussians, camera, background, sh_degree)

    means, opacities = gaussians.means, gaussians.opacities
    color = sh_to_rgb(sh_degree, gaussians.sh, means, camera.position)
    proj = project(means, gaussians.covariance(), opacities, camera)
    out = rasterize(proj["mean2d"], proj["conic"], color, opacities, proj["depth"],
                    proj["radius"], proj["visible"], camera.width, camera.height, background)
    out["projected"] = proj
    out["color"] = color
    return out


def render_gsplat(gaussians, camera, background, sh_degree):
    import gsplat

    # packed=False keeps one row per Gaussian (rather than per visible one), so
    # the 2D centres line up with our Gaussians for densification.
    image, alpha, meta = gsplat.rasterization(
        gaussians.means, gaussians.quats, gaussians.scales, gaussians.opacities, gaussians.sh,
        camera.viewmat[None], camera.K[None], camera.width, camera.height, sh_degree=sh_degree,
        packed=False)
    # Add the background ourselves (same maths: alpha = 1 - T); gsplat 1.5.3's
    # `backgrounds=` fails a shape check in its default packed mode.
    image, alpha = image[0], alpha[0, ..., 0]
    image = image + (1 - alpha[..., None]) * background
    # Same keys as the torch backend uses for densification. mean2d is gsplat's
    # own (1,N,2) tensor: retain_grad() must be called on the exact tensor the
    # renderer used, not a slice of it.
    projected = {"mean2d": meta["means2d"], "visible": (meta["radii"][0] > 0).all(-1)}
    return {"image": image, "alpha": alpha, "projected": projected, "meta": meta}


def render_depth(gaussians, camera):
    """Expected depth per pixel: the same blend, with depth as the 'colour'."""
    with torch.no_grad():
        means, opacities = gaussians.means, gaussians.opacities
        proj = project(means, gaussians.covariance(), opacities, camera)
        out = rasterize(proj["mean2d"], proj["conic"], proj["depth"][:, None], opacities,
                        proj["depth"], proj["radius"], proj["visible"], camera.width,
                        camera.height, torch.zeros(1, device=means.device))
        return out["image"][..., 0] / out["alpha"].clamp_min(1e-6)
