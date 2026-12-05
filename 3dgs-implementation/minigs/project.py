"""3D -> 2D: where each Gaussian lands on screen and its 2D shape there (Phase 2).

After this step every Gaussian is a 2D Gaussian with a depth, and the rest
(rasterize.py) is the Phase 1 blending, done tile by tile.
"""
import torch

from .splat2d import LOW_PASS, MIN_ALPHA, conic

NEAR_PLANE = 0.01   # ignore Gaussians closer than this to the camera (or behind it)
MAX_EXTEND = 3.33   # never look further than 3.33 std-devs from a centre (as gsplat)
FOV_MARGIN = 0.3    # how far outside the view x/z, y/z may go before clamping (as 3DGS)


def project(means, covs, opacities, camera, near_plane=NEAR_PLANE, eps2d=LOW_PASS):
    """Project 3D Gaussians into `camera`.

    means (N,3), covs (N,3,3), opacities (N,) -> dict of
        mean2d  (N,2)    centre in pixels
        cov2d   (N,2,2)  screen-space covariance (low-pass included)
        conic   (N,3)    its inverse, packed (A, B, C)
        depth   (N,)     distance along the camera's viewing axis
        radius  (N,2)    half-size in pixels of the box outside which alpha < 1/255
        visible (N,)     False for Gaussians that are behind, too faint or off-screen
    """
    fx, fy, cx, cy = camera.fx, camera.fy, camera.cx, camera.cy
    W, H = camera.width, camera.height
    R, t = camera.viewmat[:3, :3], camera.viewmat[:3, 3]

    # 1. World -> camera space.
    p = means @ R.T + t
    depth = p[:, 2]
    in_front = depth > near_plane
    # Culled points still go through the maths below; give them a safe z so
    # nothing divides by ~0 (an inf there would turn gradients into NaN).
    z = torch.where(in_front, depth, torch.ones_like(depth))
    x, y = p[:, 0], p[:, 1]

    # 2. The centre: ordinary pinhole projection.
    mean2d = torch.stack([fx * x / z + cx, fy * y / z + cy], -1)

    # 3. The shape (EWA splatting). Perspective projection is not linear, so
    #    it does not map a Gaussian to an exact Gaussian. Near the centre it is
    #    well approximated by its Jacobian J (a 2x3 matrix), and a linear map
    #    of a Gaussian is a Gaussian:
    #        Σ_cam = R Σ Rᵀ          rotate into the camera's axes
    #        Σ_2D  = J Σ_cam Jᵀ      flatten onto the screen
    #    J gets extreme for points far outside the view, so 3DGS clamps x/z
    #    and y/z to a bit beyond the image edges when building it.
    lim_x_pos = (W - cx) / fx + FOV_MARGIN * 0.5 * W / fx
    lim_x_neg = cx / fx + FOV_MARGIN * 0.5 * W / fx
    lim_y_pos = (H - cy) / fy + FOV_MARGIN * 0.5 * H / fy
    lim_y_neg = cy / fy + FOV_MARGIN * 0.5 * H / fy
    tx = z * (x / z).clamp(-lim_x_neg, lim_x_pos)
    ty = z * (y / z).clamp(-lim_y_neg, lim_y_pos)
    zero = torch.zeros_like(z)
    J = torch.stack([torch.stack([fx / z, zero, -fx * tx / z**2], -1),
                     torch.stack([zero, fy / z, -fy * ty / z**2], -1)], -2)   # (N,2,3)
    cov_cam = R @ covs @ R.T
    cov2d = J @ cov_cam @ J.transpose(-1, -2)
    cov2d = cov2d + eps2d * torch.eye(2, device=means.device)  # low-pass, as in Phase 1

    # 4. Screen-space bounding box (no gradient needed). Along x the Gaussian
    #    falls off with std-dev sqrt(Σ_xx), and opacity·exp(-d²/2) < 1/255 once
    #    d > sqrt(2 ln(255·opacity)). Beyond that box the pixel would skip it
    #    anyway, so the box loses nothing. (The original 3DGS used a looser
    #    square box of 3·sqrt(largest eigenvalue).)
    with torch.no_grad():
        det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] ** 2
        extend = torch.sqrt(2 * torch.log((opacities / MIN_ALPHA).clamp_min(1.0)))
        extend = extend.clamp(max=MAX_EXTEND)
        diag = torch.stack([cov2d[:, 0, 0], cov2d[:, 1, 1]], -1).clamp_min(0)
        radius = torch.ceil(extend[:, None] * diag.sqrt())
        on_screen = ((mean2d + radius > 0) & (mean2d - radius < torch.tensor([W, H], device=means.device))).all(-1)
        visible = in_front & (opacities >= MIN_ALPHA) & (det > 0) & on_screen & (radius > 0).all(-1)

    return {"mean2d": mean2d, "cov2d": cov2d, "conic": conic(cov2d), "depth": depth,
            "radius": radius, "visible": visible}
