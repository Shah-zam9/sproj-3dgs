"""Spherical harmonics: colour that changes with viewing direction (Phase 2).

A real surface can look different from different sides (shine, reflections).
3DGS gives each Gaussian not one RGB colour but a small function on the
sphere of directions: a weighted sum of spherical-harmonic basis functions.

    degree 0:  1 coefficient per channel, a constant colour (no view effect)
    degree 1:  +3  -> 4 total, linear in the direction
    degree 2:  +5  -> 9 total
    degree 3:  +7  -> 16 total (what 3DGS uses: 48 numbers per Gaussian)

The basis and constants are the ones used by 3DGS and gsplat, so models are
interchangeable.
"""
import torch

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def num_coeffs(degree):
    return (degree + 1) ** 2


def rgb_to_sh(rgb):
    """The degree-0 coefficient that gives this colour from every direction."""
    return (rgb - 0.5) / C0


def eval_sh(degree, sh, dirs):
    """Colour seen along unit directions `dirs`.

    sh:   (N, K, 3) coefficients, K >= (degree+1)^2 (extra ones are ignored)
    dirs: (N, 3) unit vectors from the camera towards each Gaussian
    returns (N, 3); 3DGS then adds 0.5 and clamps at 0.
    """
    result = C0 * sh[:, 0]
    if degree < 1:
        return result
    x, y, z = (d[:, None] for d in dirs.unbind(-1))
    result = result - C1 * y * sh[:, 1] + C1 * z * sh[:, 2] - C1 * x * sh[:, 3]
    if degree < 2:
        return result
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    result = (result
              + C2[0] * xy * sh[:, 4]
              + C2[1] * yz * sh[:, 5]
              + C2[2] * (2 * zz - xx - yy) * sh[:, 6]
              + C2[3] * xz * sh[:, 7]
              + C2[4] * (xx - yy) * sh[:, 8])
    if degree < 3:
        return result
    return (result
            + C3[0] * y * (3 * xx - yy) * sh[:, 9]
            + C3[1] * xy * z * sh[:, 10]
            + C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
            + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
            + C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
            + C3[5] * z * (xx - yy) * sh[:, 14]
            + C3[6] * x * (xx - 3 * yy) * sh[:, 15])


def sh_to_rgb(degree, sh, means, camera_position):
    """Per-Gaussian colour as seen from a camera at `camera_position`  -> (N, 3)."""
    dirs = torch.nn.functional.normalize(means - camera_position, dim=-1)
    return torch.clamp_min(eval_sh(degree, sh, dirs) + 0.5, 0.0)
