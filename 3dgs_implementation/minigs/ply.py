"""Save Gaussians in the standard 3DGS .ply format (Phase 3).

The same layout the original 3DGS code writes, so the file opens in common
viewers (e.g. SuperSplat in a browser). Per Gaussian, all float32:
    x y z  nx ny nz (unused, 0)  f_dc_0..2  f_rest_0..44  opacity
    scale_0..2  rot_0..3
Values are stored raw (before activation): opacity as a logit, scales as
logs, which is what viewers expect.
"""
import numpy as np
import torch


@torch.no_grad()
def save_ply(model, path):
    n = len(model)
    sh_rest = model.shN.transpose(1, 2).reshape(n, -1)  # all R coeffs, then G, then B
    columns = {
        "x": model.means[:, 0], "y": model.means[:, 1], "z": model.means[:, 2],
        "nx": torch.zeros(n), "ny": torch.zeros(n), "nz": torch.zeros(n),
        **{f"f_dc_{i}": model.sh0[:, 0, i] for i in range(3)},
        **{f"f_rest_{i}": sh_rest[:, i] for i in range(sh_rest.shape[1])},
        "opacity": model.opacities_raw,
        **{f"scale_{i}": model.log_scales[:, i] for i in range(3)},
        **{f"rot_{i}": torch.nn.functional.normalize(model.quats, dim=-1)[:, i] for i in range(4)},
    }
    data = np.empty(n, dtype=[(k, "<f4") for k in columns])
    for k, v in columns.items():
        data[k] = v.detach().float().cpu().numpy()
    header = "\n".join(["ply", "format binary_little_endian 1.0", f"element vertex {n}",
                        *[f"property float {k}" for k in columns], "end_header"]) + "\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
