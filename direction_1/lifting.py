"""Lifting 2D masks onto a frozen splat, with a trust score per Gaussian.

The splat is never changed. We only decide which of its Gaussians belong to
the queried object ("excavator"), from one 2D mask per training photo.

  votes   For every training photo: how much each Gaussian contributes to
          the pixels inside the mask (yes) and outside it (no). Its
          contribution to a pixel is its blending weight alpha * T, the same
          weight it gets when colours are blended.
  f       (yes - no) / (yes + no), in -1..1: the Gaussian's own vote.
          Plain voting keeps f > 0 ("more yes than no", as in B3-Seg).
  R       NormLift-style trust: |f| * N_eff / (N_eff + 1). N_eff (Kish's
          effective sample size) is how many views really contribute; 20
          near-identical frames still count as about 20.
  G       Viewing-direction spread. Each view pins a Gaussian down across
          its line of sight but not along it:
              H = sum over views of  w / r^2 * (I - d d^T)
          (w its weight in that view, r its distance to the camera, d the
          unit direction to the camera). G = lambda_min(H) / lambda_max(H):
          0 if every camera saw it from the same direction, up to 1.
  decide  final = T * own vote + (1 - T) * neighbours' vote, keep if > 0.
          The neighbours' vote is their own votes averaged with their trust
          as weights, so a Gaussian with little trust takes the label of the
          trusted Gaussians around it.
"""
import gsplat
import torch

from minigs.gaussians import Gaussians3D


def load_splat(path, device="cuda"):
    """A trained model.pt (from scripts/03_train.py) as a dict of plain tensors."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    n = ckpt["state_dict"]["means"].shape[0]
    model = Gaussians3D(torch.zeros(n, 3), torch.ones(n, 3), torch.full((n, 3), 0.5), torch.full((n,), 0.5),
                        sh_degree=ckpt["sh_degree"])
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    return {"means": model.means.detach(), "quats": model.quats.detach(), "scales": model.scales.detach(),
            "opacities": model.opacities.detach(), "sh": model.sh.detach(), "sh_degree": model.sh_degree}


def render_features(splat, cam, feats, opacities=None, render_mode="RGB"):
    """Blend any per-Gaussian values (N, D) into an image exactly as colour is blended.

    Returns (H, W, D) and alpha (H, W). render_mode="RGB+ED" adds expected depth as
    a last channel.
    """
    out, alpha, _ = gsplat.rasterization(
        splat["means"], splat["quats"], splat["scales"],
        splat["opacities"] if opacities is None else opacities, feats,
        cam.viewmat[None], cam.K[None], cam.width, cam.height, packed=False, render_mode=render_mode)
    return out[0], alpha[0, ..., 0]


def render_rgb(splat, cam, background):
    """Colour image: from SH for a trained splat, from plain rgb for the ground truth."""
    if "sh" in splat:
        colors, degree = splat["sh"], splat["sh_degree"]
    else:
        colors, degree = splat["rgb"], None
    img, alpha, _ = gsplat.rasterization(
        splat["means"], splat["quats"], splat["scales"], splat["opacities"], colors,
        cam.viewmat[None], cam.K[None], cam.width, cam.height, sh_degree=degree, packed=False)
    return img[0] + (1 - alpha[0]) * background


def accumulate_votes(splat, cameras, masks):
    """Votes and viewing geometry for every Gaussian, from all training views.

    masks: one (H, W, Q) float tensor per camera, a channel per query.
    Returns yes (N, Q): weight inside each mask; total (N,): weight anywhere;
    total_sq (N,): sum over views of (weight in that view)^2, for N_eff;
    H (N, 3, 3): the viewing-direction matrix.
    """
    means = splat["means"]
    n, q = means.shape[0], masks[0].shape[-1]
    yes = torch.zeros(n, q, device=means.device)
    total = torch.zeros(n, device=means.device)
    total_sq = torch.zeros(n, device=means.device)
    H = torch.zeros(n, 3, 3, device=means.device)
    eye = torch.eye(3, device=means.device)
    for cam, mask in zip(cameras, masks):
        # The gradient of sum(image * m) with respect to a Gaussian's value is
        # its weight alpha*T summed over the pixels where m = 1. So one
        # backward pass gives every Gaussian's votes in this view.
        feats = torch.zeros(n, q + 1, device=means.device, requires_grad=True)
        img, _ = render_features(splat, cam, feats)
        (img * torch.cat([mask, torch.ones_like(mask[..., :1])], -1)).sum().backward()
        w = feats.grad
        yes += w[:, :q]
        wv = w[:, q]
        total += wv
        total_sq += wv ** 2
        s = wv > 0
        d = cam.position - means[s]
        r2 = (d * d).sum(-1)
        d = d / r2.sqrt()[:, None]
        H[s] += (wv[s] / r2)[:, None, None] * (eye - d[:, :, None] * d[:, None, :])
    return {"yes": yes, "total": total, "total_sq": total_sq, "H": H}


def trust_scores(votes, eps=1e-12):
    """Own vote f (N, Q), N_eff (N,), R (N, Q) and G (N,). All 0 for unseen Gaussians."""
    total = votes["total"]
    f = (2 * votes["yes"] - total[:, None]) / total.clamp_min(eps)[:, None]   # (yes - no) / (yes + no)
    n_eff = total ** 2 / votes["total_sq"].clamp_min(eps)                    # Kish's effective views
    R = f.abs() * (n_eff / (n_eff + 1))[:, None]
    lam = torch.cat([torch.linalg.eigvalsh(h) for h in votes["H"].split(65536)])  # ascending
    G = (lam[:, 0] / lam[:, 2].clamp_min(eps)).clamp(0, 1)
    return {"f": f, "n_eff": n_eff, "R": R, "G": G}


def knn(points, queries, database, k, budget=2 ** 26):
    """Indices (into points) of the k nearest database points to each query, itself excluded."""
    db = points[database]
    chunk = max(1, budget // len(database))
    out = []
    for i in range(0, len(queries), chunk):
        idx = torch.cdist(points[queries[i:i + chunk]], db).topk(k + 1, largest=False).indices
        out.append(database[idx[:, 1:]])  # the nearest is the query itself
    return torch.cat(out)


def decide(f, trust, candidates, neighbours):
    """final = T * own vote + (1 - T) * trust-weighted neighbours' vote; keep if > 0.

    Only candidates (Gaussians that got some yes-vote) can be kept.
    neighbours: (len(candidates), k) indices.
    """
    tn = trust[neighbours]
    nb = (tn * f[neighbours]).sum(1) / tn.sum(1).clamp_min(1e-12)
    t = trust[candidates]
    keep = torch.zeros_like(f, dtype=torch.bool)
    keep[candidates] = t * f[candidates] + (1 - t) * nb > 0
    return keep
