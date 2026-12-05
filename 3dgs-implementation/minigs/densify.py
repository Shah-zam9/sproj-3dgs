"""Adaptive density control: growing and pruning Gaussians (Phase 3).

Training starts from a rough cloud. Gradient descent alone can move and
reshape Gaussians but never adds or removes one, so 3DGS periodically edits
the set:

* Where Gaussians keep being pulled around on screen (a large average
  gradient of their 2D position), the area is under-reconstructed:
    - small Gaussian -> **clone** it (a copy at the same place; the two
      then drift apart as training continues)
    - big Gaussian   -> **split** it into 2 smaller ones (scale / 1.6),
      placed at random points sampled from the original Gaussian
* Gaussians that became almost transparent are **pruned** (removed), as are
  ones that grew huge in world space.
* Every few thousand steps all opacities are **reset** to near 0. Gaussians
  that really matter quickly regain opacity; floaters that don't stay faint
  and get pruned.

Adding or removing Gaussians means resizing every parameter tensor *and*
Adam's running averages for it, which is most of the code below.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn

from .gaussians import inverse_sigmoid, quat_to_rotmat

PARAM_NAMES = ("means", "log_scales", "quats", "opacities_raw", "sh0", "shN")


@dataclass
class DensifyConfig:
    start: int = 500             # first step to densify at
    stop: int = 15000            # no more densifying from here on
    every: int = 100             # densify every this many steps
    reset_every: int = 3000      # opacity reset period
    grad_threshold: float = 0.0002  # mean 2D gradient (in NDC units) that triggers growth
    dense_fraction: float = 0.01    # clone if largest scale <= this * extent, else split
    min_opacity: float = 0.005      # prune below this
    max_scale: float = 0.1          # prune if largest scale > this * extent (after first reset)
    max_gaussians: int = 1_000_000  # stop growing beyond this many


class DensityControl:
    def __init__(self, config, scene_extent):
        self.cfg = config
        self.extent = scene_extent
        self.grad_sum = None
        self.count = None

    def accumulate(self, mean2d, visible, width, height):
        """Call after loss.backward(): record each Gaussian's 2D position gradient.

        mean2d must have had retain_grad() called before the backward pass.
        The gradient is in pixels; scaling by (W/2, H/2) converts it to
        normalised device coordinates (-1..1 across the image), the units the
        3DGS threshold of 0.0002 was chosen in.
        """
        g = mean2d.grad.detach().reshape(-1, 2)  # gsplat's is (1,N,2), ours (N,2)
        if self.grad_sum is None or self.grad_sum.shape[0] != g.shape[0]:
            self.grad_sum = torch.zeros(g.shape[0], device=g.device)
            self.count = torch.zeros_like(self.grad_sum)
        g = g * torch.tensor([width / 2, height / 2], device=g.device)
        self.grad_sum[visible] += g[visible].norm(dim=-1)
        self.count[visible] += 1

    @torch.no_grad()
    def step(self, step, model, optimizer):
        """Call after optimizer.step(). Returns a short description if anything changed."""
        cfg = self.cfg
        if not (cfg.start <= step < cfg.stop):
            return None
        msg = None
        if step % cfg.every == 0 and self.grad_sum is not None:
            msg = self._densify_and_prune(step, model, optimizer)
            self.grad_sum = None
        if step % cfg.reset_every == 0:
            reset_opacity(model, optimizer, 2 * cfg.min_opacity)
            msg = (msg + ", " if msg else "") + "opacities reset"
        return msg

    def _densify_and_prune(self, step, model, optimizer):
        cfg = self.cfg
        n_before = len(model)
        avg_grad = self.grad_sum / self.count.clamp_min(1)
        grow = avg_grad > cfg.grad_threshold
        if n_before >= cfg.max_gaussians:
            grow[:] = False
        big = model.scales.max(dim=-1).values > cfg.dense_fraction * self.extent
        to_clone = grow & ~big
        to_split = grow & big

        # Clone: copy the selected Gaussians as they are.
        append(model, optimizer, {k: getattr(model, k)[to_clone] for k in PARAM_NAMES})

        # Split: 2 new, smaller Gaussians per selected one, positioned by
        # sampling from the original's own distribution. (The originals are
        # removed below; the clones just appended are never split.)
        to_split = torch.cat([to_split, torch.zeros(int(to_clone.sum()), dtype=torch.bool,
                                                    device=to_split.device)])
        scales = model.scales[to_split]
        samples = torch.randn(2, *scales.shape, device=scales.device) * scales
        rot = quat_to_rotmat(model.quats[to_split])
        new = {k: getattr(model, k)[to_split].repeat(2, *[1] * (getattr(model, k).dim() - 1))
               for k in PARAM_NAMES}
        new["means"] = (torch.einsum("nij,snj->sni", rot, samples) + model.means[to_split]).reshape(-1, 3)
        new["log_scales"] = new["log_scales"] - math.log(1.6)
        append(model, optimizer, new)

        # Prune: the split originals, near-transparent ones and (after the
        # first opacity reset) ones that are huge in world space.
        remove = torch.cat([to_split, torch.zeros(len(model) - to_split.shape[0], dtype=torch.bool,
                                                  device=to_split.device)])
        remove |= model.opacities < cfg.min_opacity
        if step > cfg.reset_every:
            remove |= model.scales.max(dim=-1).values > cfg.max_scale * self.extent
        keep(model, optimizer, ~remove)
        return (f"cloned {int(to_clone.sum())}, split {int(to_split.sum())}, "
                f"pruned {int(remove.sum()) - int(to_split.sum())}: {n_before} -> {len(model)}")


def _replace(model, optimizer, edit_param, edit_state):
    """Swap every parameter for an edited copy, editing Adam's state to match.

    edit_param(name, tensor) and edit_state(name, tensor) return the new tensors.
    """
    for group in optimizer.param_groups:
        name = group["name"]
        old = group["params"][0]
        new = nn.Parameter(edit_param(name, old.detach()))
        state = optimizer.state.pop(old, None)
        if state:
            state["exp_avg"] = edit_state(name, state["exp_avg"])
            state["exp_avg_sq"] = edit_state(name, state["exp_avg_sq"])
            optimizer.state[new] = state
        group["params"][0] = new
        setattr(model, name, new)


def append(model, optimizer, values):
    """Add Gaussians (values: name -> new rows). New ones start with zero Adam momentum."""
    _replace(model, optimizer,
             lambda name, p: torch.cat([p, values[name]]),
             lambda name, s: torch.cat([s, torch.zeros_like(values[name])]))


def keep(model, optimizer, mask):
    """Remove Gaussians where mask is False."""
    _replace(model, optimizer, lambda name, p: p[mask], lambda name, s: s[mask])


def reset_opacity(model, optimizer, value):
    """Clamp every opacity to at most `value` and forget Adam's history for it."""
    group = next(g for g in optimizer.param_groups if g["name"] == "opacities_raw")
    p = group["params"][0]
    p.data.clamp_(max=inverse_sigmoid(torch.tensor(value)).item())
    state = optimizer.state.get(p)
    if state:
        state["exp_avg"].zero_()
        state["exp_avg_sq"].zero_()
