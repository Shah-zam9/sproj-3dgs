"""Tile-based rasterization in plain PyTorch (Phase 2).

Phase 1 evaluated every Gaussian at every pixel. Here, as in 3DGS:

  1. cut the image into 16x16-pixel tiles
  2. list every (Gaussian, tile) pair whose bounding box overlaps
  3. sort the pairs by tile, and within a tile by depth (front first)
  4. each tile blends only its own Gaussians, using the Phase 1 functions

The CUDA version runs one thread per pixel, walking its tile's list. We
instead pad every tile's list to the same length and run whole groups of
tiles as one big tensor. Same maths, same result, just slower.
"""
import math
import warnings

import torch
from torch.utils.checkpoint import checkpoint

from .splat2d import composite, gaussian_alpha

# torch 2.4's checkpoint() trips over its own deprecated API; harmless noise.
warnings.filterwarnings("ignore", message=".*torch.cpu.amp.autocast.*", category=FutureWarning)

TILE = 16
MAX_ALPHA = 0.999           # gsplat's cap (the original 3DGS used 0.99)
MIN_TRANSMITTANCE = 1e-4    # a pixel stops once this little light gets through
GROUP_BUDGET = 2**23        # max (tiles x pixels x Gaussians) handled in one go


def tile_pairs(mean2d, radius, depth, visible, tiles_x, tiles_y):
    """Steps 2 and 3: every (Gaussian, tile) overlap, sorted by tile then depth.

    Returns gaussian_ids and tile_ids, both (num_pairs,).
    """
    with torch.no_grad():
        n = mean2d.shape[0]
        device = mean2d.device
        limit = torch.tensor([tiles_x, tiles_y], device=device)
        lo = torch.floor((mean2d - radius) / TILE).clamp(min=0).minimum(limit).long()
        hi = torch.ceil((mean2d + radius) / TILE).clamp(min=0).minimum(limit).long()
        span = (hi - lo).clamp(min=0)                  # tiles covered along x and y
        count = span[:, 0] * span[:, 1] * visible      # tiles per Gaussian

        # One row per pair: repeat each Gaussian id once per tile it covers,
        # then work out which tile of its box each copy is.
        gaussian_ids = torch.repeat_interleave(torch.arange(n, device=device), count)
        first = torch.cumsum(count, 0) - count
        k = torch.arange(gaussian_ids.shape[0], device=device) - first[gaussian_ids]
        box_w = span[gaussian_ids, 0]
        tx = lo[gaussian_ids, 0] + k % box_w
        ty = lo[gaussian_ids, 1] + k // box_w
        tile_ids = ty * tiles_x + tx

        # Sort by (tile, depth). 3DGS packs both into one 64-bit key and does a
        # single GPU radix sort; we do the same with the depth's rank.
        depth_rank = torch.empty(n, dtype=torch.long, device=device)
        depth_rank[torch.argsort(depth)] = torch.arange(n, device=device)
        order = torch.argsort(tile_ids * n + depth_rank[gaussian_ids])
        return gaussian_ids[order], tile_ids[order]


def tile_table(gaussian_ids, tile_ids, num_tiles):
    """Step 4 prep: a (num_tiles, max_len) table of each tile's Gaussians, -1 padded."""
    with torch.no_grad():
        per_tile = torch.bincount(tile_ids, minlength=num_tiles)
        start = torch.cumsum(per_tile, 0) - per_tile
        slot = torch.arange(tile_ids.shape[0], device=tile_ids.device) - start[tile_ids]
        table = torch.full((num_tiles, max(int(per_tile.max()), 1)), -1,
                           dtype=torch.long, device=tile_ids.device)
        table[tile_ids, slot] = gaussian_ids
        return table, per_tile


def _blend_tiles(pixels, table, mean2d, conic, color, opacity, background):
    """Step 4 for a group of tiles: Phase 1's alpha + compositing, batched."""
    valid = table >= 0
    idx = table.clamp(min=0)
    alpha = gaussian_alpha(pixels, mean2d[idx], conic[idx], opacity[idx] * valid, MAX_ALPHA)
    return composite(alpha, color[idx], background, MIN_TRANSMITTANCE)


def rasterize(mean2d, conic, color, opacity, depth, radius, visible, width, height,
              background, use_checkpoint=None):
    """Blend projected Gaussians into an image.

    color can have any number of channels C (RGB, or depth for a depth map).
    Returns dict: image (H,W,C), alpha (H,W), per_tile (tiles_y, tiles_x)
    Gaussian counts, num_pairs.

    use_checkpoint (default: on when gradients are needed) recomputes each
    group's intermediate tensors during backward instead of storing them.
    That trades ~30% more time for a lot less GPU memory.
    """
    device = mean2d.device
    tiles_x, tiles_y = math.ceil(width / TILE), math.ceil(height / TILE)
    num_tiles = tiles_x * tiles_y
    if use_checkpoint is None:
        use_checkpoint = torch.is_grad_enabled()

    gaussian_ids, tile_ids = tile_pairs(mean2d, radius, depth, visible, tiles_x, tiles_y)
    table, per_tile = tile_table(gaussian_ids, tile_ids, num_tiles)

    # Pixel centres of every tile: (num_tiles, 256, 2)
    v, u = torch.meshgrid(torch.arange(TILE, device=device), torch.arange(TILE, device=device),
                          indexing="ij")
    offsets = torch.stack([u, v], -1).reshape(-1, 2) + 0.5
    ty, tx = torch.meshgrid(torch.arange(tiles_y, device=device),
                            torch.arange(tiles_x, device=device), indexing="ij")
    origins = torch.stack([tx, ty], -1).reshape(-1, 2) * TILE
    pixels = origins[:, None, :] + offsets[None]

    # Group tiles with similar list lengths so little padding is wasted.
    tile_order = torch.argsort(per_tile, descending=True)
    lengths = per_tile[tile_order].tolist()
    colors, transmittances = [], []
    i = 0
    while i < num_tiles:
        k = max(lengths[i], 1)
        n = max(1, GROUP_BUDGET // (TILE * TILE * k))
        tiles = tile_order[i:i + n]
        args = (pixels[tiles], table[tiles, :k], mean2d, conic, color, opacity, background)
        if use_checkpoint:
            c, t = checkpoint(_blend_tiles, *args, use_reentrant=False)
        else:
            c, t = _blend_tiles(*args)
        colors.append(c)
        transmittances.append(t)
        i += n

    # Undo the grouping order, then stitch tiles into an image.
    inverse = torch.argsort(tile_order)
    tile_colors = torch.cat(colors)[inverse]
    tile_T = torch.cat(transmittances)[inverse]
    C = tile_colors.shape[-1]
    image = (tile_colors.reshape(tiles_y, tiles_x, TILE, TILE, C)
             .permute(0, 2, 1, 3, 4).reshape(tiles_y * TILE, tiles_x * TILE, C))[:height, :width]
    T = (tile_T.reshape(tiles_y, tiles_x, TILE, TILE)
         .permute(0, 2, 1, 3).reshape(tiles_y * TILE, tiles_x * TILE))[:height, :width]
    return {"image": image, "alpha": 1 - T, "per_tile": per_tile.reshape(tiles_y, tiles_x),
            "num_pairs": int(tile_ids.shape[0])}
