"""A made-up construction site built from labelled Gaussians: the ground truth.

Every Gaussian knows which object it belongs to, so we can render perfect
photos and perfect masks (SAM 3 with no mistakes), and later check in 3D which
Gaussians of a trained splat really sit on an object.

Metres, z up. The site is 28 x 40 m with a 3 m wall round it:

    excavator   at (1.5, 18), its arm reaching towards the walker     query 1
    pipe pile   at (5.5, 7), 10 stacked pipes (rebar-like)             query 2
    container, sand mound, two barriers, textured ground, walls        distractors

The counting site (counting.py) swaps the pipe pile for 7 smaller piles (COUNT_PILES).

Camera paths:
    walk     forward walk from y = -2 to y = 10, looking ahead (+y), like a
             site walkthrough; the excavator is straight ahead the whole time
    orbit    two rings round the excavator (the well-covered case)
    eval     test views per query: on the walking path, and on an arc round
             the object (off the path, where depth mistakes show)
"""
import math

import torch
import torch.nn.functional as F

from minigs.camera import look_at

OBJECTS = {"ground": 0, "excavator": 1, "container": 2, "pipe_pile": 3, "mound": 4, "barrier": 5}
QUERIES = ("excavator", "pipe_pile")
WIDTH, HEIGHT, FOV = 400, 300, 70.0   # photo size and horizontal field of view (degrees)
EXCAVATOR = (1.5, 18.0)
PIPES = (5.5, 7.0)
# The counting site: 7 smaller piles instead of the one at PIPES. Two near the
# path, a pair only 0.4 m apart, and three far ahead, seen from narrow angles.
COUNT_PILES = ((4.0, 3.5), (-4.0, 6.0), (4.5, 11.0), (5.8, 11.0), (-3.0, 15.0), (5.0, 20.0), (-1.5, 23.5))
SKY_HORIZON = torch.tensor([0.86, 0.89, 0.93])
SKY_ZENITH = torch.tensor([0.42, 0.60, 0.88])

# Test views off the path: an arc round the object on the side the walker saw it from.
# query: (object centre, direction from it towards the walker, arc radius, look-at height)
EVAL_ARCS = {
    "excavator": (EXCAVATOR, (0.0, -1.0), 8.0, 1.2),
    "pipe_pile": (PIPES, (-1.0, 0.0), 5.0, 0.5),
}


# ---- Building the site ---------------------------------------------------------

def _texture(points, seed, low=0.3, high=12.0, waves=12):
    """A smooth random pattern over space, mean 0 and std 1: a sum of random waves."""
    g = torch.Generator().manual_seed(seed)
    dirs = F.normalize(torch.randn(waves, 3, generator=g), dim=1)
    freqs = torch.logspace(math.log10(low), math.log10(high), waves)
    phases = torch.rand(waves, generator=g) * 2 * math.pi
    amps = freqs ** -0.5
    n = (torch.sin(2 * math.pi * freqs * (points @ dirs.T) + phases) * amps).sum(1)
    return n / (amps.pow(2).sum() / 2).sqrt()


def _rect(origin, u, v, spacing, g):
    """Jittered grid of points on the parallelogram origin + a u + b v (a, b in 0..1)."""
    o, u, v = (torch.as_tensor(x, dtype=torch.float32) for x in (origin, u, v))
    nu = max(1, round(u.norm().item() / spacing))
    nv = max(1, round(v.norm().item() / spacing))
    a, b = torch.meshgrid((torch.arange(nu) + 0.5) / nu, (torch.arange(nv) + 0.5) / nv, indexing="ij")
    a = a.reshape(-1) + (torch.rand(nu * nv, generator=g) - 0.5) * 0.6 / nu
    b = b.reshape(-1) + (torch.rand(nu * nv, generator=g) - 0.5) * 0.6 / nv
    normal = F.normalize(torch.linalg.cross(u, v), dim=0)
    return o + a[:, None] * u + b[:, None] * v, normal.expand(nu * nv, 3)


def _box(centre, half, spacing, g, axes=None, bottom=False):
    """The faces of a box: centre, half sizes along its 3 axes (rows of `axes`)."""
    c = torch.as_tensor(centre, dtype=torch.float32)
    e = torch.eye(3) if axes is None else axes
    pts, nrm = [], []
    for i in range(3):
        j, k = [a for a in range(3) if a != i]
        for s in (-1, 1):
            if i == 2 and s == -1 and not bottom:
                continue  # resting on the ground
            origin = c + s * half[i] * e[i] - half[j] * e[j] - half[k] * e[k]
            p, n = _rect(origin, 2 * half[j] * e[j], 2 * half[k] * e[k], spacing, g)
            pts.append(p)
            nrm.append(n)
    return torch.cat(pts), torch.cat(nrm)


def _beam(a, b, width, thick, spacing, g):
    """A box from point a to point b (b - a must have no x part), `width` wide along x."""
    a, b = torch.tensor(a), torch.tensor(b)
    e3 = F.normalize(b - a, dim=0)
    e1 = torch.tensor([1.0, 0.0, 0.0])
    axes = torch.stack([e1, torch.linalg.cross(e3, e1), e3])
    return _box((a + b) / 2, (width / 2, thick / 2, (b - a).norm().item() / 2), spacing, g, axes, bottom=True)


def _pipe(x, z, y0, y1, radius, spacing, g):
    """A pipe lying along y. Returns (side points, normals), (end points, normals)."""
    n_round = max(6, round(2 * math.pi * radius / spacing))
    n_long = max(1, round((y1 - y0) / spacing))
    th, t = torch.meshgrid((torch.arange(n_round) + 0.5) / n_round * 2 * math.pi,
                           (torch.arange(n_long) + 0.5) / n_long, indexing="ij")
    th = th.reshape(-1) + (torch.rand(th.numel(), generator=g) - 0.5) * 0.6 * 2 * math.pi / n_round
    t = t.reshape(-1)
    normals = torch.stack([th.cos(), torch.zeros_like(th), th.sin()], 1)
    side = torch.stack([x + radius * th.cos(), y0 + t * (y1 - y0), z + radius * th.sin()], 1)
    n_cap = max(3, round(math.pi * radius ** 2 / spacing ** 2))
    caps = []
    for y in (y0, y1):
        r = radius * torch.rand(n_cap, generator=g).sqrt()
        a = torch.rand(n_cap, generator=g) * 2 * math.pi
        caps.append(torch.stack([x + r * a.cos(), torch.full_like(r, y), z + r * a.sin()], 1))
    caps = torch.cat(caps)
    return (side, normals), (caps, torch.tensor([0.0, 1.0, 0.0]).expand_as(caps))


def _mound(cx, cy, height, width, spacing, g):
    """A smooth heap: z = height * exp(-(d / width)^2)."""
    p, _ = _rect((cx - 2 * width, cy - 2 * width, 0), (4 * width, 0, 0), (0, 4 * width, 0), spacing, g)
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    keep = dx ** 2 + dy ** 2 < (2 * width) ** 2
    dx, dy = dx[keep], dy[keep]
    z = height * torch.exp(-(dx ** 2 + dy ** 2) / width ** 2)
    normals = F.normalize(torch.stack([2 * dx / width ** 2 * z, 2 * dy / width ** 2 * z, torch.ones_like(z)], 1),
                          dim=1)
    return torch.stack([dx + cx, dy + cy, z], 1), normals


def _quat_from_normal(n):
    """Rotation taking the disc's z axis onto the surface normal n (w, x, y, z)."""
    n = torch.where(n[:, 2:3] < 0, -n, n)  # a flat disc looks the same from both sides
    q = torch.stack([1 + n[:, 2], -n[:, 1], n[:, 0], torch.zeros_like(n[:, 0])], 1)
    return F.normalize(q, dim=1)


def build_site(seed=0, piles=None):
    """Every Gaussian of the site: dict of means, quats, scales, opacities, rgb, labels, instances.

    piles: None for the one 10-pipe pile at PIPES, or (x, y) centres of smaller
    6-pipe piles (the counting site). instances numbers the piles, -1 elsewhere.
    """
    g = torch.Generator().manual_seed(seed)
    parts = []

    def add(surface, spacing, base, label, amount=0.15, pattern=None, instance=-1):
        points, normals = surface
        shade = 1 + amount * _texture(points, len(parts) + 1)
        rgb = torch.tensor(base) * shade[:, None] + 0.04 * torch.randn(points.shape, generator=g)
        if pattern is not None:
            rgb = pattern(points, rgb)
        n = points.shape[0]
        parts.append({"means": points, "quats": _quat_from_normal(normals),
                      # flat discs: wide enough to overlap their neighbours, thin across the surface
                      "scales": (torch.tensor([0.7, 0.7, 0.1]) * spacing).expand(n, 3),
                      "rgb": rgb.clamp(0, 1), "labels": torch.full((n,), label),
                      "instances": torch.full((n,), instance)})

    ground = OBJECTS["ground"]
    dirt = lambda p, rgb: rgb * (1 + 0.15 * _texture(p, 99, 0.05, 0.4, 6))[:, None]  # noqa: E731
    add(_rect((-14, -6, 0), (28, 0, 0), (0, 40, 0), 0.1, g), 0.1, (0.47, 0.44, 0.40), ground, 0.22, dirt)
    seams = lambda p, rgb: torch.where(((p[:, 0] + p[:, 1]) % 2.0 < 0.06)[:, None], rgb * 0.6, rgb)  # noqa: E731
    for origin, u in (((-14, 34, 0), (28, 0, 0)), ((-14, -6, 0), (28, 0, 0)),
                      ((14, -6, 0), (0, 40, 0)), ((-14, -6, 0), (0, 40, 0))):
        add(_rect(origin, u, (0, 0, 3), 0.15, g), 0.15, (0.66, 0.64, 0.60), ground, 0.15, seams)

    ex, ey = EXCAVATOR
    exc = OBJECTS["excavator"]
    yellow, dark = (0.93, 0.70, 0.12), (0.22, 0.22, 0.22)
    treads = lambda p, rgb: torch.where((p[:, 1] % 0.25 < 0.08)[:, None], rgb * 0.6, rgb)  # noqa: E731
    for sx in (-1, 1):
        add(_box((ex + 1.2 * sx, ey, 0.45), (0.4, 2.0, 0.45), 0.04, g), 0.04, dark, exc, 0.15, treads)
    add(_box((ex, ey + 0.3, 1.45), (1.3, 1.5, 0.55), 0.04, g), 0.04, yellow, exc)
    add(_box((ex, ey + 2.0, 1.4), (1.3, 0.25, 0.45), 0.04, g), 0.04, (0.80, 0.58, 0.10), exc)
    window = lambda p, rgb: torch.where(((p[:, 1] < ey - 1.14) & (p[:, 2] > 2.35))[:, None],  # noqa: E731
                                        torch.tensor([0.15, 0.20, 0.25]), rgb)
    add(_box((ex - 0.65, ey - 0.55, 2.55), (0.55, 0.6, 0.55), 0.04, g), 0.04, yellow, exc, 0.15, window)
    add(_beam((ex + 0.5, ey - 0.9, 2.0), (ex + 0.5, ey - 3.2, 3.7), 0.4, 0.5, 0.04, g), 0.04, yellow, exc)
    add(_beam((ex + 0.5, ey - 3.2, 3.7), (ex + 0.5, ey - 4.2, 1.1), 0.32, 0.4, 0.04, g), 0.04, yellow, exc)
    add(_box((ex + 0.5, ey - 4.35, 0.6), (0.55, 0.35, 0.4), 0.04, g, bottom=True), 0.04, dark, exc)

    ribs = lambda p, rgb: rgb * (1 + 0.15 * torch.sin(2 * math.pi * (p[:, 0] + p[:, 1]) / 0.4))[:, None]  # noqa: E731
    add(_box((-7.5, 10.0, 1.3), (1.2, 3.0, 1.3), 0.06, g), 0.06, (0.16, 0.33, 0.62), OBJECTS["container"],
        0.15, ribs)

    if piles is None:
        piles, half_length = [PIPES], 2.0
        rows = [(-0.45, 0.15), (-0.15, 0.15), (0.15, 0.15), (0.45, 0.15), (-0.3, 0.41), (0.0, 0.41), (0.3, 0.41),
                (-0.15, 0.67), (0.15, 0.67), (0.0, 0.93)]  # a 4-3-2-1 stack of touching pipes
    else:
        half_length = 1.25
        rows = [(-0.3, 0.15), (0.0, 0.15), (0.3, 0.15), (-0.15, 0.41), (0.15, 0.41), (0.0, 0.67)]  # 3-2-1
    for k, (px, py) in enumerate(piles):
        for x_off, z in rows:
            side, ends = _pipe(px + x_off, z, py - half_length, py + half_length, 0.15, 0.03, g)
            add(side, 0.03, (0.55, 0.30, 0.15), OBJECTS["pipe_pile"], 0.25, instance=k)
            add(ends, 0.03, (0.32, 0.18, 0.10), OBJECTS["pipe_pile"], instance=k)

    add(_mound(-5.0, 28.0, 1.6, 1.6, 0.08, g), 0.08, (0.78, 0.66, 0.46), OBJECTS["mound"], 0.2)
    for bx, by in ((-1.8, 4.0), (2.2, 6.5)):
        stripes = lambda p, rgb, bx=bx: rgb * torch.where(  # noqa: E731
            (torch.sin(2 * math.pi * (p[:, 0] - bx) / 0.4) > 0)[:, None],
            torch.tensor([0.80, 0.12, 0.10]), torch.tensor([0.92, 0.92, 0.92]))
        add(_box((bx, by, 0.4), (0.6, 0.15, 0.4), 0.04, g), 0.04, (1.0, 1.0, 1.0), OBJECTS["barrier"], 0.0,
            stripes)

    site = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    site["opacities"] = torch.full((site["means"].shape[0],), 0.98)
    return site


# ---- Cameras --------------------------------------------------------------------

def _camera(eye, target):
    return look_at(eye, target, WIDTH, HEIGHT, FOV)


def walk_camera(t):
    """Camera at t in [0, 1] along the walk: y from -2 to 10, looking ahead with a little sway."""
    eye = torch.tensor([0.15 * math.sin(2 * math.pi * 3 * t), -2 + 12 * t,
                        1.6 + 0.03 * math.sin(2 * math.pi * 8 * t)])
    yaw = math.radians(3 * math.sin(2 * math.pi * 5 * t + 0.7))
    pitch = math.radians(-8 + 2 * math.sin(2 * math.pi * 4 * t))
    forward = torch.tensor([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    return _camera(eye, eye + forward)


def walk(n):
    return [walk_camera(i / (n - 1)) for i in range(n)]


def orbit_capture(n, radius=8.0, heights=(1.6, 4.0)):
    """n cameras on rings round the excavator (alternating rings), all looking at it."""
    ex, ey = EXCAVATOR
    per_ring = n // len(heights)
    cams = []
    for i in range(n):
        ring = i % len(heights)
        az = 2 * math.pi * (i // len(heights) + ring / len(heights)) / per_ring
        cams.append(_camera((ex + radius * math.cos(az), ey + radius * math.sin(az), heights[ring]),
                            (ex, ey, 1.2)))
    return cams


def eval_cameras(query, n=16):
    """Test views: n on the walking path (between the photos) and n on an arc off it."""
    (cx, cy), (fx, fy), radius, look_z = EVAL_ARCS[query]
    side = []
    for deg in torch.linspace(-80, 80, n).tolist():
        a = math.radians(deg)
        dx, dy = fx * math.cos(a) - fy * math.sin(a), fx * math.sin(a) + fy * math.cos(a)
        side.append(_camera((cx + radius * dx, cy + radius * dy, 2.0), (cx, cy, look_z)))
    return {"path": [walk_camera((k + 0.5) / n) for k in range(n)], "side": side}


def sky(cam):
    """Sky colour behind each pixel: from the horizon colour up to the zenith colour."""
    v, u = torch.meshgrid(torch.arange(cam.height) + 0.5, torch.arange(cam.width) + 0.5, indexing="ij")
    rays = torch.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, torch.ones_like(u)], -1)
    up = F.normalize(rays @ cam.viewmat[:3, :3].cpu(), dim=-1)[..., 2]  # world z of each ray
    return SKY_HORIZON + (SKY_ZENITH - SKY_HORIZON) * up.clamp(0, 1).sqrt()[..., None]
