# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Folded pinnae on an independent head. The only connection is a welded root loop.

The head chart remains the source of the attachment and the rest of the
sculpt. The finished mesh has an additional chart on each ear.
"""

import numpy as np

from .core import check
from .footforms import part, smooth
from .function_mesh import check_quads
from .routes import number

# Ear-plane locations. Use the same material sample at both preview densities.
SITES = {
    "耳轮": (10.5, 12),
    "对耳轮": (5.1, -0.5),
    "耳甲": (-3.2, -3),
    "耳屏": (-8.6, -3.7),
    "耳垂": (-2.6, -17.6),
}

# Closed outline in the ear plane, posterior and superior positive.
OUTLINE = [
    [13.6, 0],
    [14.9, 8],
    [13.3, 15.5],
    [9.0, 22.3],
    [1.0, 25.6],
    [-6, 24.9],
    [-11.5, 20.5],
    [-14.2, 15.7],
    [-14, 10.4],
    [-12, 4.2],
    [-11.3, -0.8],
    [-12.8, -6.0],
    [-10.5, -13],
    [-9.7, -19.5],
    [-6.8, -24],
    [-1.5, -25.3],
    [3.1, -22.7],
    [6.5, -17.8],
    [9, -11.7],
    [11.9, -6.5],
]


def outline(theta):
    points = np.asarray(OUTLINE)
    x = theta / (2 * np.pi) * len(points)
    i = np.floor(x).astype(int)
    t = (x - i)[:, None]
    a = 1 - t
    weights = [a**3, 4 - 6 * t * t + 3 * t**3, 4 - 6 * a * a + 3 * a**3, t**3]
    return sum(w * points[(i + k - 1) % len(points)] for k, w in enumerate(weights)) / 6


def ridge(x, y, knots, width):
    result = np.zeros_like(x)
    for q, p in zip(knots, knots[1:]):
        distance = np.linalg.norm(np.subtract(p[:2], q[:2]))
        count = int(np.ceil(distance / (width * 0.4)))
        for i in range(count):
            a, b, h = np.array(q) + np.subtract(p, q) * ((i + 0.5) / count)
            result += (
                h
                * (distance / count / (width * np.sqrt(np.pi)))
                * np.exp(-((x - a) ** 2 + (y - b) ** 2) / width**2)
            )
    return result


def anatomy(a, b, r):
    def mound(x, y, w, h):
        return np.exp(-(((a - x) / w) ** 2) - ((b - y) / h) ** 2)

    # The helix turns inwards above the tragus. No raised rim around the lobule.
    roll = smooth((b + 18) / 13) * smooth((a + 13.4) / 4 + (b - 7) / 7)
    helix = 2.45 * roll * np.exp(-(((r - 0.81) / 0.126) ** 2))
    helix += ridge(
        a, b, [[-10.4, 12, 1.2], [-9, 8, 2.4], [-6, 5.8, 2.25], [-2, 5, 1.85], [0.6, 3.5, 0]], 2.45
    )
    anti = ridge(
        a,
        b,
        [
            [-3, -13, 0],
            [1, -11, 1.8],
            [4, -7, 3.0],
            [5.3, -2, 3.4],
            [5.5, 2, 3.3],
            [3, 5, 2.45],
            [1.7, 8, 2.3],
            [1.8, 12, 2.1],
            [1, 16.5, 0],
        ],
        2.8,
    )
    anti += ridge(a, b, [[3, 4, 0], [-0.2, 6.7, 2.1], [-4, 10.2, 2.35], [-5, 13, 0]], 2.1)
    bowl = -2.55 * mound(-3.2, -3, 5.6, 7.4) - 0.78 * mound(-4, 12, 3.4, 5.1)
    tragus = 3.1 * mound(-8.6, -3.7, 2.85, 4.6)
    notch = -1.05 * mound(-5.4, -10.5, 2.8, 2.9) + 1.95 * mound(-1, -10.7, 3.1, 2.95)
    lobe = 1.9 * mound(-2.6, -17.6, 6.75, 6.7)
    return helix, anti, bowl, tragus + notch, lobe


def parameters(data):
    opts = {
        # Old recipes must still build the original weld.
        "耳前顺接": (0, 0, 1),
        "耳展": (0, -4, 5),
        "耳高": (0, -8, 5),
        "耳根高": (0, -7, 3),
        "耳前保形": (0, 0, 1),
        "耳倾": (0, -6, 6),
        "耳轮": (1, 0.4, 1.5),
        "对耳轮": (1, 0.4, 1.5),
        "耳甲": (1, 0.4, 1.3),
        "耳屏": (1, 0.5, 1.4),
        "耳垂": (1, 0.5, 1.6),
    }
    check(type(data) is dict and set(data) <= set(opts), "耳廓参数为 " + "、".join(opts))
    return {k: number(data.get(k, v), lo, hi, k) for k, (v, lo, hi) in opts.items()}


def layout(options):
    return 2.0, 133.0 + options["耳高"], np.tan(np.deg2rad(11 + options["耳倾"]))


def skin_fit(p, side, cy, cz):
    # Local fitted scalp height used only as the base of the ear. Existing
    # head points outside the root boundary never move.
    x, y, z = p.T
    use = (x * side > 41) & (abs(y - cy) < 25) & (abs(z - cz) < 32)
    check(use.sum() >= 250, "耳根附近缺少连续的头侧表面")

    def basis(y, z):
        u, v = (y - cy) / 25, (z - cz) / 32
        return np.stack([u**i * v**j for i in range(8) for j in range(8 - i)], axis=-1)

    B = basis(y[use], z[use])
    fit = np.linalg.lstsq(B, x[use] * side, rcond=None)[0]
    residual = float(np.max(abs(B @ fit - x[use] * side)))
    check(residual < 1.25, f"头侧拟合偏离 {residual:.3f} mm，先移除浮雕耳或检查耳根")
    return lambda y, z: basis(y, z) @ fit, residual


def rings(cfg, density):
    """Walk from the scalp inward, up the root, along the ear back,
    around the free margin and back to the concha on the front."""
    n = density * 56
    theta = np.arange(n) * 2 * np.pi / n
    edge = outline(theta)
    center = np.array([-1.8, -1.0])
    root = np.array([-5.0, -1.0])
    unit = np.stack([np.cos(theta), np.sin(theta)], 1)
    base = center + 0.865 * (edge - center)
    neck = root + unit * [3.75, 15.4]

    def rear(a, b):
        return 1.65 + (9.2 + cfg["耳展"]) * smooth((a + 10.0) / 25) + 1.2 * (b / 25) ** 2

    out = []

    def add(uv, x):
        out.append(np.column_stack([uv, np.broadcast_to(x, (len(uv),))]))

    add(root + unit * [7.8, 20.0], 0)
    for angle in np.linspace(0, np.pi / 2, 4 * density + 1):
        size = np.array([3.75, 15.4]) + np.array([2.65, 3.35]) * (1 - np.sin(angle))
        add(root + unit * size, 1.15 * (1 - np.cos(angle)))
    start = rear(*neck.T)
    for t in np.linspace(0, 1, density * 7 + 1)[1:-1]:
        uv = neck + (base - neck) * t * t * (2 - t)
        add(uv, rear(*uv.T) - (start - 1.15) * (1 - t) ** 3)
    r0 = 0.865
    for angle in np.linspace(0, np.pi, density * 6 + 1)[:-1]:
        r = r0 + (1 - r0) * np.sin(angle)
        uv = center + r * (edge - center)
        a, b = uv.T
        thickness = 4.35 + 1.2 * smooth((-b - 10) / 9)
        add(uv, rear(a, b) + 0.5 * thickness * (1 - np.cos(angle)))
    for r in np.linspace(r0, 0, 18 * density + 1)[:-1]:
        uv = center + r * (edge - center)
        a, b = uv.T
        add(uv, rear(a, b) + 4.35 + 1.2 * smooth((-b - 10) / 9))
    a, b = center
    add(center[None], rear(a, b) + 4.35)
    xyz = np.vstack(out)
    # Merge the anterior lip into the cheek instead of curling it behind the tragus.
    k = 1 + 14 * density
    strip = xyz[: (k + 1) * n].reshape(k + 1, n, 3)
    w = smooth((-np.cos(theta) - 0.18) / 0.6)[None, :, None]
    u = np.linspace(0, np.pi / 2, k + 1)[:, None, None]
    fillet = strip[:1] + (strip[-1:] - strip[:1]) * np.concatenate(
        (np.sin(u), np.sin(u), 1 - np.cos(u)), axis=-1
    )
    # A tangential foot in front of the tragus. The free lip only curls on the back.
    broad = smooth((-np.cos(theta) - 0.37) / 0.32)[None, :, None]
    sweep = 5.0 + 1.2 * np.sin(theta)
    fillet[:, :, :2] -= (2.45 - 2.3 * broad) * np.sin(u * 2) * np.cos(u) * unit[None]
    fillet[:, :, 0] -= ((1 - np.sin(u)) * broad)[:, :, 0] * sweep
    strip[:] += w * (fillet - strip)
    a, b, x = xyz.T
    # Front radius array, with a short continuation over the curled lip.
    phi = np.linspace(0, np.pi, density * 6 + 1)[:-1]
    rr = np.r_[
        np.full(1 + 11 * density, 1.4),
        r0 + (1 - r0) * np.sin(phi),
        np.linspace(r0, 0, 18 * density + 1)[:-1],
    ]
    scale = np.r_[
        np.zeros(1 + 11 * density), smooth((phi - np.pi * 0.42) / (np.pi * 0.58)), np.ones(18 * density)
    ]
    radii = np.r_[np.repeat(rr, n), 0.0]
    factor = np.r_[np.repeat(scale, n), 1.0]
    basis = np.column_stack(anatomy(a, b, radii)) * factor[:, None]
    change = basis @ [cfg[name] for name in SITES]
    xyz[:, 2] += change
    surface = np.arange(len(xyz) - 1).reshape(-1, n)[-(18 * density) :: density, ::density].ravel()
    ids = [
        int(surface[np.argmin(np.linalg.norm(xyz[surface, :2] - point, axis=1))])
        for point in SITES.values()
    ]
    cy, cz, slope = layout(cfg)
    # Shift the superior insertion in the scalp-depth frame. A smooth
    # deformation of the whole root preserves the fold's front and back.
    # Do not translate the unsupported rim, tragus, or ear-piercing site.
    if cfg["耳根高"]:
        rise = (b + 21.0) / 40.0
        attached = smooth((5.0 - (xyz[:, 2] - change)) / 4.0)
        xyz[:, 1] += cfg["耳根高"] * rise * attached
    xyz[:, 0] += cy + slope * b
    xyz[:, 1] += cz
    return xyz, n, theta, change, ids, basis[ids]


def bridge(angles, theta, edge, inner):
    """Zipper two increasing polar contours of unequal point counts."""
    i = j = 0
    n, m = len(edge), len(inner)
    result = []
    while i < n or j < m:
        a = angles[i] if i < n else np.inf
        b = theta[j] if j < m else np.inf
        if a <= b:
            result.append([edge[i - 1], edge[i], inner[j - 1]])
            i += 1
        else:
            result.append([edge[i - 1], inner[j], inner[j - 1]])
            j += 1
    return result


def collar(rim, angles, theta, surface, side, ear, count):
    """Follow the curved scalp across the space between the two root loops.

    A direct triangulation spans up to 20 mm under the lobule. Interpolate
    in the ear plane, then evaluate the fitted scalp and blend out the
    boundary fit residual before reaching the pinna.
    """

    def sample(values):
        return np.interp(theta, angles, values, period=2 * np.pi)

    outer = np.column_stack([sample(y) for y in rim[:, 1:].T])
    inner = ear[: len(theta), 1:]
    t = np.arange(1, count + 1)[:, None] / (count + 1)
    yz = (outer + (inner - outer) * t[:, :, None]).reshape(-1, 2)
    error = sample(side * rim[:, 0] - surface(*rim[:, 1:].T))
    x = surface(*yz.T) + (error * (1 - t) ** 2).ravel()
    return np.vstack((np.column_stack((side * x, yz)), ear))


def limit_turns(p, tri, lookup, ids, fade, system, dx):
    """Keep the original peak dihedral and bound the rise on each affected edge."""
    from .core import unit

    near = np.zeros(len(p), bool)
    near[tri[(lookup[tri] >= 0).any(axis=1)]] = True
    faces = tri[near[tri].sum(axis=1) >= 2]
    # Oriented edges with their opposite vertex. Pair the two incident triangles.
    sides = faces[:, [0, 1, 2, 1, 2, 0, 2, 0, 1]].reshape(-1, 3)
    lo, hi = np.sort(sides[:, :2], axis=1).T
    keys = lo.astype(np.int64) * len(p) + hi
    order = keys.argsort()
    same = np.flatnonzero(np.diff(keys[order]) == 0)
    hinges = np.column_stack([sides[order[same]], sides[order[same + 1], 2]])
    hinges = hinges[(lookup[hinges] >= 0).any(axis=1)]

    def angles(xyz):
        a, b, c, d = xyz.transpose(1, 0, 2)
        left = unit(np.cross(b - a, c - a))
        right = unit(np.cross(d - a, b - a))
        return np.degrees(np.arccos(np.clip((left * right).sum(axis=1), -1, 1)))

    base = angles(p[hinges])
    cap = np.minimum(base.max(), base + 2.98)  # 3 degrees with room for float32 readback
    q = p.copy()
    q[ids, 0] += dx
    for _ in range(12):
        now = angles(q[hinges])
        bad = now > cap + 1e-5
        if not bad.any():
            break
        # Linearize only offending hinges. A damped correction in the same
        # quadratic metric spreads the response over the free part of the collar.
        selected = hinges[bad]
        v = q[selected]
        jac = np.zeros((len(v), len(ids) + 1))
        for i in range(4):
            probe = v.copy()
            probe[:, i, 0] += 1e-5
            jac[np.arange(len(v)), lookup[selected[:, i]]] = (angles(probe) - now[bad]) / 1e-5
        jac = jac[:, :-1] * fade
        response = np.linalg.solve(system, jac.T)
        gram = jac @ response
        gram += np.eye(len(v)) * max(1e-10, 0.15 * np.trace(gram) / len(v))
        q[ids, 0] += fade * (response @ np.linalg.solve(gram, cap[bad] - now[bad] - 0.003))
    check(np.max(angles(q[hinges]) - cap) < 0.02, "耳前邻边折角未收敛，请减小顺接量")
    return q[ids, 0] - p[ids, 0]


def fair_collar(p, tri, edges, chart, cy, cz, amount):
    """Fit a fair continuation in X across the anterior weld, with both rims fixed.

    Work in mm rather than ring numbers. The stitched triangles are uneven, so
    the same number of graph smoothing steps would change different profiles
    at the two resolutions. Third differences preserve a curved quadratic.
    """
    from .continuity import project

    side = chart["侧"]
    ids = np.arange(chart["首点"], chart["接区末点"] + 1 - chart["每环"])

    def ramp(x):
        t = np.clip(x, 0, 1)
        return t**3 * (10 - 15 * t + 6 * t**2)

    # Only the lower anterior collar. Keep the upper root and the free
    # outline exactly as drawn, and taper the correction at both ends.
    y, z = p[ids, 1:].T
    density = chart["每环"] // 56
    # Leave the coarse grid an extra row of mobile support near the root.
    start = 20 - 8 / density
    fade = ramp((cy - y - start) / 10) * ramp((cz - z) / 10) * ramp((z - cz + 31) / 8.5)
    ids, fade = ids[fade > 1e-3], fade[fade > 1e-3]
    check(len(ids), "耳前接区无可调点")
    y, z = p[ids, 1:].T
    u = np.arange(np.floor(y.min()) - 6, np.ceil(y.max()) + 4, 0.5)
    v = np.arange(np.floor(z.min()) - 6, np.ceil(z.max()) + 6, 0.5)
    depth, face = project(p[:, [1, 2, 0]] * [1, 1, -side], tri, u, v)
    # Exclude the pinna, the opposite side and every stencil crossing a gap.
    valid = (face >= 0) & (depth < -35) & (tri[face].max(axis=2) <= chart["接区末点"])
    row, col = np.nonzero(valid)
    cuts = tri[face[valid]]
    a, b, c = p[cuts, 1:].transpose(1, 0, 2)
    d = np.column_stack((u[col], v[row])) - a

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    det = cross(b - a, c - a)
    s, t = cross(d, c - a) / det, cross(b - a, d) / det
    # One barycentric column per mobile vertex. The last column collects
    # fixed vertices and is discarded. Append the current height as RHS.
    lookup = np.full(len(p), -1, int)
    lookup[ids] = np.arange(len(ids))
    samples = np.zeros((*valid.shape, len(ids) + 1))
    samples[row[:, None], col[:, None], lookup[cuts]] = np.column_stack((1 - s - t, s, t))
    samples[:, :, :-1] *= fade
    samples[:, :, -1] = np.where(valid, -side * depth, 0)
    rows = []
    for axis in (0, 1):
        field, ok = (np.swapaxes(x, 0, axis) for x in (samples, valid))
        # Average across adjacent parallel sections before differencing at 2 mm.
        for _ in range(2):
            field = (field[:, :-4] + 2 * field[:, 2:-2] + field[:, 4:]) / 4
            ok = ok[:, :-4] & ok[:, 2:-2] & ok[:, 4:]
        for _ in range(3):
            field = field[4:] - field[:-4]
            ok = ok[4:] & ok[:-4]
        rows.append(field[ok & field[:, :, :-1].any(axis=2)])
    system = np.vstack(rows) * 0.5  # square root of the sampled area in mm²
    check(len(system), "耳前接区有效截面不足")
    mat, residual = system[:, :-1], system[:, -1]
    # Penalize both displacement and its graph Laplacian at the fixed rims.
    links = lookup[edges]
    links = links[(links >= 0).any(axis=1)]
    grad = np.zeros((len(links), len(ids) + 1))
    grad[np.arange(len(links)), links[:, 0]] = 1
    grad[np.arange(len(links)), links[:, 1]] = -1
    grad = grad[:, :-1] * fade
    lap = grad.T @ grad
    normal = mat.T @ mat + 0.2 * density * (lap @ lap) + 0.2 * np.eye(len(ids))
    dx = -amount * fade * np.linalg.solve(normal, mat.T @ residual)
    dx = limit_turns(p, tri, lookup, ids, fade, normal, dx)
    check(np.max(abs(dx)) < 0.5, "耳前接区所需移量过大，请复核底面")
    p[ids, 0] += dx


def follow_support(points, chart, source, faces, cy, cz, amount):
    """Blend the lower anterior collar back to the actual cheek triangles.

    The fitted side polynomial is useful on the root itself but extrapolates
    at the mandible. Only touch bridge vertices, never the free pinna.
    """
    from .projection import rays

    ids = np.arange(chart["首点"], chart["接区末点"] + 1 - chart["每环"])
    y, z = points[ids, 1:].T
    w = amount * smooth((cy - y - 13) / 6) * smooth((cz - z - 9) / 9)
    ids, w = ids[w > 0], w[w > 0]
    if not len(ids):
        return
    side = chart["侧"]
    original = side * rays(source, faces, "X" if side == 1 else "-X", points[ids, 1:])
    delta = original - points[ids, 0]
    check(np.isfinite(delta).all() and np.max(abs(delta)) < 1.25, "耳前保形未命中原颊面或偏离过大")
    points[ids, 0] += delta * w


def landmarks(p, charts):
    """Measured pinna landmarks in world mm, including both insertion ends."""
    return [
        dict(
            侧=c["侧"],
            **{
                k: p[i].round(5).tolist()
                for k, i in {
                    "耳根上缘": c["接根上缘"],
                    "耳根下缘": c["接根下缘"],
                    "耳轮顶": c["轮缘顶点"],
                    "耳屏": c["落点"]["耳屏"],
                    "耳垂": c["落点"]["耳垂"],
                }.items()
            },
        )
        for c in charts
    ]


def patch(mesh, options):
    cfg = parameters(options)
    info = mesh["函数网格"]
    check(
        info["类型"] == "球面" and info["格数"] in ([144, 112], [288, 224]),
        "立耳需要头坯的 1 或 2 倍球面粗模",
    )
    d = info["格数"][0] // 144
    p = mesh["v"]
    rows, cols = info["行数"], info["列数"]
    grid = np.arange(rows * cols).reshape(rows, cols)
    cy, cz, slope = layout(cfg)
    ear, n, theta, relief, sites, response = rings(cfg, d)
    extra = 4 * d
    rings_count = (len(ear) - 1) // n + extra
    faces = mesh["faces"]
    keep = np.ones(len(faces), bool)
    root_data = []
    y, z = ear[:n, :2].T
    half = cfg["耳根高"] * 0.5
    inside_angle = np.unwrap(
        np.arctan2((z - cz + 1 - half) / (20.0 + half), (y - cy - (z - cz) * slope + 5.0) / 7.8)
    )
    check(np.all(np.diff(inside_angle) > 0), "耳根内圈折返")
    for side in (1, -1):
        shift = round(cfg["耳高"] * d / 1.45)
        lo, hi = 34 * d - 1 + shift, 67 * d - 1 + shift
        start, end = 107 * d, 117 * d
        if side < 0:
            start, end = cols - end, cols - start
        inside = grid[lo:hi, start:end]
        keep[inside.ravel()] = False
        sub = grid[lo : hi + 1, start : end + 1]
        boundary = np.r_[sub[0, :-1], sub[:-1, -1], sub[-1, :0:-1], sub[:0:-1, 0]]
        if side < 0:
            boundary = boundary[::-1]
        y, z = p[boundary, 1:].T
        angle = np.arctan2((z - cz + 1 - half) / (20.0 + half), (y - cy - (z - cz) * slope + 5.0) / 7.8) % (
            2 * np.pi
        )
        angle = np.interp(angle, np.r_[inside_angle, 2 * np.pi], np.r_[theta, 2 * np.pi])
        k = np.argmin(angle)
        angle, boundary = np.roll(angle, -k), np.roll(boundary, -k)
        check(np.all(np.diff(angle) > 0), "耳根周界折返")
        root_data.append((side, boundary, angle))
    f = [face for face, yes in zip(faces, keep) if yes]
    uv = mesh["uv"][np.repeat(keep, [len(x) for x in faces])].copy()
    uv[:, 1] *= 0.62
    used = np.unique(np.fromiter((i for tri in f for i in tri), dtype=int))
    rename = np.zeros(len(p), int)
    rename[used] = np.arange(len(used))
    f = [rename[face].tolist() for face in f]
    uvs = [uv]
    parts = [p[used]]
    prev = [mesh.get("original", p)[used]]
    charts = []
    for side, boundary, angle in root_data:
        height, residual = skin_fit(p, side, cy, cz)
        original = mesh.get("original", p)
        old_height = skin_fit(original, side, cy, cz)[0]
        y, z, lift = ear.T
        coords = np.column_stack([side * (height(y, z) + lift), y, z])
        baseline = np.column_stack([side * (old_height(y, z) + lift - relief), y, z])
        coords = collar(p[boundary], angle, theta, height, side, coords, extra)
        baseline = collar(original[boundary], angle, theta, old_height, side, baseline, extra)
        first = sum(map(len, parts))
        parts.append(coords)
        prev.append(baseline)
        center = first + len(coords) - 1
        ids = np.arange(first, center).reshape(-1, n)
        bounds = rename[boundary]
        local = bridge(angle, theta, bounds, ids[0])
        for outer, inner in zip(ids, ids[1:]):
            local.extend(np.column_stack((outer, np.roll(outer, -1), np.roll(inner, -1), inner)).tolist())
        local.extend([[int(a), int(b), center] for a, b in zip(ids[-1], np.roll(ids[-1], -1))])
        if side < 0:
            local = [[face[0], *face[:0:-1]] for face in local]
        charts.append(
            dict(
                侧=side,
                首点=first,
                末点=center,
                每环=n,
                环数=rings_count,
                接区末点=first + (extra + 1) * n - 1,
                盘面首点=first + (rings_count - 18 * d) * n,
                根环=bounds.tolist(),
                接根上缘=int(ids[extra, n // 4]),
                接根下缘=int(ids[extra, 3 * n // 4]),
                轮缘顶点=int(
                    ids[extra + 1 + 14 * d, np.argmax(coords[ids[extra + 1 + 14 * d] - first, 2])]
                ),
                落点={name: first + extra * n + i for name, i in zip(SITES, sites)},
                拟合偏差mm=round(residual, 5),
            )
        )
        # A separate continuous polar island whose outer edge is the root.
        at = np.zeros((center + 1, 2))
        at[bounds] = np.column_stack([np.cos(angle), np.sin(angle)])
        unit = np.column_stack([np.cos(theta), np.sin(theta)])
        at[ids] = np.linspace(0.93, 0.93 / rings_count, rings_count)[:, None, None] * unit
        loops = np.fromiter((i for face in local for i in face), int)
        uvs.append(at[loops] * [side * 0.18, 0.18] + [0.25 if side > 0 else 0.75, 0.81])
        f.extend(local)
    points = np.vstack(parts)
    original = np.vstack(prev)
    result = part(points, f, [0] * len(f), 0, np.vstack(uvs))
    if cfg["耳前顺接"] or cfg["耳前保形"]:
        for layer, source in ((points, p), (original, mesh.get("original", p))):
            for chart in charts:
                if cfg["耳前顺接"]:
                    fair_collar(layer, result["f"], result["e"], chart, cy, cz, cfg["耳前顺接"])
                if cfg["耳前保形"]:
                    follow_support(layer, chart, source, mesh["f"], cy, cz, cfg["耳前保形"])
        a, b, c = points[result["f"]].transpose(1, 0, 2)
        area = np.min(np.linalg.norm(np.cross(b - a, c - a), axis=1)) / 2
        check(np.isfinite(area) and area > 1e-8, "顺接后三角面退化")
        result["topo"]["最小面mm2"] = round(float(area), 7)
    quads = np.asarray([face for face in f if len(face) == 4 and min(face) >= len(used)])
    for layer in (points, original):
        check_quads(layer, quads)
    check(len(points) - len(result["e"]) + len(f) == 2, "立耳改变了封闭头面的拓扑")
    result.update(
        original=original,
        耳响应=response,
        底面=mesh,
        保留点=used,
        四边形=np.asarray([face for face in f if len(face) == 4], dtype=int),
        函数网格=dict(类型="直建", 行数=len(points), 列数=1, 耳廓=charts),
    )
    return result


def brush_distances(mesh):
    """Use the periodic ear strip for small brushes. Never cross the air gap.

    Around the central fan, a chord is local only inside the front disk.
    A brush that could cross a chart boundary follows the welded edge graph.
    """
    from .core import distances
    from .function_mesh import distances as on_grid

    p = mesh["v"]
    charts = {}
    methods = set()

    def query(i, radius):
        for ear in mesh["函数网格"]["耳廓"]:
            a, b, n = ear["首点"], ear["末点"], ear["每环"]
            if not a <= i <= b:
                continue
            disk = ear["盘面首点"]
            out = np.full(len(p), np.inf)
            if i >= disk and np.min(np.linalg.norm(p[disk : disk + n] - p[i], axis=1)) > radius:
                d = np.linalg.norm(p[disk : b + 1] - p[i], axis=1)
                out[disk : b + 1] = np.where(d < radius, d, np.inf)
                check(np.isfinite(out).sum() >= 4, "耳面影响点不足，请扩大半径")
                methods.add("耳甲盘面")
                return out
            if i == b:
                break
            if a not in charts:
                info = dict(类型="筒", 行数=ear["环数"], 列数=n, 闭合U=True, 闭合V=False)
                charts[a] = on_grid(dict(函数网格=info, v=p[a:b]))
            local = charts[a](i - a, radius)
            if not np.isfinite(local[:n]).any() and not np.isfinite(local[-n:]).any():
                out[a:b] = local
                methods.add("耳廓环面")
                return out
            break
        methods.add("网格")
        return distances(dict(p1=p, e=mesh["e"]), i, radius)

    return query, methods


def adjust(mesh, options, ops):
    """Solve the coupled ear-height deltas at corresponding vertices on both sides."""
    cfg = parameters(options)
    labels = list(ops)
    check(
        all(op in ("--推", "--护") for op, _ in ops.values()),
        "立耳落点用 --推 或 --护，调大形用 --耳展、--耳倾、--耳高",
    )
    ids = [list(SITES).index(k) for k in labels]
    matrix = mesh["耳响应"][np.ix_(ids, ids)]
    check(np.linalg.cond(matrix) < 100, "耳部约束不独立")
    delta = np.linalg.solve(matrix, [value for _, value in ops.values()])
    for key, dx in zip(labels, delta):
        options[key] = round(float(cfg[key] + dx), 9)
    parameters(options)
