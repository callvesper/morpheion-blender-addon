# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Orthographic intersections for gauges, projected strokes and surface correspondence."""

import numpy as np

from .core import check


def bounds(p, tri):
    """Share axis-aligned bounds across all six views, scoped to this geometry."""
    a, b, c = p[tri].transpose(1, 0, 2)
    return np.minimum(np.minimum(a, b), c).T, np.maximum(np.maximum(a, b), c).T


def rays(p, tri, direction, uv, boxes=None):
    """Return the first layer only, never bridge misses."""
    height = np.full(len(uv), -np.inf)
    for i, z, _, _ in intersections(p, tri, direction, uv, boxes):
        height[i] = z.max()
    return height


def intersections(p, tri, direction, uv, boxes=None):
    """Yield ray index, signed heights, vertex triplets and barycentric weights.

    Shared edges can have multiple incident triangles at the same height.
    """
    check(direction in ("X", "-X", "Y", "-Y", "Z", "-Z"), "方向为 X、-X、Y、-Y、Z 或 -Z")
    depth = "XYZ".index(direction[-1])
    axes = [k for k in range(3) if k != depth]
    sign = -1 if direction[0] == "-" else 1
    lo, hi = uv.min(0), uv.max(0)
    # The bounding box is used only to cull triangles that cannot intersect the lines.
    low, high = bounds(p, tri) if boxes is None else boxes
    x, y = axes
    active = (high[x] >= lo[0]) & (high[y] >= lo[1]) & (low[x] <= hi[0]) & (low[y] <= hi[1])
    ids = tri[active]
    if len(ids):
        a, b, c = p[ids][:, :, axes].transpose(1, 0, 2)
        u, v = b - a, c - a
        determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        z = sign * p[ids, depth]
        use = abs(determinant) > 1e-10
        a, u, v, z, determinant = [x[use] for x in [a, u, v, z, determinant]]
        ids = ids[use]
        for i, q in enumerate(uv):
            x, y = (q - a).T
            s = (x * v[:, 1] - y * v[:, 0]) / determinant
            t = (u[:, 0] * y - u[:, 1] * x) / determinant
            hit = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
            if hit.any():
                weights = np.column_stack([1 - s[hit] - t[hit], s[hit], t[hit]])
                yield i, (weights * z[hit]).sum(1), ids[hit], weights


def visible(xyz, faces, ids):
    """First-hit test at exact projected vertex positions. Bins accelerate lookup only.

    A vertex is hidden if any triangle covers it at a larger depth. Do not
    assume the nearest point or the front-facing normal identifies a layer.
    """
    if not len(ids):
        return np.zeros(0, bool)
    uv = xyz[ids, :2]
    base = uv.min(axis=0)
    span = np.maximum(np.ptp(uv, axis=0), 1.0e-7)
    n = min(192, max(8, int(np.sqrt(len(ids)))))

    def cells(coords):
        return np.clip(np.floor((coords - base) * n / span), 0, n - 1).astype(int)

    x, y = cells(uv).T
    cell = y * n + x
    order = cell.argsort()
    counts = np.bincount(cell, minlength=n * n)
    offset = np.cumsum(counts) - counts
    low, high = bounds(xyz, faces)
    use = (
        (high[0] >= base[0])
        & (low[0] <= base[0] + span[0])
        & (high[1] >= base[1])
        & (low[1] <= base[1] + span[1])
        & (high[2] > xyz[ids, 2].min() + 1e-7)
    )
    tri = faces[use]
    lo, hi = cells(low[:2, use].T), cells(high[:2, use].T)
    width, height = (hi - lo + 1).T

    def expand(count, limit):
        size = int(count.sum())
        check(size <= limit, "投影重叠过密，请分区雕刻或减少输入面")
        link = np.repeat(np.arange(len(count)), count)
        local = np.arange(size) - (np.cumsum(count) - count)[link]
        return link, local

    k, index = expand(width * height, 2500000)
    bucket = (lo[k, 1] + index // width[k]) * n + lo[k, 0] + index % width[k]
    link, index = expand(counts[bucket], 5000000)
    hit = order[offset[bucket[link]] + index]
    face = k[link]
    keep = np.ones(len(ids), bool)
    for start in range(0, len(hit), 100000):
        selection = slice(start, start + 100000)
        target = hit[selection]
        point = xyz[ids[target]]
        shape = tri[face[selection]]
        test = (xyz[:, 2][shape].max(1) > point[:, 2] + 1e-7) & (shape != ids[target, None]).all(1)
        if not test.any():
            continue
        a, b, c = xyz[shape[test]].transpose(1, 0, 2)
        u, v = b - a, c - a
        x, y, z = (point[test] - a).T
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        valid = abs(det) > 1.0e-10
        inv = 1 / np.where(valid, det, 1)
        s = (x * v[:, 1] - y * v[:, 0]) * inv
        t = (u[:, 0] * y - u[:, 1] * x) * inv
        valid &= (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
        behind = z + 1.0e-6 < u[:, 2] * s + v[:, 2] * t
        keep[target[test][valid & behind]] = False
    return keep
