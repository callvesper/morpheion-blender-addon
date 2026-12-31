# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Witnesses for the closest points of two explicit triangle sets in world mm."""

import numpy as np
from .core import check


def dot(x, y):
    return np.einsum("...j,...j->...", x, y)


def squared(x):
    return dot(x, x)


def triangles(t):
    a = np.asarray(t, float)
    check(a.ndim == 3 and a.shape[1:] == (3, 3) and len(a) and np.isfinite(a).all(), "需要非空三角形数组")
    area = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    check(np.all(squared(area) > 1.0e-24), "贴合对象有退化三角形")
    return a


def pairs(left, right):
    """Closest pair for each pair of non-degenerate triangles, in matching order."""
    best = np.full(len(left), np.inf)
    pa, pb = np.empty_like(left[:, 0]), np.empty_like(left[:, 0])
    kind = np.empty(len(left), dtype=np.int8)

    def offer(a, b, which, valid=True):
        d = squared(b - a)
        ids = np.flatnonzero((d < best) & valid)
        best[ids] = d[ids]
        pa[ids] = a[ids]
        pb[ids] = b[ids]
        kind[ids] = which

    for flip, (a, b) in enumerate(((left, right), (right, left))):
        o = b[:, 0]
        u = b[:, 1] - o
        v = b[:, 2] - o
        n = np.cross(u, v)
        r = squared(n)
        # Reciprocal basis projects onto the triangle plane. In-plane interior
        # points, segment crossings and coplanar containment need separate tests.
        x = np.cross(v, n) / r[:, None]
        y = np.cross(n, u) / r[:, None]
        h = dot(a - o[:, None], n[:, None])
        for i in range(3):
            p = a[:, i]
            d = p - o
            s, t = dot(d, x), dot(d, y)
            ok = (s >= 0) & (t >= 0) & (s + t <= 1)
            q = p - n * (h[:, i] / r)[:, None]
            offer(q, p, 1, ok) if flip else offer(p, q, 0, ok)
            j = (i + 1) % 3
            crossing = (h[:, i] * h[:, j] <= 0) & (h[:, i] != h[:, j])
            if crossing.any():
                f = np.divide(h[:, i], h[:, i] - h[:, j], out=np.zeros(len(h)), where=crossing)
                point = p + (a[:, j] - p) * f[:, None]
                s, t = dot(point - o, x), dot(point - o, y)
                offer(point, point, 3, crossing & (s >= 0) & (t >= 0) & (s + t <= 1))
    for i in range(3):
        p = left[:, i]
        u = left[:, (i + 1) % 3] - p
        a = squared(u)
        for j in range(3):
            q = right[:, j]
            v = right[:, (j + 1) % 3] - q
            e = squared(v)
            r = p - q
            b, c, f = dot(u, v), dot(u, r), dot(v, r)
            axis = np.cross(u, v)
            det = squared(axis)
            # Interior solution followed by clipping in both parameters.
            # The cross-product numerator stays accurate near parallel edges.
            s = np.divide(dot(np.cross(v, r), axis), det, out=np.zeros_like(a), where=det > 0.0)
            t = np.clip((b * np.clip(s, 0.0, 1.0) + f) / e, 0.0, 1.0)
            s = np.clip((b * t - c) / a, 0.0, 1.0)
            offer(p + u * s[:, None], q + v * t[:, None], 2)
    check(np.isfinite(best).all(), "无法定位最近点")
    return best, pa, pb, kind


def morton(p):
    # Sort box centers into neighboring spatial cells. This ordering affects
    # performance only. Actual 3D bounds are recomputed for every node.
    low, high = p.min(0), p.max(0)
    q = np.floor(((p - low) / max((high - low).max(), 1.0e-12)) * 1023).astype(np.uint32)
    q = (q | (q << 16)) & 0x030000FF
    q = (q | (q << 8)) & 0x0300F00F
    q = (q | (q << 4)) & 0x030C30C3
    q = (q | (q << 2)) & 0x09249249
    return np.argsort(q[:, 0] | (q[:, 1] << 1) | (q[:, 2] << 2), kind="stable")


class Tree:
    def __init__(self, points):
        self.xyz = triangles(points)
        low, high = self.xyz.min(1), self.xyz.max(1)
        perm = morton((low + high) * 0.5)
        levels = [(low[perm], high[perm], perm)]
        while len(perm) > 1:
            a, b, perm = levels[-1]
            k = np.arange(0, len(perm), 2)
            perm = perm[::2]
            levels.append((np.minimum.reduceat(a, k, axis=0), np.maximum.reduceat(b, k, axis=0), perm))
        self.levels = levels[::-1]


def measure(a, b):
    """Dual-tree traversal with exact lower bounds. No spatial subsampling."""
    i = np.array([0])
    j = np.array([0])
    best = np.inf
    tested = 0
    count = max(len(a.levels), len(b.levels))
    for level in range(count):
        la = level + len(a.levels) - count
        lb = level + len(b.levels) - count
        lo, hi, aa = a.levels[max(0, la)]
        mn, mx, bb = b.levels[max(0, lb)]
        if la > 0:
            left = 2 * i
            take = left + 1 < len(aa)
            i, j = np.r_[left, left[take] + 1], np.r_[j, j[take]]
        if lb > 0:
            right = 2 * j
            take = right + 1 < len(bb)
            i, j = np.r_[i, i[take]], np.r_[right, right[take] + 1]
        check(len(i) <= 4000000, "贴合候选过多，请缩小面组选区")
        lower = squared(np.maximum(0.0, np.maximum(lo[i] - mx[j], mn[j] - hi[i])))
        # Every representative vertex pair provides a valid upper bound.
        bound = squared(a.xyz[aa[i], 0] - b.xyz[bb[j], 0]).min()
        best = min(best, bound)
        keep = lower <= best + 1.0e-11 * max(1.0, best)
        i, j = i[keep], j[keep]
    lower = lower[keep]
    order = np.lexsort((bb[j], aa[i], lower))
    best_pair = None
    for start in range(0, len(order), 8192):
        select = order[start : start + 8192]
        if lower[select[0]] > best + 1.0e-11 * max(1.0, best):
            break
        l, r = aa[i[select]], bb[j[select]]
        ds, x, y, kinds = pairs(a.xyz[l], b.xyz[r])
        tested += len(ds)
        k = int(ds.argmin())
        key = (float(ds[k]), int(l[k]), int(r[k]))
        if best_pair is None or key < best_pair[0]:
            best_pair = key, x[k], y[k], int(kinds[k])
            best = key[0]
    check(best_pair is not None, "贴合未能定位候选面")
    (d, a_id, b_id), p, q, kind = best_pair
    return dict(
        间距mm=d**0.5,
        面序=[a_id, b_id],
        最近点mm=[p.tolist(), q.tolist()],
        方式=["甲点到乙面", "乙点到甲面", "边到边", "边与面相接"][kind],
        精算面对=tested,
    )


def barycentric(tri, p):
    a, b, c = tri
    u, v = b - a, c - a
    n = np.cross(u, v)
    s, t = np.array([np.cross(v, n), np.cross(n, u)]) @ (np.asarray(p) - a) / (n @ n)
    return [float(1 - s - t), float(s), float(t)]
