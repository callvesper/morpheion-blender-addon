# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Intrinsic shortcuts for a brush's reach test. Never retessellate the actual model.

Long diagonals on sheared quads make even a connected planar point look like
a long detour. Unfold adjacent triangles by side length and flip non-Delaunay
diagonals in a temporary graph. Each new link is a path on the old surface,
not a 3D chord through a fold. Keep the original links as well.
"""

from heapq import heappop, heappush

import numpy as np

from .core import check, edge_key
from .relief_field import smooth


def pairs(f, n):
    """Sorted undirected edge IDs, unique half-edge offsets and opposite pairs."""
    a = f.ravel()
    b = f[:, [1, 2, 0]].ravel()
    key = edge_key(a, b, n)
    order = np.argsort(key, kind="stable")
    line = key[order]
    same = line[1:] == line[:-1]
    check(not (same[1:] & same[:-1]).any(), "笔区存在非流形边")
    x, y = order[:-1][same], order[1:][same]
    check((a[x] == b[y]).all(), "笔区面绕序不一致")
    ids = order[np.r_[True, ~same]]
    return key[ids], ids, x, y


def shortcuts(p, tri):
    n = len(p)
    f = tri.copy()
    size = np.linalg.norm(p[f[:, [1, 2, 0]]] - p[f], axis=2)
    check(len(f) and size.min() > 1e-10, "笔区没有有效三角面")
    links = []
    for step in range(16):
        existing, idx, x, y = pairs(f, n)
        if not step:
            links.append((np.column_stack((existing // n, existing % n)), size.ravel()[idx]))

        def corners(rows):
            i, j = divmod(rows, 3)
            return i, f[i, (j + 2) % 3], size[i, j], size[i, (j + 1) % 3], size[i, (j + 2) % 3]

        i, a, l, va, au = corners(x)
        j, b, _, ub, bv = corners(y)
        # u----v is shared. a and b are on opposite sides after unfolding.
        s = (au * au - va * va + l * l) / (2 * l)
        t = (ub * ub - bv * bv + l * l) / (2 * l)
        ha = np.sqrt(np.maximum(0, au * au - s * s))
        hb = np.sqrt(np.maximum(0, ub * ub - t * t))
        area = ha * hb
        hit = s * hb + t * ha
        gap = (au * au - s * l) * hb + (ub * ub - t * l) * ha
        ok = (area > 1e-14) & (gap < -1e-9 * l * area) & (hit > 0) & (hit < l * (ha + hb)) & (a != b)
        use = np.flatnonzero(ok)
        if not len(use):
            break
        other = edge_key(a, b, n)
        use = use[~np.isin(other[use], existing, kind="sort")]
        if not len(use):
            break
        # Parallel flips may neither share a triangle nor create the same link.
        score = gap[use] / (l[use] * area[use])
        use = use[np.argsort(score, kind="stable")]
        priority = np.full(len(f), len(use))
        order = np.arange(len(use))
        for side in (i, j):
            np.minimum.at(priority, side[use], order)
        take = use[(priority[i[use]] == order) & (priority[j[use]] == order)]
        take = take[np.unique(other[take], return_index=True)[1]]
        u, v = f.ravel()[x[take]], f.ravel()[y[take]]
        ab = np.hypot(s[take] - t[take], ha[take] + hb[take])
        links.append((np.column_stack((a[take], b[take])), ab))
        f[i[take]] = np.column_stack((a[take], u, b[take]))
        f[j[take]] = np.column_stack((b[take], v, a[take]))
        size[i[take]] = np.column_stack((au[take], ub[take], ab))
        size[j[take]] = np.column_stack((bv[take], va[take], ab))
    return tuple(np.concatenate(c) for c in zip(*links))


class Reach:
    """Cache one bounded walk per active constraint across the whole radius sweep."""

    def __init__(self, p, f, normals, limit):
        self.p, self.normals, self.limit = p, normals, limit
        edges, lengths = shortcuts(p, f)
        graph = [[] for _ in p]
        for (i, j), d in zip(edges.tolist(), lengths.tolist()):
            graph[i].append((j, d))
            graph[j].append((i, d))
        self.graph = graph
        self.fields = {}

    def trace(self, i):
        p = self.p
        walk = np.full(len(p), np.inf)
        walk[i] = 0.0
        queue = [(0.0, i)]
        while queue:
            d, u = heappop(queue)
            if d > walk[u]:
                continue
            for v, length in self.graph[u]:
                next_d = d + length
                if next_d < walk[v] and next_d < 1.85 * self.limit:
                    walk[v] = next_d
                    heappush(queue, (next_d, v))
        chord = np.linalg.norm(p - p[i], axis=1)
        delay = (walk - 1.45 * chord) / np.maximum(0.4 * chord, 1e-10)
        face = (self.normals @ self.normals[i] - 0.15) / 0.55
        gate = (1 - smooth(delay)) * smooth(face)
        gate[i] = 1.0
        return chord, gate

    def field(self, i):
        if i not in self.fields:
            self.fields[i] = self.trace(i)
        return self.fields[i]

    def __call__(self, i, radius):
        chord, gate = self.field(i)
        inside = (chord < radius) & (gate > 0)
        check(inside.sum() >= 4, "同侧作用点不足，请扩大半径或另选位置")
        return np.where(inside, radius - (radius - chord) * gate, np.inf)
