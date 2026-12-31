# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Triangle-interior, edge and vertex contacts against moving obstacle spheres."""

import numpy as np

from .cloth import dot
from .core import check


def closest(abc, point):
    """Closest Cartesian and barycentric point on each triangle, including outside its prism."""
    a, b, c = abc.transpose(1, 0, 2)
    e = b - a
    f = c - a
    n = np.cross(e, f)
    det = dot(n, n)
    check(det.min() > 1.0e-20, "碰撞面退化")
    r = point - a
    v = dot(np.cross(r, f), n) / det
    w = dot(np.cross(e, r), n) / det
    weights = np.column_stack([1 - v - w, v, w])
    outside = np.flatnonzero(weights.min(1) < 0.0)
    if outside.size:
        start = abc[outside]
        edge = np.roll(start, -1, axis=1) - start
        u = np.clip(dot(point - start, edge) / dot(edge, edge), 0.0, 1.0)
        delta = start - point + edge * u[:, :, None]
        k = dot(delta, delta).argmin(1)
        first = u[np.arange(len(k)), k]
        weights[outside] = 0.0
        weights[outside, k] = 1.0 - first
        weights[outside, (k + 1) % 3] = first
    return np.einsum("ij,ijk->ik", weights, abc), weights


class Spheres:
    """Use both possible diagonals of the inner quads, with an envelope for the whole thickness."""

    def __init__(self, cloth, extra):
        self.radius = cloth.thickness + extra
        self.f = cloth.q[:, [[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        self.free = ~cloth.pin
        self.minimum = None

    def push(self, p, balls, *, measure=False):
        if not len(balls):
            return False
        moved = False
        self.minimum = None
        for ball in balls:
            origin = ball[:3]
            r = ball[3] + self.radius
            xx = p[self.f]
            if measure:
                selected = self.f
            else:
                low = xx.min(1)
                high = xx.max(1)
                diff = np.maximum(np.maximum(low - origin, origin - high), 0.0)
                selected = self.f[dot(diff, diff) < r * r]
                if not len(selected):
                    continue
                xx = p[selected]
            near, bary = closest(xx, origin)
            shift = near - origin
            d = np.linalg.norm(shift, axis=1)
            gap = d - r
            if measure:
                self.minimum = min(self.minimum if self.minimum is not None else np.inf, float(gap.min()))
                check(gap.min() >= -1.0e-6, f"球面余隙不足，仍侵入 {-gap.min():.6g} mm")
                continue
            ids = np.flatnonzero(gap < -2.0e-7)
            if not len(ids):
                continue
            check(d[ids].min() > 1.0e-7, "碰撞中心在布面，无法确定推出方向")
            tri = selected[ids]
            weight = bary[ids] * self.free[tri]
            denom = dot(weight, weight)
            check(denom.min() > 1.0e-10, "障碍球与固定区冲突")
            move = shift[ids] * ((0.00005 - gap[ids]) / d[ids])[:, None]
            # Select the deepest correction per vertex, avoiding multiplication by valence.
            importance = (-gap[ids])[:, None] * weight
            active = importance > 0
            index = tri[active]
            order = np.argsort(-importance[active], kind="stable")
            chosen, first = np.unique(index[order], return_index=True)
            update = (weight / denom[:, None])[:, :, None] * move[:, None, :]
            p[chosen] += update[active][order[first]]
            moved = True
        return moved
