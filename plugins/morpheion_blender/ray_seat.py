# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Absolute orthographic attachment on explicit triangles with material barycentrics."""

import numpy as np

from .core import check
from .material_error import cross


class RaySeat:
    def __init__(self, vertices, triangles, horizontal, vertical, forward):
        p = np.asarray(vertices, dtype=float)
        f = np.asarray(triangles)
        self.axes = np.array([horizontal, vertical, forward], float)
        check(
            self.axes.shape == (3, 3)
            and np.allclose(self.axes @ self.axes.T, np.eye(3), atol=1e-9, rtol=0),
            "投影基应正交归一",
        )
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and np.isfinite(p).all()
            and f.ndim == 2
            and f.shape[1] == 3
            and f.size
            and f.dtype.kind in "iu"
            and f.min() >= 0
            and f.max() < len(p),
            "显式三角形或顶点无效",
        )
        xyz = (p @ self.axes.T)[f]
        a, b, c = xyz[:, :, :2].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = cross(u, v)
        use = abs(det) > 1e-12
        self.faces = f[use]
        self.anchor = a[use]
        self.u = u[use] / det[use, None]
        self.v = v[use] / det[use, None]
        self.z = xyz[use, :, 2]
        self.lo = xyz[use, :, :2].min(1)
        self.hi = xyz[use, :, :2].max(1)
        self.count = len(p)

    def point(self, xy):
        x, y = xy
        m = np.flatnonzero(
            (self.lo[:, 0] <= x + 1e-9)
            & (self.hi[:, 0] >= x - 1e-9)
            & (self.lo[:, 1] <= y + 1e-9)
            & (self.hi[:, 1] >= y - 1e-9)
        )
        delta = np.asarray(xy) - self.anchor[m]
        t = cross(delta, self.v[m])
        s = cross(self.u[m], delta)
        weights = np.column_stack([1.0 - t - s, t, s])
        good = np.flatnonzero((weights >= -1.0e-8).all(1))
        check(len(good) > 0, f"投影 ({x:.4f}, {y:.4f}) 未命中")
        pick = good[np.sum(self.z[m[good]] * weights[good], axis=1).argmin()]
        return self.faces[m[pick]], weights[pick]

    def bind(self, xy):
        rows = [self.point(row) for row in xy]
        check(rows, "未给出附着点")
        ids, weight = map(np.array, zip(*rows))

        def evaluate(vertices):
            arr = np.asarray(vertices)
            check(arr.shape == (self.count, 3), "附着表面点数改变")
            return np.einsum("ij,ijk->ik", weight, arr[ids])

        return evaluate
