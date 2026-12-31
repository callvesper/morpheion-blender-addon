# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Outermost cross-sections on an explicit carrier. Misses stay visible for the caller to resolve."""

import numpy as np

from .core import check
from .sweep import normalized


class Rings:
    """Angles are in radians, positive around axis, measured from the first ray."""

    def __init__(self, origin, axis, forward, heights, columns):
        self.origin = np.array(origin, float)
        self.axis = normalized(np.array(axis, float), "截面轴无效")
        u = np.array(forward, float)
        check(
            all(x.shape == (3,) and np.isfinite(x).all() for x in (self.origin, self.axis, u)),
            "轴、首射线和原点应为三维坐标",
        )
        self.u = normalized(u - self.axis * (u @ self.axis), "截面首射线与轴平行")
        self.v = np.cross(self.axis, self.u)
        self.z = np.asarray(heights, float)
        check(
            self.z.ndim == 1
            and len(self.z) >= 2
            and np.isfinite(self.z).all()
            and (np.diff(self.z) > 1.0e-6).all(),
            "截面高度应递增",
        )
        check(
            type(columns) is int and 6 <= columns <= 4096 and columns * len(self.z) <= 2000000,
            "每圈 6–4096 点，最多 200 万条射线",
        )
        self.cols = columns
        self.angles = 2 * np.pi * np.arange(columns) / columns

    def directions(self, angles):
        a = np.asarray(angles, float)[..., None]
        return self.u * np.cos(a) + self.v * np.sin(a)

    def measure(self, surface, radius):
        check(np.isfinite(radius) and radius > 0.0, "射线长度应为正数")
        directions = self.directions(self.angles)
        result = np.full((len(self.z), self.cols), np.nan)
        for i, z in enumerate(self.z):
            points = self.origin + z * self.axis + radius * directions
            for j, (p, d) in enumerate(zip(points, -directions)):
                _, _, index, length = surface.tree.ray_cast(p, d, radius)
                if index is not None:
                    result[i, j] = radius - length
        return result

    def sample(self, table, height, angle):
        check(table.shape == (len(self.z), self.cols), "截面表形状不符")
        z, a = np.broadcast_arrays(height, angle)
        check(np.all((z >= self.z[0]) & (z <= self.z[-1])) and np.isfinite(a).all(), "查询越过截面范围")
        i = np.clip(np.searchsorted(self.z, z) - 1, 0, len(self.z) - 2)
        v = (z - self.z[i]) / (self.z[i + 1] - self.z[i])
        column = np.remainder(a, 2 * np.pi) * (self.cols / (2 * np.pi))
        j = np.floor(column).astype(int)
        u = column - j

        def row(k):
            return table[k, j % self.cols] * (1.0 - u) + table[k, (j + 1) % self.cols] * u

        result = row(i) * (1.0 - v) + row(i + 1) * v
        check(np.isfinite(result).all(), "查询窗口中有未命中的射线，需另给明确支撑")
        return result

    def xyz(self, height, angle, radius):
        z, a, r = np.broadcast_arrays(height, angle, radius)
        check(np.all(r > 0) and all(np.isfinite(x).all() for x in (z, a, r)), "圆周半径或位置无效")
        return self.origin + z[..., None] * self.axis + r[..., None] * self.directions(a)


def tension(values, axial, angular, passes=2):
    """Smallest radially majorizing field with bounded slope per sample, then smooth the corners."""
    check(
        values.ndim == 2 and np.isfinite(values).all() and min(values.shape) >= 2,
        "张力计算需要完整的径向截面表",
    )
    v = values.astype(float, copy=True)
    h, w = v.shape
    check(
        type(passes) is int
        and 0 <= passes <= 256
        and np.all(np.isfinite([axial, angular]))
        and min(axial, angular) > 0.0,
        "轴向和周向的单步落差需是正数",
    )

    # A pair of linear scans gives the exact axial majorant. Extend one full lap on either side.
    def bound(p, step):
        for k in range(1, len(p)):
            np.maximum(p[k], p[k - 1] - step, out=p[k])
        for k in range(len(p) - 2, -1, -1):
            np.maximum(p[k], p[k + 1] - step, out=p[k])

    bound(v, axial)
    loop = np.concatenate([v.T] * 3)
    bound(loop, angular)
    v = loop[w : w * 2].T.copy()
    for _ in range(passes):
        v[1:-1] = 0.25 * (v[2:] + 2.0 * v[1:-1] + v[:-2])
        v = 0.25 * (np.roll(v, 1, 1) + 2.0 * v + np.roll(v, -1, 1))
        np.maximum(v, values, out=v)
    return v
