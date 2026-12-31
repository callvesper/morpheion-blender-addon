# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Broad motion transfer and one-sided contact correction for flexible fields."""

import numpy as np

from .cloth_fit import Seat, nearest
from .core import check
from .flow_grid import Grid


class Scatter:
    """Scatter a vector field onto a regular grid, then interpolate it back to the same samples."""

    def __init__(self, p, width):
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and np.isfinite(p).all()
            and len(p) > 0
            and np.isfinite(width)
            and 0.001 < width < 1.0e4,
            "平滑点和尺度无效",
        )
        center = (p.min(0) + p.max(0)) * 0.5
        size = np.ceil(np.ptp(p, axis=0) / width + 2.0).astype(int) // 2 + 1
        self.grid = Grid(
            (center - size * width).tolist(), (center + size * width).tolist(), (2 * size + 1).tolist()
        )
        self.index, self.weights = self.grid.weights(p)
        self.norm = np.maximum(
            1e-12,
            np.bincount(self.index.ravel(), weights=self.weights.ravel(), minlength=len(self.grid.rest)),
        )

    def at(self, delta):
        check(delta.shape == (len(self.index), 3), "位移数组与取样区不匹配")
        table = np.column_stack(
            [
                np.bincount(
                    self.index.ravel(),
                    weights=(self.weights * x[:, None]).ravel(),
                    minlength=len(self.norm),
                )
                / self.norm
                for x in delta.T
            ]
        )
        return self.grid.at(table, (self.index, self.weights))


class SlidingSeat:
    """Interpolate differences from a moving scaffold, so rigid turns are not averaged away."""

    def __init__(self, surface, points, width):
        self.seat = Seat(surface, points)
        self.mix = Scatter(points, width)

    def at(self, vertices, scaffold, gain):
        check(
            np.isfinite(gain).all() and np.all((np.asarray(gain) >= 0.0) & (np.asarray(gain) <= 1.0)),
            "随动比例应为 0 到 1",
        )
        base = self.seat.at(vertices)
        check(scaffold.shape == base.shape, "支架需逐点给出")
        return scaffold + gain * self.mix.at(base - scaffold)


def pressure(rest, goal, surface, gap, radius, free=None):
    """Push outward at the largest pressure, on a compact rest-space kernel, then query again.
    The result constrains samples. It still needs a triangle and self-contact check after thickening.
    """
    check(
        rest.shape == goal.shape
        and rest.ndim == 2
        and rest.shape[1] == 3
        and len(rest)
        and np.isfinite(rest).all()
        and np.isfinite(goal).all()
        and np.isfinite(radius)
        and radius > 0.0
        and np.isfinite(gap)
        and gap >= 0.0,
        "避让范围、目标或距离无效",
    )
    mask = np.ones((len(rest), 1)) if free is None else np.asarray(free, float).reshape(-1, 1)
    check(mask.shape == (len(rest), 1) and np.all((mask >= 0) & (mask <= 1)), "自由权重须逐点给出")
    moved = goal.copy()
    total = 0
    for n in range(6):
        _, normal, _, d = nearest(surface.tree, moved)
        active = np.flatnonzero(d < gap - 1.0e-4)
        if not len(active):
            return moved, dict(
                最小有向距mm=float(d.min()),
                轮数=n,
                推移次数=total,
                峰移mm=float(np.linalg.norm(moved - goal, axis=1).max()),
            )
        check(n < 5, "多面避让冲突，请调整引导或缩小扩散范围")
        check(mask[active].min() >= 1.0e-3, "低于余隙的样点落在固定区")
        x = rest[active]
        y = normal[active]
        depth = gap - d[active] + 0.015
        for _ in range(32):
            k = depth.argmax()
            if depth[k] <= 1.0e-5:
                break
            vector = y[k] * (depth[k] / mask[active[k], 0])
            weight = mask * np.maximum(0.0, 1.0 - ((rest - x[k]) ** 2).sum(1)[:, None] / radius**2) ** 3
            moved += vector * weight
            depth -= (y @ vector) * weight[active, 0]
            total += 1
    raise ValueError("未能得到有效的避让状态")
