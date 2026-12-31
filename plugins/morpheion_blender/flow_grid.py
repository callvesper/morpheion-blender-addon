# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Small trilinear control grids. Row order matches Blender Lattice U, then V, then W."""

import numpy as np

from .core import check
from .jet import ease
from .locks import count
from .pose import matrices
from .routes import number, vec


class Grid:
    def __init__(self, lo, hi, shape):
        a = np.asarray(vec(lo, 3, 1e5, "格架最小值"))
        b = np.asarray(vec(hi, 3, 1e5, "格架最大值"))
        check((b - a >= 0.1).all(), "格架范围无效")
        check(type(shape) in (tuple, list) and len(shape) == 3, "需要格点数 [U,V,W]")
        n = np.array([count(k, 2, 64, "格点数") for k in shape])
        check(n.prod() <= 32000, "格架总数超过 32000 点")
        self.shape = n
        self.step = (b - a) / (n - 1)
        self.lo, self.hi = a, b
        w, v, u = np.meshgrid(
            *(np.linspace(x, y, z) for x, y, z in zip(a[::-1], b[::-1], n[::-1])), indexing="ij"
        )
        self.rest = np.column_stack([m.ravel() for m in (u, v, w)])
        self.center = (a + b) * 0.5

    def weights(self, points):
        p = np.asarray(points, dtype=float)
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and len(p) > 0
            and (p >= self.lo - 1e-6).all()
            and (p <= self.hi + 1e-6).all(),
            "待测点超出格架范围",
        )
        coord = np.clip((p - self.lo) / self.step, 0, self.shape - 1.0)
        low = np.minimum(coord.astype(int), self.shape - 2)
        f = coord - low
        u, v, _ = self.shape
        stride = np.array([1, u, u * v])
        offsets = np.indices((2, 2, 2)).reshape(3, 8).T
        ids = (low @ stride)[:, None] + (offsets @ stride)[None, :]
        weights = np.ones((len(p), 8))
        for j in range(3):
            weights *= np.where(offsets[:, j], f[:, j, None], 1.0 - f[:, j, None])
        return ids, weights

    def at(self, controls, weights):
        idx, values = weights
        points = np.asarray(controls)
        check(points.shape == self.rest.shape and np.isfinite(points).all(), "格架控制点不完整")
        return np.einsum("ij,ijk->ik", values, points[idx])

    def check(self, frames):
        # Exact derivatives at the eight corners of each cell. Detect sampled folds.
        seq = np.asarray(frames, dtype=float)
        check(
            seq.ndim == 3 and seq.shape[1:] == self.rest.shape and len(seq) > 0 and np.isfinite(seq).all(),
            "格架序列异常",
        )
        floor = float("inf")
        for a in seq:
            q = a.reshape(*self.shape[::-1], 3)
            x, y, z = [np.diff(q, axis=2 - i) / self.step[i] for i in range(3)]
            for h, v, u in np.ndindex(2, 2, 2):
                H, V, U = (slice(i, None if i else -1) for i in (h, v, u))
                det = np.einsum("...k,...k->...", np.cross(x[H, V], y[H, :, U]), z[:, V, U])
                floor = min(floor, float(det.min()))
        check(floor > 0.015, "控制格角点翻折或压缩过度")
        return floor


def apply(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def inverse(m, p):
    return (p - m[:3, 3]) @ m[:3, :3]


def transform(seq):
    a = np.asarray(seq, dtype=float)
    check(
        a.ndim == 3
        and a.shape[1:] == (4, 4)
        and np.isfinite(a).all()
        and np.allclose(a[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0)
        and np.max(abs(np.linalg.det(a[:, :3, :3]) - 1.0)) < 1e-5
        and np.max(abs(a[:, :3, :3].transpose(0, 2, 1) @ a[:, :3, :3] - np.eye(3))) < 1e-5,
        "格架随动需要刚性变换",
    )
    return a


def suspend(grid, roots, goals, fixed, transition, lag, return_frames=0):
    """World space spring lag, expressed back in the moving anchor's rest coordinates."""
    points = grid.rest
    anchors = transform(roots)
    targets = np.asarray(goals, float)
    check(targets.shape == (len(anchors), len(points), 3) and np.isfinite(targets).all(), "随动目标有误")
    check(
        grid.lo[2] <= fixed <= grid.hi[2]
        and transition > 0.0
        and 0 <= lag <= 1.0
        and len(anchors) > return_frames >= 0,
        "固定高度、过渡、滞后或尾帧范围有误",
    )
    z = points[:, 2, None]
    grip = ease((fixed - z) / transition)
    length = np.clip((fixed - z) / max(1e-6, fixed - grid.lo[2]), 0.0, 1.0)
    gain = (0.12 + 0.88 * length) * lag
    d = 0.44 + 0.23 * length
    speed = 0.44 - 0.225 * length
    pos = targets[0].copy()
    velocity = np.zeros_like(points)
    seq = []
    peak = error = 0.0
    for i, (anchor, goal) in enumerate(zip(anchors, targets)):
        if i:
            velocity = d * velocity + speed * (goal - pos)
            pos += velocity
        impact = (pos - goal) * gain
        if return_frames:
            impact *= ease((len(anchors) - 1 - i) / return_frames)
        parent = apply(anchor, points)
        actual = parent + grip * (goal + impact - parent)
        q = inverse(anchor, actual)
        q[(z >= fixed).ravel()] = points[(z >= fixed).ravel()]
        seq.append(q)
        peak = max(peak, float(np.linalg.norm(impact * grip, axis=1).max()))
        error = max(error, float(np.max(abs(apply(anchor, q) - actual))))
    floor = grid.check(seq)
    return np.array(seq), dict(
        帧数=len(seq),
        格点数=len(points),
        滞后峰值mm=round(peak, 6),
        单元角点行列式下限=round(floor, 6),
        回算峰差mm=round(error, 9),
        固定区格点数=int((z >= fixed).sum()),
        收尾帧=return_frames,
    )


def coverage(grid, layers, fixed):
    levels = grid.rest[:, 2]
    lowest = levels[levels >= fixed].min()
    amount = 0
    for group in layers.values():
        for t in group:
            grid.weights(t.points)
            n = 1 + (t.pin - 1) * t.steps
            check(
                t.rings[:n, :, 2].min() >= lowest - 1.0e-7,
                f"{t.name} 的固定段超出固定格点范围，请降低固定高度或加密格架",
            )
            amount += n * t.cols
    return dict(固定段点数=amount, 固定格面高度mm=float(lowest))


def rigged(grid, roots, seq):
    return np.array([apply(r, q) for r, q in zip(roots, seq, strict=True)])


def plan(raw):
    check(
        type(raw) is dict
        and {"范围mm", "格点", "固定高度mm", "过渡mm", "帧"}
        <= set(raw)
        <= {"范围mm", "格点", "固定高度mm", "过渡mm", "帧", "滞后", "收尾帧", "旋心mm"},
        "格架配方字段错误",
    )
    box = raw["范围mm"]
    check(type(box) is list and len(box) == 2, "范围需给两个角点")
    grid = Grid(*box, raw["格点"])
    fixed = number(raw["固定高度mm"], grid.lo[-1], grid.hi[-1], "固定高度")
    height = number(raw["过渡mm"], 0.1, 1e5, "过渡")
    follow = number(raw.get("滞后", 0.86), 0, 1, "滞后")
    frames = raw["帧"]
    check(
        type(frames) is list and 2 <= len(frames) <= 1200 and len(frames) * len(grid.rest) <= 2_000_000,
        "帧数 2–1200，最多 200 万格点帧",
    )
    end = count(raw.get("收尾帧", 0), 0, len(frames) - 1, "收尾帧")
    center = np.asarray(vec(raw.get("旋心mm", [0, 0, 0]), 3, 1e5, "旋心mm"))

    def matrix(row):
        check(type(row) is dict and set(row) <= {"旋转度", "位移mm"}, "仅支持旋转度和位移mm")
        m = np.eye(4)
        m[:3, :3] = matrices(vec(row.get("旋转度", [0, 0, 0]), 3, 3600, "旋转度"))
        m[:3, 3] = center - m[:3, :3] @ center + vec(row.get("位移mm", [0, 0, 0]), 3, 1e5, "位移mm")
        return m

    roots, goals = [], []
    for f in frames:
        check(type(f) is dict and {"根"} <= set(f) <= {"根", "目标"}, "每帧需要根变换")
        roots.append(matrix(f["根"]))
        goals.append(apply(matrix(f.get("目标", f["根"])), grid.rest))
    seq, report = suspend(grid, roots, goals, fixed, height, follow, end)
    return grid, np.array(roots), seq, report
