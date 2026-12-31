# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Edge projections on an open rectangular chart, with hard attachment rows."""

import numpy as np

from .core import check
from .locks import count
from .routes import number, vec


def spectrum(n, pin):
    # Drop the fixed columns of the first-difference operator before diagonalising.
    # This pins displacements to zero, even when a boundary moves in the input pose.
    d = np.diff(np.eye(n), axis=0)[:, pin:]
    return np.linalg.eigh(d.T @ d)


def length(edges):
    dist = np.linalg.norm(edges, axis=2, keepdims=True)
    check(float(dist.min()) > 1.0e-7, "松弛布面有重合边")
    return dist


def strain(c, p):
    values = c.distortion(p) - 1.0
    high = int(np.argmax(abs(values)))
    return dict(
        峰值=float(abs(values[high])),
        均方根=float(np.sqrt(np.mean(values * values))),
        边=c.edges[high].tolist(),
        相对边长=float(values[high] + 1.0),
    )


class Relax:
    """Refit local edge lengths using separable solves of a regularised grid Laplacian.

    No scene or collision assumptions. x is along rows, y follows columns.
    Each global step solves for a displacement d from the target, minimising
    weighted edge errors plus hold |d|² and smooth |L d|² in the free rows.
    """

    def __init__(self, cloth, settings):
        check(
            type(settings) is dict
            and settings.keys() <= {"保护行", "迭代", "横向权重", "保形", "平滑", "应变上限", "位移上限mm"},
            "松弛参数无效",
        )
        check(len(cloth.idx) == 1 and not cloth.seams, "松弛仅适用无缝单片")
        self.c = cloth
        self.idx = idx = next(iter(cloth.idx.values()))
        rows, cols = idx.shape
        check(rows <= 256 and cols <= 256 and idx.size == cloth.n, "松弛的单边上限是 256 点")
        fixed = cloth.pin[idx]
        minimum = int(fixed.all(1).sum())
        check(
            np.all(fixed[:minimum]) and not fixed[minimum:].any() and minimum < rows,
            "需要连续固定行和自由行",
        )
        self.n = n = count(settings.get("保护行", max(1, minimum)), max(1, minimum), rows - 1, "保护行")
        self.steps = count(settings.get("迭代", 32), 1, 160, "迭代")
        self.weight = number(settings.get("横向权重", 2.0), 0.01, 100.0, "横向权重")
        smooth = number(settings.get("平滑", 0.002), 0.0, 10.0, "平滑")
        hold = number(settings.get("保形", 0.001), 0.000001, 10.0, "保形")
        self.limit = number(settings.get("应变上限", 0.25), 0.00001, 2.0, "应变上限")
        self.radius = number(settings.get("位移上限mm", 1000.0), 0.000001, 1.0e5, "位移上限mm")
        rest = cloth.rest[idx]
        self.dx = length(np.diff(rest, axis=1))
        self.dy = length(np.diff(rest, axis=0))
        wx, self.x = spectrum(cols, 0)
        wy, self.y = spectrum(rows, n)
        lap = wx[None, :] * self.weight + wy[:, None]
        self.den = lap + hold + smooth * lap**2

    def solve(self, target):
        """Return a new inner surface. Never write through to input or rest arrays."""
        goal = np.asarray(target, dtype=float)
        check(
            goal.shape == self.c.rest.shape and np.isfinite(goal).all() and np.max(abs(goal)) <= 2.0e5,
            "需要有限、同点序的内面坐标",
        )
        self.c.shell(goal)
        ref = goal[self.idx]
        p = ref.copy()
        n = self.n
        base_x = np.diff(ref, axis=1)
        base_y = np.diff(ref, axis=0)
        before = strain(self.c, goal)
        for _ in range(self.steps if before["峰值"] > 1.0e-12 else 0):
            dx = np.diff(p, axis=1)
            dy = np.diff(p, axis=0)
            x = (dx * (self.dx / length(dx)) - base_x) * self.weight
            y = dy * (self.dy / length(dy)) - base_y
            b = np.zeros_like(p)
            b[:, 1:] += x
            b[:, :-1] -= x
            b[1:] += y
            b[:-1] -= y
            rhs = self.y.T @ b[n:].transpose(2, 0, 1) @ self.x
            move = self.y @ (rhs / self.den) @ self.x.T
            p[n:] = ref[n:] + move.transpose(1, 2, 0)
        q = np.empty_like(goal)
        q[self.idx] = p
        after = strain(self.c, q)
        distance = float(np.linalg.norm(q - goal, axis=1).max())
        check(
            np.array_equal(p[:n], ref[:n]) and np.array_equal(q[self.c.pin], goal[self.c.pin]), "保护行漂移"
        )
        check(distance <= self.radius + 1.0e-9, f"松弛位移 {distance:.6f} mm 超过上限 {self.radius}")
        check(
            after["峰值"] <= self.limit + 1.0e-8,
            f"松弛后边长应变 {after['峰值']:.6f} 超过上限 {self.limit}",
        )
        self.c.shell(q)
        return q, dict(
            原始=before, 结果=after, 位移峰值mm=distance, 保护行=n, 固定峰差mm=0.0, 迭代上限=self.steps
        )


def fit(old, changed):
    """Allow a static guide edit only when both the peak and RMS strain improve."""
    from .cloth import Cloth

    base = Cloth(old)
    target = Cloth(changed)
    check(
        base.idx.keys() == target.idx.keys()
        and np.array_equal(base.q, target.q)
        and np.array_equal(base.pin, target.pin)
        and np.array_equal(base.rest[base.pin], target.rest[base.pin]),
        "拓扑或固定行变化",
    )
    q, stats = Relax(base, {}).solve(target.rest)
    check(
        all(stats["结果"][k] < stats["原始"][k] - 1.0e-9 for k in ("峰值", "均方根")),
        "未同时改善峰值与均方根，保留现状",
    )
    delta = q - target.plain
    offsets = [[int(i), *delta[i].tolist()] for i in np.flatnonzero((delta != 0).any(1))]
    data = dict(changed, 修正mm=offsets)
    obj = Cloth(data)
    check(abs(obj.rest - q).max() < 1.0e-8, "静态松弛重建不符")
    return obj, data, stats


def sample(cloth, raw):
    check(
        set(raw) == {"松弛", "帧"} and type(raw["帧"]) is list and 2 <= len(raw["帧"]) <= 1200,
        "松弛时间轴需要 2–1200 个同序内面帧",
    )
    solver = Relax(cloth, raw["松弛"])
    count_frames = len(raw["帧"])
    rows, cols = solver.idx.shape
    check(
        count_frames * len(cloth.skin) <= 4000000
        and count_frames * cloth.n * solver.steps * (rows + cols) <= 1800000000,
        "松弛超预算，请减少密度、帧数或迭代",
    )
    seq = []
    logs = []
    for i, row in enumerate(raw["帧"], 1):
        try:
            check(
                type(row) is dict
                and set(row) == {"内面mm"}
                and type(row["内面mm"]) is list
                and len(row["内面mm"]) == cloth.n,
                "每帧须给出全部内面mm 点",
            )
            goal = np.array([vec(p, 3, 2.0e5, "内面mm") for p in row["内面mm"]])
            p, stats = solver.solve(goal)
            logs.append(dict(帧=i, **stats))
            seq.append(cloth.shell(p))
        except ValueError as exc:
            raise ValueError(f"第 {i} 帧 {exc}") from exc
    return np.stack(seq), dict(
        帧数=len(seq),
        保护行=solver.n,
        固定峰差mm=0.0,
        原始应变峰值=max(v["原始"]["峰值"] for v in logs),
        应变峰值=max(v["结果"]["峰值"] for v in logs),
        松弛峰移mm=max(v["位移峰值mm"] for v in logs),
        首尾峰差mm=float(np.max(abs(seq[0] - seq[-1]))),
        分帧=logs,
    )
