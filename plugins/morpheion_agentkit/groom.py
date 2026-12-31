# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Order-preserving cross-section edits in a lock's undeformed local frame, in millimetres."""

import numpy as np

from .bend_probe import Window
from .core import check
from .locks import count, label
from .pose import stamp
from .routes import number, vec


def axis(v):
    a = np.asarray(vec(v, 3, 1.0e5, "方向"), float)
    d = np.linalg.norm(a)
    check(d > 1.0e-7, "需要非零方向")
    return a / d


class Profile:
    """Monotone cubic Hermite pieces. Endpoints extend as constants, with a zero end slope."""

    def __init__(self, rows, limits):
        check(type(rows) is list and 2 <= len(rows) <= 128, "曲线需要 2–128 站")
        a = np.array([vec(r, 2, 1.0e6, "截面站和数值") for r in rows])
        t, x = self.t, self.x = a[:, 0], a[:, 1]
        check(
            np.all(np.diff(t) > 1.0e-4) and limits[0] <= x.min() and x.max() <= limits[1],
            "站位需递增，数值超界或含重站",
        )
        m = self.m = np.zeros_like(x)
        slope = np.diff(x) / np.diff(t)
        same = slope[1:] * slope[:-1] > 0.0
        m[1:-1][same] = 2.0 / (1.0 / slope[:-1][same] + 1.0 / slope[1:][same])
        # Derivative along a cubic segment is a quadratic in normalised distance.
        b = 6.0 * slope - 4.0 * m[:-1] - 2.0 * m[1:]
        a = -6.0 * slope + 3.0 * (m[:-1] + m[1:])
        peak = -0.5 * np.divide(b, a, out=np.zeros_like(b), where=abs(a) > 1.0e-15)
        z = np.clip(peak, 0, 1)
        d = np.r_[m, m[:-1] + (a * z + b) * z]
        self.derivatives = float(d.min()), float(d.max())

    def __call__(self, v):
        t = self.t
        k = np.clip(np.searchsorted(t, v) - 1, 0, len(t) - 2)
        h = t[k + 1] - t[k]
        f = np.clip((v - t[k]) / h, 0, 1)
        return (
            self.x[k]
            + f * f * (3.0 - 2.0 * f) * (self.x[k + 1] - self.x[k])
            + f * (1.0 - f) * h * ((1.0 - f) * self.m[k] - f * self.m[k + 1])
        )


def names(seq):
    check(type(seq) is list and len(seq) <= 4096, "请列出明确的发束名")
    return [label(k) for k in seq]


class Sweep:
    def __init__(self, raw, gain):
        required = {"名称", "主束", "测轴", "方向", "位移mm"}
        check(
            type(raw) is dict and required <= set(raw) <= required | {"随束", "遮罩", "收幅"},
            "梳理组需要名称、主束、测轴、方向和位移表",
        )
        self.name = label(raw["名称"])
        self.anchors = names(raw["主束"])
        self.follow = names(raw.get("随束", []))
        self.members = self.anchors + self.follow
        check(self.anchors and len(set(self.members)) == len(self.members), "主束为空或重复点名")
        self.axis = axis(raw["测轴"])
        front = axis(raw["方向"])
        check(abs(front @ self.axis) < 1.0e-6, "梳理方向应与测轴垂直")
        self.cross = np.cross(front, self.axis)
        self.cross /= np.linalg.norm(self.cross)
        self.front = np.cross(self.axis, self.cross)
        self.profile = Profile(raw["位移mm"], (-5000.0, 5000.0))
        self.gain = gain
        self.gate = None
        self.minimum = 1.0
        if "遮罩" in raw:
            self.gate = Profile(raw["遮罩"], (0.0, 1.0))
            bounds = np.outer(self.gate.derivatives, self.profile.x)
            self.minimum = 1.0 + gain * float(bounds.min())
            check(self.minimum > 0.05, "遮罩和位移会压扁或颠倒前后层次")
        self.width = None
        if "收幅" in raw:
            check(type(raw["收幅"]) is list, "收幅需要测轴站位、横向中心和宽度倍率")
            rows = [vec(r, 3, 1.0e6, "收幅站") for r in raw["收幅"]]
            self.mid = Profile([[s, m] for s, m, _ in rows], (-1.0e6, 1.0e6))
            self.width = Profile([[s, w] for s, _, w in rows], (0.05, 5.0))
            check(1.0 + gain * (self.width.x.min() - 1.0) > 0.02, "倍率使收幅翻转")

    def shift(self, points):
        p = np.asarray(points, float)
        check(p.ndim == 2 and p.shape[1] == 3 and len(p) > 0 and np.isfinite(p).all(), "需要有限的三维点表")
        s = p @ self.axis
        weight = self.gain if self.gate is None else self.gain * self.gate(p @ self.front)
        delta = (weight * self.profile(s))[:, None] * self.front
        if self.width is not None:
            dx = (p @ self.cross - self.mid(s)) * (self.width(s) - 1.0) * weight
            delta += dx[:, None] * self.cross
        check(np.isfinite(delta).all(), "梳理位移异常")
        return delta


def settings(rows):
    check(type(rows) is list and len(rows) <= 96, "最多指定 96 个层次检查")
    used = set()
    for row in rows:
        keys = {"名称", "前束", "后层", "方向"}
        check(
            type(row) is dict
            and keys <= set(row) <= keys | {"环段", "遮挡上限", "命中下限", "后束", "夹露上限"},
            "层次表需指定名称、前束、后层和方向",
        )
        name = label(row["名称"])
        check(name not in used, "层次检查重名")
        used.add(name)
        label(row["前束"])
        axis(row["方向"])
        back = row["后层"]
        check(
            type(back) is list and 1 <= len(back) <= 64 and len(set(label(x) for x in back)) == len(back),
            "后层需要不同对象名",
        )
        if "后束" in row:
            filt = row["后束"]
            check(type(filt) is dict and filt and set(filt) <= set(back), "后束表的键必须是后层对象名")
            for included in filt.values():
                wanted = names(included)
                check(
                    wanted and len(set(wanted)) == len(wanted) and row["前束"] not in wanted,
                    "后束名重复、为空或含前束",
                )
        for k in ["遮挡上限", "命中下限", "夹露上限"]:
            if k in row:
                count(row[k], 0, 10000, k)
        if "环段" in row:
            r = row["环段"]
            check(type(r) is list and len(r) == 2, "环段需要起止环号")
            count(r[1], count(r[0], 0, 9999, "起环"), 9999, "止环")
    return rows


class Plan:
    def __init__(self, recipe):
        keys = {"名称", "组", "限移mm", "主伸缩范围"}
        check(
            type(recipe) is dict
            and keys <= set(recipe) <= keys | {"强度", "层次"}
            and type(recipe["组"]) is list
            and 1 <= len(recipe["组"]) <= 128,
            "梳理表需要名称、组、限移和主伸缩范围",
        )
        self.name = label(recipe["名称"])
        self.gain = number(recipe.get("强度", 1.0), 0.001, 2.0, "强度")
        self.limit = number(recipe["限移mm"], 0.001, 5000.0, "限移mm")
        self.lo, self.hi = vec(recipe["主伸缩范围"], 2, 20.0, "主伸缩范围")
        check(0.01 <= self.lo < 1.0 < self.hi, "主伸缩范围应包含 1")
        from .groom_along import Along

        self.groups = [
            Along(g, self.gain) if isinstance(g, dict) and "沿束" in g else Sweep(g, self.gain)
            for g in recipe["组"]
        ]
        self.paths = [g for g in self.groups if isinstance(g, Along)]
        self.bound = {}
        check(len(set(g.name for g in self.groups)) == len(self.groups), "组名重复")
        self.members = {k: g for g in self.groups for k in g.members}
        check(
            len(self.members) == sum(len(g.members) for g in self.groups) <= 4096, "束名重复或总数超过 4096"
        )
        self.sensors = settings(recipe.get("层次", []))
        self.digest = stamp(recipe)

    def bind(self, locks):
        self.bound = {}
        by = {l.name: l for l in locks}
        check(
            len(by) == len(locks) and all(k in by for path in self.paths for k in path.members),
            "缺少弧长成员或束名重复",
        )
        self.bound = {k: t for group in self.paths for k, t in group.bind(by).items()}
        return self

    def offsets(self, ranges, points):
        p = np.asarray(points, float)
        delta = np.zeros_like(p)
        roots = 0
        for name, (start, end, fixed) in ranges.items():
            g = self.members.get(name)
            if g is not None:
                check(not self.paths or self.bound, "需先用原始发层绑定沿束控制")
                d = self.bound.get(name, g).shift(p[start:end])
                if name in g.anchors:
                    check(fixed > 0 and not np.any(d[:fixed]), "主束固定根段有位移 " + name)
                    roots += fixed
                delta[start:end] = d
        length = np.linalg.norm(delta, axis=1)
        i = int(length.argmax())
        check(length[i] <= self.limit + 1.0e-9, "梳理超出限移")
        return delta, dict(
            点数=len(p),
            固定根点=roots,
            峰移mm=float(length[i]),
            峰点=i,
            移动点数=int(np.count_nonzero(length)),
        )

    def measure(self, p, q, f):
        check(p.shape == q.shape and np.isfinite(q).all(), "修改前后网格点表不同")
        active = np.any(q != p, axis=1)
        window = np.asarray(f)[active[f].any(axis=1)]
        if not len(window):
            return dict(三角数=0, 最短主伸缩=[1.0, []], 最长主伸缩=[1.0, []], 最小法向余弦=1.0)
        watch = Window(p, window)
        low, high, ratio, normals = watch.values(q)
        lo, hi = low.argmin(), high.argmax()
        cosines = (normals * watch.reference[3]).sum(1)
        check(
            np.isfinite(low).all()
            and np.isfinite(high).all()
            and np.isfinite(ratio).all()
            and low[lo] >= self.lo
            and high[hi] <= self.hi
            and cosines.min() > 0.0,
            f"移动后三角面翻转或超出主伸缩范围 {low[lo]:.6g} 至 {high[hi]:.6g}，最小法向余弦 {cosines.min():.6g}",
        )
        return dict(
            三角数=len(window),
            最短主伸缩=[float(low[lo]), window[lo].tolist()],
            最长主伸缩=[float(high[hi]), window[hi].tolist()],
            最小法向余弦=float(cosines.min()),
        )


def layout(spec):
    """Return vertex and control ranges in declared order. Validation of the mesh itself is separate."""
    check(type(spec) is dict and set(spec) == {"束组"} and 0 < len(spec["束组"]) <= 4096, "需要原发束表")
    points = {}
    controls = {}
    i = j = 0
    for row in spec["束组"]:
        k = label(row["名称"])
        check(k not in points, "层内束名重复")
        cols = row.get("横点", 5 if row.get("类型") == "片" else 12)
        step = row.get("分段", 4)
        sampled = "实测环" in row
        n = len(row["实测环" if sampled else "路径"])
        fixed = row.get("固定点", 1)
        check(
            2 <= n <= (1024 if sampled else 96) and 1 <= fixed <= n and 3 <= cols <= 64 and 1 <= step <= 16,
            "发束点数、固定段或分段错误",
        )
        m = ((n - 1) * step + 1) * cols
        points[k] = (i, i + m, ((fixed - 1) * step + 1) * cols)
        controls[k] = (j, j + n, fixed)
        i += m
        j += n
    return points, controls
