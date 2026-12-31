# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit sections of a loose panel carried by an animated polyline. No Blender dependency."""

import numpy as np

from .cloth_pattern import quads
from .contact_plan import clock, name
from .core import check
from .locks import count, label
from .pigment import recipe
from .pose import stamp
from .routes import number, vec
from .sweep import interpolate, normalized

UV = "叠片坐标"
REST = "叠片 · 原点"
X = "叠片 · 横移"
Y = "叠片 · 离面"
SAMPLES = ("脊", "前", "后")


def rail(seq, low, high):
    check(type(seq) is list and low <= len(seq) <= high, "沿线点数需要在范围内")
    ids = np.array([count(v, 0, 20000000, "承载点号") for v in seq], np.int32)
    check(len(np.unique(ids)) == len(ids), "引导线不可重复取点")
    return ids


DX = "叠片 · 收梢"
DY = "叠片 · 垂梢"


class Drop:
    """Use one shared lift direction. Local normals at a tight bend can point to opposite sides."""

    def __init__(self, d, path, x, y):
        keys = {"参考段", "向侧", "起弯mm", "半径mm", "限角度"}
        check(
            type(d) is dict and keys <= d.keys() <= keys | {"中性高度mm", "朝上", "仰向段"},
            "下垂需给出参考段、向侧、起弯、半径与限角",
        )
        i, j = rail(d["参考段"], 2, 2)
        check(i < j < len(path), "参考段沿脊线取递增的两个整数站号")
        self.ends = path[[i, j]]
        self.up = normalized(
            np.array(vec(d.get("朝上", [0.0, 0.0, 1.0]), 3, 1.0e4, "朝上")), "朝上方向不能为零"
        )
        self.start, self.stop = vec(d.get("仰向段", [0.16, 0.946]), 2, 1.0, "仰向段")
        check(self.stop - self.start >= 0.05, "仰向段太短或倒置")
        s = count(d["向侧"], -1, 1, "向侧")
        check(s in (-1, 1), "向侧请用 -1 或 1")
        start = number(d["起弯mm"], 0.0, 1.0e5, "起弯mm")
        radius = number(d["半径mm"], 0.01, 1.0e5, "半径mm")
        angle = np.deg2rad(number(d["限角度"], 0.1, 89.9, "限角度"))
        neutral = number(d.get("中性高度mm", 0.0), -1.0e5, 1.0e5, "中性高度mm")
        # Unroll the transverse neutral line onto a circular arc followed by a straight tail.
        u = np.maximum(s * x - start, 0.0)
        turn = np.minimum(u / radius, angle)
        extra = u - radius * turn
        sn, cs = np.sin(turn), np.cos(turn)
        arm = radius + y - neutral
        check(np.any(u > 0) and arm[u > 0].min() > 0.01, "没有自由梢或内弯半径过小")
        self.dx = s * (arm * sn + extra * cs - u)
        self.dy = arm * (cs - 1.0) - extra * sn

    def weights(self, points, x):
        a, b = points[self.ends]
        d = normalized(b - a, "下垂参考段重合")
        axis = np.cross(d, x)
        check(np.linalg.norm(axis) > 0.035, "下垂参考段近乎平行于横向")
        n = normalized(axis, "下垂转向退化")
        t = float(np.clip((n @ self.up - self.start) / (self.stop - self.start), 0.0, 1.0))
        return n, t * t * (3.0 - 2.0 * t)


class Plan:
    def __init__(self, d):
        fields = {"名称", "脊线", "横向", "截面", "分段", "材料", "时段", "主伸缩范围"}
        check(
            type(d) is dict
            and fields <= d.keys() <= fields | {"邻件", "跨距", "褶形", "随向点", "起边限距mm", "下垂"},
            "叠片表缺字段或有未知项",
        )
        self.title = label(d["名称"])
        check(len(self.title.encode()) <= 39, "叠片名过长")
        self.object = "叠片 · " + self.title
        self.group = "随线 · " + self.title
        self.times = clock(d["时段"])
        others = d.get("邻件", [])
        check(
            type(others) is list
            and len(others) <= 96
            and all(name(k) == k for k in others)
            and len(set(others)) == len(others),
            "邻件请列出不同网格名",
        )
        self.others = list(others)
        self.lo, self.hi = vec(d["主伸缩范围"], 2, 20, "主伸缩范围")
        check(0.02 <= self.lo < 1 < self.hi, "主伸缩范围须包含 1")
        self.near = number(d["起边限距mm"], 0.005, 1.0e5, "起边限距mm") if "起边限距mm" in d else None
        self.rail = rail(d["脊线"], 3, 4096)
        self.pair = rail(d["随向点"], 2, 2) if "随向点" in d else None
        self.x = normalized(np.array(vec(d["横向"], 3, 1.0e4, "横向")), "横向不能为零")
        self.last = max(int(self.rail.max()), -1 if self.pair is None else int(self.pair.max()))
        span = number(d.get("跨距", 1.0), 0.05, len(self.rail) - 1, "跨距")
        spec = d["材料"]
        check(
            type(spec) is dict
            and spec.get("样式") in ("织物", "轻纱")
            and "UV" not in spec
            and not spec.get("色层"),
            "材料请指定织物或轻纱，使用新片坐标",
        )
        self.material = recipe(dict(spec, UV=UV))
        stations = d["截面"]
        check(type(stations) is list and 2 <= len(stations) <= 256, "需要 2–256 组截面")
        rows = np.array([vec(row, 7, 1.0e5, "截面") for row in stations])
        check(
            0 <= rows[0, 0] and rows[-1, 0] <= len(self.rail) - 1 and (np.diff(rows[:, 0]) > 0.001).all(),
            "截面站号沿脊线递增，不得越界",
        )
        div = d["分段"]
        check(type(div) is list and len(div) == 2, "分段请指定纵向每段细分数与横向总段数")
        step = count(div[0], 1, 64, "纵向分段")
        self.cols = count(div[1], 2, 512, "横向分段") + 1
        self.rows = step * (len(rows) - 1) + 1
        self.size = self.cols * self.rows
        check(
            self.rows >= 3 and self.size <= 200000 and self.size * len(self.times) <= 120000000,
            "纵向至少两段，每片最多二十万点，过大请分段",
        )
        self.station = interpolate(rows, step)
        a, left, right, lo, mid, hi, amp = self.station.T[:, :, None]
        check((right - left > 0.01).all(), "各站须保持正宽，检查边界和插值后的宽度")
        wave, phase, twist = vec(d.get("褶形", [1, 0, 0]), 3, 3600.0, "褶形")
        check(0 <= wave <= (self.cols - 1) / 3, "每波至少三个横向间隔")
        u = np.linspace(0.0, 1.0, self.cols)
        v = (a - a[0]) / (a[-1] - a[0])
        self.offx = (left + (right - left) * u).ravel()
        # Bezier through the two edges and the specified midpoint.
        height = lo * (1 - u) ** 2 + 2 * (2 * mid - 0.5 * (lo + hi)) * u * (1 - u) + hi * u**2
        self.offy = (height + amp * np.cos(2 * np.pi * wave * u + np.deg2rad(phase + twist * v))).ravel()
        self.drop = Drop(d["下垂"], self.rail, self.offx, self.offy) if "下垂" in d else None
        self.samples = {}
        for key, stations in zip(SAMPLES, [a, a - span, a + span], strict=True):
            t = np.clip(stations.ravel(), 0.0, len(self.rail) - 1)
            i = np.minimum(t.astype(int), len(self.rail) - 2)
            self.samples[key] = tuple(
                np.repeat(w, self.cols) for w in [self.rail[i], self.rail[i + 1], t - i]
            )
        idx = np.arange(self.size, dtype=np.int32).reshape(self.rows, self.cols)
        self.quads = quads(idx)
        self.faces = self.quads.ravel()
        self.counts = np.full(len(self.quads), 4, np.int32)
        self.triangles = self.quads[:, [0, 1, 2, 0, 2, 3, 0, 1, 3, 1, 2, 3]].reshape(-1, 3)
        self.uv = np.stack(np.broadcast_arrays(u, 1 - v), axis=-1).reshape(-1, 2)[self.faces].astype("f")
        self.digest = stamp(d)

    def place(self, p):
        p = np.asarray(p, float)
        check(
            p.ndim == 2 and p.shape[1] == 3 and self.last < len(p) and np.isfinite(p).all(),
            "承载坐标或点号越界",
        )
        x = self.x
        if self.pair is not None:
            x = normalized(p[self.pair[1]] - p[self.pair[0]], "两个随向点重合")

        def sample(key):
            i, j, t = self.samples[key]
            return p[i] + (p[j] - p[i]) * t[:, None]

        center = sample("脊")
        axis = sample("后") - sample("前")
        direction = normalized(axis, "承载纵向折返")
        normal = np.cross(direction, x)
        check(np.linalg.norm(normal, axis=1).min() > 0.035, "横向与脊线近乎平行，无法确定法线")
        n = normalized(normal, "承载朝向退化")
        out = center + x * self.offx[:, None] + n * self.offy[:, None]
        if self.drop:
            axis0, amount = self.drop.weights(p, x)
            out += (self.drop.dx[:, None] * x + self.drop.dy[:, None] * axis0) * amount
        # A reversing chart can fold back onto itself between neighbouring rows.
        grid = out.reshape(self.rows, self.cols, 3)
        along = np.diff(grid, axis=0)
        line = np.diff(center[:: self.cols], axis=0)
        plane = line - (line @ x)[:, None] * x
        tangent = direction[:: self.cols]
        check(
            (np.sum(plane * tangent[:-1], axis=1) > 1.0e-8).all()
            and (np.sum(plane * tangent[1:], axis=1) > 1.0e-8).all(),
            "承载折返或近于横向，检查脊线及其跨距",
        )
        check(
            (np.sum(plane[:, None, :] * along, axis=2) > 1.0e-8).all(),
            "叠片纵向回折，请检查离面量、弯幅或跨距",
        )
        return out

    def sag(self, p):
        if not self.drop:
            return 0.0, 0.0
        x = self.x if self.pair is None else normalized(p[self.pair[1]] - p[self.pair[0]], "两个随向点重合")
        axis, amount = self.drop.weights(p, x)
        return amount, float((np.hypot(self.drop.dx, self.drop.dy) * amount).max())

    def attributes(self, xyz, unit):
        rows = {
            REST: ("FLOAT_VECTOR", xyz / unit),
            X: ("FLOAT", self.offx / unit),
            Y: ("FLOAT", self.offy / unit),
        }
        for k, (i, j, t) in self.samples.items():
            rows[k + "始"] = ("INT", i)
            rows[k + "终"] = ("INT", j)
            rows[k + "份"] = ("FLOAT", t)
        if self.drop:
            rows[DX] = ("FLOAT", self.drop.dx / unit)
            rows[DY] = ("FLOAT", self.drop.dy / unit)
        return rows


def ordered(edges):
    """Sort a single open edge path. Reverse direction is an explicit UI option."""
    check(2 <= len(edges) <= 4095, "选择 2–4095 条连成一路的边")
    graph = {}
    for i, j in edges:
        check(i != j and j not in graph.get(i, ()), "请去除零长边和重复边")
        graph.setdefault(i, []).append(j)
        graph.setdefault(j, []).append(i)
    ends = sorted(i for i, row in graph.items() if len(row) == 1)
    check(len(ends) == 2 and all(len(r) <= 2 for r in graph.values()), "选边需连成单条未闭合路径")
    out = [ends[0]]
    while out[-1] != ends[-1]:
        here = out[-1]
        out.append(next(k for k in graph[here] if len(out) == 1 or k != out[-2]))
    check(len(out) == len(graph), "请移去分开的选边")
    return out
