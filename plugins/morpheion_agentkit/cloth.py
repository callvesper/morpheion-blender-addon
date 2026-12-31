# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A complete sheet uses a welded inner surface, oriented outer skin and separate selvage UVs."""

import numpy as np

from .cloth_pattern import Pattern, align, borders
from .core import check
from .locks import label
from .pose import stamp
from .routes import number, vec
from .sweep import normalized


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def field(points, faces, title, reference=None):
    """Use all four corners, so a skinny inverted triangle cannot hide in a quad."""
    a, b, c, d = points[faces].transpose(1, 0, 2)
    e = b - a
    f = c - b
    g = d - c
    h = a - d
    face = normalized(np.cross(c - a, d - b), title + "区出现零面积格子")
    for edge, nxt in ((e, f), (f, g), (g, h), (h, e)):
        area = dot(np.cross(edge, nxt), face)
        if area.min() <= 1.0e-9:
            raise ValueError(f"{title}区第 {area.argmin()} 格有局部倒折")
    if reference is not None:
        forward = dot(face, reference)
        check(forward.min() > 1.0e-5, f"{title}区第 {forward.argmin()} 格翻面，请降低褶幅或偏移量")
    return face


def normals(points, faces, normal):
    output = np.zeros_like(points, dtype=float)
    for col in faces.T:
        np.add.at(output, col, normal)
    return normalized(output, "相邻裁片反向或缝侧弯曲过急")


def side_uv(p, edge):
    """One UV strip for each boundary, cut once, parameterized by rest length."""
    length = np.linalg.norm(p[edge[:, 1]] - p[edge[:, 0]], axis=1)
    following = {i: k for k, (i, j) in enumerate(edge)}
    seen = set()
    uv = np.empty((len(edge), 4, 2))
    for i in range(len(edge)):
        if i in seen:
            continue
        ring = []
        j = i
        while j not in seen:
            ring.append(j)
            seen.add(j)
            j = following[edge[j, 1]]
        check(j == i and len(ring) >= 3, "边界不是简单环")
        u = np.r_[0.0, length[ring].cumsum()]
        u /= u[-1]
        uv[ring, :, 0] = np.array([u[:-1], u[1:], u[1:], u[:-1]]).T
    uv[:, :, 1] = [0.0, 0.0, 1.0, 1.0]
    return uv


class Cloth:
    def __init__(self, raw):
        check(
            type(raw) is dict
            and {"名称", "裁片"}
            <= raw.keys()
            <= {"名称", "裁片", "厚度mm", "间隙mm", "缝合", "修正mm", "固定基准mm"},
            "布料需要名称和裁片，可给厚度mm、间隙mm、缝合",
        )
        self.name = label(raw["名称"])
        self.source = stamp(raw)
        self.thickness = number(raw.get("厚度mm", 0.0), 0.0, 50, "厚度mm")
        check(self.thickness == 0.0 or self.thickness >= 0.001, "厚度应为零或至少 0.001 mm")
        self.clearance = number(raw.get("间隙mm", 0.0), -500.0, 500.0, "间隙mm")
        self.charts = charts = {}
        check(type(raw["裁片"]) is list and 1 <= len(raw["裁片"]) <= 128, "一件 1–128 片")
        n = 0
        for spec in raw["裁片"]:
            item = Pattern(spec, n, 300000 - n)
            check(item.name not in charts, "同件中裁片重名")
            charts[item.name] = item
            n += item.ids.size
        panels = list(charts.values())
        p = np.vstack([t.p.reshape(-1, 3) for t in panels])
        pin = np.concatenate([t.pin for t in panels])
        h = np.concatenate([t.offset for t in panels])
        self.mapping, self.weights, self.pin, self.seams = align(charts, raw.get("缝合", []), p, pin)
        self.n = len(self.pin)
        self.idx = {k: self.mapping[q.ids] for k, q in charts.items()}
        self.patch = np.repeat(np.arange(len(charts)), [len(q.f) for q in panels])
        self.q = self.mapping[np.vstack([q.f for q in panels])]
        self.boundary, self.edges = borders(self.q, self.n)
        self.base = base = self.merge(p)
        gap = np.linalg.norm(base[self.mapping] - p, axis=1)
        self.gap = float(gap.max())
        check(not pin.any() or gap[pin].max() <= 1e-7, "缝边有互相冲突的固定点")
        shift = self.merge(h[:, None])
        check(np.max(abs(shift[self.mapping, 0] - h)) < 1e-6, "缝合处的褶高不同，请先收边或对齐振幅和相位")
        ref = field(base, self.q, "引导")
        self.axis = normals(base, self.q, ref)
        self.plain = base + self.axis * (shift + self.clearance)
        if "固定基准mm" in raw:
            fixed = raw["固定基准mm"]
            check(
                type(fixed) is list and len(fixed) == self.pin.sum() and fixed,
                "固定基准应对应每个固定内面点",
            )
            self.plain[self.pin] = [vec(v, 3, 2.0e5, "固定基准mm") for v in fixed]
        self.rest = self.plain.copy()
        offsets = raw.get("修正mm", [])
        check(type(offsets) is list and len(offsets) <= self.n, "修正mm 应为内面点号和三轴位移列表")
        used = set()
        for row in offsets:
            check(
                type(row) is list
                and len(row) == 4
                and type(row[0]) is int
                and 0 <= row[0] < self.n
                and row[0] not in used
                and not self.pin[row[0]],
                "固定、重复或越界的修正点",
            )
            used.add(row[0])
            self.rest[row[0]] += vec(row[1:], 3, 1000, "修正mm")
        self.baseface = field(self.rest, self.q, "褶形", ref)
        self.restlen = np.linalg.norm(self.rest[self.edges[:, 1]] - self.rest[self.edges[:, 0]], axis=1)
        self.skin = self.shell(self.rest)
        uv = np.concatenate([t.uv for t in panels])
        if self.thickness:
            i, j = self.boundary.T
            rim = np.column_stack((i, j, j + self.n, i + self.n))
            # Reverse winding around the same corner. Reversing all four indices would
            # split opposite sides of a thin saddle on *different* diagonals in Blender.
            order = [0, 3, 2, 1]
            self.faces = np.vstack([self.q + self.n, self.q[:, order], rim])
            self.uv = np.vstack([uv, uv[:, order, :], side_uv(self.rest, self.boundary)])
        else:
            self.faces = self.q
            self.uv = uv
        self.uv = np.ascontiguousarray(self.uv, dtype="f")
        self.tri = self.faces[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)

    def merge(self, p):
        check(len(p) == len(self.mapping) and p.ndim == 2, "输入未按裁片原点序给出")
        out = np.zeros((self.n, p.shape[1]))
        np.add.at(out, self.mapping, p * self.weights[:, None])
        return out

    def shell(self, inside):
        check(inside.shape == (self.n, 3) and np.isfinite(inside).all(), "内面形状不同")
        inner = field(inside, self.q, "内面")
        if not self.thickness:
            return inside.copy()
        direction = normals(inside, self.q, inner)
        outer = inside + self.thickness * direction
        field(outer, self.q, "外面", inner)
        i, j = self.boundary.T
        sides = np.vstack([inside, outer])
        field(sides, np.column_stack((i, j, j + self.n, i + self.n)), "包边")
        return sides

    def distortion(self, p):
        e = self.edges
        lengths = np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1)
        return lengths / self.restlen

    def summary(self):
        return dict(
            来源=self.source,
            名称=self.name,
            厚度mm=self.thickness,
            引导偏移mm=self.clearance,
            引导点数=sum(t.guide.size // 3 for t in self.charts.values()),
            裁片={k: list(map(int, q.shape)) for k, q in self.idx.items()},
            缝合=self.seams,
            缝合峰移mm=round(self.gap, 8),
            固定点数=int(self.pin.sum()),
            内面点数=self.n,
            点数=len(self.skin),
            面数=len(self.faces),
            包边面数=len(self.boundary) if self.thickness else 0,
            修正点数=int(np.sum((self.rest != self.plain).any(1))),
            最短边mm=round(float(self.restlen.min()), 8),
        )
