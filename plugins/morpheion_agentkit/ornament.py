# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Closed swept blades, round stock, faceted stones and rings in material coordinates."""

from copy import deepcopy
from functools import lru_cache

import numpy as np

from .core import check
from .locks import count, label, width_range
from .orn_bend import DepthMap
from .pose import stamp
from .routes import number, vec
from .sweep import curve, interpolate, normalized, transport

TYPES = ("翼片", "圆线", "珠", "晶石", "环")


def direction(raw, name):
    return np.array(vec(raw[name], 3, 1.0e5, name))


def axes(u, v):
    a = normalized(u, "横轴不能为零")
    b = normalized(v - a * (a @ v), "两轴不能平行")
    return a, b, np.cross(a, b)


@lru_cache(maxsize=64)
def layout(rows, cols, loop):
    """Give Blender the same longitudinal and transverse chart on each spoke.
    Caps on bowed profiles are strips between opposite samples, never concave n-gons.
    """
    ids = np.arange(rows * cols).reshape(rows, cols)
    m = rows if loop else rows - 1
    a = ids[:m]
    b = np.roll(ids, -1, axis=0)[:m]
    faces = np.stack((a, np.roll(a, -1, axis=1), np.roll(b, -1, axis=1), b), axis=2).reshape(-1, 4)
    index = faces.ravel()
    sizes = np.full(len(faces), 4)
    cap = np.zeros(len(faces), bool)
    y, x = np.mgrid[0:m, 0:cols]
    uv = np.stack((x, y), axis=2)[:, :, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    uv = uv.reshape(-1, 2) / [cols, m]
    if not loop:
        caps = []
        for j in range(cols // 2):
            line = [j, j + 1, cols - j - 1, (cols - j) % cols]
            ring = np.array(list(dict.fromkeys(line)))
            caps.extend([ring[::-1], ring + (rows - 1) * cols])
        size = np.array([len(x) for x in caps])
        border = np.concatenate(caps)
        angle = border % cols * (2 * np.pi / cols)
        uv = np.vstack([uv, 0.5 + 0.5 * np.stack([np.cos(angle), np.sin(angle)], axis=1)])
        sizes = np.r_[sizes, size]
        cap = np.r_[cap, np.ones(len(size), bool)]
        index = np.r_[index, border]
    for prop in (sizes, index, cap, uv):
        prop.setflags(write=False)
    return sizes, index, cap, uv


def swept(raw, kind, n):
    blade = kind == "翼片"
    allowed = {"路径", "分段", "正向", "最小保宽比"}
    if blade:
        allowed |= {"中脊", "翘边"}
    check("路径" in raw and raw.keys() <= allowed and (not blade or "正向" in raw), "路径造型参数不符")
    controls = raw["路径"]
    check(type(controls) is list and 2 <= len(controls) <= 1024, "路径需要 2–1024 个截面")
    step = count(raw.get("分段", 3), 1, 32, "分段")
    check(((len(controls) - 1) * step + 1) * n <= 140000, "单条路径超出密度预算")
    base = np.asarray([vec(v, 7 if blade else 4, 1.0e5, "截面") for v in controls])
    values = base[:, 3:]
    check(
        np.all((values[:, :3] >= 0.001) & (values[:, :3] <= 1.0e4)),
        "半径、左右半宽和半厚须在 0.001–10000 mm",
    )
    if blade:
        check(np.max(abs(values[:, 3])) <= 3600.0, "扭转角无效")
    line, center, axis = curve(base[:, :3], step)
    if "正向" in raw:
        front = direction(raw, "正向")
        first = normalized(np.cross(front, axis[0]), "正向与路径平行")
    else:
        first = None
    u, v = transport(axis, first)
    w = interpolate(np.column_stack([line, values]), step)[:, 1:]
    phi = np.arange(n) * 2.0 * np.pi / n
    x = np.cos(phi)
    y = np.sin(phi)
    if blade:
        left, right, depth, twist = w.T
        a = np.radians(twist[:, None])
        u, v = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a)
        half = np.where(x[None, :] < 0.0, left[:, None], right[:, None])
        ridge = number(raw.get("中脊", 0.0), -2.0, 3.0, "中脊")
        cup = number(raw.get("翘边", 0.0), -0.65, 0.65, "翘边")
        dx = x * half
        dy = depth[:, None] * (y + ridge * np.exp(-20.0 * x * x)) + cup * (x * x) * half
    else:
        dx = w * x
        dy = w * y
    relative = dx[:, :, None] * u[:, None, :] + dy[:, :, None] * v[:, None, :]
    floor = number(raw.get("最小保宽比", 0.55), 0.01, 1.0, "最小保宽比")
    factors = width_range(center, axis, relative, floor)
    rings = center[:, None, :] + relative * factors[:, None, None]
    return rings, base[:, :3], float(factors.min())


def solid(raw, kind, n):
    keys = {"中心", "横轴", "纵轴"}
    limit = {"珠": {"纬分", "半厚"}, "晶石": {"半厚", "水滴", "尖角"}, "环": {"管半径", "周分"}}[kind]
    check(keys <= raw.keys() <= keys | limit, "硬件需要中心、横轴、纵轴和该种类的尺寸")
    p, x, y = [direction(raw, k) for k in ("中心", "横轴", "纵轴")]
    a, b, t = axes(x, y)
    h, j = np.linalg.norm(x), np.linalg.norm(y)
    check(min(h, j) >= 0.001 and max(h, j) <= 1.0e4, "轴半径无效")
    guide = np.stack([p, p + x, p + y])
    k = np.arange(n) * 2.0 * np.pi / n
    c = np.cos(k)
    s = np.sin(k)
    if kind == "环":
        steps = count(raw.get("周分", 48), 8, 1024, "环周分")
        r = number(raw.get("管半径"), 0.001, 0.97 * min(h, j) ** 2 / max(h, j), "管半径")
        angle = np.arange(steps)[:, None] * 2.0 * np.pi / steps
        center = p + np.cos(angle) * a * h + np.sin(angle) * b * j
        # A right-handed frame with radial normal and negative depth.
        u = normalized(np.cos(angle) * a / h + np.sin(angle) * b / j, "环法向无效")
        q = center[:, None] + r * (c[:, None] * u[:, None, :] - s[:, None] * t)
    else:
        depth = number(raw.get("半厚", float(min(h, j))), 0.001, 10000.0, "半厚")
        if kind == "珠":
            m = count(raw.get("纬分", 8), 3, 128, "纬分")
            angles = np.linspace(-np.pi / 2.0, np.pi / 2.0, m + 1)[1:-1]
            z = np.sin(angles)
            width = np.cos(angles)
            z = np.r_[-1.0, z, 1.0]
            pole = min(0.035, float(width[0]) * 0.4)
            width = np.r_[pole, width, pole]
        else:
            drop = number(raw.get("水滴", 0.0), -0.85, 0.85, "水滴")
            point = number(raw.get("尖角", 0.0), 0.0, 0.95, "尖角")
            c = c * (1.0 - drop * s) * (1.0 - point * abs(s))
            z = np.array([-1.0, -0.53, -0.09, 0.07, 0.62, 1.0])
            width = np.array([0.075, 0.64, 1.0, 1.0, 0.78, 0.41])
        ring = h * c[:, None] * a + j * s[:, None] * b
        q = p + width[:, None, None] * ring[None, :, :] + z[:, None, None] * depth * t
    return q, guide, 1.0


class Part:
    def __init__(self, spec):
        check(type(spec) is dict and {"名", "形"} <= spec.keys(), "缺少零件名或造型")
        extra = dict(spec)
        self.name = label(extra.pop("名"))
        self.kind = kind = extra.pop("形")
        check(type(kind) is str and kind in TYPES, "不支持的造型")
        self.slot = label(extra.pop("材质", kind))
        self.layer = label(extra.pop("层", "默认"))
        n = count(extra.pop("环分", 12 if kind != "圆线" else 8), 6, 128, "环分")
        check(n % 2 == 0, "环分须为偶数")
        self.path = kind in ("翼片", "圆线")
        self.spec = deepcopy(spec)
        self.held = count(extra.pop("保护点", 0), 0, 1024, "保护点")
        self.bend = DepthMap(extra.pop("弧面")) if self.path and "弧面" in extra else None
        create = swept if self.path else solid
        rings, self.guide, self.width = create(extra, kind, n)
        check(self.held <= len(self.guide), "保护点超出引导")
        self.rows, self.cols = rings.shape[:2]
        self.points = rings.reshape(-1, 3)
        if self.bend is not None:
            self.guide = self.bend.project(self.guide)
            self.points = self.bend.project(self.points)
        check(np.isfinite(self.points).all() and abs(self.points).max() <= 2.0e5, "零件坐标异常")
        self.sizes, self.index, cap, self.uv = layout(self.rows, n, kind == "环")
        self.smooth = ~cap if kind != "晶石" else np.zeros_like(cap)
        self.triangles = int((self.sizes - 2).sum())
        self.edges = (
            np.column_stack([np.arange(len(self.guide) - 1), np.arange(1, len(self.guide))])
            if self.path
            else np.array([[0, 1], [0, 2]])
        )

    def replace(self, points):
        check(
            points.shape == self.guide.shape
            and np.array_equal(points[: self.held], self.guide[: self.held]),
            "引导保护点有变动 " + self.name,
        )
        spec = deepcopy(self.spec)
        if self.path:
            src = self.bend.project(points, inverse=True) if self.bend is not None else points
            for j in np.flatnonzero(np.any(points != self.guide, axis=1)):
                spec["路径"][j][:3] = src[j].tolist()
        else:
            p, x, y = points
            spec.update(中心=p.tolist(), 横轴=(x - p).tolist(), 纵轴=(y - p).tolist())
        return spec


class Assembly:
    def __init__(self, raw):
        check(type(raw) is dict and set(raw) == {"组名", "零件"}, "需要组名和零件列表")
        self.name = label(raw["组名"])
        items = raw["零件"]
        check(type(items) is list and 1 <= len(items) <= 4096, "每组 1–4096 个零件")
        self.parts = {}
        self.spans = {}
        self.slots = []
        self.layers = {}
        self.n = 0
        for item in items:
            t = Part(item)
            check(t.name not in self.parts, "本组零件重名 " + t.name)
            self.parts[t.name] = t
            if t.slot not in self.slots:
                self.slots.append(t.slot)
            check(len(self.slots) <= 64, "单组最多 64 个材质槽")
            self.layers.setdefault(t.layer, []).append(t.name)
            self.spans[t.name] = slice(self.n, self.n + len(t.points))
            self.n += len(t.points)
            check(self.n <= 400000, "单组超过 40 万点")
        self.raw = deepcopy(raw)
        self.points = np.vstack([p.points for p in self.parts.values()])
        self.controls = np.vstack([p.guide for p in self.parts.values()])
        self.edges = []
        k = 0
        for p in self.parts.values():
            self.edges.append(k + p.edges)
            k += len(p.guide)
        self.edges = np.vstack(self.edges)

    def buffers(self):
        parts = self.parts.values()
        starts = [self.spans[p.name].start for p in parts]
        faces = np.concatenate([p.index + s for p, s in zip(parts, starts, strict=True)])
        sizes = np.concatenate([p.sizes for p in parts])
        smooth = np.concatenate([p.smooth for p in parts])
        uv = np.vstack([p.uv for p in parts])
        slots = np.repeat([self.slots.index(p.slot) for p in parts], [len(p.sizes) for p in parts])
        return faces, sizes, smooth, uv, slots

    def summary(self):
        pieces = list(self.parts.values())
        return dict(
            组名=self.name,
            来源=stamp(self.raw),
            零件数=len(pieces),
            点数=self.n,
            面数=sum(len(p.sizes) for p in pieces),
            引导点数=len(self.controls),
            类别={k: sum(p.kind == k for p in pieces) for k in TYPES},
            分层={k: len(v) for k, v in self.layers.items()},
            材质槽=self.slots,
            最小保宽比=min(p.width for p in pieces),
            保护点数=sum(p.held for p in pieces),
            弧面件数=sum(p.bend is not None for p in pieces),
        )
