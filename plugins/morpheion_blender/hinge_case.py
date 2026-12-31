# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Passive folded-strip and skinned-joint fixtures. No files, identities or scene search."""

import numpy as np

from .bend_case import Case, turn
from .bend_case import example as bend_example
from .bend_pack import Skin, compress, lengths
from .core import check
from .hinge import Hinge, options


def tapered():
    """Short oblique tapered capsule with a defined rib on one side and an uneven skin blend."""
    count = 24
    rings = 43
    center = np.array([14.0, -19.0, 27.0])
    z = np.array([0.71, 0.45, -0.38])
    z /= np.linalg.norm(z)
    v = np.cross(z, [0.1, -1.0, 0.3])
    v /= np.linalg.norm(v)
    u = np.cross(v, z)
    height = 42.0
    xyz = []
    tri = []
    weights = []
    influence = []
    frozen = []
    for i, t in enumerate(np.linspace(-1.0, 1.0, rings)):
        h = t * height
        r = 7.3 - 1.4 * t + 0.7 * np.cos(t * 6.0)
        for j in range(count):
            angle = j * 2.0 * np.pi / count
            ridge = 1.0 + 0.085 * np.exp(-(((j - 16.0) / 1.1) ** 2))
            x = 0.94 * r * np.cos(angle)
            y = 0.82 * r * ridge * np.sin(angle)
            xyz.append(center + z * h + x * u + y * v)
            w = np.clip(0.5 + (h - 0.07 * y) / (7.3 * 4.3), 0.0, 1.0)
            weights.append(float(w * w * (3.0 - 2.0 * w)))
            influence.append(float(np.clip((0.84 - abs(t)) / 0.26, 0.04, 1.0)))
            if abs(t) > 0.71:
                frozen.append(i * count + j)
            if i < rings - 1:
                a = i * count + j
                b = i * count + (j + 1) % count
                tri.extend([[a, b, b + count], [a, b + count, a + count]])
    end = len(xyz)
    for j in range(count):
        k = (j + 1) % count
        tri.extend([[k, j, end], [end - count + j, end - count + k, end + 1]])
    xyz.extend([center - height * z, center + height * z])
    weights.extend([0.0, 1.0])
    influence.extend([1.0, 1.0])
    frozen.extend([end, end + 1])
    return dict(
        名称="斜指节",
        点mm=np.array(xyz).round(8).tolist(),
        三角=tri,
        远端权重=weights,
        弯角度=(85.0 * np.sin(np.linspace(0.0, np.pi, 15)) ** 2).round(6).tolist(),
        保护点=frozen,
        影响=influence,
        参数=dict(
            中心mm=center.tolist(),
            骨向=z.tolist(),
            弯向=u.tolist(),
            范围mm=[36.0, 37.0, 14.0],
            外弧=0.55,
            内弧=0.45,
            侧展=0.19,
            褶口=0.49,
            限移mm=4.5,
        ),
        应变=dict(下限=0.56, 上限=1.4, 迭代=10, 限移mm=1.8),
    )


KINDS = ("斜指节", "弯膝", "屈肘", "保留踝")


def example(kind="斜指节"):
    check(kind in KINDS, "可用斜指节、弯膝、屈肘、保留踝")
    material = tapered() if kind == "斜指节" else bend_example("屈踝" if kind == "保留踝" else kind)
    threshold = {"斜指节": 36.0, "弯膝": 25.0, "屈肘": 18.0, "保留踝": 24.0}[kind]
    return dict(
        材料=material,
        折角=dict(折角度=threshold, 原折余量度=6.0, 迭代=36, 限移mm=1.5),
        受压垫层=kind in ("弯膝", "屈肘"),
    )


def summarize(rows, layer, detail):
    worst = max(rows, key=lambda x: x["原姿"]["超额平方和"])
    result = dict(
        帧数=len(rows),
        材料=layer.summary(),
        最重帧=worst,
        发生修正帧=[x["帧"] for x in rows if x["比例"] > 0.0],
        原折角峰度=max(x["原姿"]["最大折角"]["折角度"] for x in rows),
        新折角峰度=max(x["修正"]["最大折角"]["折角度"] for x in rows),
        最大移动mm=max(x["最大移动mm"] for x in rows),
        保护峰差mm=max(x["保护峰差mm"] for x in rows),
        相对翻面数=sum(x["修正"]["应变"].get("相对原姿翻面数", 0) for x in rows),
    )
    if detail:
        result["分帧"] = rows
    return result


class Study:
    def __init__(self, spec):
        check(
            type(spec) is dict
            and set(spec) == {"材料", "折角", "受压垫层"}
            and type(spec["受压垫层"]) is bool,
            "输入需要材料、折角和受压垫层开关",
        )
        self.spec = spec
        self.case = c = Case(spec["材料"])
        self.layered = spec["受压垫层"]
        self.options = options(spec["折角"])
        self.op = Hinge(c.p, c.f, c.bend.ids, self.options, influence=np.clip(c.bend.weight, 0.0, 1.0))
        self.skin = Skin(self.op.ids, np.column_stack([1.0 - c.w, c.w]), ["近端", "远端"])

    def raw_sample(self, j):
        c = self.case
        last = turn(c.center, c.axis, c.angles[j])
        points = c.p + c.w[:, None] * (c.p @ last[:3, :3].T + last[:3, 3] - c.p)
        return points, np.eye(4), last

    def sample(self, j, detail=0):
        c = self.case
        if self.layered:
            start, q, _, first, last = c.sample(c.angles[j])
        else:
            start, first, last = self.raw_sample(j)
            q = start
        d, log = self.op.solve(q, detail=detail)
        v = q.copy()
        v[self.op.ids] += d
        local = (
            self.skin.project({"近端": first, "远端": last}, d, self.options["限移mm"] * 12.0)
            if np.any(d)
            else np.zeros_like(d)
        )
        log.update(帧=j + 1, 保护峰差mm=float(lengths(v[c.frozen] - q[c.frozen]).max(initial=0.0)))
        return start, q, v, local, log

    def study(self, *, detail=False):
        rows = []
        changes = []
        for j in range(len(self.case.angles)):
            _, _, _, material, log = self.sample(j, 4 if detail else 0)
            rows.append(log)
            changes.append(material)
        compressed = compress("折角", self.op.ids, np.asarray(changes), 0.0002)
        out = summarize(rows, compressed, detail)
        out.update(名称=self.case.spec["名称"], 受压垫层=self.layered)
        return out
