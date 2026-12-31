# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Flexible threads between material anchors. The cut stones keep their own rigid bones."""

import numpy as np

from .core import check
from .locks import label
from .routes import vec


def parse(record, names):
    check(type(record) is dict and set(record) == {"骨列", "分段", "边长比"}, "柔链需要骨列、分段和边长比")
    keys = record["骨列"]
    check(
        type(keys) is list
        and 2 <= len(keys) <= 256
        and all(label(k) in names for k in keys)
        and len(set(keys)) == len(keys),
        "柔链骨列缺失或重复",
    )
    fractions = np.array(vec(record["分段"], len(keys), 1.0, "长度分段"))
    check(
        fractions[0] == 0.0 and fractions[-1] == 1.0 and np.diff(fractions).min() > 1e-6,
        "分段须从 0 严增到 1",
    )
    a, b = vec(record["边长比"], 2, 20.0, "柔链边长比")
    check(0.01 <= a <= 1.0 <= b, "柔链需要覆盖静态长度的有效上下界")
    return keys, fractions, (a, b)


def lengths(points):
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    check(len(segment) > 0 and segment.min() > 1e-8, "柔链存在重复站位")
    d = np.r_[0.0, segment.cumsum()]
    return d / d[-1]


def weights(part, record, guide=False):
    check(part.path, "柔链只能指定圆线、翼片，硬件需保留自身挂点")
    bands = part.points.reshape(part.rows, part.cols, 3).mean(axis=1)
    nodes = part.guide if guide else bands
    x = lengths(nodes)
    u = np.interp(x, record["分段"], np.arange(len(record["骨列"])))
    i = np.minimum(np.floor(u).astype(int), len(record["骨列"]) - 2)
    t = (u - i).astype("f").astype(float)
    return (i, t) if guide else (np.repeat(i, part.cols), np.repeat(t, part.cols))


def groups(part, record, guide=False):
    """Same weights around a ring. The guide samples its own material distances."""
    n = len(part.guide if guide else part.points)
    if type(record) is str:
        yield record, np.arange(n), np.ones(n)
        return
    i, t = weights(part, record, guide)
    for j, k in enumerate(record["骨列"]):
        w = (i == j) * (1.0 - t) + (i == j - 1) * t
        ids = np.flatnonzero(w > 0.0)
        if len(ids):
            yield k, ids, w[ids]


def deform(part, record, tracks, *, guide=False):
    p = part.guide if guide else part.points
    out = np.zeros((len(next(iter(tracks.values()))), len(p), 3))
    for k, ids, w in groups(part, record, guide):
        f = tracks[k]
        out[:, ids] += (p[ids] @ f[:, :3, :3].transpose(0, 2, 1) + f[:, None, :3, 3]) * w[None, :, None]
    return out


def names(mapping):
    return {k for r in mapping.values() for k in ([r] if type(r) is str else r["骨列"])}


def validate(group, mapping, valid):
    check(type(mapping) is dict and mapping and set(mapping) <= group.layers.keys(), "饰组层与骨列不同")
    for k, r in mapping.items():
        if type(r) is str:
            check(r in valid, "缺少饰件骨")
            continue
        parse(r, valid)
        for x in group.layers[k]:
            part = group.parts[x]
            check(part.path and len(r["骨列"]) <= part.rows, "柔链须是足够密的圆线或翼片")
            w = {name for name, _, _ in groups(part, r)}
            check(w == set(r["骨列"]), "柔链存在没有影响点的骨，请加密路径或合并站位")


def install(o, vertex, part, record, start, guide):
    for k, ids, w in groups(part, record, guide):
        # Batch equal weights. One call per ring rather than per vertex.
        order = np.argsort(w)
        for row in np.split(order, np.flatnonzero(np.diff(w[order])) + 1):
            vertex[k].add((ids[row] + start).tolist(), float(w[row[0]]), "REPLACE")


class EdgeAudit:
    def __init__(self, group, edges, mapping):
        self.edges = edges
        self.limits = {}
        base = np.full(group.n, -1)
        for k, item in mapping.items():
            if type(item) is str:
                continue
            tag = len(self.limits)
            self.limits[tag] = (k, item["边长比"])
            for p in group.layers[k]:
                base[group.spans[p]] = tag
        self.ids = base[edges[:, 0]]
        check(np.array_equal(self.ids, base[edges[:, 1]]), "跨层边不属于独立饰件")
        self.original = self.measure(group.points)
        check(self.original.min() > 1e-9, "饰件存在零长边")
        self.bounds = {}
        self.rigid = 0.0

    def measure(self, points):
        return np.linalg.norm(points[self.edges[:, 0]] - points[self.edges[:, 1]], axis=1)

    def add(self, points):
        q = self.measure(points)
        self.rigid = max(self.rigid, float(abs(q - self.original)[self.ids < 0].max(initial=0.0)))
        check(self.rigid < 0.001, "刚性边长变化")
        for i, (k, (a, b)) in self.limits.items():
            ids = self.ids == i
            r = q[ids] / self.original[ids]
            lo, hi = float(r.min()), float(r.max())
            check(lo >= a - 1e-5 and hi <= b + 1e-5, f"柔链 {k} 边长比 {lo:.6f} 至 {hi:.6f} 超出约束")
            old = self.bounds.get(k, (lo, hi))
            self.bounds[k] = [min(lo, old[0]), max(hi, old[1])]
