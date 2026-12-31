# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rectangular material charts with optional Hermite refinement and stitched sub-edges."""

import numpy as np

from .core import check, edge_key
from .locks import count, label
from .routes import number, vec
from .sweep import normalized


def refine(grid, step):
    if step == 1:
        return grid
    edges = np.diff(grid, axis=0)
    lengths = np.linalg.norm(edges, axis=-1, keepdims=True)
    check(lengths.min() > 1e-5, "引导线有重合点")
    axis = edges / lengths
    turn = normalized(axis[:-1] + axis[1:], "引导线原地折返")
    tangent = np.concatenate([axis[:1], turn, axis[-1:]])
    p = lengths * tangent[:-1]
    q = lengths * tangent[1:]
    t = np.arange(step)[None, :, None, None] / step
    delta = t * (p[:, None] + t * ((3 * edges - 2 * p - q)[:, None] + t * (p + q - 2 * edges)[:, None]))
    body = (grid[:-1, None] + delta).reshape(-1, *grid.shape[1:])
    return np.concatenate([body, grid[-1:]])


def quads(idx):
    return np.stack((idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]), axis=-1).reshape(-1, 4)


def array3(grid):
    check(
        type(grid) is list
        and 2 <= len(grid) <= 1024
        and type(grid[0]) is list
        and 2 <= len(grid[0]) <= 1024
        and all(type(row) is list and len(row) == len(grid[0]) for row in grid),
        "引导应为等宽的行列，每边 2–1024 点",
    )
    return np.array([[vec(p, 3, 1e5, "裁片坐标") for p in row] for row in grid])


def pleat(terms, u, v):
    """Smooth signed relief specified in panel coordinates. Offsets are in mm."""
    check(type(terms) is list and len(terms) <= 16, "每片最多叠加 16 道褶形")
    height = np.zeros_like(v)
    for row in terms:
        check(
            type(row) is dict
            and {"振幅mm", "波数"}
            <= row.keys()
            <= {"振幅mm", "波数", "起相度", "偏转度", "起幅", "止幅", "收边", "起点", "终点"},
            "褶形字段不符",
        )
        amp = number(row["振幅mm"], -500, 500, "褶形振幅")
        n = number(row["波数"], 0, 128, "波数")
        check(n * 3 <= u.shape[1] - 1, "横向密度不足，每波至少三段")
        phase = number(row.get("起相度", 0), -3600, 3600, "起相度")
        twist = number(row.get("偏转度", 0), -3600, 3600, "偏转度")
        a = number(row.get("起幅", 0), 0, 1, "起幅")
        b = number(row.get("止幅", 1), 0, 1, "止幅")
        x = number(row.get("起点", 0), 0, 1, "起点")
        y = number(row.get("终点", 1), 0, 1, "终点")
        check(y > x, "褶形终点应在起点后")
        t = np.clip((v - x) / (y - x), 0, 1)
        power = a + (b - a) * (3 - 2 * t) * t * t
        edge = row.get("收边", False)
        check(type(edge) is bool, "收边应为布尔值")
        if edge:
            power *= np.sin(np.pi * u) ** 2
        height += amp * power * np.sin(2 * np.pi * n * u + np.deg2rad(phase + twist * v))
    return height


class Pattern:
    def __init__(self, spec, offset, budget):
        check(
            type(spec) is dict
            and {"名称", "引导"} <= spec.keys() <= {"名称", "引导", "加密", "固定行", "褶形", "反面"},
            "裁片需要名称、引导，可指定加密、固定行、褶形、反面",
        )
        self.name = label(spec["名称"])
        self.guide = base = array3(spec["引导"])
        steps = spec.get("加密", [1, 1])
        check(type(steps) is list and len(steps) == 2, "加密须给出行、列步数")
        self.steps = r, c = [count(i, 1, 32, "每格分段") for i in steps]
        self.reverse = spec.get("反面", False)
        check(type(self.reverse) is bool, "反面应为布尔值")
        rows = (len(base) - 1) * r + 1
        cols = (base.shape[1] - 1) * c + 1
        n = rows * cols
        check(n <= budget, "一件裁片组至多 30 万个中面点")
        self.p = refine(refine(base, r).swapaxes(0, 1), c).swapaxes(0, 1)
        self.ids = np.arange(offset, offset + n).reshape(rows, cols)
        self.f = quads(self.ids)
        if self.reverse:
            self.f = self.f[:, ::-1]
        self.pinned = count(spec.get("固定行", 0), 0, len(base), "固定引导行")
        self.pin = np.arange(n) // cols < max(0, (self.pinned - 1) * r + 1)
        v, u = np.meshgrid(np.linspace(0.0, 1.0, rows), np.linspace(0.0, 1.0, cols), indexing="ij")
        self.uv = np.stack([u, 1 - v], axis=-1).reshape(n, 2)[self.f - offset]
        self.offset = pleat(spec.get("褶形", []), u, v).ravel()

    def edge(self, path):
        idx = self.ids
        name, edge, *interval = path
        check(edge in ("上", "下", "左", "右"), "缝边应为上、下、左、右")
        ids = {"上": idx[0], "下": idx[-1], "左": idx[:, 0], "右": idx[:, -1]}[edge]
        if interval:
            a, b = [count(i, 0, len(ids) - 1, "缝边点号") for i in interval]
            check(a < b, "缝边按加密后的本地递增点号给出，含两端")
            ids = ids[a : b + 1]
        # Trace both sides using oriented boundary winding. Mates traverse in opposite directions.
        return ids[::-1] if (edge in ("上", "右")) != self.reverse else ids


def align(patterns, joins, p, pin):
    check(type(joins) is list and len(joins) <= 512, "缝合列表过长或不是数组")
    used = set()
    contact = []
    log = []

    def path(row):
        check(
            type(row) is list and len(row) in (2, 4) and label(row[0]) in patterns,
            "缝边需要片名、边，可给首末点号",
        )
        return patterns[row[0]].edge(row)

    for number_, seam in enumerate(joins, 1):
        check(
            type(seam) is dict and {"甲", "乙"} <= seam.keys() <= {"甲", "乙", "允差mm"},
            "缝合应给甲、乙和可选允差mm",
        )
        a = path(seam["甲"])
        b = path(seam["乙"])[::-1]
        check(len(a) == len(b), "缝边的分段数不同，请用加密配平")
        for side in (a, b):
            edges = set(zip(side, side[1:])) | set(zip(side[1:], side))
            check(edges.isdisjoint(used), "同一条边被重复缝合")
            used.update(edges)
        d = np.linalg.norm(p[a] - p[b], axis=-1)
        peak = int(np.argmax(d))
        cap = number(seam.get("允差mm", 0.02), 0, 100, "缝合允差")
        check(
            d[peak] <= cap + 1e-9, f"第 {number_} 道缝边第 {peak} 对偏差 {d[peak]:.6g} mm，检查端点和朝向"
        )
        log.append(dict(点对=len(d), 原峰差mm=float(d[peak])))
        contact.extend(zip(a, b))
    groups = np.arange(len(p))
    for a, b in contact:
        while groups[a] != a:
            a = groups[a]
        while groups[b] != b:
            b = groups[b]
        groups[max(a, b)] = min(a, b)
    while np.any(groups != groups[groups]):
        groups = groups[groups]
    root, mapping = np.unique(groups, return_inverse=True)
    fixed = np.bincount(mapping, weights=pin) > 0
    weights = (pin | ~fixed[mapping]).astype(float)
    weights /= np.bincount(mapping, weights=weights)[mapping]
    check(len(root) >= 4, "缝合使裁片坍缩")
    return mapping, weights, fixed, log


def borders(faces, n):
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    check(np.all(a != b) and np.all(faces[:, :2] != faces[:, 2:]), "缝合使格子坍缩")
    directed = a * n + b
    check(len(np.unique(directed)) == len(a), "缝合后边界朝向不一致或多面共边")
    keys = edge_key(a, b, n)
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    ids = first[counts == 1]
    check(
        len(ids) > 0
        and len(np.unique(a[ids])) == len(ids)
        and np.array_equal(np.sort(a[ids]), np.sort(b[ids])),
        "缝合后边界未闭合、分叉或无开口",
    )
    return np.stack([a[ids], b[ids]], axis=1), np.stack([a[first], b[first]], axis=1)
