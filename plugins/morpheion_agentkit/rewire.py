# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Pairwise triangle flips, quad-flow rotations and local quality optimisation."""

import numpy as np
from .core import check
from .routes import number
from .refine import change
from .stencil import Stencil


def corner_angles(points):
    a = np.roll(points, -1, axis=0) - points
    b = -np.roll(a, 1, axis=0)
    cross = np.cross(a, b)
    normal = cross.sum(0)
    check(np.all(cross @ normal > 0), "重布线会产生凹面或翻折")
    return float(
        np.degrees(np.arctan2(np.linalg.norm(cross, axis=1), np.einsum("ij,ij->i", a, b))).min()
    ), normal / np.linalg.norm(normal)


def uv_area(xy):
    a = np.roll(xy, -1, axis=0) - xy
    z = np.roll(a, -1, axis=0)
    return a[:, 0] * z[:, 1] - a[:, 1] * z[:, 0]


def chart(xy, count):
    """Put an opt-in replacement chart strictly inside the first old UV face."""
    points = np.asarray(xy, float)
    area = uv_area(points)
    check(np.all(area * area[0] > 0), "原 UV 面退化，不能安全重铺")
    center = points.mean(0)
    vec = np.roll(points, -1, axis=0) - points
    b = center - points
    dist = np.abs(vec[:, 0] * b[:, 1] - vec[:, 1] * b[:, 0]) / np.linalg.norm(vec, axis=1)
    angle = np.sign(area[0]) * 2 * np.pi * np.arange(count) / count
    return (center + 0.92 * dist.min() * np.column_stack((np.cos(angle), np.sin(angle)))).astype("f")


def pair(net, e, mode, side, reset, lock, limit):
    check(not net.split[e], "不能跨开口、面组或材质边改线")
    i, j = net.left[e], net.right[e]
    f, g = int(net.owner[i]), int(net.owner[j])
    n = int(net.size[f])
    check(n == net.size[g] and (mode != "并面" or n == 3), "改线需两三角面或两四边面，并面仅限两三角面")
    check(net.normal[f] @ net.normal[g] >= np.cos(np.deg2rad(limit)) - 1e-10, "原边转角超过限转")

    def bank(c):
        start = net.start[net.owner[c]]
        return (c - start + np.arange(1, n)) % n + start

    corners = np.r_[bank(i), bank(j)]
    ring = net.a[corners].tolist()
    check(len(set(ring)) == len(ring) and not set(ring) & lock, "邻面不构成单环或触及保护点")
    lower = net.uv[corners]
    if net.seam[e]:
        check(reset, "此边为 UV 接缝。如允许重铺这对面，请指定重铺")
        lower = chart(net.uv[net.start[f] : net.start[f] + n], len(ring))
    uv = dict(zip(ring, lower))
    if mode == "并面":
        parts = [ring]
    else:
        start = 1 if side == 1 else n - 2
        ring = ring[start:] + ring[:start]
        a, b = ring[0], ring[n - 1]
        key = min(a, b) * net.n + max(a, b)
        q = np.searchsorted(net.keys, key)
        check(q == len(net.keys) or key != net.keys[q], "新边已存在")
        parts = [ring[:n], ring[n - 1 :] + ring[:1]]
    best = 180.0
    result = {f: [], g: []}
    for k, part in zip((f, g), parts):
        angle, v = corner_angles(net.p[part])
        check(
            min(v @ net.normal[f], v @ net.normal[g]) >= np.cos(np.deg2rad(limit)) - 1e-10,
            "新面反转或超出限转",
        )
        best = min(best, angle)
        xy = np.asarray([uv[t] for t in part])
        area = uv_area(xy.astype(float))
        ref = uv_area(net.uv[net.start[f] : net.start[f] + n].astype(float))[0]
        check((area * ref > 0).all(), "新 UV 折返或退化")
        result[k].append((part, xy))
    gain = best - min(net.angle[f], net.angle[g])
    return result, float(gain), ring


def rewire(net, req, names, pins):
    mode = req.pop("操作")
    lock = set(pins)
    patches = {}
    changed = []
    if mode == "三角化":
        selected = net.select(req, names)
        diagonal = req.pop("对角", 0)
        check(type(diagonal) is int and diagonal in (0, 1), "对角使用 0 或 1")
        for i in selected:
            if net.size[i] != 4:
                continue
            face = net.faces[i]
            check(not set(face) & lock, "三角化区域触及保护点")
            ids = (np.asarray([[0, 1, 2], [0, 2, 3]]) + diagonal) % 4
            patches[i] = [(np.asarray(face)[k].tolist(), net.uv[net.start[i] + k]) for k in ids]
        check(patches, "所选区域没有四边面")
    else:
        reset = req.pop("重铺", False)
        limit = number(req.pop("限转", 30), 0, 89, "限转")
        check(type(reset) is bool, "重铺需为布尔值")
        if mode == "优化":
            selected = net.select(req, names)
            take = np.zeros(len(net.faces), bool)
            take[selected] = True
            f, g = net.owner[net.left], net.owner[net.right]
            edges = np.flatnonzero(
                take[f] & take[g] & ~net.split & (net.size[f] == net.size[g]) & (reset | ~net.seam)
            )
            check(len(edges) <= 12000, "一次优化至多评估 12000 条候选边，请缩小区域")
            choices = []
            for e in edges:
                for side in (1,) if net.size[f[e]] == 3 else (1, -1):
                    try:
                        ps, gain, ring = pair(net, e, mode, side, reset, lock, limit)
                    except ValueError:
                        continue
                    if gain > 0.05:
                        choices.append((-gain, int(e), side, ring, ps))
            used = set()
            for loss, e, side, ring, ps in sorted(choices):
                if used.intersection(ring):
                    continue
                used.update(ring)
                patches.update(ps)
                changed.append(e)
            check(patches, "没有可改善最小角且满足接缝和保护的边，保留原网")
        else:
            side = req.pop("方向", 1) if mode == "改线" else 1
            check(type(side) is int and side in (1, -1), "改线方向为 1 或 -1")
            e = net.edge(req.pop("边", None))
            patches, _, _ = pair(net, e, mode, side, reset, lock, limit)
            changed = [e]
    check(not req, "未知改线选项 " + str(list(req)))
    note = dict(
        操作=mode,
        改线边数=len(changed),
        重铺对数=int(net.seam[changed].sum()),
        原边端点=net.edges[changed[:32]].tolist(),
    )
    return change(net, patches, Stencil(net.n, net.n, {}), note)
