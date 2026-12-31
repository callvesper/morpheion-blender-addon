# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Find a minimum-travel order-preserving separation of projected pieces."""

from copy import deepcopy

import numpy as np

from .core import check
from .ornament import Assembly
from .routes import number, vec
from .sweep import normalized


def shifts(bounds, pinned, stride):
    """Directed acyclic difference constraints. The first feasible radius minimizes max travel."""
    n = len(bounds)

    def attempt(half, solve=False):
        top = [0.0 if k in pinned else half for k in range(n)]
        lo = [-v for v in top]
        for i in range(n):
            for j, d in bounds[i]:
                lo[i] = max(lo[i], lo[j] + d)
            if lo[i] > top[i] + 1e-9:
                return None
        if not solve:
            return lo
        for i in reversed(range(n)):
            for j, d in bounds[i]:
                top[j] = min(top[j], top[i] - d)
        for i in range(n):
            for j, d in bounds[i]:
                lo[i] = max(lo[i], lo[j] + d)
            lo[i] = 0.0 if i in pinned else min(top[i], max(0.0, lo[i]))
        return lo

    check(attempt(stride) is not None, "指定层序、锁定件与行程无法同时满足，保留原组")
    if attempt(0.0) is not None:
        return np.zeros(n)
    low, high = 0.0, stride
    for _ in range(40):
        mid = (low + high) / 2
        if attempt(mid) is not None:
            high = mid
        else:
            low = mid
    return np.asarray(attempt(min(stride, high + 1e-8), True))


def slabs(piece, p, start, step, margin, n):
    """Bound every whole face in all cells touched by its expanded projection."""
    q = p[piece.index]
    offsets = np.r_[0, np.cumsum(piece.sizes)[:-1]]
    a = np.minimum.reduceat(q, offsets, axis=0)
    b = np.maximum.reduceat(q, offsets, axis=0)
    low = np.floor((a[:, :2] - start - margin * 0.5) / step).astype(int).clip(0, n - 1)
    high = np.floor((b[:, :2] - start + margin * 0.5) / step).astype(int).clip(0, n - 1)
    size = high - low + 1
    counts = size[:, 0] * size[:, 1]
    # Deliberately broad fallback for very long, dense polygons.
    if counts.sum() > max(120000, len(counts) * 80):
        return np.full(n * n, a[:, 2].min()), np.full(n * n, b[:, 2].max())
    ids = np.repeat(np.arange(len(size)), counts)
    offset = np.arange(len(ids)) - (np.cumsum(counts) - counts)[ids]
    ix = low[ids, 0] + offset // size[ids, 1]
    iy = low[ids, 1] + offset % size[ids, 1]
    depth = np.stack([np.full(n * n, np.inf), np.full(n * n, -np.inf)], 0)
    np.minimum.at(depth[0], ix * n + iy, a[ids, 2])
    np.maximum.at(depth[1], ix * n + iy, b[ids, 2])
    return depth


def stack(data):
    check(
        type(data) is dict
        and {"原组", "沿向", "层序", "锁定", "余量mm", "行程mm"}
        <= data.keys()
        <= {"原组", "沿向", "法线", "层序", "锁定", "余量mm", "行程mm"},
        "分层需要原组、沿向、层序、锁定、余量和行程",
    )
    group = Assembly(data["原组"])
    move = normalized(np.asarray(vec(data["沿向"], 3, 1e4, "移动方向")), "移动方向无效")
    side = normalized(np.asarray(vec(data.get("法线", data["沿向"]), 3, 1e4, "分离法线")), "法线无效")
    scale = move @ side
    check(scale > 0.05, "移动方向必须朝向分离法线")
    margin = number(data["余量mm"], 0.0001, 1.0e4, "余量mm")
    stride = number(data["行程mm"], 0.0, 1.0e5, "行程mm")
    names = data["层序"]
    check(
        type(names) is list
        and 2 <= len(names) <= 512
        and len(names) == len(group.parts)
        and all(type(k) is str for k in names)
        and set(names) == set(group.parts),
        "请按从前到后的顺序逐件给出 2–512 个不重名零件",
    )
    locked = data["锁定"]
    check(
        type(locked) is list
        and all(type(k) is str and k in names for k in locked)
        and len(set(locked)) == len(locked),
        "锁定件不符",
    )
    fixed = set(names.index(k) for k in locked)
    # A separating slab along either projected axis remains valid for every allowed shift.
    x = normalized(np.cross(move, np.eye(3)[int(np.argmin(abs(move)))]), "投影轴无效")
    basis = np.column_stack([x, np.cross(move, x), side])
    project = group.points @ basis[:, :2]
    n = 72
    start = project.min(0) - margin
    grid = (np.ptp(project, axis=0).max() + 2 * margin) / n
    bounds = []
    for name in names:
        piece = group.parts[name]
        check(piece.bend is None, "请先在弧面映射之前分层")
        p = piece.points @ basis
        bounds.append(slabs(piece, p, start, grid, margin, n))
    lo, hi = np.asarray(bounds).transpose(1, 0, 2)
    incoming = []
    for i in range(len(names)):
        ids = np.flatnonzero(np.isfinite(lo[i]))
        gaps = ((hi[:i, ids] - lo[i, ids][None, :]).max(1) + margin) / scale
        incoming.append([(int(j), float(gaps[j])) for j in np.flatnonzero(np.isfinite(gaps))])
    delta = shifts(incoming, fixed, stride)
    check(
        float(np.max(abs(delta))) <= stride + 1e-7 and all(delta[i] == 0.0 for i in fixed),
        "分层超过锁定范围",
    )
    for i, pairs in enumerate(incoming):
        check(all(delta[i] >= delta[j] + d - 1e-7 for j, d in pairs), "分层行程误差")
    travel = dict(zip(names, (float(v) for v in delta), strict=True))
    out = deepcopy(group.raw)
    for item in out["零件"]:
        step = travel[item["名"]]
        if step == 0.0:
            continue
        if "路径" in item:
            for point in item["路径"]:
                point[:3] = (point[:3] + move * step).tolist()
        else:
            item["中心"] = (item["中心"] + move * step).tolist()
    actual = Assembly(out)
    v = actual.points - group.points
    error = np.linalg.norm(v - (v @ move)[:, None] * move, axis=1).max()
    check(error < 1e-6, "分层时投影漂移")
    return out, dict(
        移动mm=travel,
        移动件数=int(np.sum(abs(delta) > 1e-8)),
        最大行程mm=float(np.max(abs(delta))),
        深度约束数=sum(map(len, incoming)),
        保证间隔mm=margin,
        投影格距mm=float(grid),
        投影峰差mm=float(error),
        锁定件=locked,
    )
