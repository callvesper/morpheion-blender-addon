# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Space-preserving virtual sockets and conservative convex support distances."""

from itertools import combinations

import numpy as np

from .core import check
from .flow_grid import transform
from .orn_mount import rotate
from .routes import number, vec


def scaled(rotation, gain):
    """Shortest rotation from rest. Fractional tracking across an antipode is ambiguous."""
    if gain == 0.0:
        return np.eye(3)
    if gain == 1.0:
        return rotation
    x = (rotation - rotation.T)[[2, 0, 1], [1, 2, 0]]
    size = np.linalg.norm(x)
    cos = np.trace(rotation) - 1.0
    angle = np.degrees(np.arctan2(size, cos))
    check(angle < 179.5, "悬浮跟转接近半周，请调整静止方向或分段")
    if size < 1.0e-12:
        return np.eye(3)
    return rotate(x / size, gain * angle)


def suspend(roots, anchor, pivot, *, orbit=1.0, facing=1.0):
    """Rest-to-world matrices in mm. Position and orientation can follow at distinct gains."""
    check(1 <= len(roots) <= 10000, "需要 1–10000 帧悬浮输入")
    parent = transform(roots)
    a = np.asarray(vec(anchor, 3, 1e5, "悬浮基点"))
    q = np.asarray(vec(pivot, 3, 1e5, "悬浮支点"))
    length = np.linalg.norm(q - a)
    check(length > 1.0e-4, "悬浮基点和支点不可重合")
    orbit = number(orbit, 0.0, 1.0, "随位置")
    facing = number(facing, 0.0, 1.0, "随朝向")
    origin = parent[:, :3, :3] @ a + parent[:, :3, 3]
    path, direction = [np.array([scaled(r, w) for r in parent[:, :3, :3]]) for w in (orbit, facing)]
    # Large discontinuities must be split by the caller. Do not interpolate the wrong way.
    if len(parent) > 1:
        if any(0.0 < w < 1.0 for w in (orbit, facing)):
            r = parent[:, :3, :3]
            skew = r - r.transpose(0, 2, 1)
            q4 = np.column_stack(
                [1.0 + np.trace(r, axis1=1, axis2=2), skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]]
            )
            check((q4[1:] * q4[:-1]).sum(1).min() > 0.0, "悬浮跟转穿过半周，请调整静止方向或分段")
        for rows in (path, direction):
            dot = (rows[1:] * rows[:-1]).sum(axis=(1, 2))
            check(dot.min() >= 1.0 - 1e-6, "悬浮跟转跳变超过 90 度，请检查半周翻转或加密采样")
    centers = origin + path @ (q - a)
    out = parent.copy()
    out[:, :3, :3] = direction
    out[:, :3, 3] = centers - direction @ q
    pos = out[:, :3, :3] @ q + out[:, :3, 3]
    error = np.abs(np.linalg.norm(pos - origin, axis=1) - length)
    jitter = np.linalg.norm(pos - (parent[:, :3, :3] @ q + parent[:, :3, 3]), axis=1)
    check(error.max() <= max(1e-6, length * 1e-5), "悬浮距离变化异常")
    return transform(out), dict(
        随位置=orbit,
        随朝向=facing,
        悬距mm=float(length),
        悬距峰差mm=float(error.max()),
        相对刚接峰移mm=float(jitter.max()),
        峰移帧=int(jitter.argmax()) + 1,
    )


def _nearest(simplex):
    # Project the origin onto each feasible face of a simplex of at most four points.
    best, subset, point = np.inf, None, None
    for n in range(1, len(simplex) + 1):
        for ids in combinations(range(len(simplex)), n):
            p = simplex[list(ids)]
            q = p[0]
            if n > 1:
                m = p[1:] - p[0]
                w, _, rank, _ = np.linalg.lstsq(m.T, -p[0], rcond=1e-12)
                if rank < n - 1 or w.min() < -1e-10 or w.sum() > 1.0 + 1e-10:
                    continue
                q = p[0] + np.maximum(0.0, w) @ m / max(1.0, np.maximum(0.0, w).sum())
            if q @ q < best:
                best, subset, point = q @ q, p, q
    return subset, point


def hull_gap(left, right, *, tolerance=1e-5):
    """Lower/upper bounds on distance between convex hulls. A positive lower bound separates all faces.
    The upper bound only concerns the hulls. A zero lower bound does not imply a mesh intersection.
    """
    a, b = np.asarray(left, float), np.asarray(right, float)
    check(
        all(v.ndim == 2 and v.shape[1] == 3 and len(v) and np.isfinite(v).all() for v in (a, b)), "点集无效"
    )
    tolerance = number(tolerance, 1e-10, 1e4, "求距公差")
    v = a.mean(axis=0) - b.mean(axis=0)
    lower = 0.0
    simplex = np.empty((0, 3))
    for _ in range(64):
        upper = float(np.linalg.norm(v))
        if upper <= lower + tolerance or len(simplex) == 4:
            break
        axis = v / upper
        support = a[(a @ axis).argmin()] - b[(b @ axis).argmax()]
        lower = max(lower, float(support @ axis))
        if upper <= lower + tolerance:
            break
        simplex, v = _nearest(np.vstack([simplex, support]))
    upper = float(np.linalg.norm(v))
    return min(lower, upper), upper


def spaces(assembly, rows, contacts):
    check(type(rows) is list and len(rows) <= 2048, "留空应给零件对与最小间隔")
    seen = set((a, b) for a, b, _ in contacts)
    out = []
    for row in rows:
        check(
            type(row) is list
            and len(row) == 3
            and row[0] != row[1]
            and all(type(k) is str and k in assembly.parts for k in row[:2]),
            "留空需要两个不同的零件名",
        )
        pair = tuple(sorted(row[:2]))
        check(pair not in seen, "留空重复或与连接冲突")
        seen.add(pair)
        out.append([*pair, number(row[2], 0.0001, 1e5, "留空间距mm")])
    return out


def separation(group, points, rows):
    margin = None
    for a, b, limit in rows:
        lower, _ = hull_gap(points[group.spans[a]], points[group.spans[b]])
        check(lower >= limit, f"留空 {a} / {b} 凸包间距下界 {lower:.6f} mm，要求 {limit}")
        if margin is None or lower - limit < margin["余量mm"]:
            margin = dict(零件=[a, b], 间距下界mm=lower, 余量mm=lower - limit)
    return margin
