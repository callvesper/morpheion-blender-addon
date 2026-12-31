# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Adaptive whole-triangle distance tests with explicit unresolved results."""

import numpy as np

from .cloth_fit import nearest
from .core import check
from .locks import count
from .routes import number


def cover(x, d):
    """A nearest-surface distance changes by at most the distance moved.
    Cover each corner's two subtriangles using that corner, or use a single corner for the entire face.
    """
    lengths = np.linalg.norm(np.roll(x, -1, axis=1) - x, axis=2)
    edge = np.maximum(lengths, np.roll(lengths, 1, axis=1))
    centroid = x.mean(1)
    radius = np.maximum(edge * 0.5, np.linalg.norm(x - centroid[:, None, :], axis=2))
    lower = np.maximum((d - radius).min(1), (d - edge).max(1))
    return np.maximum(lower, 0.0)


def tessellations(quads):
    q = np.asarray(quads)
    check(
        q.ndim == 2 and q.shape[1] == 4 and np.issubdtype(q.dtype, np.integer) and len(q) > 0,
        "布面需要有效四边形",
    )
    return q[:, [[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)


def clearance(surface, points, tri, gap, *, levels=5, limit=600000):
    """Unsigned lower bound, plus outward-facing vertex samples on an oriented support.
    Stop at a gap violation, insufficient budget or a full cover. No false PASS on exhaustion.
    """
    gap = number(gap, 0.001, 500.0, "整面距离mm")
    levels = count(levels, 0, 9, "细分级数")
    limit = count(limit, 3, 3000000, "采样上限")
    p = np.asarray(points, float)
    f = np.asarray(tri)
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and len(p)
        and np.isfinite(p).all()
        and f.ndim == 2
        and f.shape[1] == 3
        and 0 < len(f) <= 1200000
        and np.issubdtype(f.dtype, np.integer)
        and f.min() >= 0
        and f.max() < len(p),
        "需要有限点与三角形",
    )
    ids, local = np.unique(f, return_inverse=True)
    check(len(ids) <= limit, "顶点数超过采样上限")
    local = local.reshape(-1, 3)
    y = p[ids]
    _, _, _, dist = nearest(surface.tree, y)
    safety = 1.0e-5 + max(abs(y).max(), abs(surface.p).max()) * 2.0e-6
    used = len(ids)
    min_vertex = float(dist.min())
    min_seen = min_vertex
    valid_min = float("inf")
    worst = None
    index = np.arange(len(f))
    tri_pts = p[f]
    dist = dist[local]
    bary = np.broadcast_to(np.eye(3), (len(f), 3, 3))
    branch = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])
    for depth in range(levels + 1):
        lower = np.maximum(0.0, cover(tri_pts, abs(dist)) - safety)
        minimum = int(dist.argmin())
        i, j = divmod(minimum, 3)
        if worst is None or dist[i, j] < min_seen:
            min_seen = float(dist[i, j])
            worst = (int(index[i]), bary[i, j].copy(), tri_pts[i, j].copy())
        confirmed = (lower >= gap) & (dist.min(1) > 0.0)
        if confirmed.any():
            valid_min = min(valid_min, float(lower[confirmed].min()))
        uncertain = ~confirmed
        n = int(uncertain.sum())
        status = "达到间距"
        if min_seen < gap:
            status = "低于间距"
        elif n and depth == levels:
            status = "细分未决"
        elif n and (used + 3 * n > limit or n > 60000):
            status = "预算未决"
        if status != "达到间距" or n == 0:
            limit_low = valid_min if n == 0 else min(valid_min, float(lower[uncertain].min()))
            if status in ("细分未决", "预算未决"):
                a = int(np.flatnonzero(uncertain)[np.argmin(lower[uncertain])])
                b = int(np.argmin(dist[a]))
                worst = (int(index[a]), bary[a, b].copy(), tri_pts[a, b].copy())
            face, witness, location = worst
            return dict(
                结论=status,
                通过=status == "达到间距",
                要求mm=gap,
                顶点最小有向距mm=min_vertex,
                采样最小有向距mm=min_seen,
                绝对间距下界mm=float(limit_low),
                预扣mm=float(safety),
                测点数=used,
                原三角面数=len(f),
                细分层=depth,
                未通过片数=n,
                定位面=face,
                重心=witness.tolist(),
                位置mm=location.tolist(),
            )
        index = np.repeat(index[uncertain], 4)
        q = tri_pts[uncertain]
        mid = 0.5 * (q + np.roll(q, -1, axis=1))
        md = nearest(surface.tree, mid.reshape(-1, 3))[-1].reshape(-1, 3)
        used += 3 * n
        v = bary[uncertain]
        bary = np.concatenate([v, 0.5 * (v + np.roll(v, -1, axis=1))], axis=1)[:, branch].reshape(-1, 3, 3)
        tri_pts = np.concatenate([q, mid], axis=1)[:, branch].reshape(-1, 3, 3)
        dist = np.concatenate([dist[uncertain], md], axis=1)[:, branch].reshape(-1, 3)
    raise ValueError("面距检查未结束")


def relieve(cloth, goal, surface, gap, *, radius=40.0, budget=16.0, rounds=20, levels=6, free=None):
    """Push a compact material neighbourhood, then measure the thick shell from scratch."""
    radius = number(radius, 0.01, 2.0e4, "扩散半径mm")
    budget = number(budget, 0.0, 500.0, "允许位移mm")
    rounds = count(rounds, 0, 100, "迭代次数")
    p = np.asarray(goal, float)
    check(p.shape == cloth.rest.shape and np.isfinite(p).all(), "修正目标点数或位置不符")
    mobile = (~cloth.pin).astype(float)
    if free is not None:
        weight = np.asarray(free, float)
        check(
            weight.shape == (cloth.n,) and np.all((weight >= 0.0) & (weight <= 1.0)), "自由权重须逐点给出"
        )
        mobile *= weight
    tri = tessellations(cloth.faces)
    result = p.copy()
    log = []
    for i in range(rounds + 1):
        shell = cloth.shell(result)
        test = clearance(surface, shell, tri, gap, levels=levels)
        if not log:
            before = test
        if test["通过"]:
            moved = np.linalg.norm(result - p, axis=1)
            check(np.all(moved[mobile == 0.0] == 0.0), "保护点发生变化")
            return result, dict(
                改前=before,
                改后=test,
                迭代=i,
                位移峰值mm=float(moved.max()),
                改动点数=int((moved > 1e-8).sum()),
                保护点数=int((mobile == 0.0).sum()),
                修正记录=log,
            )
        check(i < rounds, "整面间隙未满足，保留原件。" + test["结论"] + "，面号 " + str(test["定位面"]))
        check(test["结论"] != "预算未决", "测量规模超过预算，请分区")
        f = test["定位面"]
        face = tri[f] % cloth.n
        bary = np.asarray(test["重心"])
        center = bary @ cloth.rest[face]
        weight = mobile * np.maximum(0.0, 1.0 - np.sum((cloth.rest - center) ** 2, axis=1) / radius**2) ** 3
        effect = float(weight[face] @ bary)
        check(effect > 0.001, f"第 {f} 面的接触位置受保护或超出扩散半径，保留原件")
        location = np.asarray(test["位置mm"])
        _, normal, _, d = nearest(surface.tree, location[None, :])
        buffer = 0.02 + max(0.025, gap * 0.08) + 2.0 * test["预扣mm"]
        if test["结论"] == "细分未决":
            buffer += max(0.02, gap - test["绝对间距下界mm"])
        distance = max(gap - d[0], 0.0) + buffer
        step = weight[:, None] * (normal[0] * distance / effect)
        check(
            np.max(np.linalg.norm(result + step - p, axis=1)) <= budget + 1.0e-8,
            "整面避让超出限移，保留原件",
        )
        result += step
        log.append(dict(定位面=f, 重心=bary.tolist(), 推距mm=float(distance), 修前有向距mm=float(d[0])))
    raise ValueError("整面避让未结束")


def adjust(cloth, spec, support, gap, **kwargs):
    from .cloth_grade import correction

    p, stats = relieve(cloth, cloth.rest, support, gap, **kwargs)
    out, data = correction(cloth, spec, p)
    return out, data, stats
