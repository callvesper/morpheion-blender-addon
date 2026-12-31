# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rigid fittings on a deformable patch. Keep the material centre, estimate orientation from neighbours."""

import heapq

import numpy as np

from .core import check
from .flow_grid import transform
from .locks import count
from .routes import number, vec
from .sweep import normalized


def neighborhood(points, edges, face, radius, *, cap=1024):
    """Only walk material edges. Nearby loose layers must never influence the rotation."""
    p = np.asarray(points, float)
    edges = np.asarray(edges)
    root = np.asarray(face)
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and len(p) >= 3
        and np.isfinite(p).all()
        and edges.ndim == 2
        and edges.shape[1] == 2
        and len(edges) > 0
        and np.issubdtype(edges.dtype, np.integer)
        and 0 <= edges.min()
        and edges.max() < len(p)
        and root.shape in ((3,), (4,))
        and np.issubdtype(root.dtype, np.integer)
        and 0 <= root.min()
        and root.max() < len(p)
        and len(np.unique(root)) == len(root),
        "需要有效的挂面点号和原始材料边",
    )
    r = number(radius, 1e-5, 1e5, "挂面半径mm")
    distance = np.linalg.norm(p - p[root].mean(0), axis=1)
    check(distance[root].max() < r, "邻域半径要覆盖整个挂面")
    adj = {}
    for a, b in edges[(distance[edges] < r).all(1)].tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    check(all(b in adj.get(a, ()) for a, b in zip(root, np.roll(root, -1))), "首面边在网格中不存在")
    ids = root.tolist()
    best = {k: float(distance[k]) for k in ids}
    queue = [(d, k) for k, d in best.items()]
    heapq.heapify(queue)
    while queue:
        d, a = heapq.heappop(queue)
        if d > best[a]:
            continue
        for b in adj[a]:
            step = d + float(np.linalg.norm(p[b] - p[a]))
            if step < best.get(b, r):
                best[b] = step
                check(len(best) <= cap, "挂面邻域超出点数预算，请减小半径")
                heapq.heappush(queue, (step, b))
    ids += sorted(best.keys() - set(ids))
    check(len(ids) > len(root), "挂点没有邻面支撑，请增大半径或用单面")
    x = np.array([best[i] / r for i in ids])
    w = (1 - x * x) ** 2
    return np.asarray(ids, int), w / w.sum()


def plate(q, corners):
    p = np.asarray(q, float)
    t = p[..., :3, :]
    return t + (p[..., :corners, :].mean(-2) - t.mean(-2))[..., None, :]


def fit(q, weights, *, max_step=90.0):
    """Rest→pose Kabsch orientation for each sample. Translation is resolved separately."""
    p = np.asarray(q, float)
    w = np.asarray(weights, float)
    check(
        p.ndim == 3
        and p.shape[2] == 3
        and 2 <= len(p) <= 2000
        and 3 <= p.shape[1] <= 8192
        and p.size <= 9_000_000
        and np.isfinite(p).all()
        and abs(p).max() < 1e6
        and w.shape == p.shape[1:2]
        and np.isfinite(w).all()
        and w.min() >= 0.0
        and w.max() <= 1e6
        and w.sum() > 1e-10,
        "挂面位置或权重异常",
    )
    w = w / w.sum()
    center = np.einsum("fnc,n->fc", p, w)
    base = p - center[:, None, :]
    cov = base.transpose(0, 2, 1) @ (base[0] * w[:, None])
    u, s, vt = np.linalg.svd(cov)
    check(np.all(s[:, 1] > np.maximum(1e-10, s[:, 0] * 1e-6)), "邻域不足以确定朝向，检查局部坍缩和权重")
    sign = np.linalg.det(u @ vt)
    check(not np.any((sign < 0) & (s[:, 1] - s[:, 2] < s[:, 0] * 1e-6)), "邻域翻面且旋转不唯一")
    u[:, :, 2] *= np.where(sign < 0.0, -1.0, 1.0)[:, None]
    r = u @ vt
    r[0] = np.eye(3)
    theta = np.rad2deg(np.arccos(np.clip(((r[1:] * r[:-1]).sum((1, 2)) - 1.0) * 0.5, -1.0, 1.0)))
    check(
        theta.max() <= number(max_step, 1e-6, 180.0, "允许单步转角") + 1e-7,
        "邻域单步转角过大，请加密轨迹或检查挂面",
    )
    diff = base[0] @ r.transpose(0, 2, 1) - base
    rms = np.sqrt(((diff**2).sum(2) @ w).max())
    return (
        r,
        center,
        dict(参与点数=len(w), 最大单步转角度=float(theta.max()), 局部刚性拟合峰方均根mm=float(rms)),
    )


def anchor(r, pivot, centers):
    p = np.asarray(pivot, float)
    c = np.asarray(centers, float)
    check(
        r.shape == (len(c), 3, 3)
        and p.shape == (3,)
        and c.shape == (len(r), 3)
        and np.linalg.norm(c[0] - p) < 1e-5,
        "挂点首帧与支点不一致",
    )
    m = np.repeat(np.eye(4)[None], len(r), axis=0)
    m[:, :3, :3] = r
    m[:, :3, 3] = c - r @ p
    return transform(m)


def follow_patch(triangle, weights, off, origin, region):
    check(type(region) is dict and set(region) == {"面点数", "权重", "邻域轨"}, "挂面邻域字段不同")
    corners = count(region["面点数"], 3, 4, "面点数")
    data = region["邻域轨"]
    n = len(triangle)
    check(
        type(data) is list
        and len(data) == n
        and type(data[0]) is list
        and corners < len(data[0]) <= 1024
        and len(data[0]) * n <= 1200000
        and all(type(row) is list and len(row) == len(data[0]) for row in data),
        "邻域轨迹需要与三角轨逐帧同步",
    )
    w = vec(region["权重"], len(data[0]), 1e5, "挂面权重")
    v = np.array([[vec(x, 3, 2e5, "邻域坐标") for x in row] for row in data])
    check(np.max(abs(plate(v, corners) - triangle)) < 1e-6, "邻域与挂面不同步")
    r, _, stats = fit(v, w)
    a, b, c = triangle.transpose(1, 0, 2)
    x = normalized(b - a, "挂面边坍缩")
    z = normalized(np.cross(b - a, c - a), "挂面退化")
    chart = np.stack((x[0], np.cross(z[0], x[0]), z[0]), axis=1)
    # The material point is exact. A rough local normal cannot wobble the offset.
    center = np.einsum("nij,i->nj", triangle, weights / weights.sum()) + r @ (chart @ off)
    m = anchor(r, origin, center)
    residual = np.linalg.norm(r @ origin + m[:, :3, 3] - center, axis=1)
    return m, dict(
        stats,
        支点峰差mm=float(residual.max()),
        移动峰距mm=float(np.linalg.norm(center - origin, axis=1).max()),
    )


def payload(paths, weights, corners):
    p = np.asarray(paths, float)
    check(
        p.ndim == 3
        and 3 <= corners <= 4
        and corners < p.shape[1] <= 1024
        and p.shape[2] == 3
        and p.shape[1] * len(p) <= 1200000
        and np.shape(weights) == p.shape[1:2],
        "邻域轨迹尺寸不符",
    )
    return dict(面点数=corners, 权重=np.asarray(weights, float).tolist(), 邻域轨=p.tolist())
