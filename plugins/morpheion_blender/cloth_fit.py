# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Projection and material transport against a mesh supplied explicitly by the caller."""

import numpy as np

from .cloth import dot
from .core import check, component_labels
from .sweep import normalized


def nearest(bvh, p):
    rows = [bvh.find_nearest(q) for q in p]
    check(rows and all(i is not None for _, _, i, _ in rows), "邻面查找失败")
    q, n, f, d = [np.asarray(values) for values in zip(*rows)]
    sign = np.where(dot(p - q, n) >= 0.0, 1.0, -1.0)
    return q, n, f, d * sign


def basis(p, tri):
    a, b, c = p[tri].transpose(1, 0, 2)
    x = normalized(b - a, "附着面退化")
    z = normalized(np.cross(x, c - a), "附着面退化")
    return np.stack((x, np.cross(z, x), z), axis=-1)


class Seat:
    """Bind a point to triangle barycentrics and a co-rotating local offset in mm."""

    def __init__(self, support, p):
        q, _, idx, self.d = nearest(support.tree, p)
        self.faces = support.f[idx]
        self.size = len(support.p)
        a, b, c = support.p[self.faces].transpose(1, 0, 2)
        e, f = b - a, c - a
        n = np.cross(e, f)
        det = dot(n, n)
        check(det.min() > 1.0e-18, "材料坐标落到退化面")
        t = dot(np.cross(q - a, f), n) / det
        u = dot(np.cross(e, q - a), n) / det
        bary = np.stack((1.0 - t - u, t, u), axis=1).clip(0.0, 1.0)
        self.weights = bary / bary.sum(1, keepdims=True)
        self.offset = np.einsum("nij,ni->nj", basis(support.p, self.faces), p - self.foot(support.p))

    def foot(self, p):
        check(p.shape == (self.size, 3), "附着面点数变化")
        return np.einsum("ni,nij->nj", self.weights, p[self.faces])

    def at(self, p):
        return self.foot(p) + np.einsum("nij,nj->ni", basis(p, self.faces), self.offset)


class Support:
    def __init__(self, p, f, closed=False):
        self.p = p = np.asarray(p, float)
        self.f = f = np.asarray(f)
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and np.isfinite(p).all()
            and f.ndim == 2
            and f.shape[1] == 3
            and f.size
            and f.dtype.kind in "iu"
            and f.min() >= 0
            and f.max() < len(p),
            "承载面数据异常",
        )
        if closed:
            a = f.ravel().astype(np.int64)
            b = np.roll(f, -1, 1).ravel().astype(np.int64)
            ids = np.unique(a * len(p) + b)
            check(
                len(ids) == len(a) and np.array_equal(ids, np.sort(b * len(p) + a)),
                "避让需要有向封闭网格，请检查边界与法线",
            )
            groups = component_labels(np.ones(len(p), bool), np.column_stack((a, b)))
            root = groups[f[:, 0]]
            a, b, c = p[f].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            volume = np.bincount(root, weights=dot(normal, a - p[root]))
            check(
                dot(normal, normal).min() > 1.0e-18 and np.min(volume[np.unique(root)]) > 1.0e-9,
                "请检查承载面各个连通分量的法向和退化面",
            )
        from .lock_guard import tree

        self.tree = tree(p, f)

    def measure(self, p, f):
        _, _, _, gaps = nearest(self.tree, p)
        from .lock_guard import tree

        hits = self.tree.overlap(tree(p, f))
        i = int(gaps.argmin())
        return dict(
            采样点数=len(p),
            最小有向距mm=float(gaps[i]),
            点号=i,
            最近绝对距mm=float(abs(gaps).min()),
            负向点数=int(np.sum(gaps < 0)),
            相交候选对=len(hits),
            首对=list(hits[0]) if hits else None,
        )

    def push(self, p, margin, fixed, *, steps=12, check_all=True):
        """Resolve sampled penetrations. A second mesh-to-mesh check is required on the finished shell."""
        x = p.copy()
        test = np.arange(len(p))
        for k in range(steps + 1):
            q, n, _, d = nearest(self.tree, x[test])
            mask = d < margin - 1e-6
            if not mask.any():
                return x
            test = test[mask]
            check(not fixed[test].any(), "固定区低于指定间隙，保留原形")
            if k == steps:
                break
            x[test] = q[mask] + n[mask] * (margin + 0.0003)
        check(not check_all, "局部多面冲突，无法在给定步数内避让")
        return x


def cushion(cloth, p, iterations=12):
    """Spread the minimum contact correction without smoothing the underlying folds."""
    delta = p - cloth.rest
    length = np.linalg.norm(delta, axis=1)
    if not length.max():
        return p
    unit = delta / np.maximum(length[:, None], 1.0e-10)
    i, j = np.vstack([cloth.edges, cloth.edges[:, ::-1]]).T
    total = np.bincount(i)
    for _ in range(iterations):
        average = np.column_stack([np.bincount(i, weights=x[j]) for x in delta.T]) / total[:, None]
        delta = 0.30 * delta + 0.70 * average
        delta += unit * np.maximum(0.0, length - dot(delta, unit))[:, None]
        delta[cloth.pin] = 0.0
    return cloth.rest + delta


def avoid(cloth, spec, support, margin):
    from .cloth import Cloth
    from .routes import number

    gap = number(margin, 0.001, 500.0, "目标间隙")
    p = support.push(cloth.rest, gap, cloth.pin)
    p = support.push(cushion(cloth, p), gap, cloth.pin)
    index = np.flatnonzero((p != cloth.plain).any(1))
    rows = [[int(i), *(p[i] - cloth.plain[i]).tolist()] for i in index]
    edited = dict(spec, 修正mm=rows)
    item = Cloth(edited)
    report = support.measure(item.skin, item.tri)
    check(
        not report["相交候选对"] and report["最小有向距mm"] >= gap - 0.0001,
        "外面或面内仍与承载面冲突，请加密或调整法向",
    )
    return item, edited, report
