# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Find clearance around explicitly supplied obstacles on a shared Euclidean grid."""

from heapq import heappop, heappush

import numpy as np

from .core import check
from .locks import count, label
from .routes import number, vec


class Passage:
    """Accumulate minimum unsigned distances from multiple poses, in a common rest frame.
    On a straight edge the two endpoint cones give a conservative clearance.
    """

    def __init__(self, lo, step, shape, reach):
        self.origin = np.array(vec(lo, 3, 1.0e5, "起点坐标"))
        self.step = number(step, 0.01, 1000.0, "格距mm")
        check(type(shape) is list and len(shape) == 3, "格数应有三个维度")
        self.shape = np.array([count(i, 2, 192, "格数") for i in shape])
        check(self.shape.prod() <= 140000, "通道格点超过 14 万")
        self.cap = number(reach, 0.01, 1.0e4, "搜索半径mm")
        self.index = np.indices(tuple(self.shape)).reshape(3, -1).T
        self.points = self.origin + self.index * self.step
        self.field = np.full(len(self.points), self.cap)
        self.owners = np.full(len(self.points), -1, dtype=int)
        self.samples = []
        offsets = np.indices((3, 3, 3)).reshape(3, 27).T - 1
        self.moves = offsets[np.any(offsets != 0, axis=1)]
        self.lengths = np.linalg.norm(self.moves, axis=1) * self.step
        self.cost = 0

    def _add(self, d, mask, tag):
        check(d.shape == (len(mask),) and np.isfinite(d).all(), "距离场坐标异常")
        changed = d < self.field[mask]
        self.owners[mask[changed]] = len(self.samples)
        self.field[mask[changed]] = d[changed]
        self.samples.append(tag)

    def spheres(self, balls, tag):
        check(type(balls) is list and 0 < len(balls) <= 1200, "球障碍应有 1–1200 项")
        check(self.cost + len(balls) * len(self.points) <= 80000000, "球与格点测量预算超限")
        d = np.full(len(self.points), self.cap)
        for sphere in balls:
            r = vec(sphere, 4, 2.0e5, "障碍球")
            check(r[3] > 0, "球半径应为正")
            d = np.minimum(d, np.linalg.norm(self.points - r[:3], axis=1) - r[3])
        self._add(d, np.arange(len(d)), tag)
        self.cost += len(balls) * len(d)

    def surface(self, points, tri, tag):
        from .lock_guard import tree

        p = np.asarray(points, float)
        f = np.asarray(tri)
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and len(p)
            and np.isfinite(p).all()
            and f.ndim == 2
            and f.shape[1] == 3
            and len(f)
            and np.issubdtype(f.dtype, np.integer)
            and f.min() >= 0
            and f.max() < len(p),
            "需要有限点列和有效的三角面",
        )
        # Crop by triangle bounds, not by vertex inclusion.
        xyz = p[f]
        low = self.origin - self.cap
        high = self.points[-1] + self.cap
        use = ((xyz.max(1) >= low) & (xyz.min(1) <= high)).all(1)
        ids, faces = np.unique(f[use], return_inverse=True)
        if not len(ids):
            self.samples.append(tag)
            return
        q = p[ids]
        mask = np.flatnonzero(
            ((self.points >= q.min(0) - self.cap) & (self.points <= q.max(0) + self.cap)).all(1)
        )
        obj = tree(q, faces.reshape(-1, 3))
        data = [obj.find_nearest(x, self.cap)[-1] for x in self.points[mask]]
        d = np.array([self.cap if x is None else x for x in data], float)
        self._add(d, mask, tag)

    def key(self, value):
        check(
            type(value) is list
            and len(value) == 3
            and all(type(x) is int and 0 <= x < k for x, k in zip(value, self.shape)),
            "格点位置无效",
        )
        return int(np.ravel_multi_index(tuple(value), tuple(self.shape)))

    def find(self, start, end, radius, preferred=None):
        radius = number(radius, 0.001, self.cap, "所需半径mm")
        target = self.cap if preferred is None else number(preferred, radius, self.cap, "期望净空mm")
        a, b = self.key(start), self.key(end)
        check(a != b and self.samples, "请先输入障碍，指定不同的首末点")
        check(min(self.field[a], self.field[b]) >= radius, "通道端点净空不足")
        distance = np.linalg.norm(self.points - self.points[b], axis=1)
        weights = 1.0 + 12.0 * np.maximum(0.0, 1.0 - self.field / target) ** 2
        previous = np.full(len(self.points), -1, dtype=int)
        scores = np.full(len(self.points), np.inf)
        scores[a] = 0.0
        todo = [(float(distance[a]), 0.0, a)]
        used = 0
        with_margin = radius + 1.0e-6
        stride = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        shifts = self.moves @ stride
        while todo:
            _, score, u = heappop(todo)
            if score > scores[u]:
                continue
            used += 1
            if u == b:
                break
            near = self.index[u] + self.moves
            valid = np.flatnonzero(((near >= 0) & (near < self.shape)).all(1))
            nxt = shifts[valid] + u
            length = self.lengths[valid]
            lower = (self.field[nxt] + self.field[u] - length) * 0.5
            trial = score + length * (weights[u] + weights[nxt]) * 0.5
            for j in np.flatnonzero(
                (lower >= with_margin) & (self.field[nxt] >= with_margin) & (trial < scores[nxt])
            ):
                v = nxt[j]
                scores[v] = trial[j]
                previous[v] = u
                heappush(todo, (float(scores[v] + distance[v]), float(scores[v]), int(v)))
        check(previous[b] >= 0, "没有找到具备所需净空的连续路径，检查格距、搜索半径与空隙")
        indices = []
        k = b
        while k >= 0:
            indices.append(k)
            k = int(previous[k])
        indices = indices[::-1]
        points = self.points[indices]
        d = self.field[indices]
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        bounds = np.minimum(np.minimum(d[1:], d[:-1]), (d[1:] + d[:-1] - length) * 0.5)
        i = int(bounds.argmin())
        which = i + int(d[i + 1] < d[i])
        key = self.owners[indices[which]]
        return points, dict(
            输入批次=len(self.samples),
            格点总数=len(self.points),
            访问数=used,
            路径格点数=len(points),
            长度mm=float(length.sum()),
            净空下界mm=float(bounds[i]),
            最窄段=i,
            近端样本=self.samples[key] if key >= 0 else None,
        )


def route(raw):
    check(
        type(raw) is dict
        and {"组名", "原点", "格距mm", "格数", "搜索半径mm", "起格", "终格", "半径mm", "球组"}
        <= raw.keys()
        <= {
            "组名",
            "原点",
            "格距mm",
            "格数",
            "搜索半径mm",
            "起格",
            "终格",
            "半径mm",
            "球组",
            "余量mm",
            "期望净空mm",
        },
        "通道参数不符",
    )
    field = Passage(raw["原点"], raw["格距mm"], raw["格数"], raw["搜索半径mm"])
    check(type(raw["球组"]) is list and 1 <= len(raw["球组"]) <= 1200, "需要逐批球组")
    for i, row in enumerate(raw["球组"]):
        field.spheres(row, i + 1)
    r = number(raw["半径mm"], 0.001, 1.0e4, "半径mm")
    margin = number(raw.get("余量mm", 0.0), 0.0, 1.0e4, "余量mm")
    points, stats = field.find(raw["起格"], raw["终格"], r + margin, raw.get("期望净空mm"))
    check(len(points) <= 1024, "路径超过 1024 个控制点，请分段")
    tube = dict(
        名="穿行线", 形="圆线", 路径=[[*p, r] for p in points.tolist()], 保护点=1, 分段=1, 最小保宽比=1.0
    )
    return dict(组名=label(raw["组名"]), 零件=[tube]), dict(
        stats, 半径mm=r, 余量下界mm=stats["净空下界mm"] - r
    )
