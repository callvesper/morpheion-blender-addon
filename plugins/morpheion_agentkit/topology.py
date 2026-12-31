# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Oriented polygon edges and face-corner data. The render triangulation is never an editable edge."""

import hashlib
import numpy as np

from .core import check, corner_order, edge_key, edge_runs, distances, unit
from .function_mesh import check_quads
from .routes import number


def distinct(ids, size, what):
    check(
        type(ids) is list
        and len(ids) <= size
        and all(type(i) is int and 0 <= i < size for i in ids)
        and len(set(ids)) == len(ids),
        what + "需用不重复、从零开始的有效编号",
    )
    return np.asarray(ids, dtype=int)


def boundaries(a, b):
    nxt = dict(zip(a.tolist(), b.tolist()))
    check(len(nxt) == len(a) and set(nxt) == set(nxt.values()), "边界分叉或朝向不一致")
    sizes = []
    while nxt:
        k = start = next(iter(nxt))
        n = 0
        while k in nxt:
            k = nxt.pop(k)
            n += 1
        check(k == start and n >= 3, "开口边没有闭合")
        sizes.append(n)
    return sorted(sizes)


class Corners:
    """One directed half-edge per polygon corner. Keep both UVs at a seam."""

    def __init__(self, n, faces, uv):
        self.n = n
        self.size = size = np.fromiter(map(len, faces), int)
        check(
            0 < len(faces) <= 500000 and 3 <= n <= 250000 and np.isin(size, (3, 4)).all(),
            "仅支持 25 万点、50 万面内的三角形和四边形",
        )
        self.start, self.nxt = start, nxt = corner_order(size)
        self.owner = np.repeat(np.arange(len(size)), size)
        self.a = a = np.fromiter((k for f in faces for k in f), int)
        check(a.min() >= 0 and a.max() < n, "多边形点号越界")
        self.uv = np.asarray(uv, dtype=np.float32)
        check(self.uv.shape == (len(a), 2) and np.isfinite(self.uv).all(), "角点 UV 数目或数值错误")
        self.prev = prev = np.arange(len(a)) - 1
        prev[start] = start + size - 1
        self.b = b = a[nxt]
        key = edge_key(a, b, n)
        order, pos, count = edge_runs(key, stable=True)
        check(count.max() <= 2 and (a != b).all(), "多面共边或零长度边")
        self.left = left = order[pos]
        self.right = right = order[pos + count - 1]
        self.boundary = wall = count == 1
        check((a[left[~wall]] == b[right[~wall]]).all(), "邻面绕序不一致")
        self.keys = key[left]
        self.edges = np.column_stack((self.keys // n, self.keys % n))
        self.eid = np.empty_like(a)
        self.eid[order] = np.repeat(np.arange(len(pos)), count)
        self.seam = (
            wall
            | (self.uv[left] != self.uv[nxt[right]]).any(1)
            | (self.uv[right] != self.uv[nxt[left]]).any(1)
        )

    def edge_ids(self, pairs):
        values = np.asarray(pairs)
        check(values.ndim == 2 and values.shape[1] == 2 and len(values), "请给一组端点对")
        key = edge_key(*values.T, self.n)
        j = np.searchsorted(self.keys, key)
        check(
            (j < len(self.keys)).all() and np.array_equal(self.keys[j], key),
            "指定的边不存在，四边面的显示对角线不能作为输入",
        )
        return j


class Surface(Corners):
    """Coordinates in mm. A tag identifies a region whose boundary cannot be rewired."""

    def __init__(self, points, faces, uv, labels=None):
        self.p = p = np.asarray(points, dtype=float)
        check(
            p.shape == (len(p), 3) and np.isfinite(p).all() and np.max(abs(p), initial=0) <= 1e5,
            "点位应为有限毫米坐标",
        )
        self.faces = faces
        super().__init__(len(p), faces, uv)
        self.tags = np.zeros(len(faces), int) if labels is None else np.asarray(labels, dtype=int)
        check(self.tags.shape == (len(faces),), "面组长度与面数不符")
        self.rim = boundaries(self.a[self.left[self.boundary]], self.b[self.left[self.boundary]])
        self.val = np.bincount(self.edges.ravel(), minlength=self.n)
        check(self.val.min() >= 2, "存在孤点或孤边")
        self.split = self.boundary | (self.tags[self.owner[self.left]] != self.tags[self.owner[self.right]])
        self.border = np.zeros(self.n, bool)
        self.border[self.edges[self.boundary]] = True
        self.check_fans()
        q = self.start[self.size == 4, None] + np.arange(4)
        check_quads(p, self.a[q])
        self.normal, self.angle, self.area = self.geometry(p)
        self.chi = len(p) - len(self.edges) + len(faces)

    def check_fans(self):
        # Successor around a vertex is the next corner of the twin. Double
        # the walk to find the terminal corner (open) or cycle minimum (closed).
        twin = np.arange(len(self.a))
        il = self.left[~self.boundary]
        ir = self.right[~self.boundary]
        twin[il], twin[ir] = ir, il
        nxt = self.nxt[twin]
        ends = self.left[self.boundary]
        nxt[ends] = ends
        label = np.arange(len(nxt))
        label[self.border[self.a]] = len(nxt)
        label[ends] = ends
        for _ in range(int(self.val.max()).bit_length()):
            label = np.minimum(label, label[nxt])
            nxt = nxt[nxt]
        incidence = np.empty(self.n, int)
        incidence[self.a] = label
        check((label == incidence[self.a]).all(), "一个顶点上有不连续的扇区")

    def geometry(self, p):
        ab = p[self.b] - p[self.a]
        ac = -ab[self.prev]
        cross = np.cross(ab, ac)
        heights = np.linalg.norm(cross, axis=1)
        check(heights.min() > 2e-8, "存在退化或翻折面角")
        normal = np.add.reduceat(cross, self.start, axis=0)
        check((np.einsum("ij,ij->i", normal[self.owner], cross) > 0).all(), "存在翻折面角")
        area = np.linalg.norm(normal, axis=1) / self.size
        # Three corners contribute 6 times the triangle area. The quad sum is 4 times its vector area.
        area[self.size == 3] *= 0.5
        angle = np.degrees(np.arctan2(heights, np.einsum("ij,ij->i", ab, ac)))
        return unit(normal), np.minimum.reduceat(angle, self.start), area

    def edge(self, pair):
        check(type(pair) is list and len(pair) == 2, "边用两个端点号")
        distinct(pair, self.n, "边")
        return int(self.edge_ids([pair])[0])

    def ring(self, pair):
        todo = [self.edge(pair)]
        seen = set()
        while todo:
            edge = todo.pop()
            if edge in seen:
                continue
            seen.add(edge)
            for j in (self.left[edge], self.right[edge]):
                if self.size[self.owner[j]] == 4:
                    todo.append(int(self.eid[self.nxt[self.nxt[j]]]))
        return np.asarray(sorted(seen), int)

    def select(self, request, names):
        if "面" in request:
            take = distinct(request.pop("面"), len(self.faces), "选面")
        elif "定位" in request:
            k = request.pop("定位")
            radius = number(request.pop("半径", None), 0.05, 80, "半径")
            d = distances(dict(p1=self.p, e=self.edges), k, radius)
            take = np.flatnonzero(np.minimum.reduceat(d[self.a], self.start) < radius)
        elif "面组" in request:
            keys = request.pop("面组")
            check(
                type(keys) is list
                and keys
                and all(type(k) is str and k in names for k in keys)
                and len(set(keys)) == len(keys),
                "面组需用不重复的现有组名",
            )
            take = np.flatnonzero(np.isin(self.tags, [i for i, k in enumerate(names) if k in keys]))
        else:
            check(request.pop("全部", False) is True, "请明确指定面、面组、定位与半径，或全部")
            take = np.arange(len(self.faces))
        check(len(take) > 0, "选面为空")
        return np.sort(take)

    def stamp(self):
        h = hashlib.sha256()
        for v, t in (
            (self.p, "<f8"),
            (self.size, "<i4"),
            (self.a, "<i4"),
            (self.uv, "<f4"),
            (self.tags, "<i4"),
        ):
            h.update(np.ascontiguousarray(v, dtype=t))
        return h.hexdigest()

    def stats(self, verbose=False):
        length = np.linalg.norm(self.p[self.edges[:, 0]] - self.p[self.edges[:, 1]], axis=1)
        unusual = np.flatnonzero(~self.border & (self.val != 4))
        short = int(length.argmin())
        sharp = int(self.angle.argmin())
        report = dict(
            点=self.n,
            边=len(self.edges),
            面=len(self.size),
            三角面=int((self.size == 3).sum()),
            四边面=int((self.size == 4).sum()),
            欧拉数=self.chi,
            开口数=len(self.rim),
            边界边=int(self.boundary.sum()),
            UV缝边=int(self.seam.sum()),
            内部非四价点=len(unusual),
            最小角度=round(float(self.angle[sharp]), 6),
            最小角面=sharp,
            最短边=self.edges[short].tolist(),
            边长mm=np.percentile(length, [0, 50, 100]).round(7).tolist(),
        )
        if verbose:
            counts = np.bincount(self.val)
            report.update(
                各开口边数=self.rim,
                点价={int(k): int(counts[k]) for k in np.flatnonzero(counts)},
                内部非四价点号=unusual[:64].tolist(),
                最小角面点号=self.faces[sharp],
                小于15度面数=int((self.angle < 15).sum()),
                连接与点位摘要=self.stamp(),
            )
        return report
