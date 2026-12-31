# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Minimum retained midpoint set for a particular high-resolution stroke.

An omitted first-generation midpoint has the displacement of its original
edge. Nested edits need a separate search: a retained parent can remove a
child's residual. Both paths check actual material triangles and transitions.
"""

from collections import defaultdict
from heapq import heappop, heappush
from itertools import combinations
import math
import numpy as np

from .core import check, component_labels
from .material_error import FaceError
from .refine import tiles, children, change
from .review_data import ranked, PIN_LIMIT
from .rewire import corner_angles, uv_area
from .stencil import Stencil, Transfer


def regions(dense, ids, trace):
    if not ids:
        return []
    vertices = np.asarray(sorted(ids), int)
    local = np.zeros(dense.n, bool)
    local[vertices] = True
    labels = component_labels(local, dense.edges)
    sets = defaultdict(list)
    for i in vertices.tolist():
        sets[int(labels[i])].append(i)

    def priority(group):
        return int(group[np.argmax(trace["gap"][group])])

    return sorted(sets.values(), key=lambda g: (-trace["gap"][priority(g)], priority(g)))


def check_source(d):
    check(
        all(
            op.get("保面")
            and (
                op.get("操作") in ("细分", "环切", "切边")
                or (
                    op.get("操作") == "局部环切"
                    and all(line.get("比例", 0.5) == 0.5 for line in op.get("线路", [op]))
                )
            )
            for op in d.ops
        )
        and not d.transfer.movable().any(),
        "仅支持保面中点细分，改线或平滑网保留密网原笔",
    )


def material_pairs(d):
    check_source(d)
    pairs = {}
    for k in range(d.original.n, d.net.n):
        src = d.transfer.describe(k)
        check(
            len(src) == 2 and all(w == 0.5 for i, w in src),
            "需要直接来自原点的中点，嵌套加密需逐层求解",
        )
        pair = tuple(i for i, w in src)
        check(pair not in pairs, "存在重合的来源中点")
        pairs[pair] = k
    check(pairs, "没有可选的密网中点")
    return pairs


def split(face, mids, center):
    if len(face) == 4 and center is None and None not in mids:
        # A fully cut boundary without a diagonal midpoint still has
        # a valid tessellation inside the two original triangles.
        faces = children(face[:3], [*mids[:2], None], None) + children(
            [face[0], *face[2:]], [None, *mids[2:]], None
        )
    else:
        faces = tiles(face, mids, center, True)
    return faces


class Choices:
    """A face has at most four real edges and one old material diagonal."""

    def __init__(self, d, pairs, edited, limit, surface_limit):
        net, base = d.original, d.fine
        self.surface_limit = surface_limit
        self.net = net
        self.pairs = pairs
        self.source = {v: k for k, v in pairs.items()}
        self.base = base
        self.edited = edited
        self.limit = limit
        self.by_face = defaultdict(set)
        self.by_point = {}
        self.cache = {}
        quad = np.flatnonzero(net.size == 4)
        ab = np.sort(net.a[net.start[quad, None] + [0, 2]], axis=1)
        keys = ab[:, 0] * net.n + ab[:, 1]
        order = keys.argsort()
        keys = keys[order]
        for (a, b), k in pairs.items():
            key = a * net.n + b
            j = int(np.searchsorted(net.keys, key))
            lo, hi = np.searchsorted(keys, [key, key + 1])
            if j < len(net.keys) and net.keys[j] == key:
                check(lo == hi, "真实边与材料对角线来源不唯一")
                faces = {int(net.owner[net.left[j]]), int(net.owner[net.right[j]])}
            else:
                check(hi - lo == 1, "未找到唯一的原网对角面")
                faces = {int(quad[order[lo]])}
            self.by_point[k] = faces
            for face in faces:
                self.by_face[face].add(k)

        self.error = FaceError(d, self.source, self.by_face)

    def touched(self, ids):
        return {f for k in ids for f in self.by_point[k]}

    def parts(self, i, selected):
        face = self.net.faces[i]
        uv = {v: self.net.uv[self.net.start[i] + j] for j, v in enumerate(face)}

        def mid(a, b):
            k = self.pairs.get((min(a, b), max(a, b)))
            if k in selected:
                uv[k] = (uv[a] + uv[b]) * 0.5
                return k

        mids = [mid(a, b) for a, b in zip(face, face[1:] + face[:1])]
        center = mid(face[0], face[2]) if len(face) == 4 else None
        return [(q, [uv[v] for v in q]) for q in split(face, mids, center)]

    def quality(self, i, picks):
        key = i, tuple(sorted(picks))
        if key not in self.cache:
            result = []
            try:
                parts = self.parts(i, picks)
                for points, coords in parts:
                    turn = uv_area(np.asarray(coords, float))
                    check((turn * turn[0] > 0).all(), "切分角点 UV 翻转")
                    x, n = corner_angles(self.base[points])
                    y, m = corner_angles(self.edited[points])
                    check(n @ m > 0 and n @ self.net.normal[i] > 0, "切分面翻折")
                    result.append((x, y))
                gap = self.error.maximum(i, [part for part, _ in parts], self.edited)
                self.cache[key] = (float(np.min(result)), gap)
            except ValueError:
                self.cache[key] = (0.0, math.inf)
        return self.cache[key]

    def valid(self, i, picks):
        angle, loss = self.quality(i, picks)
        return angle >= max(1e-8, self.limit) and loss <= self.surface_limit

    def extend(self, i, picks):
        """Only minimal local supersets. Every feasible completion contains one."""
        options = []
        free = sorted(self.by_face[i] - picks)
        for n in range(1, len(free) + 1):
            for added in combinations(free, n):
                more = frozenset(added)
                if not any(s <= more for s in options) and self.valid(i, picks | more):
                    options.append(more)
        return options

    def partitions(self, required):
        """Two repair sites interact only through a shared candidate face.

        Traverse *all* eligible midpoints (including optional transitions).
        Splitting only on the connected components of losses would miss
        bridges. With disjoint sets of faces both objective costs add.
        """
        remaining = set(required)
        for root in sorted(required):
            if root not in remaining:
                continue
            pending = [root]
            seen = {root}
            seeds = set()
            while pending and remaining:
                k = pending.pop()
                if k in remaining:
                    remaining.remove(k)
                    seeds.add(k)
                for f in self.by_point[k]:
                    for j in self.by_face[f]:
                        if j not in seen:
                            pending.append(j)
                            seen.add(j)
            yield seeds

    def solve(self, required, cap, audit, max_checks=4096):
        """Best-first by number of points, number of touched faces, then IDs."""
        check(len(required) <= cap, "必留点数超过增点上限")
        chosen = set(required)
        audit["已验组合数"] = 0 if required else 1
        for seeds in self.partitions(required):
            chosen.update(self.complete(seeds, cap - len(chosen), audit, max_checks))
        return tuple(sorted(chosen))

    def complete(self, seeds, extra_limit, audit, max_checks):
        # Keep only **optional** IDs in the queue. A large mandatory interior
        # is fixed and cannot change the ordering of competing solutions.
        pending = []
        seen = set()
        blocked = False
        fixed = self.touched(seeds)
        invalid = {f for f in fixed if not self.valid(f, self.by_face[f] & seeds)}

        def enqueue(points):
            nonlocal blocked
            if len(points) > extra_limit:
                blocked = True
                return
            if points not in seen:
                seen.add(points)
                heappush(pending, (len(points), len(self.touched(points) - fixed), tuple(sorted(points))))

        enqueue(frozenset())
        while pending:
            check(audit["已验组合数"] < max_checks, "过渡区组合过多，尚未证明最小范围")
            _, _, ids = heappop(pending)
            active = frozenset(ids)
            audit["已验组合数"] += 1
            conflicts = None
            for f in sorted(invalid | self.touched(ids)):
                picks = {k for k in self.by_face[f] if k in seeds or k in active}
                if not self.valid(f, picks):
                    extra = self.extend(f, picks)
                    if conflicts is None or len(extra) < len(conflicts):
                        conflicts = extra
                        audit["受限原面"] = f
                    if not extra:
                        break
            if conflicts is None:
                audit.pop("受限原面", None)
                return ids
            for added in conflicts:
                enqueue(active | added)
        raise ValueError(
            "增点上限内无满足条件的补点范围"
            if blocked
            else "现有中点不能同时满足面角、面内限差与过渡要求"
        )

    def rebuild(self, ids):
        """Retain exact dense samples without re-evaluating the brush on new topology."""
        net = self.net
        small = {k: net.n + i for i, k in enumerate(ids)}
        updates = {v: {x: 0.5 for x in self.source[k]} for k, v in small.items()}
        step = Stencil(net.n, net.n + len(ids), updates)
        expand = Transfer(net.n)
        expand.append(step)
        # Map from the retained mesh into the unmodified original dense ID order.
        back = Transfer(step.count)
        lookup = {
            k: ({small[k]: 1.0} if k in small else {a: 0.5, b: 0.5}) for (a, b), k in self.pairs.items()
        }
        back.append(Stencil(step.count, len(self.edited), lookup))
        return self.splice(ids, small, step, expand, back)

    def splice(self, ids, small, step, expand, back):
        net = self.net
        if not ids:
            return net, np.arange(len(net.faces)), expand, back, {}
        pieces = {}
        for i in self.touched(ids):
            parts = self.parts(i, small)
            pieces[i] = [([small.get(k, k) for k in q], uv) for q, uv in parts]
        after, parent, _, note = change(net, pieces, step, {})
        return after, parent, expand, back, note


def necessary(groups, trace, surface_limit):
    return (
        set(groups["回传超差"])
        | set(groups["保护失准"])
        | set(np.flatnonzero(trace["gap"] > surface_limit).tolist())
    )


def candidate(d, trace, tol, angle, budget, report, verbose, surface_limit=0.001):
    q = trace["p"]
    n = d.original.n
    groups = ranked(trace, tol)
    failures = necessary(groups, trace, surface_limit)
    check_source(d)
    multi = any((step.col >= n).any() for step in d.transfer.steps)
    if multi:
        from .multilevel import Hierarchy

        choice = Hierarchy(d, trace, tol, angle, surface_limit)
        needed = choice.required(failures)
        report.update(
            加密层数=max(choice.depth.values()), 原待修点数=len(failures),
            多级范围="按原步骤切分，保留子点须同时保留父点",
        )
    else:
        needed = failures
    lost = set(groups["保护失准"])
    chunks = regions(d.net, needed, trace)

    def area(chunk):
        peak = int(chunk[np.argmax(trace["gap"][chunk])])
        item = dict(
            必留点数=len(chunk),
            峰点=peak,
            回投误差mm=float(trace["gap"][peak]),
            失准保护点数=len(lost.intersection(chunk)),
        )
        if verbose:
            item.update(密网点号=chunk, 峰点来源=d.transfer.describe(peak))
        return item

    report.update(
        原点数=n,
        完整密网增点数=d.net.n - n,
        必留点数=len(needed),
        连通区数=len(chunks),
        连通区=[area(c) for c in (chunks if verbose else chunks[:6])],
        面内限差mm=surface_limit,
        增点上限=budget,
        角下限度=angle,
        原超差点数=len(groups["回传超差"]),
        原失准保护点数=len(groups["保护失准"]),
        硬保护点数=len(trace["pins"]),
    )
    check(len(needed) <= budget, "必留点数超过增点上限")
    if multi:
        ids = choice.search(failures, needed, budget, report)
        report.update(免补原待修点数=len(failures - set(ids)))
        if verbose:
            report.update(
                必留点=sorted(needed), 免补原待修点=sorted(failures - set(ids)),
                补点层级=[choice.depth[k] for k in ids],
            )
    else:
        pairs = material_pairs(d)
        check(needed <= set(pairs.values()), "必要点不在新增中点中")
        choice = Choices(d, pairs, q, angle, surface_limit)
        ids = choice.solve(needed, budget, report)
    touched = sorted(choice.touched(ids))
    retained = set(ids)
    bounds = {i: choice.quality(i, choice.by_face[i] & retained)[1] for i in touched}
    low, parent, expand, back, changes = choice.rebuild(ids)
    select = np.r_[np.arange(n), np.asarray(ids, int)]
    points = q[select]
    check(
        np.max(abs(expand.apply(d.coarse) - d.fine[select])) <= 1e-9
        and np.max(abs(back.apply(d.fine[select]) - d.fine)) <= 1e-9,
        "材料点映射不守恒",
    )
    residual = (q - d.fine) - back.apply(points - d.fine[select])
    err = np.linalg.norm(residual, axis=1)
    at = int(err.argmax())
    hard = float(err[trace["pins"]].max(initial=0.0))
    check(hard <= PIN_LIMIT and float(err[at]) <= min(tol, surface_limit), "重投影复算超限，拒绝交付")
    if multi:
        back.mandatory = sorted(needed)
    actual = low.geometry(points)[1]
    hit = np.isin(parent, touched)
    if ids:
        check(actual[hit].min() >= angle, "新网最小角不合格")
    report.update(
        材料面内峰差mm=max(float(err[at]), max(bounds.values(), default=0.0)),
        新增点数=len(ids),
        额外过渡点数=len(ids) - len(needed),
        触及原面数=len(touched),
        补点后总点数=low.n,
        原面最小角度=round(float(d.original.geometry(d.coarse)[1][touched].min()), 6) if ids else None,
        补点后最小角度=round(float(actual[hit].min()), 6) if ids else None,
        回投峰差mm=float(err[at]),
        回投峰点=at,
        保护回投峰差mm=hard,
        回投均方根mm=math.sqrt(float(err @ err) / len(err)),
        超差点数=int((err > tol).sum()),
        省下点数=d.net.n - low.n,
        最小范围已证=True,
    )
    if verbose:
        report.update(
            补点序列=list(ids),
            过渡点=sorted(set(ids) - needed),
            触及原面=touched,
            补点来源=[list(choice.source[k]) for k in ids],
            划分=changes,
            逐面峰差mm=[[i, val] for i, val in bounds.items()],
        )
    return points, low, parent, expand, back, ids


def retained_rows(data, path):
    """Do not assume the retained mesh is a prefix of the dense vertex buffer."""
    from .topology import distinct

    check(
        type(data) is dict and set(data) - {"材料回投摘要"} == {"原点数", "补点", "硬保护"}
        and len(path.steps) == 1,
        "补点映射格式无效",
    )
    n = data["原点数"]
    new = distinct(data["补点"], path.count, "保留密网中点")
    pins = distinct(data["硬保护"], path.count, "硬保护")
    check(
        type(n) is int
        and 3 <= n <= path.n
        and n + len(new) == path.n
        and (new >= n).all()
        and (np.diff(new) > 0).all(),
        "补点与原点数不符",
    )
    rows = np.r_[np.arange(n), new]
    dense = np.zeros(path.count, bool)
    dense[rows] = True
    step = path.steps[0]
    check(np.array_equal(step.ids, np.arange(n, path.count)), "补点映射行不全")
    lengths = np.diff(np.r_[step.start, len(step.w)])
    copied = dense[n:]
    layered = "材料回投摘要" in data
    check(
        (np.array_equal(lengths, np.where(copied, 1, 2)) if not layered else
         (lengths[copied] == 1).all() and np.isin(lengths[~copied], (2, 3)).all())
        and np.array_equal(step.col[step.start[copied]], np.arange(n, path.n))
        and (step.w[step.start[copied]] == 1).all(),
        "补点编号与插值权重不符",
    )
    if layered:
        check(
            data["材料回投摘要"] == step.stamp() and (step.w > 0).all()
            and ((np.diff(step.row) != 0) | (np.diff(step.col) > 0)).all(),
            "多级材料回投权重或摘要不符",
        )
        return rows, dense, pins
    first = step.start[~copied]
    check(
        (step.w[first] == 0.5).all()
        and (step.w[first + 1] == 0.5).all()
        and (step.col[first] < step.col[first + 1]).all()
        and (step.col[first + 1] < n).all(),
        "省略点需要两端原点等权",
    )
    return rows, dense, pins
