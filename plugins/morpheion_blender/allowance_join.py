# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Pressure propagation in connected cloth charts, respecting welded points and held rows."""

from heapq import heappop, heappush

import numpy as np

from .core import check
from .hem import Bound


class Joined(Bound):
    """Use the same native motion checks as a single hem, with an explicit seam mask."""

    def __init__(self, plan, c):
        self.plan = plan.template
        self.cloth = c
        self.names = names = [plan.panel, *plan.joined]
        check(set(names) <= set(c.idx), "联片中有未知裁片")
        self.idx = c.idx[plan.panel]
        free = np.ones(c.n)
        for tag, grid in c.idx.items():
            if tag not in names:
                free[grid] = 0.0
                continue
            n = self.plan.keep
            check(
                n + 2 <= len(grid) and n + plan.blend <= len(grid),
                "各片保护区之后需保留至少两行并容纳过渡行 " + tag,
            )
            v = np.clip((np.arange(len(grid)) - n + 1.0) / (plan.blend + 1.0), 0, 1)
            u = v * v * (3.0 - 2.0 * v)
            # Shared vertices obey the strictest protection on either side.
            np.minimum.at(free, grid, np.broadcast_to(u[:, None], grid.shape))
        free[c.pin] = 0.0
        self.free = free
        alive = free > 0.0
        self.active = np.flatnonzero(alive)
        self.inner = c.n
        check(len(self.active) > 0, "无可放量点")
        for k in names:
            check(alive[c.idx[k]].any(), "指定裁片可动区为空 " + k)
        self.mask = np.tile(alive, 2) if c.thickness else alive
        self.faces = c.q[alive[c.q].any(1)]
        self.rim = c.faces[self.mask[c.faces].any(1)]
        self.tri = self.rim[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
        # Never cross folds through the air or through protected rows. Include both
        # quad diagonals so left/right travel is symmetric for a regular grid.
        graph = [[] for _ in range(c.n)]
        q = self.faces
        pairs = np.vstack((c.edges, q[:, [0, 2]], q[:, [1, 3]]))
        pairs = pairs[alive[pairs].all(1)]
        lengths = np.linalg.norm(c.rest[pairs[:, 0]] - c.rest[pairs[:, 1]], axis=1)
        check(len(pairs) > 0 and lengths.min() > 1.0e-6, "联片活动区有重合点或没有连边")
        for (i, j), w in zip(pairs.tolist(), lengths.tolist(), strict=True):
            graph[i].append((j, w))
            graph[j].append((i, w))
        self.graph = graph
        self.seams = np.bincount(c.mapping, minlength=c.n) > 1
        if len(names) > 1:
            # The selected free region must be truly connected. A shared pin alone
            # does not join the carrying surfaces.
            seen = np.zeros(c.n, bool)
            start = int(self.active[0])
            stack = [start]
            seen[start] = True
            while stack:
                for i, _ in graph[stack.pop()]:
                    if not seen[i]:
                        seen[i] = True
                        stack.append(i)
            check(seen[alive].all(), "联片活动区不连通，请只选跨缝相接的裁片")

    def path2(self, spot, radius):
        i = int(spot)
        check(self.free[i] > 0.0, "压力起点已锁定")
        dist = np.full(self.cloth.n, np.inf)
        dist[i] = 0.0
        queue = [(0.0, i)]
        while queue:
            d, j = heappop(queue)
            if d > dist[j]:
                continue
            for k, w in self.graph[j]:
                add = d + w
                if add < radius and add < dist[k]:
                    dist[k] = add
                    heappush(queue, (add, k))
        return (dist / radius) ** 2

    def report(self, delta):
        moved = np.max(np.sum(delta**2, axis=2), axis=0) > 1.0e-12
        blocked = self.free == 0.0
        check(not (moved & blocked).any(), "联片固定区改变")
        return dict(
            联片=self.names,
            可动缝点数=int(np.count_nonzero(self.seams & ~blocked)),
            移动缝点数=int(np.count_nonzero(self.seams & moved)),
            固定缝点数=int(np.count_nonzero(self.seams & blocked)),
            分片移动点={name: int(moved[np.unique(self.cloth.idx[name])].sum()) for name in self.names},
        )
