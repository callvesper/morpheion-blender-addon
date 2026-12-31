# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Minimum ancestor-closed subset of a recorded sequence of interpolatory cuts."""

from collections import defaultdict
from heapq import heappop, heappush

import numpy as np

from .core import check
from .material_error import FaceError
from .retention import Choices, split
from .review_data import PIN_LIMIT
from .stencil import Stencil, Transfer


class Hierarchy(Choices):
    """Retile each original polygon in operation order, keeping seam UVs per side."""

    def __init__(self, d, trace, tol, angle, surface_limit):
        self.net, self.base, self.edited = d.original, d.fine, trace["p"]
        self.limit, self.surface_limit = angle, surface_limit
        self.cache = {}
        self.source = {}
        self.level = {}
        self.depth = {}
        self.ancestors = {}
        self.support = {}
        self.by_point = defaultdict(set)
        self.by_face = defaultdict(set)
        for t, step in enumerate(d.transfer.steps):
            check(not len(step.old), "多级加密不能移动原有点")
            for k in range(step.n, step.count):
                weights = step.describe(k)
                check(len(weights) == 2 and set(weights.values()) == {0.5}, "只支持等权父边中点")
                a, b = sorted(weights)
                self.source[k] = a, b
                self.level[k] = t
                self.depth[k] = 1 + max(self.depth.get(a, 0), self.depth.get(b, 0))
                self.ancestors[k] = set()
                self.support[k] = self.support.get(a, {a}) | self.support.get(b, {b})
                for parent in (a, b):
                    if parent >= self.net.n:
                        self.ancestors[k].update(self.ancestors[parent], [parent])
        # The final corner-to-parent map covers both sides of every shared edge,
        # including UV seams, and also the single side of an open boundary.
        new = np.flatnonzero(d.net.a >= self.net.n)
        for k, f in zip(d.net.a[new].tolist(), d.parent[d.net.owner[new]].tolist()):
            self.by_face[f].add(k)
            self.by_point[k].add(f)
        check(self.source.keys() == self.by_point.keys(), "新增点没有对应原面")
        for f, scope in self.by_face.items():
            # Bound the pairwise triangle overlay before creating dense arrays.
            check(len(scope) <= 96, "单个原面超过 96 个新增点，尚未证明最小范围")
            vertices = scope | set(self.net.faces[f])
            check(all(set(self.source[k]) <= vertices for k in scope), "父边离开原材料面")
        self.error = FaceError(d, self.source, self.by_face)
        self.original = d.transfer
        self.residual = trace["residual"]
        self.tolerance = np.full(d.net.n, min(tol, surface_limit), float)
        self.tolerance[trace["pins"]] = min(PIN_LIMIT, tol, surface_limit)

    def required(self, failures):
        """Separate a vertex from the convex hull of all possible substitutes.

        An omitted point can be interpolated only by other available vertices
        in the same face. Its own descendants are unavailable by construction.
        Use a strict margin: ties must be decided in the search.
        """
        check(failures <= self.source.keys(), "待修点不在多级加密范围")
        forced = set()
        for k in failures:
            r = self.residual[k]
            norm = np.linalg.norm(r)
            if norm <= self.tolerance[k] + 1e-11:
                continue
            for f in self.by_point[k]:
                # Nonnegative material weights cannot cancel an off-edge source.
                possible = [
                    j for j in self.by_face[f]
                    if j != k and k not in self.ancestors[j] and self.support[j] <= self.support[k]
                ]
                high = (self.residual[possible] @ (r / norm)).max(initial=0.0)
                if norm - high > self.tolerance[k] + 1e-11:
                    forced.update(self.ancestors[k], [k])
                    break
        return forced

    def parts(self, i, selected):
        original = self.net.faces[i]
        faces = [original]
        uv = {k: self.net.uv[self.net.start[i] + j] for j, k in enumerate(original)}
        steps = defaultdict(dict)
        if isinstance(selected, dict):
            selected = selected.keys()
        for k in self.by_face[i].intersection(selected):
            check(self.ancestors[k] <= selected, "子点缺少父点")
            steps[self.level[k]][self.source[k]] = k
        for t in sorted(steps):
            mids = steps[t]
            used = set()

            def cut(a, b):
                k = mids.get((min(a, b), max(a, b)))
                if k is not None:
                    used.add(k)
                    uv[k] = (uv[a] + uv[b]) * 0.5
                return k

            updated = []
            for face in faces:
                boundary = [cut(a, b) for a, b in zip(face, face[1:] + face[:1])]
                center = cut(face[0], face[2]) if len(face) == 4 else None
                if center is None and all(k is None for k in boundary):
                    updated.append(face)
                else:
                    updated.extend(split(face, boundary, center))
            check(used == set(mids.values()), "缺少同层切分所需的父边")
            faces = updated
        return [(q, [uv[v] for v in q]) for q in faces]

    def project(self, i, selected):
        parts = [p for p, _ in self.parts(i, selected)]
        return self.error.project(i, parts)

    def valid(self, i, picks):
        if not picks:
            return i not in self.failed_faces
        if not super().valid(i, picks):
            return False
        corners, weights = self.project(i, picks)
        delta = self.residual[corners]
        return bool((np.linalg.norm(delta - weights @ delta, axis=1) <= self.tolerance[corners]).all())

    def search(self, failures, forced, cap, audit, max_checks=4096):
        """Branch only on a violating face; every solution must change that face.

        Adding a child requires all its parents. One available ancestor in the
        violating face must therefore be addable in any feasible extension.
        """
        check(len(forced) <= cap, "必留点数超过增点上限")
        self.failed_faces = self.touched(failures)
        chosen = set(forced)
        audit["已验组合数"] = 0 if failures else 1
        for seeds in self.partitions(failures):
            roots = self.touched(seeds)
            start = forced & {k for f in roots for k in self.by_face[f]}
            fixed = self.touched(start)
            queue = [(0, 0, ())]
            seen = {()}
            blocked = False
            while queue:
                check(audit["已验组合数"] < max_checks, "多级组合过多，尚未证明最小范围")
                audit["已验组合数"] += 1
                _, _, ids = heappop(queue)
                picks = start.union(ids)
                conflict = None
                for f in sorted(roots | self.touched(picks)):
                    scope = self.by_face[f]
                    if self.valid(f, scope & picks):
                        continue
                    # A small local truth table can skip whole impossible subtrees.
                    # For deeper cells avoid exponential enumeration. Every feasible
                    # superset contains at least one currently available ancestor.
                    if len(scope - picks) <= 6:
                        options = self.extend(f, scope & picks)
                    else:
                        options = [{k} for k in scope - picks if self.ancestors[k] <= picks]
                    if conflict is None or len(options) < len(conflict):
                        conflict = options
                        audit["受限原面"] = f
                    if not options:
                        break
                if conflict is None:
                    chosen.update(ids)
                    audit.pop("受限原面", None)
                    break
                for group in conflict:
                    if len(chosen) + len(ids) + len(group) > cap:
                        blocked = True
                        continue
                    more = tuple(sorted((*ids, *group)))
                    if more not in seen:
                        check(len(seen) < 65536, "多级候选过多，尚未证明最小范围")
                        seen.add(more)
                        heappush(queue, (len(more), len(self.touched(more) - fixed), more))
            else:
                raise ValueError("增点上限内无解" if blocked else "多级切分不能同时满足面角、形差与保护")
        return tuple(sorted(chosen))

    def rebuild(self, ids):
        n = self.net.n
        small = {k: n + i for i, k in enumerate(ids)}
        updates = {v: dict(self.original.describe(k)) for k, v in small.items()}
        step = Stencil(n, n + len(ids), updates)
        expand = Transfer(n)
        expand.append(step)
        back = Transfer(step.count)
        lookup = {k: {v: 1.0} for k, v in small.items()}
        for i in sorted(self.touched(ids)):
            corners, weights = self.project(i, small)
            for j, k in enumerate(corners):
                if k < n or k in small:
                    continue
                row = {}
                for t in np.flatnonzero(weights[j] > 1e-12):
                    key = corners[t]
                    row[small.get(key, key)] = float(weights[j, t])
                if k in lookup:
                    other = lookup[k]
                    check(row.keys() == other.keys() and all(abs(row[v] - other[v]) < 1e-10 for v in row),
                          "同一材料边的两侧回投不一致")
                lookup[k] = dict(sorted(row.items()))
        for k in self.source.keys() - lookup.keys():
            lookup[k] = dict(self.original.describe(k))
        back.append(Stencil(step.count, self.original.count, lookup))
        return self.splice(ids, small, step, expand, back)
