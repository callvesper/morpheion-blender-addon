# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Conservative linear-time separation for the changed triangles of a mesh.

Time intervals may be subdivided but only separating axes valid over the
whole subinterval are accepted. Pairs with one shared corner use a plane
through that corner. A common edge is excluded.
"""

import numpy as np


def changed_faces(faces, plan):
    """Output face numbers whose original corners changed, in output ordering."""
    return np.flatnonzero((faces[plan["source_faces"]] != plan["triangles"]).any(1))


def spatial_order(centres):
    # Morton order is only a performance hint; bounds are refitted every step.
    u = (centres - centres.min(0)) / np.maximum(np.ptp(centres, axis=0), 1e-15)
    x = (1023 * u).astype(np.uint32)
    code = np.zeros(len(x), np.uint32)
    for b in range(10):
        for k in range(3):
            code |= ((x[:, k] >> b) & 1) << (3 * b + k)
    return np.argsort(code, kind="stable")


def _clearance(value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or value < 0):
        raise ValueError("分离余量须为有限非负长度")
    return float(value)


def candidates(a, b, faces, active, order, *, clearance=0.0):
    """Broad phase with a single pairwise clearance in input units."""
    clearance = _clearance(clearance)
    lo = np.minimum(a, b)[faces].min(1)
    hi = np.maximum(a, b)[faces].max(1)
    if clearance:
        # Extend just the lower end of every box. Each ordered test covers
        # one full clearance, including the case of an exact boundary tie.
        lo = np.nextafter(lo.astype(float) - clearance, -np.inf)
    levels = []
    low, high = lo[order], hi[order]
    while len(low) > 1:
        levels.append((low, high))
        if len(low) % 2:
            low = np.concatenate((low, low[-1:]))
            high = np.concatenate((high, high[-1:]))
        low = np.minimum(low[::2], low[1::2])
        high = np.maximum(high[::2], high[1::2])
    lhs = active
    node = np.zeros(len(active), int)
    for low, high in reversed(levels):
        node = np.repeat(node * 2, 2)
        node[1::2] += 1
        lhs = np.repeat(lhs, 2)
        if node.max(initial=-1) >= len(low):
            good = node < len(low)
            lhs, node = lhs[good], node[good]
        good = ((lo[lhs] <= high[node]) & (hi[lhs] >= low[node])).all(1)
        lhs, node = lhs[good], node[good]
    rhs = order[node]
    keep = ~(faces[lhs, :, None] == faces[rhs, None, :]).any((1, 2))
    keep &= (lhs < rhs) | ~np.isin(rhs, active)
    return lhs[keep], rhs[keep]


def separates(a, b, axes, clearance=0.0):
    # axes are fixed throughout the tested interval. Separating at *both*
    # ends in the same direction separates all linear vertex trajectories.
    pa = np.einsum("ntvc,nkc->ntvk", a, axes)
    pb = np.einsum("ntvc,nkc->ntvk", b, axes)
    scale = np.maximum(abs(a).max((1, 2, 3)), abs(b).max((1, 2, 3)))
    tol = np.linalg.norm(axes, axis=2) * (scale[:, None] * 1e-12 + clearance)
    forward = (pa.max(2) + tol[:, None] < pb.min(2)).all(1)
    reverse = (pb.max(2) + tol[:, None] < pa.min(2)).all(1)
    return (forward | reverse).any(1)


def separated(a, b, clearance=0.0):
    # Remove common translation at both ends, including rigid motion.
    origin = a[:, :, :1]
    a, b = a - origin, b - origin
    x, y = a.mean(1), b.mean(1)
    u, v = x - np.roll(x, 1, axis=1), y - np.roll(y, 1, axis=1)
    n, m = np.cross(u[:, 0], u[:, 1]), np.cross(v[:, 0], v[:, 1])
    ok = separates(a, b, np.stack([n, m], 1), clearance)
    if ok.all():
        return ok
    ids = np.flatnonzero(~ok)
    u, v = u[ids], v[ids]
    # Include in-plane edge normals to handle disjoint coplanar triangles.
    axes = np.concatenate(
        (
            np.cross(u[:, :, None], v[:, None]).reshape(len(ids), 9, 3),
            np.cross(n[ids, None], u),
            np.cross(m[ids, None], v),
        ),
        1,
    )
    ok[ids] = separates(a[ids], b[ids], axes, clearance)
    return ok


def interval_pairs(a, b, depth=10, *, clearance=0.0):
    """Prove a gap larger than clearance over a linear interval.

    Each array has axes pair, time endpoint, triangle corner, XYZ.
    False means unproven, including a near miss or insufficient subdivision.
    Use the same clearance for the broad phase. If each moving vertex may
    deviate from its chord by e, allow at least 2*e for the pair.
    """
    clearance = _clearance(clearance)
    ok = np.ones(len(a), bool)
    pending = [(np.arange(len(a)), a, b, 0)]
    splits = 0
    while pending:
        ids, x, y, level = pending.pop()
        bad = ok[ids] & ~separated(x, y, clearance)
        if not bad.any():
            continue
        if level == depth:
            ok[ids[bad]] = False
            continue
        x, y, ids = x[bad], y[bad], ids[bad]
        splits += len(ids)
        mx, my = x.mean(1), y.mean(1)
        for k in (0, 1):
            pending.append((ids, np.stack([x[:, k], mx], 1), np.stack([y[:, k], my], 1), level + 1))
    return ok, splits


def fan_batches(faces, active, batch=4096):
    """Yield face pairs and [root, a, b, c, d] for exactly one common vertex.

    Pairs sharing a full edge are not part of this check. Build the incidence
    order once and bound the space used even at a high-valence vertex.
    """
    if not len(active):
        return
    flat = faces.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_ids = flat[order]
    use = np.zeros(len(faces), bool)
    use[active] = True
    corner = (3 * np.flatnonzero(use)[:, None] + np.arange(3)).ravel()
    first = np.searchsorted(sorted_ids, flat[corner])
    stop = np.searchsorted(sorted_ids, flat[corner], side="right")
    ends = np.cumsum(stop - first, dtype=np.int64)
    for start in range(0, int(ends[-1]), batch * 4):
        offsets = np.arange(start, min(start + batch * 4, ends[-1]))
        ix = np.searchsorted(ends, offsets, side="right")
        x, y = corner[ix], order[stop[ix] + offsets - ends[ix]]
        a, b = x // 3, y // 3
        keep = (a < b) | ~use[b]
        x, y, a, b = x[keep], y[keep], a[keep], b[keep]

        def others(k):
            return 3 * (k // 3)[:, None] + (k[:, None] + [1, 2]) % 3

        u, v = flat[others(x)], flat[others(y)]
        one = ~(u[:, :, None] == v[:, None, :]).any((1, 2))
        pairs = np.column_stack((a, b))[one]
        ids = np.column_stack((flat[x], u, v))[one]
        for i in range(0, len(ids), batch):
            yield pairs[i : i + batch], ids[i : i + batch]


def _fan_separated(a, b):
    # For a plane through the common point, put the two other corners
    # on one side and both corners of the other face on the opposite side.
    # A fixed witness at both endpoints certifies the whole linear interval.
    def passes(x, y, axes):
        axes = axes / np.maximum(np.linalg.norm(axes, axis=2, keepdims=True), 1e-30)
        px = np.einsum("nvc,nkc->nvk", x, axes)
        py = np.einsum("nvc,nkc->nvk", y, axes)
        return ((px > 1e-12).all(1) & (py > 1e-12).all(1)).any(1)

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-30)

    mid = unit(a + b)
    x, y = unit(a), unit(b)
    ok = passes(x, y, mid.sum(1, keepdims=True))
    ids = np.flatnonzero(~ok)
    if len(ids):
        # The closest point of the normalized directions' convex hull
        # lies on a vertex, an edge midpoint, or a triangular support plane.
        v = mid[ids]
        edges = v[:, [0, 0, 0, 1, 1, 2]] + v[:, [1, 2, 3, 2, 3, 3]]
        n = np.cross(v - np.roll(v, 1, 1), v - np.roll(v, -1, 1))
        axes = np.concatenate([v, edges, n, -n], 1)
        ok[ids] = passes(x[ids], y[ids], axes)
    return ok


def interval_fans(before, after, ids, depth=10):
    """Check a shared-point fan away from its root. No distance is possible at the root."""
    def directions(p):
        v = p[ids].astype(float)
        u = v[:, 1:] - v[:, :1]
        u[:, 2:] *= -1
        return u

    a = directions(before)
    b = a if before is after else directions(after)
    return _subdivide(a, b, depth, _fan_separated)


def _subdivide(a, b, depth, check):
    ok = np.ones(len(a), bool)
    pending = [(np.arange(len(a)), a, b, 0)]
    splits = 0
    while pending:
        ids, x, y, level = pending.pop()
        bad = ok[ids] & ~check(x, y)
        if not bad.any():
            continue
        if level == depth:
            ok[ids[bad]] = False
            continue
        x, y, ids = x[bad], y[bad], ids[bad]
        splits += len(ids)
        middle = (x + y) * 0.5
        pending.extend(((ids, x, middle, level + 1), (ids, middle, y, level + 1)))
    return ok, splits


def verify_fans(positions, faces, active, intervals, *, static=False):
    count = splits = 0
    for pairs, ids in fan_batches(faces, active):
        for start, end in intervals:
            before = positions[start]
            after = before if start == end else positions[end]
            passed, cuts = interval_fans(before, after, ids, depth=0 if static else 10)
            count += len(passed)
            splits += cuts
            if not passed.all():
                i = np.flatnonzero(~passed)[0]
                a, b = pairs[i]
                raise ValueError(f"样本 {start}–{end}，面 {a} 和面 {b} 在共点 {ids[i, 0]} 外无法确认分离")
    return count, splits


def sweep_contacts(positions, faces, active, clock, *, clearance=0.0):
    clearance = _clearance(clearance)
    times, order = clock
    total = splits = 0
    if len(active):
        perm = spatial_order(positions[order[0], faces].astype(float).mean(1))
        a = positions[order[0]].astype(float)
        for start, end in zip(order[:-1], order[1:]):
            b = positions[end].astype(float)
            left, right = candidates(a, b, faces, active, perm, clearance=clearance)
            total += len(left)
            for j in range(0, len(left), 4096):

                def corners(ids):
                    tri = faces[ids[j : j + 4096]]
                    return np.stack([a[tri], b[tri]], 1)

                passed, count = interval_pairs(corners(left), corners(right), clearance=clearance)
                splits += count
                if not passed.all():
                    i = j + np.flatnonzero(~passed)[0]
                    raise ValueError(
                        f"时段 {times[start]}–{times[end]}，新面 {left[i]} 和面 {right[i]} 无法确认分离"
                    )
            a = b
    fans, cuts = verify_fans(positions, faces, active, list(zip(order[:-1], order[1:])))
    return dict(仅共点检查对数=fans, 共点细分次数=cuts, 改线三角面数=len(active), 时段数=len(order) - 1, 包围盒相交对数=total, 细分次数=splits)
