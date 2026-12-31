# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Conforming local subdivision of a triangle/quad surface and matched edge loops."""

from collections import defaultdict
import numpy as np

from .core import check
from .routes import number
from .stencil import Stencil
from .topology import Surface


def change(net, patches, step, note):
    """Splice polygons without reordering untouched material runs."""
    ids = np.asarray(list(patches), int)
    check(len(ids), "没有可修改的面")
    mult = np.ones(len(net.faces), int)
    mult[ids] = [len(patches[i]) for i in ids]
    parent = np.repeat(np.arange(len(net.faces)), mult)
    check(len(parent) <= 500000, "面数超过 50 万")
    faces = []
    uv = []
    off = 0
    for i in np.sort(ids):
        i = int(i)
        if off < i:
            faces.extend(net.faces[off:i])
            uv.append(net.uv[net.start[off] : net.start[i]])
        for corners, coords in patches[i]:
            faces.append(list(map(int, corners)))
            uv.append(coords)
        off = i + 1
    if off < len(net.faces):
        faces.extend(net.faces[off:])
        uv.append(net.uv[net.start[off] :])
    q = step.apply(net.p)
    after = Surface(q, faces, np.concatenate(uv), net.tags[parent])
    check(net.chi == after.chi and len(net.rim) == len(after.rim), "欧拉数或开口数发生变化")
    alignment = np.einsum("ij,ij->i", after.normal, net.normal[parent])
    check(alignment.min() > 0, "改线产生翻面或垂直面")
    changed = np.isin(parent, ids)

    # Work in the per-loop UV field. A valid 3D face can still fold or
    # collapse after a UV midpoint is rounded to Blender's single precision.
    def uv_turn(src, indices):
        v = src.uv[indices].astype(float)
        x = src.uv[src.nxt[indices]] - v
        y = src.uv[src.prev[indices]] - v
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    idx = np.flatnonzero(changed[after.owner])
    signs = uv_turn(after, idx)
    check(
        (signs * uv_turn(net, net.start[parent[after.owner[idx]]]) > 0).all(),
        "新面 UV 翻折或退化，请核对原展开和接缝",
    )
    note.update(
        改动原面数=len(ids),
        生成面数=int(changed.sum()),
        新增点=step.count - step.n,
        旧点峰移mm=round(float(np.linalg.norm(q[: net.n] - net.p, axis=1).max()), 9),
        区内最小角度=[round(float(z), 5) for z in (net.angle[ids].min(), after.angle[changed].min())],
        最大转面度=round(float(np.degrees(np.arccos(np.clip(alignment.min(), -1, 1)))), 5),
        权重摘要=step.stamp(),
    )
    return after, parent, step, note


def children(face, mids, center):
    """Rotate a split pattern into canonical position, then tile it without T-junctions."""
    n = len(face)
    bits = [e is not None for e in mids]
    count = sum(bits)
    if not count:
        return [face]
    if count == n:
        if center is not None:
            return [[v, mids[i], center, mids[i - 1]] for i, v in enumerate(face)]
        a, b, c = face
        x, y, z = mids
        return [[a, x, z], [b, y, x], [c, z, y], [x, y, z]]
    k = next(i for i in range(n) if bits[i] and not bits[i - 1])
    face = face[k:] + face[:k]
    mids = mids[k:] + mids[:k]
    if n == 3:
        a, b, c = face
        x, y, _ = mids
        if count == 1:
            return [[a, x, c], [x, b, c]]
        return [[x, b, y], [a, x, y, c]]
    a, b, c, d = face
    x, y, z, _ = mids
    if count == 1:
        return [[a, x, d], [x, b, c], [x, c, d]]
    if count == 2:
        if z is not None:
            return [[a, x, z, d], [x, b, c, z]]
        return [[x, b, y], [a, x, y, d], [y, c, d]]
    return [[x, b, y], [y, c, z], [x, y, z], [a, x, z, d]]


def tiles(face, mids, center, keep):
    if keep and len(face) == 4 and None in mids:
        # Clip the two old facets separately to maintain the original 0–2 crease.
        parts = children(face[:3], [mids[0], mids[1], center], None)
        return parts + children([face[0], face[2], face[3]], [center, mids[2], mids[3]], None)
    return children(face, mids, center)


def trim_edges(net, edges, keep, threshold):
    """Peel incompatible cuts from the transition inwards, never grow the brush footprint."""
    from itertools import combinations
    from .rewire import corner_angles

    diagonal = set()

    def retained(i, bits):
        pts = net.p[net.faces[i]]
        count = len(pts)
        pts = np.vstack((pts, (pts + np.roll(pts, -1, axis=0)) * 0.5))
        if keep and count == 4:
            pts = np.vstack((pts, (pts[0] + pts[2]) * 0.5))
        for width in range(len(bits), 0, -1):
            options = []
            for chosen in combinations(bits, width):
                mids = [k + count if k in chosen else None for k in range(count)]
                # A split on the internal diagonal improves some transitions
                # without requiring another split on the adjacent polygon.
                for extra in (False, True) if keep and count == 4 else (False,):
                    parts = tiles(list(range(count)), mids, 8 if extra else None, keep)
                    try:
                        angle = min(corner_angles(pts[part])[0] for part in parts)
                    except ValueError:
                        continue
                    if angle >= threshold:
                        options.append((angle, chosen, extra))
                        break
            if options:
                _, chosen, extra = max(options)
                if extra:
                    diagonal.add(i)
                return chosen
        return ()

    cuts = np.zeros(len(net.edges), bool)
    cuts[edges] = True
    current = edges
    while current.size:
        near = np.unique(net.owner[np.r_[net.left[current], net.right[current]]])
        drop = []
        for i in near:
            diagonal.discard(i)
            idx = net.eid[net.start[i] : net.start[i] + net.size[i]]
            mask = cuts[idx]
            if not mask.any() or mask.all():
                continue
            bits = np.flatnonzero(mask)
            chosen = retained(i, bits)
            drop.extend(idx[b] for b in bits if b not in chosen)
        if not drop:
            break
        current = np.unique(drop)
        cuts[current] = False
    check(cuts.any(), "角下限使所有切边失效，保留原网")
    return np.flatnonzero(cuts), sorted(diagonal)


def smooth_points(net, inner, updates, alpha, pins):
    # Catmull–Clark only where the complete fan belongs to the selection.
    # Hold the outer edge, region boundaries and hard anchors at their original positions.
    movable = inner[net.eid].copy()
    forbidden = np.zeros(net.n, bool)
    forbidden[net.a[~movable]] = True
    forbidden[net.b[~movable]] = True
    forbidden[pins] = True
    corner = np.flatnonzero(~forbidden[net.a])
    for c in corner:
        a, b, i = int(net.a[c]), int(net.b[c]), int(net.owner[c])
        n = int(net.val[a])
        check(n >= 3, "二价点不做平滑细分，请加保护点")
        if a not in updates:
            updates[a] = defaultdict(float, {a: 1.0 - 2.0 * alpha / n})
        r = updates[a]
        k = alpha / (n * n)
        r[b] += k
        for j in net.faces[i]:
            r[j] += k / len(net.faces[i])


def refine(net, req, names, lock, budget):
    op = req.pop("操作")
    keep = req.pop("保面", False)
    check(type(keep) is bool, "保面需为布尔值")
    limit = 0.0
    dropped = 0
    ratios, paths = {}, []
    extras = []
    if op == "细分":
        center_id = req.get("定位")
        take = net.select(req, names)
        alpha = number(req.pop("平滑", 0.0), 0, 1, "平滑")
        limit = number(req.pop("角下限", 0.0), 0, 60, "角下限")
        check(not (keep and alpha), "保面与平滑细分二选一")
        check(not (limit and alpha), "按角下限择边用于线性或保面细分")
        selected = np.zeros(len(net.faces), bool)
        selected[take] = True
        edges = np.unique(net.eid[selected[net.owner]])
        if limit:
            initial = len(edges)
            edges, extras = trim_edges(net, edges, keep, limit)
            dropped = initial - len(edges)
            if center_id is not None:
                check((net.edges[edges] == center_id).any(), "角下限会让中心没有切边，保留原网")
    else:
        alpha = 0.0
        selected = np.zeros(len(net.faces), bool)
        if op == "局部环切":
            from .edge_run import routes

            limit = number(req.pop("角下限", 0.0), 0, 60, "角下限")
            edges, ratios, paths, through = routes(net, req)
            selected[through] = True
        elif op == "环切":
            edges = net.ring(req.pop("边", None))
        else:
            pairs = req.pop("边", None)
            check(type(pairs) is list and 0 < len(pairs) <= len(net.edges), "切边需给端点对数组")
            edges = np.unique([net.edge(t) for t in pairs])
            check(len(edges) == len(pairs), "切边重复")
    check(not req, "未知或冲突的细分参数 " + str(list(req)))
    cuts = np.zeros(len(net.edges), bool)
    cuts[edges] = True
    marked = cuts[net.eid]
    counts = np.add.reduceat(marked.astype(int), net.start)
    touched = np.flatnonzero(counts)
    full = np.flatnonzero((counts == net.size) & ((net.size == 4) | ((alpha > 0) & selected)))
    if ratios and keep:
        full = through
    if extras:
        full = np.union1d(full, extras)
    total = net.n + len(edges) + len(full)
    check(total <= budget, f"细分后本件 {total} 点，超过余量 {budget}，请缩小范围")
    midid = dict(zip(edges, range(net.n, net.n + len(edges))))
    centers = dict(zip(full, range(net.n + len(edges), total)))
    updates = {}
    if alpha:
        owned = selected[net.owner]
        inner = owned[net.left] & owned[net.right] & ~net.split
        smooth_points(net, inner, updates, alpha, lock)
    for e, i in midid.items():
        a, b = map(int, net.edges[e])
        if e in ratios:
            updates[i] = {a: 1.0 - ratios[e], b: ratios[e]}
        elif alpha and inner[e]:
            row = defaultdict(float, {a: 0.5 - 0.25 * alpha, b: 0.5 - 0.25 * alpha})
            for c in (net.left[e], net.right[e]):
                f = net.faces[net.owner[c]]
                for k in f:
                    row[k] += 0.25 * alpha / len(f)
            updates[i] = row
        else:
            updates[i] = {a: 0.5, b: 0.5}
    patches = {}
    for i in touched:
        face = net.faces[i]
        j = net.start[i]
        mids = [midid.get(e) for e in net.eid[j : j + len(face)]]
        uv = {v: net.uv[j + k] for k, v in enumerate(face)}
        center = centers.get(i)
        if center is not None and ratios:
            # The edge run meets the 0–2 diagonal at the same parametric
            # fraction as edge 0 (or 1). Cutting this diagonal keeps the
            # resulting edge chain continuous across a non-planar quad.
            k = 0 if mids[0] is not None else 1
            t = updates[mids[k]][face[k + 1]]
            a, b = face[0], face[2]
            updates[center] = {a: 1.0 - t, b: t}
            uv[center] = (1.0 - t) * uv[a].astype(float) + t * uv[b].astype(float)
        elif center is not None:
            base = face[::2] if keep else face
            updates[center] = {v: 1.0 / len(base) for v in base}
            uv[center] = np.mean([uv[v] for v in base], axis=0, dtype=float)
        for k, mid in enumerate(mids):
            if mid is not None:
                if ratios:
                    uv[mid] = sum(v * uv[i].astype(float) for i, v in updates[mid].items())
                else:
                    uv[mid] = (uv[face[k]] + uv[face[(k + 1) % len(face)]]) * 0.5
        parts = tiles(face, mids, center, keep)
        patches[i] = [(part, [uv[v] for v in part]) for part in parts]
    step = Stencil(net.n, total, updates)
    step.cuts = edges
    note = dict(
        操作=op,
        保面=keep,
        切开边数=len(edges),
        选面数=int(selected.sum()),
        平滑旧点=len(step.old),
        过渡面数=int(np.sum((counts > 0) & (counts < net.size))),
    )
    if ratios:
        cuts_by_pair = {tuple(sorted(net.edges[e])): int(midid[e]) for e in edges}
        for route in paths:
            route["切点"] = [cuts_by_pair[tuple(sorted(e))] for e in route["有向边"]]
            route["对角点数"] = route["经过面数"] if keep else 0
        note["线路"] = paths
        note["过渡面数"] = len(touched) - len(through)
        note["原环面数"] = len(through)
    result = change(net, patches, step, note)
    if ratios:
        from .edge_run import confirm

        for route in paths:
            confirm(net, result[0], route, centers)
    if limit and ratios:
        new, parent = result[:2]
        check(new.angle[np.isin(parent, touched)].min() >= limit, "局部环切会低于角下限")
        note.update(角下限=limit)
    elif limit:
        note.update(
            角下限=limit,
            放弃切边数=dropped,
            额外对角点数=len(extras),
            实际触及选面=int(np.sum(selected & (counts > 0))),
        )
        new, parent = result[:2]
        check(new.angle[np.isin(parent, touched)].min() >= limit, "完整细分后仍有面角低于下限，保留原网")
    return result
