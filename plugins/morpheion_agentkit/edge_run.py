# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Trace an oriented, bounded chain of opposing quad edges."""

import numpy as np
from .core import check
from .routes import number


def trace(net, request):
    pair = request.pop("边", None)
    eid = net.edge(pair)
    limit = request.pop("两侧步数", None)
    check(
        type(limit) is list and len(limit) == 2 and all(type(k) is int and 0 <= k <= 4096 for k in limit),
        "两侧步数用两个 0–4096 的整数",
    )
    t = number(request.pop("比例", 0.5), 0.01, 0.99, "比例")
    by_group = request.pop("止于组界", True)
    by_uv = request.pop("止于UV缝", False)
    check(type(by_group) is bool and type(by_uv) is bool, "组界与 UV 缝开关须为布尔值")
    barriers = request.pop("止边", [])
    check(type(barriers) is list and len(barriers) <= 4096, "止边需要端点对数组")
    forbidden = {net.edge(e) for e in barriers}
    check(len(forbidden) == len(barriers) and eid not in forbidden, "止边重复或包含起始边")

    def barrier(e):
        if e in forbidden:
            return "止边"
        if not net.boundary[e]:
            if by_group and net.split[e]:
                return "组界"
            if by_uv and net.seam[e]:
                return "UV缝"
        return None

    check(not barrier(eid), "起始边位于指定的停止边界")
    oriented = {eid: tuple(pair)}
    left, right = int(net.left[eid]), int(net.right[eid])
    if net.a[left] != pair[0]:
        left, right = right, left

    def follow(first, cap, same):
        if net.boundary[eid] and bool(net.a[first] == pair[0]) != same:
            return [], "开口", eid
        j = first
        path = []
        for _ in range(cap):
            if net.size[net.owner[j]] != 4:
                return path, "三角面", int(net.eid[j])
            other = net.nxt[net.nxt[j]]
            e = int(net.eid[other])
            a, b = int(net.a[other]), int(net.b[other])
            ref = (b, a) if same else (a, b)
            if e in oriented:
                check(ref == oriented[e], "环路接回时材料方向不一致")
                return path, "接回", e
            reason = barrier(e)
            if reason:
                return path, reason, e
            path.append(e)
            oriented[e] = ref
            if net.boundary[e]:
                return path, "开口", e
            j = int(net.left[e] if net.right[e] == other else net.right[e])
        return path, "步数", path[-1] if path else eid

    a = follow(left, limit[0], True)
    b = follow(right, limit[1], False)
    order = [*reversed(a[0]), eid, *b[0]]
    # Express each split against the canonical, undirected edge. Texture
    # interpolation will invert this fraction separately on each opposite loop.
    ratios = {i: t if net.edges[i, 0] == u else 1.0 - t for i, (u, v) in oriented.items()}
    end = [dict(追踪步数=len(path), 停止=why, 末边=net.edges[k].tolist()) for path, why, k in (a, b)]
    return (
        np.asarray(sorted(oriented), int),
        ratios,
        dict(两侧=end, 比例=t, 有向边=[list(oriented[e]) for e in order]),
    )


def routes(net, request):
    if "线路" in request:
        items = request.pop("线路")
    else:
        items = [request.copy()]
        request.clear()
    check(
        not request and type(items) is list and 0 < len(items) <= 64, "局部环切给单一路径或 1–64 条线路数组"
    )
    plan, ratios, through = [], {}, []
    reserve = set()
    for raw in items:
        check(type(raw) is dict, "每条线路需要一组环切参数")
        item = raw.copy()
        edges, weights, line = trace(net, item)
        check(not item, "未知线路参数 " + str(list(item)))
        # The two ends of open edges share a single half-edge. Count it once.
        touched = {}
        for e in edges:
            for j in {net.left[e], net.right[e]}:
                touched.setdefault(int(net.owner[j]), []).append(j)
        check(not reserve.intersection(touched), "不同线路不能共用过渡面或相交")
        reserve.update(touched)
        faces = []
        for k, corners in touched.items():
            if len(corners) == 1:
                continue
            check(
                len(corners) == 2 and net.size[k] == 4 and abs(corners[1] - corners[0]) == 2,
                "环切与自身交叉或在同一面相邻边相遇，请缩短步数",
            )
            faces.append(k)
        check(len(faces) in (len(edges) - 1, len(edges)), "环切路径不连续")
        line.update(闭环=len(faces) == len(edges), 经过面数=len(faces))
        ratios.update(weights)
        plan.append(line)
        through.extend(faces)
    return np.asarray(sorted(ratios), int), ratios, plan, np.asarray(sorted(through), int)


def confirm(net, after, route, centers):
    """Ensure successive cut points really are linked by editable mesh edges."""
    cuts = route["切点"]
    pairs = route["有向边"]
    ids = net.edge_ids(pairs)
    sequence = []
    for i, k in enumerate(cuts):
        sequence.append(k)
        if centers and (i + 1 < len(cuts) or route["闭环"]):

            def incident(j):
                return set(map(int, net.owner[[net.left[j], net.right[j]]]))

            common = incident(ids[i]) & incident(ids[(i + 1) % len(ids)])
            check(len(common) == 1, "环路穿过的四边面不唯一")
            sequence.append(centers[common.pop()])
    links = list(zip(sequence, sequence[1:]))
    if route["闭环"]:
        links.append((sequence[-1], sequence[0]))
    if links:
        after.edge_ids(links)
    expected = net.p[np.asarray(pairs)]
    t = route["比例"]
    gap = float(
        np.linalg.norm(after.p[cuts] - ((1.0 - t) * expected[:, 0] + t * expected[:, 1]), axis=1).max()
    )
    check(gap < 1.0e-8 and len(set(sequence)) == len(sequence), "切点顺序、比例或相接处不一致")
    route.update(环点=sequence, 连边数=len(links), 切点峰差mm=round(gap, 12))
