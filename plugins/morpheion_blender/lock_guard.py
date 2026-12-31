# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Per-lock checks on the actual tessellation. Cross-layer nesting is intentional."""

import numpy as np

from .continuity import self_crossings
from .core import check
from .live import array


def split(locks, points, triangles):
    start = offset = 0
    for lock in locks:
        count = len(lock.points)
        n = int((lock.sizes - 2).sum())
        tri = triangles[offset : offset + n] - start
        check(len(tri) == n and tri.min() == 0 and tri.max() == count - 1, "发束三角形顺序不同")
        yield lock, points[start : start + count], tri
        start += count
        offset += n
    check(start == len(points) and offset == len(triangles), "发束点数或面数不同")


def inspected(locks, points, triangles):
    bad = {}
    for lock, v, tri in split(locks, points, triangles):
        count = self_crossings(dict(v=v, f=tri), limit=1)["严格相穿对"]
        if count:
            bad[lock.name] = count
    return bad


def guard(mesh, locks, unit):
    p = array(mesh.vertices, "co", 3).astype(float) * unit
    f = array(mesh.loop_triangles, "vertices", 3, "i")
    bad = inspected(locks, p, f)
    if bad:
        first = next(iter(bad))
        raise ValueError(f"{first} 束内有 {bad[first]} 对非邻面相穿，请分开转弯或减小宽度")


def tree(p, tri):
    from mathutils.bvhtree import BVHTree

    # Dense numeric tolist() allocates hundreds of thousands of acyclic short
    # lists. Suspending cyclic scans just for this call avoids traversing the
    # whole authoring scene while the temporary lists are still alive.
    import gc

    delay = len(tri) >= 400 and gc.isenabled()
    if delay:
        gc.disable()
    try:
        return BVHTree.FromPolygons(p.tolist(), tri.tolist(), all_triangles=True)
    finally:
        if delay:
            gc.enable()


def inside(bvh, origin):
    """Three nonparallel parity rays. For closed, filled anchor surfaces only."""
    votes = []
    for v in ([0.37, 0.8, 0.19], [-0.1, 0.37, -0.7], [0.19, -0.14, 0.49]):
        forward = np.array(v) / np.linalg.norm(v)
        loc = origin
        for n in range(81):
            point, _, _, _ = bvh.ray_cast(loc, forward)
            if point is None:
                votes.append(n % 2)
                break
            loc = np.asarray(point) + forward * 0.00048
    return sum(votes) >= 2


def support(blocks, anchor, *, solid=False, fraction=0.22, cap=48.0, minimum=1.5):
    """A directed path from each root region to the anchor, including through other strands."""
    check(
        0 < fraction <= 1 and 0 <= minimum <= cap and blocks and len(blocks) <= 4096,
        "请提供有效的发根窗口和 1–4096 束",
    )
    check(len({t.name for t, _, _ in blocks}) == len(blocks), "发根检查时束名须唯一")
    anchors = tree(*anchor)
    low = np.array([x.min(0) for t, x, f in blocks])
    high = np.array([x.max(0) for t, x, f in blocks])
    trees = [tree(x, f) for t, x, f in blocks]
    connected = set()
    links = {}
    for i, (t, x, f) in enumerate(blocks):
        reach = min(cap, max(t.distance[-1] * fraction, minimum))
        stop = int(np.clip(np.searchsorted(t.distance, reach), 2, len(t.distance)))
        k = stop * t.cols
        small = tree(x[:k], f[f.max(1) < k])
        center = x[: t.cols].mean(0)
        if anchors.overlap(small) or solid and inside(anchors, center):
            connected.add(t.name)
            continue
        a, b = x[:k].min(0), x[:k].max(0)
        possible = np.flatnonzero(((high >= a) & (low <= b)).all(1))
        adj = set()
        for j in possible:
            if i == j:
                continue
            if trees[j].overlap(small) or not blocks[j][0].ribbon and inside(trees[j], center):
                adj.add(blocks[j][0].name)
        links[t.name] = adj
    direct = len(connected)
    steps = 0
    while True:
        more = {
            n for n, contacts in links.items() if n not in connected and not contacts.isdisjoint(connected)
        }
        if not more:
            break
        connected.update(more)
        steps += 1
    return dict(
        总数=len(blocks),
        直接=direct,
        间接=len(connected) - direct,
        传播轮数=steps,
        未接入=sorted(set(links) - connected),
        无直接邻接=sorted(k for k, v in links.items() if not v),
        检查窗口=dict(比例=fraction, 上限mm=cap, 下限mm=minimum, 最少两圈=True, 封闭承载面=solid),
    )


def evaluated(obj, dg, unit):
    ob = obj.evaluated_get(dg)
    mesh = ob.data
    m = np.array(ob.matrix_world)
    p = array(mesh.vertices, "co", 3).astype(float)
    return (p @ m[:3, :3].T + m[:3, 3]) * unit, array(mesh.loop_triangles, "vertices", 3, "i")


def selected(c):
    from . import json_io as json

    from .lock_mesh import OWNER, SOURCE
    from .locks import describe

    active = c.active_object
    check(
        c.mode == "OBJECT"
        and active
        and active.type == "MESH"
        and active.select_get()
        and active.get("生成器") != OWNER,
        "末选承载网格，并同时选中要检查的发层",
    )
    group = [ob for ob in c.selected_objects if ob != active]
    check(
        group and all(o.type == "MESH" and o.get("生成器") == OWNER for o in group),
        "只选发层网格和最后选中的承载网格",
    )
    dg = c.evaluated_depsgraph_get()
    unit = c.scene.unit_settings.scale_length * 1000.0
    blocks = []
    for ob in group:
        layers = describe(json.loads(ob[SOURCE]))
        blocks.extend(split(layers[ob["层"]], *evaluated(ob, dg, unit)))
    return support(blocks, evaluated(active, dg, unit))
