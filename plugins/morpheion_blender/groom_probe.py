# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Which of a lock's leading ring samples are hidden by an explicit set of backing surfaces?"""

from . import json_io as json
from collections import Counter

import numpy as np

from . import lock_mesh
from .core import check
from .groom import axis, layout, settings
from .lock_guard import evaluated, tree
from .pose import stamp


def sample(c, objects, rows, enforce=False):
    settings(rows)
    if not rows:
        return {}
    dg = c.evaluated_depsgraph_get()
    unit = c.scene.unit_settings.scale_length * 1000.0
    items = {}
    for obj in objects:
        spec = json.loads(obj[lock_mesh.SOURCE])
        ranges = layout(spec)[0]
        for entry in spec["束组"]:
            k = entry["名称"]
            check(k not in items, "同名发束无法测量")
            items[k] = obj, ranges[k], entry.get("横点", 5 if entry.get("类型") == "片" else 12)
    cache = {}

    def get(o):
        if o not in cache:
            v, f = evaluated(o, dg, unit)
            check(len(f) > 0 and np.isfinite(v).all(), "有空物体或非法坐标")
            cache[o] = v, f
        return cache[o]

    selected = {}

    def ranges_for(o):
        if o not in selected:
            from .live import array
            from .pick_parts import describe

            check(o.get("生成器") == lock_mesh.OWNER and lock_mesh.SOURCE in o, "指定后束需要原生发层")
            doc = json.loads(o[lock_mesh.SOURCE])
            m = o.evaluated_get(dg).data
            describe(
                doc,
                True,
                len(m.vertices),
                array(m.loops, "vertex_index", 1, "i").ravel(),
                array(m.polygons, "loop_total", 1, "i").ravel(),
            )
            selected[o] = layout(doc)[0]
        return selected[o]

    bvh = {}
    out = {}
    for row in rows:
        key = row["前束"]
        check(key in items, "没有前束 " + key)
        obj, (i, j, _), cols = items[key]
        p = get(obj)[0]
        check(len(p) == len(obj.data.vertices), "发束求值点数发生改变")
        rings = p[i:j].reshape(-1, cols, 3)
        a, b = row.get("环段", [0, len(rings) - 1])
        check(b < len(rings), "超出发束环段")
        rings = rings[a : b + 1]
        d = np.asarray(obj.matrix_world)[:3, :3] @ axis(row["方向"])
        check(np.linalg.norm(d) > 1.0e-8, "变换退化")
        d /= np.linalg.norm(d)
        lead = (rings @ d).argmax(axis=1)
        queries = rings[np.arange(len(rings)), lead]
        top = float((queries @ d).max())
        backs = []
        for name in row["后层"]:
            o = c.view_layer.objects.get(name)
            check(
                o and not o.hide_render and o.type == "MESH",
                "需要明确可渲染的其他后层 " + name,
            )
            wanted = tuple(sorted(row.get("后束", {}).get(name, ())))
            check(o != obj or wanted, "同层检测需要明确后束")
            slot = o, wanted
            if slot not in bvh:
                v, f = get(o)
                if wanted:
                    check(key in ranges_for(obj), "前束分段不符")
                    segments = ranges_for(o)
                    check(set(wanted) <= segments.keys(), "没有指定的后束 " + name)
                    use = np.zeros(len(v), bool)
                    for w in wanted:
                        start, end, _fixed = segments[w]
                        use[start:end] = True
                    f = f[use[f[:, 0]]]
                    check(len(f) and use[f].all(), "后束没有连续三角面")
                bvh[slot] = tree(v, f)
            top = max(top, float((get(o)[0] @ d).max()))
            backs.append((name, bvh[slot]))
        launch = top + max(10.0, abs(top) * 1.0e-5)
        gaps = []
        for idx, q in enumerate(queries, a):
            length = launch - float(q @ d)
            at = q + length * d
            hits = []
            for name, bv in backs:
                loc, normal, face, dist = bv.ray_cast(at, -d)
                if loc is not None:
                    hits.append((float(dist) - length, name, face))
            if hits:
                gap, objname, tri = min(hits)
                gaps.append([idx, round(gap, 5), objname, tri])
        shut = [r[0] for r in gaps if r[1] < -0.01]
        sets = []
        for r in shut:
            if sets and sets[-1][1] + 1 == r:
                sets[-1][1] = r
            else:
                sets.append([r, r])
        mark = dict(
            前束=key,
            总环数=len(rings),
            命中环数=len(gaps),
            遮挡环数=len(shut),
            遮挡环段=sets,
            首遮者=dict(Counter(r[2] for r in gaps if r[1] < -0.01)),
            最小前后差mm=min((r[1] for r in gaps), default=None),
            取样=stamp(gaps),
        )
        if "后束" in row or "夹露上限" in row:
            holes = [[left[1] + 1, right[0] - 1] for left, right in zip(sets, sets[1:])]
            mark.update(夹露环段=holes, 夹露段数=len(holes))
            if enforce:
                check(len(holes) <= row.get("夹露上限", len(holes)), "两段遮挡间仍有露头 " + row["名称"])
        if enforce:
            check(
                len(gaps) >= row.get("命中下限", 0) and len(shut) <= row.get("遮挡上限", len(rings)),
                "前后层次未达标 " + row["名称"],
            )
        out[row["名称"]] = mark
    return out


def peaks(rings, ribbon=False):
    """Peak per-step changes with ring indices, not acceptance thresholds."""
    from .locks import ring_frame
    from .groom_along import carry

    _, tangent, u, _, x, y, axis, length = ring_frame(rings, ribbon)
    w, h = np.ptp(x, axis=1), np.ptp(y, axis=1)

    def angle(a, b):
        return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))

    def peak(x):
        return [float(x.max()), int(x.argmax()) + 1] if len(x) else None

    turn = angle(axis[:-1], axis[1:])
    return dict(
        转折度=peak(turn),
        曲率每mm=peak(np.radians(turn) * 2 / (length[:-1] + length[1:])),
        捻转度=peak(angle(carry(tangent[:-1], tangent[1:], u[:-1]), u[1:])),
        宽差mm=peak(abs(np.diff(w))),
        厚差mm=peak(abs(np.diff(h))),
    )


def structure(mesh, spec, out):
    from .core import components
    from .live import array
    from .pick_parts import describe

    n = len(mesh.vertices)
    e = array(mesh.edges, "vertices", 2, "i")
    groups = len(np.unique(components(n, *e.T)))
    out.update(连通块=groups, 环序="未通过" if spec else "无配方，未判定")
    if spec:
        describe(
            spec,
            True,
            n,
            array(mesh.loops, "vertex_index", 1, "i").ravel(),
            array(mesh.polygons, "loop_total", 1, "i").ravel(),
        )
        check(groups == len(spec["束组"]), "连通块数量与束数不符")
        out["环序"] = "一致"
