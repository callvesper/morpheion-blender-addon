# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Seat a weighted region against another part by directed first intersection."""

import numpy as np

from .core import check
from .function_mesh import unpack, pack, check_quads
from .measures import name, fields, choice, axis, located
from .pose import plan, projected, sparse, stamp, expansion
from .projection import intersections
from .routes import number
from .skinfield import unpack as weight_column


def face_rows(item, tab, groups):
    if not groups:
        return tab
    runs = item["面组"]
    choice(groups, {label for _, _, label, _ in runs})
    return np.vstack([tab[a:b] for a, b, label, _ in runs if label in groups])


def cast(vertices, triangles, probes, direction):
    z = axis(direction)
    helper = np.eye(3)[np.argmin(abs(z))]
    y = np.cross(z, helper)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    basis = np.column_stack((x, y, z))
    source = probes @ basis
    distance = np.full(len(source), np.inf)
    for j, h, _, _ in intersections(vertices @ basis, triangles, "Z", source[:, :2]):
        valid = h - source[j, 2]
        valid = valid[valid > 1.0e-8]
        if len(valid):
            distance[j] = valid.min()
    check(np.isfinite(distance).all(), f"有 {int((~np.isfinite(distance)).sum())} 处正向射线缺测")
    return distance, z


def project(rule, reference, weights, ids, triangles):
    p = reference[rule["部件"]][ids]
    target = reference[rule["目标件"]]
    length, z = cast(target, triangles, p, rule["方向"])
    space = number(rule["保留mm"], 1.0e-5, 1.0e4, "保留间隙")
    limit = number(rule["限移mm"], 1.0e-6, 1.0e4, "限移")
    check(length.min() >= space, "原部位过近，无法沿给定方向贴合")
    delta = (length - space) * weights[ids]
    check(delta.max() <= limit, "贴合超过限移")
    top = int(np.argmax(delta))
    residual = length - delta
    return delta[:, None] * z, dict(
        射线数=len(p),
        射程mm=[float(length.min()), float(length.max())],
        峰移mm=float(delta[top]),
        峰点=int(ids[top]),
        最小余隙mm=float(residual.min()),
    )


def replace(item, xyz, info, faces, uv, source):
    check_quads(xyz, faces[faces[:, 0] == 4, 1:])
    blob = xyz.astype("<f8").tobytes() + faces.tobytes() + (b"" if uv is None else uv.tobytes())
    spec = pack(dict(info, 源摘要=source), blob)
    _, p, f, u = unpack(spec, corners=True)
    check(
        np.array_equal(p, xyz)
        and np.array_equal(f, faces)
        and ((uv is None and u is None) or np.array_equal(u, uv)),
        "贴合改变点序、面或角点 UV",
    )
    return dict(item, 形体=dict(函数面=spec))


def seat(doc, ctrl, request):
    fields(request, ["来源", "操作"])
    check(request["来源"] == stamp(doc), "贴合与配方不匹配")
    rules = request["操作"]
    check(type(rules) is list and 1 <= len(rules) <= 16, "贴合一次使用 1–16 个独立部件")
    items = {i["名称"]: i for i in doc["部件"]}
    meshes = {k: unpack(row["形体"]["函数面"], corners=True) for k, row in items.items()}
    positions = {k: m[1] for k, m in meshes.items()}
    centers, edits, _ = plan(doc, ctrl)
    shape = {k: v.copy() for k, v in ctrl["形态"].items()}
    changed = {}
    evidence = {}
    for rule in rules:
        fields(
            rule,
            ["部件", "方向", "目标件", "权重", "保留mm", "限移mm"],
            ["目标面组", "保护面组", "保护", "响应", "实距范围mm"],
        )
        src = name(rule["部件"])
        dst = name(rule["目标件"])
        check(
            src in items and dst in items and src != dst and src not in changed and src not in centers,
            "贴合需要独立、无转轴且不重复的源件和明确目标件",
        )
        with located("贴合", src):
            info, p, f, uv = meshes[src]
            weights = weight_column(rule["权重"], len(p))
            ids = np.flatnonzero(weights)
            check(len(ids) <= 32768 and weights.max() == 1.0, "至少一个完整权重点，每件最多 32768 个活动点")
            locks = rule.get("保护", [])
            check(
                type(locks) is list
                and all(type(k) is int and 0 <= k < len(p) for k in locks)
                and len(locks) == len(set(locks)),
                "保护点越界或重复",
            )
            if "保护面组" in rule:
                check(rule["保护面组"], "保护面组不能为空")
                tab = face_rows(items[src], f, rule["保护面组"])
                locks = np.union1d(
                    np.array(locks, int), tab[:, 1:][np.arange(4)[None, :] < tab[:, 0, None]]
                ).astype(int)
            check(not weights[locks].any(), "保护点或保护面的公共边参与贴合")
            check("目标面组" not in rule or rule["目标面组"], "目标面组不能为空")
            patch = face_rows(items[dst], meshes[dst][2], rule.get("目标面组"))
            tri = np.vstack((patch[:, [1, 2, 3]], patch[patch[:, 0] == 4][:, [1, 3, 4]]))
            check(len(tri) > 0, "找不到贴合目标三角面")
            shift, base = project(rule, positions, weights, ids, tri)
            q = p.copy()
            q[ids] += shift
            check(np.array_equal(q[weights == 0], p[weights == 0]), "保护点变化")
            changed[src] = replace(items[src], q, info, f, uv, stamp([request["来源"], rule]))
            evidence[src] = dict(
                静止=base, 保护点数=len(locks), 静区点数=int(np.sum(weights == 0)), 响应={}
            )
            if "响应" in rule:
                for key in choice(rule["响应"], edits):
                    check(src in edits[key], "响应必须来自源件的已有线性形态")
                    target = projected(positions, centers, edits, {key: 1.0}, {})
                    follow, report = project(rule, target, weights, ids, tri)
                    delta = np.zeros_like(p)
                    ix, old = edits[key][src]
                    delta[ix] = old
                    delta[ids] += follow - shift
                    shape[key][src] = sparse(np.zeros_like(delta), delta)
                    ii, v = expansion(shape[key][src], len(p))
                    actual = np.zeros_like(delta)
                    actual[ii] = v
                    check(
                        np.array_equal(actual[weights == 0], delta[weights == 0]),
                        "响应改变了贴合区外的控制",
                    )
                    evidence[src]["响应"][key] = report
    check(
        not set(changed).intersection(r["目标件"] for r in rules), "贴合过程中目标件需固定，不能再作为源件"
    )
    result = dict(doc, 部件=[changed.get(k, v) for k, v in items.items()])
    after = dict(ctrl, 来源=stamp(result), 形态=shape)
    plan(result, after)
    return result, after, evidence
