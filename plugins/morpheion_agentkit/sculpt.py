# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Named projected strokes on passive UV surfaces, in millimetres.

Every stroke sees the same base. A layer is a sparse original-space vector
field. Measured depth constraints are solved jointly after layer assembly.
"""

import numpy as np

from . import function_mesh as fm
from .core import smootherstep as fade
from .core import check, normals
from .forms import edited
from .projection import bounds, rays, visible
from .region import guards, lattice
from .routes import number, vec


def frame(view, mirrored=False):
    check(view in ("X", "-X", "Y", "-Y", "Z", "-Z"), "视向用 X、-X、Y、-Y、Z、-Z")
    depth = "XYZ".index(view[-1])
    axes = np.eye(3)[[i for i in range(3) if i != depth] + [depth]]
    if view.startswith("-"):
        axes[-1] *= -1
    if mirrored:
        axes[:, 0] *= -1
    return axes


def brush(field, points, spec):
    """Soft elliptic stamp or a pressure-weighted line integral along an open stroke."""
    check(
        type(spec) is dict
        and set(spec) <= {"中心", "线", "转角", "半径", "深度", "平移"}
        and ("中心" in spec) != ("线" in spec),
        "雕刻笔给中心或线、半径、深度，可附平移",
    )
    delta = np.array(
        [*vec(spec.get("平移", [0, 0]), 2, 12, "平移"), number(spec.get("深度", 0), -24, 24, "深度")]
    )
    check(delta.any(), "笔需要非零深度或平移")
    if "线" in spec:
        check("转角" not in spec, "线笔由路径定向")
        path = spec["线"]
        radius = number(spec.get("半径"), 0.2, 90, "线笔半径")
        check(type(path) is list and 2 <= len(path) <= 48, "线笔需要 2–48 个 [横,纵,压力] 结点")
        path = np.array([vec(p, 3, 1.0e5, "线笔结点") for p in path])
        check(np.max(abs(path[:, 2])) <= 2, "压力范围为 ±2")
        length = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        count = np.ceil(length / (0.5 * radius)).astype(int)
        check(count.min() > 0 and count.sum() <= 512, "线笔结点重叠或过长，请拆笔或增大半径")
        weight = np.zeros(len(points))
        for a, b, steps, width in zip(path, path[1:], count, length):
            for i in range(steps):
                x, y, force = a + (b - a) * ((i + 0.5) / steps)
                q = ((points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2) / radius**2
                ids = q < 9
                weight[ids] += (
                    force
                    * width
                    / (steps * radius * np.sqrt(np.pi))
                    * np.exp(-q[ids])
                    * fade((9 - q[ids]) / 4)
                )
    else:
        center = vec(spec["中心"], 2, 1.0e5, "中心")
        radii = vec(spec.get("半径"), 2, 120, "椭圆笔半径")
        check(min(radii) >= 0.2, "椭圆笔半径至少 0.2 mm")
        t = np.radians(number(spec.get("转角", 0), -360, 360, "转角"))
        c, s = np.cos(t), np.sin(t)
        local = (points - center) @ np.array([[c, -s], [s, c]]) / radii
        q = np.einsum("ij,ij->i", local, local)
        weight = np.exp(-q) * fade((9 - q) / 4)
    field += weight[:, None] * delta


def anchor(layer, mirror):
    view = layer["视向"]
    local = layer.get("对侧", layer) if mirror else layer
    x, y = vec(local["落点"], 2, 1.0e5, "落点")
    if mirror:
        if view.endswith("X"):
            view = "X" if view == "-X" else "-X"
        else:
            x = -x
    return view, x, y


def readings(p, tri, anchors):
    boxes = bounds(p, tri)
    result = {}
    for key, (view, x, y) in anchors.items():
        z = rays(p, tri, view, np.array([[x, y]]), boxes)[0]
        check(np.isfinite(z), "落点缺测 " + key[0] + "，请检查视向和坐标")
        result[key] = float(z)
    return result


def inputs(mesh, pen):
    """Build only affected material points per layer. Test occlusion once per view."""
    p, f = mesh["v"], mesh["f"]
    info = mesh.get("函数网格")
    lattice(info)
    check(
        set(pen) <= {"雕刻", "目标深度", "限移", "保护区", "护片"},
        "雕刻支持目标深度、限移、保护区和护片",
    )
    layers = pen["雕刻"]
    check(type(layers) is list and 1 <= len(layers) <= 32, "一笔雕刻用 1–32 个命名层")
    fields, anchors, views = {}, {}, {}
    n = normals(p, f)
    normal = np.column_stack([np.bincount(f.ravel(), np.repeat(t, 3), minlength=len(p)) for t in n.T])
    normal /= np.maximum(1.0e-12, np.linalg.norm(normal, axis=1)[:, None])
    total = 0
    for layer in layers:
        check(
            type(layer) is dict
            and {"名称", "视向", "笔", "落点"}
            <= set(layer)
            <= {"名称", "视向", "笔", "镜像", "对侧", "强度", "落点", "深度窗"},
            "每层给名称、视向、落点、笔，可给镜像、对侧、强度和深度窗",
        )
        label = layer["名称"]
        check(
            type(label) is str and label.strip() and len(label) <= 40 and (label, False) not in anchors,
            "层名须唯一且不超过 40 字",
        )
        gain = number(layer.get("强度", 1), 0, 3, "强度")
        mirror = layer.get("镜像", False)
        check(type(mirror) is bool, "镜像用布尔值")
        if "对侧" in layer:
            check(
                mirror and type(layer["对侧"]) is dict and set(layer["对侧"]) == {"落点", "笔"},
                "对侧仅支持镜像层的局部落点和笔",
            )
        for other in range(1 + mirror):
            local = layer.get("对侧", layer) if other else layer
            brushes = local["笔"]
            check(type(brushes) is list and brushes, "层内缺笔 " + label)
            total += len(brushes)
            check(total <= 160, "连同镜像最多 160 笔")
            key = (label, bool(other))
            axes = frame(layer["视向"], other)
            anchors[key] = anchor(layer, other)
            facing = normal @ axes[2]
            ids = np.flatnonzero(facing > 0.08)
            xy = p[ids] @ axes[:2].T
            delta = np.zeros((len(ids), 3))
            for spec in brushes:
                brush(delta, xy, spec)
            delta *= fade((facing[ids] - 0.08) / 0.45)[:, None]
            if "深度窗" in layer:
                lo, hi, margin = vec(layer["深度窗"], 3, 1.0e5, "深度窗")
                check(0 < margin <= (hi - lo) / 2, "深度窗为下限、上限、正渐变宽度，渐变至多半窗")
                z = p[ids] @ axes[2]
                delta *= fade(np.minimum(z - lo, hi - z) / margin)[:, None]
            use = np.max(abs(delta), axis=1) > 1.0e-8
            fields[key] = (ids[use], delta[use] @ axes, gain)
            views.setdefault(anchors[key][0], []).append(key)
    for view, keys in views.items():
        ids = np.unique(np.concatenate([fields[k][0] for k in keys]))
        allowed = np.zeros(len(p), bool)
        allowed[ids] = visible(p @ frame(view).T, f, ids)
        for key in keys:
            which, delta, gain = fields[key]
            keep = allowed[which]
            check(
                keep.sum() >= 3 and np.max(abs(delta[keep])) > 1.0e-5,
                "雕刻作用面不足 " + key[0] + "，请检查遮挡、视向或网格密度",
            )
            fields[key] = (which[keep], delta[keep], gain)
    return fields, anchors


def solve(mesh, pen, fields, anchors):
    """Fit actual first-hit depths, including cross-talk between close layers."""
    goals = pen.get("目标深度", {})
    check(type(goals) is dict and set(goals) <= {k[0] for k in fields}, "目标深度含未知层")
    desired = {}
    for label, values in goals.items():
        keys = [key for key in fields if key[0] == label]
        for key, z in zip(keys, vec(values, len(keys), 1.0e5, label + "目标深度")):
            desired[key] = z
    check(len(desired) <= 16, "联立落点最多 16 个，含镜像")
    p, f = mesh["v"].copy(), mesh["f"]
    gains = {}
    for key, (ids, delta, gain) in fields.items():
        p[ids] += gain * delta
        gains[key] = gain
    if not desired:
        return p, gains
    targets = np.array(list(desired.values()))
    sites = {k: anchors[k] for k in desired}

    def measure(v):
        return np.array(list(readings(v, f, sites).values()))

    for _ in range(6):
        start = measure(p)
        if np.max(abs(start - targets)) < 0.0001:
            return p, gains
        jac = []
        for key in sites:
            ids, delta, _ = fields[key]
            shift = p.copy()
            shift[ids] += 0.001 * delta
            jac.append((measure(shift) - start) * 1000)
        matrix = np.array(jac).T
        check(
            np.linalg.cond(matrix) < 1.0e5 and np.linalg.norm(matrix) > 1.0e-6,
            "目标冲突或层在落点无作用，请分开落点，检查遮挡和层强度",
        )
        for key, step in zip(sites, np.linalg.solve(matrix, targets - start)):
            ids, delta, _ = fields[key]
            gains[key] += float(step)
            check(-1.0e-8 <= gains[key] <= 3 + 1.0e-8, "目标不可达 " + key[0] + "，所需强度超出 0–3")
            p[ids] += step * delta
    raise ValueError("目标深度未收敛，请缩小推量或减少约束")


def locked_weight(p, tri, anchors, radii):
    """Freeze whole triangles touching a named projected disc, through all depth layers.

    Use conservative projected triangle boxes and the minimum over incident
    faces. This also protects a small disc sitting between coarse vertices.
    """
    check(type(radii) is dict and radii and set(radii) <= {k[0] for k in anchors}, "护片含未知层或为空")
    low, high = bounds(p, tri)
    weight = np.ones(len(tri))
    for (name, mirror), (view, u, v) in anchors.items():
        if name not in radii:
            continue
        radius = number(radii[name], 0.25, 50, "护片半径")
        x, y = [i for i in range(3) if i != "XYZ".index(view[-1])]
        dx = np.maximum(0, np.maximum(low[x] - u, u - high[x]))
        dy = np.maximum(0, np.maximum(low[y] - v, v - high[y]))
        d = np.hypot(dx, dy)
        check(d.min() <= radius, "护片未覆盖材料点 " + name)
        weight = np.minimum(weight, fade((d - radius) / max(4, 1.5 * radius)))
    result = np.ones(len(p))
    np.minimum.at(result, tri.ravel(), np.repeat(weight, 3))
    return result


def soften(weight, p, edges):
    """Diffuse the mask only, with absorbing boundaries at protected vertices.

    Several overlapping discs have a crease along their distance bisector.
    A fixed number of local relaxation sweeps removes it without smoothing
    the sculpt itself, bridging a cut or moving the protected triangles.
    """
    fixed = weight == 0
    i, j = np.vstack((edges, edges[:, ::-1])).T
    length = np.linalg.norm(p[i] - p[j], axis=1)
    inv = 1 / np.maximum(length, 1.0e-8)
    total = np.bincount(i, inv, minlength=len(p))
    for _ in range(12):
        value = np.bincount(i, inv * weight[j], minlength=len(p))
        mean = np.divide(value, total, out=weight.copy(), where=total > 0)
        weight = 0.4 * weight + 0.6 * mean
        weight[fixed] = 0
    return weight


def masked(mesh, pen, fields, anchors):
    """Re-evaluate the pre-edit reference at this density. Blend the change only."""
    lock = pen["护片"]
    check(
        type(lock) is dict
        and set(lock) == {"半径", "原强度", "原目标"}
        and type(lock["原强度"]) is dict
        and set(lock["原强度"]) == {k[0] for k in fields},
        "护片缺少原强度或原目标",
    )
    old = {
        k: (ids, d, number(lock["原强度"][k[0]], 0, 3, "原强度")) for k, (ids, d, _) in fields.items()
    }
    prior, gains = solve(mesh, dict(目标深度=lock["原目标"]), old, anchors)
    weight = soften(locked_weight(prior, mesh["f"], anchors, lock["半径"]), prior, mesh["e"])
    start = prior.copy()
    adjusted = {}
    for key, (ids, d, gain) in fields.items():
        delta = d * weight[ids, None]
        start[ids] -= delta * gains[key]
        adjusted[key] = (ids, delta, gain)
    q, levels = solve(dict(v=start, f=mesh["f"]), pen, adjusted, anchors)
    fixed = weight == 0
    check(np.array_equal(q[fixed], prior[fixed]), "护片发生位移")
    return q, levels, int(fixed.sum())


def sculpt(mesh, pen):
    fields, anchors = inputs(mesh, pen)
    if "护片" in pen:
        q, gains, count = masked(mesh, pen, fields, anchors)
    else:
        q, gains = solve(mesh, pen, fields, anchors)
        count = 0
    p = mesh["v"]
    jump = np.linalg.norm(q - p, axis=1)
    limit = number(pen.get("限移", 20), 0.001, 40, "限移")
    check(jump.max() <= limit, f"最大位移 {jump.max():.4f} mm 超出限移，请降低强度")
    for name, mask in guards(mesh["函数网格"], pen.get("保护区", [])).items():
        check(jump[: len(mask)][mask].max(initial=0) <= 1.0e-7, "雕刻覆盖保护区 " + name)
    fm.check_quads(q, mesh["四边形"])
    stats = edited(mesh, q)
    check(not stats.get("翻面或垂直"), "雕刻导致翻面，调低强度或放宽笔触")
    heights = readings(q, mesh["f"], anchors)
    details = {}
    for key, (ids, delta, _) in fields.items():
        row = details.setdefault(key[0], dict(强度=[], 深度mm=[], 影响点=0))
        row["强度"].append(round(gains[key], 7))
        row["深度mm"].append(round(heights[key], 7))
        row["影响点"] += int(len(ids))
    k = int(jump.argmax())
    stats.update(
        距离="投影雕刻",
        护片点数=count,
        分层=details,
        目标深度=pen.get("目标深度", {}),
        保护点=[],
        保护落点=[],
        同边复核={},
        控点=[dict(点=k, 吸附距离mm=0.0, 实移mm=(q[k] - p[k]).round(6).tolist())],
    )
    return stats, q
