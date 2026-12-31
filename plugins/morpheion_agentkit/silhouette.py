# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Orthographic gauges. Intersect 3D triangles at continuous image rows.

The clipping box is applied to each section segment, not to its endpoints
alone. A decoration must not silently become the outline of its support.
"""

import numpy as np
from .core import check
from .routes import number, vec


def camera(spec):
    yaw, pitch = np.deg2rad(vec(spec.get("角度", [0, 0]), 2, 360, "偏航和俯仰"))
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c, -s, 0])
    z = np.array([np.sin(pitch) * s, np.sin(pitch) * c, np.cos(pitch)])
    scale = number(spec.get("像素每mm", 1), 1.0e-4, 1.0e4, "正交比例")
    origin = vec(spec.get("原点px", [0, 0]), 2, 1.0e6, "投影原点")
    if "转屏度" in spec:
        roll = np.deg2rad(number(spec["转屏度"], -360, 360, "转屏度"))
        c, s = np.cos(roll), np.sin(roll)
        return (c * x + s * z) * scale, (s * x - c * z) * scale, origin, scale
    return x * scale, -z * scale, origin, scale


def bounds(spec):
    if "范围mm" not in spec:
        return None
    box = spec["范围mm"]
    check(type(box) is list and len(box) == 2, "范围mm 需要最小、最大两个三维角点")
    lo, hi = np.array([vec(q, 3, 1.0e6, "范围mm") for q in box])
    check(np.all(lo < hi), "三轴截取范围需要正宽度")
    return lo, hi


def clipped(a, b, box):
    """Intersect the union of closed 3D line segments with a box."""
    if box is None:
        return a, b
    lo, hi = box
    d = b - a
    flat = abs(d) < 1.0e-12
    valid = ~(flat & ((a < lo) | (a > hi))).any(1)
    q = (lo - a) / np.where(flat, 1, d)
    r = (hi - a) / np.where(flat, 1, d)
    t = np.maximum(0, np.where(flat, -np.inf, np.minimum(q, r)).max(1))
    u = np.minimum(1, np.where(flat, np.inf, np.maximum(q, r)).min(1))
    use = valid & (u >= t)
    return a[use] + t[use, None] * d[use], a[use] + u[use, None] * d[use]


def section(points, faces, yy, row, box, xaxis, x0, *, gaps=False):
    # Include tangencies and horizontal triangles exactly on the section.
    signed = yy[faces] - row
    q = points[faces]
    eq = np.abs(signed) <= 1.0e-9
    d = np.where(eq, 0.0, signed)
    e = np.roll(d, -1, axis=1)
    cross = d * e < 0
    ends = []
    for mask, mode in (
        (eq.sum(1) == 3, 3),
        (eq.sum(1) == 2, 2),
        (eq.sum(1) == 1, 1),
        ((eq.sum(1) == 0) & cross.any(1), 0),
    ):
        if not mask.any():
            continue
        v = q[mask]
        if mode == 3:
            ends.append((v.reshape(-1, 3), np.roll(v, -1, axis=1).reshape(-1, 3)))
            continue
        exactly = v[eq[mask]].reshape(len(v), mode, 3)
        if mode == 2:
            ends.append((exactly[:, 0], exactly[:, 1]))
            continue
        i, j = np.where(cross[mask])
        t = (d[mask][i, j] / (d[mask][i, j] - e[mask][i, j]))[:, None]
        hits = v[i, j] * (1 - t) + v[i, (j + 1) % 3] * t
        if mode == 1:
            a = exactly[:, 0]
            b = a.copy()
            b[i] = hits
            ends.append((a, b))
        else:
            h = hits.reshape(-1, 2, 3)
            ends.append((h[:, 0], h[:, 1]))
    if not ends:
        return None
    a, b = clipped(*(np.concatenate(v) for v in zip(*ends)), box)
    if not len(a):
        return None
    p = np.concatenate((a, b))
    x = p @ xaxis + x0
    k = [int(x.argmin()), int(x.argmax())]
    if gaps:
        # Each triangle contributes one closed interval. Use the running
        # maximum so a fully hidden, shorter segment cannot open a false gap.
        a, b = x.reshape(2, -1)
        left, right = np.minimum(a, b), np.maximum(a, b)
        order = np.argsort(left)
        start = left[order][1:]
        end = np.maximum.accumulate(right[order])[:-1]
        holes = np.column_stack((end, start))[start > end + 1e-9]
        return x[k], p[k], holes
    return x[k], p[k]


def measure(p, f, spec):
    check(
        type(spec) is dict
        and {"行"}
        <= set(spec)
        <= {"行", "角度", "原点px", "像素每mm", "范围mm", "限移mm", "名称", "侧",
            "转屏度", "读转角", "读间隙", "间隙窗口px"},
        "截面需给行，可选角度、原点px、像素每mm、范围mm、限移mm、名称、侧",
    )
    p = np.asarray(p, float)
    f = np.asarray(f)
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and np.isfinite(p).all()
        and f.ndim == 2
        and f.shape[1] == 3
        and len(f) > 0
        and f.dtype.kind in "iu"
        and f.min() >= 0
        and f.max() < len(p),
        "轮廓要求有效三角面",
    )
    rows = spec["行"]
    check(type(rows) is list and 0 < len(rows) <= 512, "每个机位给 1–512 个采样行")
    side = spec.get("侧", "双")
    check(side in ("双", "左", "右"), "侧用双、左或右")
    check(type(spec.get("读转角", False)) is bool, "读转角需要布尔值")
    gaps = spec.get("读间隙", False)
    check(type(gaps) is bool, "读间隙需要布尔值")
    if "间隙窗口px" in spec:
        left, right = vec(spec["间隙窗口px"], 2, 1.0e6, "间隙窗口px")
        check(gaps and left < right, "间隙窗口px 需开启读间隙并给出递增的左右边界")
    axes = {"双": [0, 1], "左": [0], "右": [1]}[side]
    xaxis, yaxis, (x0, y0), scale = camera(spec)
    box = bounds(spec)
    yy = p @ yaxis + y0
    lo, hi = yy[f].min(1), yy[f].max(1)
    hits = []
    for item in rows:
        row = number(item, -1.0e6, 1.0e6, "采样行")
        candidates = f[(lo <= row + 1.0e-9) & (hi >= row - 1.0e-9)]
        hit = section(p, candidates, yy, row, box, xaxis, x0, gaps=gaps)
        if hit is None:
            hits.append(dict(行=row, 横坐标px=None, 落点mm=None))
        else:
            hits.append(
                dict(行=row, 横坐标px=hit[0][axes].round(7).tolist(), 落点mm=hit[1][axes].round(7).tolist())
            )
        if gaps:
            holes = None if hit is None else hit[2]
            if holes is not None and "间隙窗口px" in spec:
                # Select complete gaps after occlusion, without cutting the mesh.
                holes = holes[(holes[:, 0] < right) & (holes[:, 1] > left)]
            hits[-1].update(
                间隙px=None if holes is None else holes.round(9).tolist(),
                隙宽mm=None if holes is None else ((holes[:, 1] - holes[:, 0]) / scale).round(9).tolist(),
            )
    return hits


def gap_profile(rows, scale):
    """Integrate sampled gap widths only when the entire requested span is observed."""
    y = np.array([r["行"] for r in rows])
    check(np.all(np.diff(y) > 0), "读间隙请给递增采样行")
    widths = [r["隙宽mm"] for r in rows]
    total = [None if w is None else round(sum(w), 9) for w in widths]
    area = None
    if len(y) > 1 and None not in total:
        w = np.array(total)
        area = round(float(np.dot(np.diff(y), w[:-1] + w[1:]) / (2 * scale)), 7)
    return dict(
        行=y.tolist(),
        段数=[None if w is None else len(w) for w in widths],
        总宽mm=total,
        采样面积mm2=area,
    )


def turns(rows, side):
    """Read signed tangent turns. Missing rows invalidate both adjoining chords."""
    axis = np.array([row["行"] for row in rows], dtype=float)
    check(len(rows) >= 3 and np.all(np.diff(axis) > 0), "读转角请给至少三条递增采样行")
    result = {}
    for j, label in enumerate("左右" if side == "双" else side):
        x = np.array([np.nan if row["横坐标px"] is None else row["横坐标px"][j] for row in rows])
        tangent = np.arctan2(np.diff(x), np.diff(axis))
        angles = np.degrees(np.diff(tangent)) * (1.0 if label == "左" else -1.0)
        valid = np.isfinite(angles)
        result[label] = dict(
            采样行=axis[1:-1].tolist(),
            缺测行=axis[1:-1][~valid].tolist(),
            转角度=[round(float(a), 7) if np.isfinite(a) else None for a in angles],
            最小转角度=round(float(angles[valid].min()), 7) if valid.any() else None,
            转角绝对峰值度=round(float(np.max(abs(angles[valid]))), 7) if valid.any() else None,
        )
    return result


def compare(p, f, views, previous=None, verbose=False):
    check(type(views) is list and 1 <= len(views) <= 24, "标尺给 1–24 组正交机位的列表")
    names = set()
    result = []
    for i, spec in enumerate(views):
        rows = measure(p, f, spec)
        name = spec.get("名称", str(i + 1))
        check(type(name) is str and 0 < len(name) <= 48 and name not in names, "标尺名称需唯一")
        names.add(name)
        report = dict(名称=name, 采样行=len(rows), 缺测行=[r["行"] for r in rows if r["横坐标px"] is None])
        if spec.get("读间隙"):
            report["间隙"] = gap_profile(rows, spec.get("像素每mm", 1))
        if spec.get("读转角"):
            report["转角"] = turns(rows, spec.get("侧", "双"))
        if "限移mm" in spec:
            check(previous is not None, "限移需提供对照配方")
            report["限移mm"] = number(spec["限移mm"], 0, 1.0e6, "轮廓限移")
        if previous is not None:
            old = measure(*previous, spec)
            if spec.get("读间隙"):
                report["对照间隙"] = gap_profile(old, spec.get("像素每mm", 1))
                report["间隙段数变化行"] = [
                    b["行"] for a, b in zip(old, rows)
                    if a["间隙px"] is not None and b["间隙px"] is not None
                    and len(a["间隙px"]) != len(b["间隙px"])
                ]
                if verbose:
                    report["对照截面"] = old
            if spec.get("读转角"):
                report["对照转角"] = turns(old, spec.get("侧", "双"))
            report["对照缺测行"] = [r["行"] for r in old if r["横坐标px"] is None]
            changes = []
            for a, b in zip(old, rows):
                if a["横坐标px"] is None or b["横坐标px"] is None:
                    continue
                offset = (np.array(b["横坐标px"]) - a["横坐标px"]) / spec.get("像素每mm", 1)
                b["偏移mm"] = offset.round(7).tolist()
                changes.extend((float(abs(d)), b["行"], k) for k, d in enumerate(offset))
            if changes:
                peak, line, k = max(changes)
                report.update(
                    最大位移mm=round(peak, 7),
                    峰值行=line,
                    峰值侧="左右"[k] if spec.get("侧", "双") == "双" else spec["侧"],
                    平均位移mm=round(float(np.mean([c[0] for c in changes])), 7),
                )
                if "限移mm" in report:
                    report["超限"] = peak > report["限移mm"] + 1.0e-8
        if verbose or previous is None:
            report["截面"] = rows
        result.append(report)
    return result


def mask_edges(channel, rows):
    """Pixel centres are integers. Trace only unambiguous solid, unclipped spans."""
    h, w = channel.shape
    check(type(rows) is list and 2 <= len(rows) <= 64, "给 2–64 行遮罩采样")
    result = []
    for i in rows:
        check(type(i) is int and 0 <= i < h, "采样行需要图内整数")
        x = np.flatnonzero(channel[i] >= 0.5)
        check(x.size and x[0] > 0 and x[-1] < w - 1, f"第 {i} 行缺测或左右截断")
        check(x[-1] - x[0] + 1 == x.size, f"第 {i} 行有多个区间，请隔离主体或明确提供边界px")
        result.append([i, float(x[0]) - 0.5, float(x[-1]) + 0.5])
    return result


def drawing(views):
    """Calibrated image spans or explicit dimensions -> ordinary editable loft."""
    from .sweep import profiles

    check(type(views) is dict and set(views) == {"正", "侧"}, "需要正侧两组取样。推断尺寸可手填毫米截面")
    out = {}
    for key, view in views.items():
        if type(view) is list:
            out[key] = view
            continue
        check(type(view) is dict and set(view) == {"原点px", "像素每mm", "边界px"}, "请指定原点、比例与边界")
        x0, y0 = vec(view["原点px"], 2, 1e6, "原点px")
        scale = number(view["像素每mm"], 1e-4, 1e4, "像素每mm")
        edges = view["边界px"]
        check(type(edges) is list and 2 <= len(edges) <= 64, "边界px 需 2–64 组 [行,左缘,右缘]")
        spans = np.array([vec(r, 3, 1e6, "边界px") for r in edges])
        dims = (spans - [y0, x0, x0]) * [-1, 1, 1] / scale
        out[key] = sorted(dims.round(9).tolist())
    recipe = dict(轮廓=out)
    profiles(recipe, 6)
    return recipe


def against(p, f, target, tolerance=None, verbose=False, *, native_unit=None):
    """Compare actual edges to the same design rows, independent of contact and topology."""
    from .sweep import profiles

    check(type(target) is dict and set(target) == {"轮廓"}, "目标只给原始正侧轮廓配方")
    profiles(target, 6)
    result = []
    for label, yaw in (("正", 0), ("侧", -90)):
        levels = target["轮廓"][label]
        z = np.array(levels, float)[:, 0]
        # Use the same representable plane as the loft builder. No snapping
        # to nearby vertices: a genuinely missing end must remain missing.
        plane = z if native_unit is None else (z / native_unit).astype("f").astype(float) * native_unit
        check((np.diff(plane) > 0).all(), "相邻截面在原生精度下重合")
        spec = dict(角度=[yaw, 0], 行=(-plane).tolist())
        hits = measure(p, f, spec)
        wanted = np.array(levels, float)[:, 1:]
        actual = np.array([row["横坐标px"] or [np.nan, np.nan] for row in hits])
        delta = actual - wanted
        missing = [row[0] for row, ok in zip(levels, np.isfinite(actual[:, 0])) if not ok]
        report = dict(名称=label, 缺测高度mm=missing, 采样数=len(hits))
        if native_unit is not None:
            report["测站最大舍入mm"] = float(abs(z - plane).max())
        peak = None
        if len(missing) < len(hits):
            i, j = np.unravel_index(np.nanargmax(abs(delta)), delta.shape)
            peak = round(float(abs(delta[i, j])), 7)
            report.update(最大边差mm=peak, 峰值高度mm=levels[i][0], 峰值侧="左右"[j],
                          峰值落点mm=hits[i]["落点mm"][j])
        if tolerance is not None:
            report["超限"] = True if peak is not None and peak > tolerance else (None if missing else False)
        if verbose:
            widths = np.ptp(actual, axis=1)
            base = None if missing else float(widths.max())
            target_width = np.ptp(wanted, axis=1)
            widest = float(target_width.max())
            report["逐站"] = [
                dict(
                    高度mm=height, 目标边界mm=[a, b], 实测边界mm=hits[i]["横坐标px"],
                    边差mm=delta[i].round(7).tolist() if hits[i]["横坐标px"] else None,
                    目标宽mm=round(float(target_width[i]), 7),
                    实测宽mm=round(float(widths[i]), 7) if hits[i]["横坐标px"] else None,
                    目标宽比=round(float(target_width[i] / widest), 7),
                    实测宽比=round(float(widths[i] / base), 7) if base else None,
                )
                for i, (height, a, b) in enumerate(levels)
            ]
        result.append(report)
    return result
