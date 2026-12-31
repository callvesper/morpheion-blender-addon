# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Continuous view contours. Identify actual edges first, never cut a face to invent one."""

from collections import Counter

import numpy as np

from .core import check, edge_key, edge_runs
from .photo_cover import _label, _mesh, _project, clip_limits, evaluated
from .photo_recipe import lens, matrix
from .pose import stamp
from .rim_detail import band, read, steps
from .routes import number
from .silhouette import bounds


def _cross(u, v):
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def contour(xyz, tri):
    """Find open borders and folds between opposite projected orientations."""
    ids = np.asarray(tri, np.int64)
    check(len(ids) <= 2400000, "网格过大，请按连续部件复查")
    x, y, z = xyz[ids].transpose(1, 0, 2)
    det = _cross(y - x, z - x)
    sign = np.where(abs(det) > 1.0e-12, np.sign(det), 0).astype(np.int8)
    a, b = ids.ravel(), ids[:, [1, 2, 0]].ravel()
    check(np.all(a != b), "轮廓网格有重复端点")
    size = len(xyz)
    order, start, counts = edge_runs(edge_key(a, b, size))
    check(counts.max() <= 2, "轮廓网格存在多邻边")
    i = order[start]
    j = order[start + counts - 1]
    shared = counts == 2
    check(np.all((a[i] == b[j]) | ~shared), "相邻面绕序不一致")
    face = sign[i // 3]
    other = sign[j // 3]
    keep = np.where(shared, face != other, face != 0)
    return np.column_stack([a[i], b[i]])[keep], ~shared[keep]


def intersections(points, xy, tri, rows, mid, box, perspective, mesh_index, guide=None):
    edges, openings = contour(xy, tri)
    a, b = xy[edges].transpose(1, 0, 2)
    result = []
    for number_y, y in enumerate(rows):
        # Half-open rows avoid counting a shared vertex twice. Parallel
        # segments alone never nominate an x value.
        hit = np.flatnonzero((a[:, 1] <= y) != (b[:, 1] <= y))
        if not len(hit):
            continue
        u, v = a[hit], b[hit]
        t = (y - u[:, 1]) / (v[:, 1] - u[:, 1])
        x = u[:, 0] + (v[:, 0] - u[:, 0]) * t
        if perspective:
            t = (t / v[:, 2]) / ((1.0 - t) / u[:, 2] + t / v[:, 2])
        i, j = edges[hit].T
        pos = points[i] + (points[j] - points[i]) * t[:, None]
        depth = u[:, 2] + (v[:, 2] - u[:, 2]) * t
        inside = (
            np.ones(len(hit), bool)
            if box is None
            else np.all((pos >= box[0] - 1.0e-8) & (pos <= box[1] + 1.0e-8), axis=1)
        )
        for side, multiplier in enumerate((-1, 1) if guide is None else (guide[2],)):
            if guide is None:
                group = np.flatnonzero(inside & ((x - mid) * multiplier > 1.0e-9))
            else:
                group = np.flatnonzero(inside & (abs(x - guide[0][number_y]) <= guide[1]))
                if not multiplier and len(group) > 1:
                    result.append((number_y, side, None))
                    continue
            if not len(group):
                continue
            k = group[np.lexsort((depth[group], -multiplier * x[group]))[0]]
            result.append(
                (
                    number_y,
                    side,
                    dict(
                        横坐标px=float(x[k]),
                        轴深mm=float(depth[k]),
                        落点mm=pos[k].tolist(),
                        边=edges[hit[k]].tolist(),
                        网格序=mesh_index,
                        开边=bool(openings[hit[k]]),
                    ),
                )
            )
    return result


def nearest(xyz, tri, targets, perspective):
    """Exact centre-line samples. Projected bounding boxes only reduce the search."""
    best = np.full(len(targets), np.inf)
    if len(targets) == 0:
        return best
    left, right = targets.min(0), targets.max(0)
    for i in range(0, len(tri), 100000):
        rows = tri[i : i + 100000]
        u, v, w = xyz[rows].transpose(1, 0, 2)
        lo = np.minimum(np.minimum(u, v), w)[:, :2] - 1.0e-8
        hi = np.maximum(np.maximum(u, v), w)[:, :2] + 1.0e-8
        match = (lo <= right).all(1) & (hi >= left).all(1)
        if not match.any():
            continue
        lo, hi, u, v, w = (q[match] for q in (lo, hi, u, v, w))
        for j, (x, y) in enumerate(targets):
            ids = np.flatnonzero((lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y))
            if not len(ids):
                continue
            a, b, c = u[ids], v[ids], w[ids]
            p = b[:, :2] - a[:, :2]
            q = c[:, :2] - a[:, :2]
            d = targets[j] - a[:, :2]
            det = _cross(p, q)
            valid = np.abs(det) > 1.0e-12
            safe = np.where(valid, det, 1.0)
            beta = _cross(d, q) / safe
            gamma = _cross(p, d) / safe
            keep = valid & (beta >= -1.0e-8) & (gamma >= -1.0e-8) & (beta + gamma <= 1.0 + 1.0e-8)
            if not keep.any():
                continue
            alpha = 1.0 - beta - gamma
            if perspective:
                inverse = alpha / a[:, 2] + beta / b[:, 2] + gamma / c[:, 2]
                depth = 1.0 / inverse[keep]
            else:
                depth = (alpha * a[:, 2] + beta * b[:, 2] + gamma * c[:, 2])[keep]
            best[j] = min(best[j], float(depth.min()))
    return best


def trace(
    groups,
    camera,
    subject,
    rows,
    *,
    window=None,
    middle=None,
    tolerance=0.001,
    clip_mm=None,
    guide=None,
    read_turns=False,
    strides=None,
):
    view = lens(camera)
    w, h = view["尺寸"]
    clips = clip_limits(view, clip_mm)
    tol = number(tolerance, 0.0, 1000.0, "并列容差mm")
    check(
        type(groups) is dict and 1 <= len(groups) <= 64 and _label(subject) in groups,
        "指定轮廓对象与同屏网格",
    )
    keys = sorted(_label(k) for k in groups)
    check(type(rows) is list and 1 <= len(rows) <= 256, "轮廓测量需要 1 至 256 行")
    ys = [number(k, 0, h, "行px") for k in rows]
    check(all(a < b for a, b in zip(ys, ys[1:])) and ys[-1] < h, "行号应在画幅内严格递增")
    mid = number(w * 0.5 if middle is None else middle, 0, w, "中线px")
    box = None if window is None else bounds({"范围mm": window})
    check(all(type(groups[k]) in (list, tuple) and groups[k] for k in keys), "分组内需要非空网格列表")
    projection = matrix(view, 1.0)
    perspective = view["镜头"] == "透视"

    def project(p):
        return _project(p, view, projection, w, h, clips)

    check(type(read_turns) is bool, "读转角应为布尔值")
    check(guide is None or middle is None, "选边时无需中线")
    search = None if guide is None else band(guide, ys, w, h)
    sweep = steps(ys, strides)
    hits = {}
    ambiguous = set()
    for j, item in enumerate(groups[subject]):
        p, tri = _mesh(item)
        for row, side, v in intersections(p, project(p), tri, ys, mid, box, perspective, j, search):
            old = hits.get((row, side))
            if search is not None and not search[2] and (v is None or old is not None or row in ambiguous):
                ambiguous.add(row)
                hits.pop((row, side), None)
                continue
            m = (1 if side == 0 else -1) if search is None else -search[2]
            if old is None or (m * v["横坐标px"], v["轴深mm"]) < (m * old["横坐标px"], old["轴深mm"]):
                hits[row, side] = v
    coords = np.array([[r["横坐标px"], ys[key[0]]] for key, r in hits.items()], float).reshape(-1, 2)
    visible = np.full((len(coords), len(keys)), np.inf)
    for i, k in enumerate(keys):
        for item in groups[k]:
            p, f = _mesh(item)
            available = nearest(project(p), f, coords, perspective)
            visible[:, i] = np.minimum(visible[:, i], available)
    for row, depths in zip(hits.values(), visible, strict=True):
        z = row["轴深mm"]
        top = float(depths.min())
        names = [k for k, z0 in zip(keys, depths, strict=True) if z0 <= top + tol]
        if not 0.0 <= row["横坐标px"] < w:
            state = "画外"
        elif depths[keys.index(subject)] > z + max(1.0e-5, tol):
            state = "深度待查"
        elif z > top + tol + 1.0e-7:
            state = "自身遮挡" if names == [subject] else "同屏遮挡"
        elif len(names) > 1:
            state = "共深待判"
        else:
            state = "可见"
        row.update(
            状态=state, 首层=names if np.isfinite(top) else [], 首层深度mm=top if np.isfinite(top) else None
        )
    out = []
    freq = Counter()
    sides = ("左", "右") if search is None else ("指定",)
    for i, y in enumerate(ys):
        row = dict(行px=y)
        for side, key in enumerate(sides):
            item = hits.get((i, side), dict(状态="多边待判" if i in ambiguous else "缺测"))
            row[key] = item
            freq[item["状态"]] += 1
        out.append(row)
    report = dict(
        机位=view["名称"],
        机位摘要=stamp(view),
        主体=subject,
        中线px=mid,
        范围mm=window,
        并列容差mm=tol,
        裁切mm=list(clips),
        状态计数=dict(freq),
        逐行=out,
        范围="从投影转向边和开边取每侧最外候选，再用全网检验是否可见。截取框不生成新边。遮挡或缺测不拿其他边填补。",
    )

    if search is not None:
        report.pop("中线px")
        report.update(选边=guide, 范围="按折线带内指定侧或唯一原边测量。遮挡、歧义或缺测不补值。")
    if read_turns or sweep:
        report["转角"] = {s: read(out, s, sweep, guide.get("侧") if guide else s) for s in sides}
    return report


def stage(c, objects, subject, rows, **opts):
    from .photo_scene import _project as verify_camera
    from .photo_scene import verify

    reel = verify(c)
    cam = c.scene.camera.data
    unit = c.scene.unit_settings.scale_length * 1000.0
    check(all(o.name != reel["幕布"] for items in objects.values() for o in items), "请排除摄影幕布")
    view = reel["配方"]["机位"][reel["当前"][0]]
    r = trace(
        evaluated(c, objects),
        view,
        subject,
        rows,
        clip_mm=(cam.clip_start * unit, cam.clip_end * unit),
        **opts,
    )
    r.update(
        时刻=[c.scene.frame_current, c.scene.frame_subframe],
        投影峰差px=verify_camera(c.scene, view),
        场景=c.scene.name,
        来源={k: [o.name for o in items] for k, items in objects.items()},
    )
    return r
