# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Measure openings and relative projected depths on evaluated assemblies.

Both target and occluders are raycast from the same orthographic plane.
Rows choose the visible union of ALL supplied meshes as their silhouette.
"""

import numpy as np
from .core import check
from .routes import vec


def prepare(specs, parts):
    check(type(specs) is list and 0 < len(specs) <= 16, "视窗需要1到16个窗口")
    rows = {}
    total = 0
    for s in specs:
        check(
            type(s) is dict and set(s) - {"沿线mm"} == {"名称", "部件", "角度", "范围mm", "格数"},
            "视窗需要名称、部件、角度、范围mm、格数",
        )
        key = s["名称"]
        check(
            type(key) is str and key.isprintable() and 0 < len(key) <= 64 and key not in rows,
            "窗口重名或无效",
        )
        target = s["部件"]
        check(type(target) is str and target in parts, "视窗目标部件缺失")
        yaw, pitch = np.deg2rad(vec(s["角度"], 2, 360, "偏航和俯仰"))
        c, t = np.cos(yaw), np.sin(yaw)
        up = np.array([np.sin(pitch) * t, np.sin(pitch) * c, np.cos(pitch)])
        right = np.array([c, -t, 0.0])
        direction = -np.cross(right, up)
        dims = s["格数"]
        check(
            type(dims) is list and len(dims) == 2 and all(type(v) is int and 4 <= v <= 1024 for v in dims),
            "格数指定4到1024的列数和行数",
        )
        w, h = dims
        total += w * h * len(parts)
        check(total <= 2400000, "视窗请求超过240万次射线，请拆分或降低采样")
        left, bottom, r, b = vec(s["范围mm"], 4, 1e5, "左下右上")
        dx, dy = (r - left) / w, (b - bottom) / h
        check(min(dx, dy) > 0.001, "视窗颠倒、过小或采样过密")
        u = left + (np.arange(w) + 0.5) * dx
        v = bottom + (np.arange(h) + 0.5) * dy
        record = (target, right, up, direction, u, v, dx, dy)
        if "沿线mm" in s:
            points = s["沿线mm"]
            check(type(points) is list and 2 <= len(points) <= 1024, "沿线需要 2–1024 个投影点")
            xx, yy = np.asarray([vec(point, 2, 1.0e5, "沿线坐标") for point in points]).T
            check(
                (np.diff(xx) > 0).all() and xx[0] <= left < r <= xx[-1],
                "沿线须自左向右覆盖整个窗口，不能重复或外推",
            )
            record += (np.interp(u, xx, yy),)
        rows[key] = record
    return rows


def longest(mask):
    pad = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(pad, axis=1)
    return int((np.where(d < 0)[1] - np.where(d > 0)[1]).max(initial=0))


def measure(spec, boxes, trees):
    target, right, up, direction, u, v, dx, dy = spec[:8]
    strip = len(spec) == 9
    start = min(np.where(direction >= 0, lo, hi) @ direction for lo, hi in boxes.values()) - 2
    base = start * direction
    y, x = np.meshgrid(v, u, indexing="ij")
    if strip:
        y += spec[8][None, :]
    ray = tuple(direction)
    origin = (x[..., None] * right + y[..., None] * up + base).reshape(-1, 3).tolist()
    hits = {}
    for name, (lo, hi) in boxes.items():
        # Exclude projected boxes only when the ray cannot touch them.
        low = np.array([np.where(a >= 0, lo, hi) @ a for a in (right, up)]) - 0.001
        high = np.array([np.where(a >= 0, hi, lo) @ a for a in (right, up)]) + 0.001
        take = (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
        d = np.full(x.shape, np.inf)
        cast = trees[name].ray_cast
        for i in np.flatnonzero(take):
            depth = cast(origin[i], ray)[3]
            if depth is not None:
                d.flat[i] = depth
        hits[name] = d
    depth = hits.pop(target)
    peer = np.minimum.reduce(list(hits.values())) if hits else np.full_like(depth, np.inf)
    possible = np.isfinite(depth)
    screen = possible | np.isfinite(peer)
    visible = possible & (depth + 0.0002 < peer)
    blocked = possible & (depth > peer + 0.0002)
    overlap = possible & ~visible & ~blocked
    count = lambda a: int(np.count_nonzero(a))
    summary = dict(
        像距mm=np.round([dx, dy], 6).tolist(),
        射线=int(x.size),
        空背景=count(~screen),
        目标命中=count(possible),
        可见=count(visible),
        遮挡=count(blocked),
        共深待判=count(overlap),
        可见面积mm2=round(count(visible) * dx * dy, 5),
        最大连续宽高mm=np.round([longest(visible) * dx, longest(visible.T) * dy], 5).tolist(),
        边界截到目标=bool(visible[:, [0, -1]].any() or visible[[0, -1]].any()),
    )
    if strip:
        # A constant offset along the guide is not a straight image row.
        # Retain the vertical runs and label the projected span explicitly.
        summary.update(
            窗型="沿线",
            口径="横向为沿线等高偏移处的投影宽度，纵向为同一列的连续高度",
            覆盖列=int(possible.any(0).sum()),
            可见列=int(visible.any(0).sum()),
            取样列=int(len(u)),
        )
    ok = visible.any(1) & ~screen[:, 0] & (not strip)
    offsets = (np.argmax(visible, axis=1) - np.argmax(screen, axis=1))[ok] * dx
    summary.update(
        左缘可比行=count(ok),
        左缘截断行=count(visible.any(1) & screen[:, 0]),
        左轮廓至目标mm=np.round(np.percentile(offsets, [0, 50, 100]), 4).tolist() if len(offsets) else None,
    )
    if visible.any():
        summary.update(
            可见中心mm=np.round([x[visible].mean(), y[visible].mean()], 4).tolist(),
            可见像心范围mm=np.round(
                [x[visible].min(), y[visible].min(), x[visible].max(), y[visible].max()], 4
            ).tolist(),
        )
    summary["状态"] = (
        "目标缺测"
        if not possible.any()
        else "存在共深"
        if overlap.any()
        else "可见"
        if visible.any()
        else "遮挡"
    )
    return summary


def inspect(windows, boxes, trees):
    return {key: measure(row, boxes, trees) for key, row in windows.items()}


def series(specs, parts, titles):
    """Compile explicitly named pose windows. Keep the per-pose ray cap."""
    check(type(specs) is list and 1 <= len(specs) <= 64, "动作视窗需要 1–64 个标尺")
    result = {}
    for row in specs:
        check(type(row) is dict, "动作视窗标尺应为对象")
        row = dict(row)
        names = row.pop("姿势", titles)
        check(
            type(names) is list
            and names
            and all(type(k) is str and k in titles for k in names)
            and len(names) == len(set(names)),
            "视窗姿势需要已有档名且不能重复",
        )
        for title in names:
            result.setdefault(title, []).append(row)
    return {title: prepare(group, parts) for title, group in result.items()}
