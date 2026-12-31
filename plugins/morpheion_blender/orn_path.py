# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Trace one open edge chain or centreline into a closed ornament assembly."""

import numpy as np

from .core import check
from .locks import count, label
from .routes import number, vec
from .sweep import curve, normalized, transport


def trace(points, edges, *, reverse=False):
    p = np.asarray(points, float)
    lines = np.asarray(edges)
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and np.isfinite(p).all()
        and lines.ndim == 2
        and lines.shape[1] == 2
        and 1 <= len(lines) <= 1023
        and np.issubdtype(lines.dtype, np.integer)
        and lines.min() >= 0
        and lines.max() < len(p),
        "请选择一条有 1–1023 段的开放边链",
    )
    graph = {}
    for a, b in lines:
        check(a != b and b not in graph.get(a, ()), "引导边重合")
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    ends = sorted(k for k, v in graph.items() if len(v) == 1)
    check(len(ends) == 2 and all(len(v) <= 2 for v in graph.values()), "请选单条无闭环、无分叉的连续边链")
    keys = [ends[int(reverse)]]
    while True:
        nxt = [k for k in graph[keys[-1]] if len(keys) == 1 or k != keys[-2]]
        if not nxt:
            break
        keys.append(nxt[0])
    check(len(keys) == len(graph), "还有分离的边链")
    return p[keys].tolist()


def profile(points, half, depth, twist, skew):
    """Keep authored stations, add missing interior samples so a single segment also tapers."""
    distance, p, tangent = curve(points, 6)
    t = distance / distance[-1]
    if len(t) < 5:
        points = p
        t = np.interp(np.arange(len(p)), np.arange(len(t)) * 6, t)
    width = half * np.interp(t, [0.0, 0.26, 0.59, 0.8, 1.0], [0.14, 0.79, 1.0, 0.68, 0.015])
    thick = depth * np.interp(t, [0.0, 0.21, 0.70, 1.0], [0.49, 1.0, 0.81, 0.04])
    return np.column_stack([points, width * (1.0 - skew), width * (1.0 + skew), thick, t * twist]).tolist()


def beads(
    points,
    radius,
    spacing,
    *,
    prefix="珠",
    layer="线",
    material="珠",
    steps=6,
    ends=True,
    sides=8,
    latitudes=6,
):
    """Station centres lie on the actual sampled polyline of the carrier, in arc order."""
    check(2 <= len(points) <= 1024 and type(ends) is bool, "穿珠需要路径和端点选择")
    radius = number(radius, 0.001, 1.0e4, "珠半径mm")
    spacing = number(spacing, 2.01 * radius, 1e5, "珠间距mm")
    steps = count(steps, 1, 32, "分段")
    _, axis, _ = curve(np.asarray(points, float), steps)
    spans = np.diff(axis, axis=0)
    s = np.r_[0.0, np.linalg.norm(spans, axis=1).cumsum()]
    count0 = int(np.floor((s[-1] + 1e-8) / spacing))
    check(1 <= count0 <= 1023, "请调整珠间距，保证至少一段，最多 1023 段")
    station = np.linspace(0.0, s[-1], count0 + 1) if ends else (np.arange(count0) + 0.5) * s[-1] / count0
    j = np.clip(np.searchsorted(s, station, side="right") - 1, 0, len(spans) - 1)
    t = (station - s[j]) / (s[j + 1] - s[j])
    seats = axis[j] + spans[j] * t[:, None]
    if len(seats) > 1:
        # Any pair of centres closer than a diameter risks interpenetrating, including return bends.
        for i in range(1, len(seats)):
            check(
                np.min(np.linalg.norm(seats[:i] - seats[i], axis=1)) > 2.003 * radius,
                f"第 {i + 1} 颗珠与前珠过近，请加大间距或放缓转弯",
            )
    yaw = normalized(spans[j], "珠座切向异常")
    u, v = transport(yaw, None)
    return [
        dict(
            名=label(prefix + str(i + 1)),
            形="珠",
            层=layer,
            材质=material,
            中心=x.tolist(),
            横轴=(a * radius).tolist(),
            纵轴=(b * radius).tolist(),
            半厚=radius,
            环分=sides,
            纬分=latitudes,
        )
        for i, (x, a, b) in enumerate(zip(seats, u, v, strict=True))
    ]


def along(raw):
    keys = {"线形", "组名", "引导", "半宽mm"}
    check(
        type(raw) is dict and keys <= raw.keys() and raw["线形"] in ("翼片", "圆线", "珠链"),
        "沿线需要组名、线形、引导和半宽mm",
    )
    name = label(raw["组名"])
    mode = raw["线形"]
    allowed = {
        "翼片": {"半厚mm", "扭角度", "偏宽", "正向", "翘边", "中脊"},
        "圆线": set(),
        "珠链": {"珠半径mm", "珠间距mm", "端点含珠"},
    }[mode]
    check(raw.keys() <= keys | allowed | {"分段", "层", "保护点"}, "沿线参数与线形不符")
    line = raw["引导"]
    check(type(line) is list and 2 <= len(line) <= 1024, "引导点数应为 2–1024")
    points = np.array([vec(v, 3, 1e5, "引导点") for v in line])
    layer = label(raw.get("层", "线"))
    width = number(raw["半宽mm"], 0.2 if mode == "翼片" else 0.001, 10000.0, "半宽mm")
    step = count(raw.get("分段", 6), 1, 32, "分段")
    hold = count(raw.get("保护点", 1), 0, len(line), "保护点")
    if mode == "翼片":
        depth = number(raw.get("半厚mm", 0.22 * width), 0.025, 10000.0, "半厚mm")
        twist = number(raw.get("扭角度", 0.0), -360.0, 360.0, "扭角度")
        skew = number(raw.get("偏宽", 0.0), -0.65, 0.65, "偏宽")
        rows = profile(points, width, depth, twist, skew)
        held = hold if len(rows) == len(points) or not hold else 1 + 6 * (hold - 1)
        front = raw.get("正向", [0.0, -1.0, 0.0])
        items = [
            dict(
                名="羽片",
                形=mode,
                层=layer,
                材质="羽",
                路径=rows,
                保护点=held,
                分段=step,
                正向=front,
                翘边=raw.get("翘边", 0.08),
                中脊=raw.get("中脊", 0.55),
            )
        ]
    else:
        items = [
            dict(
                名="芯线",
                形="圆线",
                层=layer,
                材质="金",
                路径=[[*pt, width] for pt in line],
                保护点=hold,
                分段=step,
            )
        ]
        if mode == "珠链":
            radius = number(raw.get("珠半径mm", width * 3.5), 1.01 * width, 1e4, "珠半径mm")
            items += beads(
                points,
                radius,
                raw.get("珠间距mm", radius * 3.0),
                layer=layer,
                steps=step,
                ends=raw.get("端点含珠", True),
            )
    return dict(组名=name, 零件=items)
