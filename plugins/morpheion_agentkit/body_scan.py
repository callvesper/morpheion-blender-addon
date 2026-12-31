# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicitly selected triangle meshes. X lateral, -Y anterior, Z up."""

from functools import lru_cache
import numpy as np
from .core import check
from .profile_field import segments, has_crossings


def component(lines, axis, *, center_y=None):
    lines = np.asarray(lines, dtype=float)
    graph = {}
    origins = {}
    for i, (a, b) in enumerate(np.round(lines, 6)):
        a, b = tuple(a), tuple(b)
        origins.setdefault(a, []).append(i)
        if a == b:
            continue
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    seen = set()
    parts = []
    for start in graph:
        if start in seen:
            continue
        todo, part = [start], []
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                part.append(node)
                todo.extend(graph[node])
        parts.append(part)
    central = [p for p in parts if min(p)[0] < axis < max(p)[0]]
    if center_y is not None:
        # A limb cut needs a closed loop around the bone in both axes.
        central = [p for p in central if min(k[1] for k in p) < center_y < max(k[1] for k in p)]
    out = dict(分量=len(parts), 跨轴=len(central))
    if len(central) != 1:
        return dict(out, 状态="多层" if central else "缺测")
    part = central[0]
    (x, y), (u, v) = np.min(part, axis=0), np.max(part, axis=0)
    if min(u - x, v - y) <= 0:
        return dict(out, 状态="退化")
    out.update(左=u, 右=x, 前=y, 后=v, 宽=u - x, 厚=v - y, 中轴=(v + y) / 2)
    if any(len(graph[k]) != 2 for k in part):
        return dict(out, 状态="开链或分叉")
    ring = [part[0], min(graph[part[0]])]
    while len(ring) < len(part):
        ring.append(next(k for k in graph[ring[-1]] if k != ring[-2]))
    p = np.array(ring)
    q = np.roll(p, -1, axis=0)
    # Rounded keys weld the graph. At an oblique join, rounding the lines
    # themselves can both introduce and erase a strict crossing.
    ids = [i for k in part for i in origins.get(k, ())]
    if has_crossings(lines[ids]):
        return dict(out, 状态="自交")
    if center_y is not None:
        hit = (p[:, 1] > center_y) != (q[:, 1] > center_y)
        a, b = p[hit], q[hit]
        u = (center_y - a[:, 1]) / (b[:, 1] - a[:, 1])
        if np.count_nonzero(a[:, 0] + u * (b[:, 0] - a[:, 0]) > axis) % 2 != 1:
            return dict(out, 状态="骨轴出环")
    area = abs(p[:, 0] @ q[:, 1] - p[:, 1] @ q[:, 0]) / 2
    return dict(out, 状态="闭环", 面积=area, 围=np.linalg.norm(p - q, axis=1).sum())


def mesh_reader(vertices, faces, axis=0):
    v, f = np.asarray(vertices, float), np.asarray(faces)
    check(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), "顶点须为有限三维坐标")
    check(
        f.ndim == 2
        and f.shape[1] == 3
        and f.dtype.kind in "iu"
        and f.size
        and f.min() >= 0
        and f.max() < len(v),
        "三角面索引错误",
    )
    check(np.isfinite(axis), "中线无效")
    heights = v[f, 2]
    lo, hi = heights.min(1), heights.max(1)

    @lru_cache(maxsize=4096)
    def read(z):
        cut = f[(lo <= z) & (hi > z)]
        lines = segments(v, cut, z - v[:, 2])
        return dict(component(lines[:, :, :2], axis), 高=float(z))

    return read


def chain(points):
    out = {}
    for key, names in [("臂", "肩肘腕"), ("腿", "髋膝踝")]:
        if not all(n in points for n in names):
            continue
        p = np.asarray([points[n] for n in names], float)
        check(p.shape == (3, 3) and np.isfinite(p).all(), "关节点坐标错误")
        a, b = np.linalg.norm(np.diff(p, axis=0), axis=1)
        check(min(a, b) > 0, "关节重合")
        out[key] = dict(近段=a, 远段=b, 段比=a / b, 关节位置=a / (a + b))
    if len(out) == 2:
        leg = out["腿"]["近段"] + out["腿"]["远段"]
        out["肩髋高差比腿长"] = (points["肩"][2] - points["髋"][2]) / leg
        out["臂长比腿长"] = (out["臂"]["近段"] + out["臂"]["远段"]) / leg
    check(out, "需肩肘腕或髋膝踝三点")
    return out


def side(rows):
    """Central differences along physical height. Never bridge missing stations."""
    rows = [dict(r) for r in rows]
    for prev, row, nxt in zip(rows, rows[1:], rows[2:]):
        if not all("前" in r for r in (prev, row, nxt)):
            continue
        a, b = row["高"] - prev["高"], nxt["高"] - row["高"]
        for k in ("前", "后", "中轴", "厚", "宽"):
            u, v = (row[k] - prev[k]) / a, (nxt[k] - row[k]) / b
            slope = (u * b + v * a) / (a + b)
            row[k + "斜率"] = slope
            row[k + "曲率"] = 2 * (v - u) / (a + b) / (1 + slope * slope) ** 1.5
    return rows


def arm_join(rows, hip_width):
    """First abrupt lateral expansion in the chest window. Keep the last safe height."""
    for a, b in zip(rows, rows[1:]):
        if "宽" not in a or "宽" not in b:
            continue
        step = b["宽"] - a["宽"]
        dz = b["高"] - a["高"]
        if 0 < dz < 0.05 * hip_width and step > max(0.25 * hip_width, 0.25 * a["宽"]):
            return dict(
                末站=a["高"],
                起站=b["高"],
                宽差比臀宽=step / hip_width,
                分量=[a.get("分量"), b.get("分量")],
            )
    return None


def join_limit(report):
    if "接臂边界" in report:
        return report["接臂边界"]
    # Old scan reports might have only the regular stations.
    m = report["标点"]
    if "胸厚" in m and "臀厚" in m:
        c, h = m["胸厚"], m["臀厚"]
        low = c["高"] - 0.3 * (c["高"] - h["高"])
        return arm_join([r for r in report.get("逐站", []) if r["高"] >= low], h["宽"])
    return None


def extrema(read, anchors, n=61):
    c, w, h = map(float, anchors)
    check(np.isfinite([c, w, h]).all() and c > w > h, "锚高须胸 > 腰 > 臀")
    span = c - h
    zones = {
        "胸": (c - 0.12 * span, c + 0.14 * span),
        "腰": (w - 0.25 * span, w + 0.16 * span),
        "臀": (h - 0.105 * span, h + 0.15 * span),
    }
    windows = {k: [read(z) for z in np.linspace(lo, hi, n)] for k, (lo, hi) in zones.items()}
    marks, warnings = {}, {}
    for label, key, fn in [
        ("胸厚", "厚", max),
        ("胸前", "前", min),
        ("腰窄", "宽", min),
        ("腰薄", "厚", min),
        ("臀厚", "厚", max),
        ("臀宽", "宽", max),
        ("臀后", "后", max),
    ]:
        rows = windows[label[0]]
        good = [i for i, r in enumerate(rows) if key in r]
        if not good:
            warnings[label] = "无有效截面"
            continue
        i = fn(good, key=lambda j: rows[j][key])
        if i - 1 not in good or i + 1 not in good:
            warnings[label] = "触窗或邻站缺失"
            continue
        marks[label] = rows[i]
    border = arm_join(windows["胸"], marks["臀厚"]["宽"]) if "臀厚" in marks else None
    if border and "胸厚" in marks and marks["胸厚"]["高"] > border["末站"]:
        warnings["接臂"] = "胸厚站疑似合并上臂，原包络仅供排查"
    ratios, shifts = {}, {}
    if all(k in marks for k in ("胸厚", "腰薄", "腰窄", "臀厚")):
        C, D, W, H = [marks[k] for k in ("胸厚", "腰薄", "腰窄", "臀厚")]
        gap = C["高"] - H["高"]
        if all(H["高"] < r["高"] < C["高"] for r in (D, W)):
            for label, end in (("腰至胸", C), ("腰至臀", H)):
                front, back = D["前"] - end["前"], end["后"] - D["后"]
                shifts[label] = dict(
                    向前=front,
                    向后=back,
                    增厚=front + back,
                    中轴后移=(back - front) / 2,
                    向前比臀宽=front / H["宽"],
                    向后比臀宽=back / H["宽"],
                )
            ratios = {
                "腰宽/臀宽": W["宽"] / H["宽"],
                "腰厚/臀厚": D["厚"] / H["厚"],
                "胸厚/臀厚": C["厚"] / H["厚"],
                "臀厚/臀宽": H["厚"] / H["宽"],
                "胸腰高差/胸臀高差": (C["高"] - D["高"]) / gap,
                "腰厚/臀宽": D["厚"] / H["宽"],
                "胸臀高差/臀宽": gap / H["宽"],
            }
        else:
            warnings["顺序"] = "腰站超出胸臀"
    return dict(
        标点=marks,
        接臂边界=border,
        侧线分解=shifts,
        比例=ratios,
        提示=warnings,
        分区缺测={k: sum("厚" not in r for r in win) for k, win in windows.items()},
    )


def analyze(read, cfg):
    from collections import Counter

    n = cfg.get("站数", 121)
    check(type(n) is int and 3 <= n <= 4096, "站数 3 至 4096")
    anchors = cfg.get("锚高")
    out = extrema(read, anchors) if anchors is not None else {}
    if "高度" in cfg:
        z = np.asarray(cfg["高度"], float)
    elif "范围" in cfg:
        start, end = cfg["范围"]
        z = np.linspace(start, end, n)
    else:
        check(anchors is not None, "请给锚高、范围或高度列表")
        c, w, h = anchors
        z = np.linspace(h - 0.105 * (c - h), c + 0.14 * (c - h), n)
    check(
        z.ndim == 1 and 1 <= len(z) <= 4096 and np.isfinite(z).all() and (np.diff(z) > 0).all(),
        "高度需递增且有限",
    )
    rows = side([read(i) for i in z])
    out.update(
        单位=cfg.get("单位", "mm"),
        逐站=rows,
        状态统计=dict(Counter(r["状态"] for r in rows)),
    )
    return out


def normalized(report):
    check(report.get("比例"), "缺少可靠的胸腰臀标点")
    hip = report["标点"]["臀厚"]
    scale = hip["宽"]
    return [
        (
            (r["高"] - hip["高"]) / scale,
            [(r[k] - hip["中轴"]) / scale for k in ("前", "后")] if "前" in r else None,
        )
        for r in report["逐站"]
    ]


def compare(base, ref):
    a, b = normalized(base), normalized(ref)
    z = np.array([r[0] for r in b])
    check(len(z) >= 2 and (np.diff(z) > 0).all(), "参照高度不足")
    delta = []
    for h, pair in a:
        if pair is None or not z[0] <= h <= z[-1]:
            continue
        j = max(1, int(z.searchsorted(h)))
        low, high = b[j - 1][1], b[j][1]
        if h == z[j]:
            low = high
        elif h == z[j - 1]:
            high = low
        if low is None or high is None:
            continue
        t = (h - z[j - 1]) / (z[j] - z[j - 1])
        f, r = np.array(pair) - ((1 - t) * np.array(low) + t * np.array(high))
        delta.append(dict(高=h, 前差=f, 后差=r, 厚差=r - f, 中轴差=(r + f) / 2))
    check(delta, "没有共同有效站")
    return dict(
        比例差={k: v - ref["比例"][k] for k, v in base["比例"].items()},
        差值=delta,
        共同站=len(delta),
        未比站=len(a) - len(delta),
        最大侧差=max(max(abs(r["前差"]), abs(r["后差"])) for r in delta),
    )
