# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Declarative orthographic line gauges for independent 3D studies, in mm."""

import numpy as np

from . import jaw_check
from .core import check
from .projection import bounds, intersections, rays
from .routes import number, vec


def section(p, tri, direction, xy, boxes, kind):
    """One outward crossing at the root, three on a free pinna.

    Coalesce coincident edge/vertex hits. A missing or extra sheet is
    a failed sample, never substitute a first-hit surface.
    """
    layers = [[] for _ in xy]
    for i, z, _, _ in intersections(p, tri, direction, xy, boxes):
        zz = np.sort(z[z > 0])
        if len(zz):
            layers[i] = zz[np.r_[True, np.diff(zz) > 1e-5]].round(7).tolist()
    count = 1 if kind == "根接" else 3
    missing = sum(len(heights) != count for heights in layers)
    if missing:
        return dict(缺测=missing, 交点mm=layers)
    h = np.asarray(layers)
    values = h[:, 0] if count == 1 else np.diff(h, axis=1)[:, int(kind == "廓厚")]
    k = int(np.argmin(values))
    return dict(
        读数mm=round(float(values[k]), 6),
        最大mm=round(float(values.max()), 6),
        峰位mm=xy[k].round(4).tolist(),
        交点mm=layers,
    )


def measure(p, tri, spec, boxes=None):
    check(
        isinstance(spec, dict) and set(spec) <= {"方向", "线", "点数", "名称", "上下限", "量", "机位"},
        "截线定义无效",
    )
    count = spec.get("点数", 65)
    check(type(count) is int and 3 <= count <= 257, "每线用 3–257 点")
    lines = spec["线"]
    check(type(lines) is list and 1 <= len(lines) <= 16, "一组给 1–16 条线")
    kind = spec["量"]
    check(
        kind in ("弦凹", "拱高", "起伏", "高点", "低点", "端差", "背隙", "廓厚", "根接"),
        "不支持的截线指标",
    )
    series = []
    for line in lines:
        xy = np.array(vec(line, 4, 1e5, "截线端点")).reshape(2, 2)
        check(np.linalg.norm(xy[1] - xy[0]) > 1e-6, "截线不能重合")
        points = np.linspace(*xy, count)
        if kind in ("背隙", "廓厚", "根接"):
            check(spec["方向"] in ("X", "-X"), "多层耳检沿 X 或 -X 测量")
            series.append(dict(线=line, **section(p, tri, spec["方向"], points, boxes, kind)))
            continue
        h = rays(p, tri, spec["方向"], points, boxes)
        mask = np.isfinite(h)
        if not mask.all():
            series.append(dict(缺测=int((~mask).sum()), 线=line))
            continue
        residual = h - np.linspace(h[0], h[-1], count)
        values = {
            "弦凹": -residual,
            "拱高": residual,
            "起伏": h - h.min(),
            "高点": h,
            "低点": -h,
            "端差": np.array([h[-1] - h[0]]),
        }[kind]
        k = int(values.argmax())
        if kind == "端差":
            k = count - 1
        series.append(
            dict(
                线=line,
                读数mm=round(float(values.max()) * (-1 if kind == "低点" else 1), 6),
                峰位mm=points[k].round(4).tolist(),
                首交mm=h.round(5).tolist(),
            )
        )
    values = [s["读数mm"] for s in series if "读数mm" in s]
    low, high = vec(spec["上下限"], 2, 1e5, "上下限")
    check(low <= high, "下限大于上限")
    passed = (
        len(values) == len(lines)
        and min(values) >= low
        and max(s.get("最大mm", s["读数mm"]) for s in series) <= high
    )
    return dict(通过=passed, 读数mm=values, 缺测线=len(lines) - len(values), 分线=series)


def diagnose(p, tri, tests, shape=None, previous=None):
    check(type(tests) is list and 1 <= len(tests) <= 48, "形检需要 1–48 组截线")
    report = {}
    boxes = None
    for spec in tests:
        check(type(spec) is dict and set(spec) >= {"名称", "方向", "量"}, "缺少截线字段")
        name = spec["名称"]
        check(type(name) is str and name.strip() and name not in report, "截线名称为空或重复")
        if spec["量"] == jaw_check.KIND:
            report[name] = jaw_check.measure(p, tri, spec, (previous or {}).get(name))
            continue
        check("线" in spec and "上下限" in spec, "缺少截线字段")
        if boxes is None:
            boxes = bounds(p, tri)
        if spec.get("耳区") is True:
            from .auricle import layout, parameters

            cy, cz, slope = layout(parameters((shape or {}).get("立耳", {})))
            spec = spec.copy()
            spec.pop("耳区")
            lines = np.array([vec(line, 4, 1e5, "耳区端点") for line in spec["线"]])
            check(1 <= len(lines) <= 16, "耳区给 1–16 条线")
            lines[:, ::2] += cy + lines[:, 1::2] * slope
            lines[:, 1::2] += cz
            spec["线"] = lines.tolist()
        if "机位" in spec:
            frame = vec(spec["机位"], 6, 1e5, "机位")
            number(frame[3], 1, 1000, "视野")
            vec(frame[-2:], 2, 360, "视角")
        report[name] = measure(p, tri, spec, boxes)
    return report


def failures(rows):
    result = {}
    for name, row in rows.items():
        if row["通过"]:
            continue
        if "读数mm" in row:
            result[name] = row["读数mm"]
        else:
            values = dict(zip(row["列"], row["峰值"])) if row["峰值"] else {}
            result[name] = dict(峰位mm=row["峰位mm"], 缺测点向=row["缺测点向"], **values)
    return result
