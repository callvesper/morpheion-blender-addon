# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A screen-space guide restricts original edge candidates, never clipped triangles."""

import numpy as np

from .core import check
from .locks import count
from .routes import number, vec
from .silhouette import turns


def band(guide, rows, w, h):
    check(
        type(guide) is dict and {"折线px", "半宽px"} <= set(guide) <= {"折线px", "半宽px", "侧"},
        "选边需要折线px与半宽px",
    )
    path = guide["折线px"]
    check(type(path) is list and 2 <= len(path) <= 256, "折线需要 2–256 个 [列,行] 点")
    x, y = np.array([vec(pt, 2, 8192, "折线px") for pt in path]).T
    check(x.min() >= 0 and x.max() < w and y.min() >= 0 and y.max() < h, "选边折线超出画幅")
    if y[0] > y[-1]:
        x, y = x[::-1], y[::-1]
    check((np.diff(y) > 0).all() and y[0] <= rows[0] and y[-1] >= rows[-1], "选边折线应沿行号单调且覆盖测行")
    side = guide.get("侧", "唯一")
    check(side in ("左", "右", "唯一"), "选边侧为左、右或唯一")
    return (
        np.interp(rows, y, x),
        number(guide["半宽px"], 0.001, w, "半宽px"),
        {"左": -1, "右": 1, "唯一": 0}[side],
    )


def steps(rows, requested):
    if requested is None:
        return []
    check(type(requested) is list and 1 <= len(requested) <= 16, "错行步距px 需要 1–16 个步距")
    check(np.allclose(np.diff(rows), 1, rtol=0, atol=1e-8), "错行复测需要连续像素行")
    values = [count(k, 1, len(rows) // 3, "错行步距px") for k in requested]
    check(len(set(values)) == len(values), "错行步距重复")
    return values


def read(rows, side, strides, orientation):
    use = np.array([r[side]["状态"] == "可见" for r in rows])
    x = np.array([r[side]["横坐标px"] if good else np.nan for r, good in zip(rows, use)])
    data = [{"行": r["行px"], "横坐标px": [v] if ok else None} for r, v, ok in zip(rows, x, use)]
    orientation = "左" if orientation == "左" else "右"
    result = turns(data, orientation)[orientation]
    result["可见行数"] = int(use.sum())
    series = []
    for step in strides:
        peaks = []
        for offset in range(step):
            # Every original row matters, including occluded points between retained stations.
            if not use.all():
                peaks.append(None)
                continue
            vals = turns(data[offset::step], orientation)[orientation]
            peaks.append(vals["转角绝对峰值度"])
        series.append(
            {
                "步距px": step,
                "各起点峰值度": peaks,
                "中位数度": float(np.median(peaks)) if use.all() else None,
            }
        )
    if series:
        result["错行复测"] = series
    return result


def comparison(old, new):
    sides = new["转角"].keys()
    out = {}
    for side in sides:
        a, b = old["转角"][side], new["转角"][side]
        pairs = list(zip(old["逐行"], new["逐行"], strict=True))
        valid = [(i[side], j[side]) for i, j in pairs if i[side]["状态"] == j[side]["状态"] == "可见"]
        delta = [abs(j["横坐标px"] - i["横坐标px"]) for i, j in valid]
        result = {
            "共同可见行": len(valid),
            "最大横移px": max(delta, default=None),
            "原转角": a,
            "全段可比": len(valid) == len(pairs),
        }
        if "错行复测" in b:
            scores = [
                (x, y)
                for i, j in zip(a["错行复测"], b["错行复测"], strict=True)
                for x, y in zip(i["各起点峰值度"], j["各起点峰值度"], strict=True)
                if x is not None and y is not None
            ]
            result.update(可比组数=len(scores), 峰值下降组数=sum(x > y for x, y in scores))
        out[side] = result
    return out
