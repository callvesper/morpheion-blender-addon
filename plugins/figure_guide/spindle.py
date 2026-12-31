# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bilateral ring preset. Distances are in the same units as the input."""

from .guide import number, require


def bell(t, peak):
    if not 0 < t < 1:
        return 0.0
    s = t / peak if t < peak else (1 - t) / (1 - peak)
    return s * s * s * (10 + s * (-15 + 6 * s))


def controls_for(recipe):
    require(
        type(recipe) == dict
        and set(recipe) == {"上界", "下界", "内缘", "外缘", "半厚"},
        "需要上界、下界和三个控制项",
    )
    top, bottom = recipe["上界"], recipe["下界"]
    require(number(top) and number(bottom) and top > bottom, "上下界次序错误")
    controls = [recipe[k] for k in ("内缘", "外缘", "半厚")]
    for p in controls:
        require(
            type(p) == list and len(p) == 2 and all(map(number, p)) and 0 < p[0] < 1,
            "控制项为 [峰位0至1之间,偏移量]",
        )
    return top, bottom, controls


def apply(rows, recipe):
    top, bottom, controls = controls_for(recipe)
    require(type(rows) == list and len(rows) >= 3, "至少三圈")
    out = []
    for row in rows:
        require(
            type(row) == list and len(row) == 6 and all(map(number, row)),
            "每圈需要六个数",
        )
        x, y, h, w, r, tilt = row
        require(
            w > 0 and r > 0 and (not out or h < out[-1][2]), "截面应从高到低且半径为正"
        )
        t = (top - h) / (top - bottom)
        if not 0 < t < 1:
            out.append(row.copy())
            continue
        i, o, d = (bell(t, p) * delta for p, delta in controls)
        require(
            x - w + i >= 0 and 2 * w + o - i > 0 and r + d > 0, "截面越过中线或半径无效"
        )
        out.append([x + (o + i) / 2, y, h, w + (o - i) / 2, r + d, tilt])
    require(any(bottom < q[2] < top for q in out), "作用范围没有控制圈")
    return out
