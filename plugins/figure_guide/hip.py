# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Passive hip controls in mm. No scene or character lookup."""

import math
from .guide import number, require, name
from .guide import read as read
from .bridge import Bridge
from .spindle import apply, controls_for

WINDOWS = ("随动", "深屈", "退边", "展褶")


def validate(p):
    require(
        type(p) == dict
        and set(p) == set("名称 股骨长 桥面 浅线 纺锤 半幅 凸高 角度".split())
        and name(p["名称"]),
        "胯部预制字段错误",
    )
    b = Bridge(p["桥面"])
    for k in ["股骨长", "半幅", "凸高"]:
        require(number(p[k]) and p[k] > 0, "正数长度 " + k)
    require(0.01 <= p["股骨长"] <= 1e6, "股骨长超出范围")
    require(p["凸高"] < p["半幅"] < p["股骨长"], "凸高、半幅或股骨长错误")
    line = p["浅线"]
    require(
        type(line) == list
        and len(line) == 3
        and all(number(x) and x > 0 for x in line)
        and line[2] > p["半幅"],
        "浅线需 [深、半宽、横向止点]",
    )
    a = p["角度"]
    require(type(a) == dict and set(a) == set(WINDOWS), "随动区间不全")
    for pair in a.values():
        require(
            type(pair) == list
            and len(pair) == 2
            and all(map(number, pair))
            and 0 <= pair[0] < pair[1] <= 180,
            "屈髋角范围无效",
        )
    controls_for(p["纺锤"])
    return b


def ease(t):
    u = min(1, max(0, t))
    return u * u * (3 - 2 * u)


def weights(p, left, right):
    require(
        all(number(x) and -180 <= x <= 180 for x in (left, right)),
        "左右屈髋角须在 ±180° 内",
    )

    def w(key, x):
        a, b = p["角度"][key]
        return ease((x - a) / (b - a))

    peak = max(left, right)
    s = w("随动", peak)
    return [
        1 - s,
        s,
        w("深屈", left),
        w("深屈", right),
        s * (1 - w("退边", peak)),
        w("展褶", left),
        w("展褶", right),
    ]


def surface(p, length=None, rings=None):
    b = validate(p)
    length = p["股骨长"] if length is None else length
    require(number(length) and length > 0, "股骨长无效")
    scale = length / p["股骨长"]
    depth, width, end = p["浅线"]
    half = p["半幅"]
    lines = b.sample(end)
    out = {k: [[x * scale, d * scale] for x, d in line] for k, line in lines.items()}
    # A depth field on a local tangent plane. Fade the crease at both ends.
    grid = []
    for j in range(41):
        d = b.crease(end) + (b.d - b.crease(end)) * j / 40
        row = []
        for i in range(-40, 41):
            x = end * i / 40
            u = abs(x) / end
            cap = (
                p["凸高"]
                * max(0, 1 - (x / half) ** 2) ** 2
                * math.sin(math.pi * j / 40) ** 2
                if abs(x) < half
                else 0
            )
            groove = (
                depth
                * math.exp(-(min(30, abs(d - b.crease(x)) / width) ** 2))
                * ease(u * 3)
                * ease((1 - u) * 4)
            )
            row.append([scale * x, scale * d, scale * (cap - groove)])
        grid.append(row)
    out.update(名称=p["名称"], 股骨长=length, 局部曲面=grid)
    if rings is not None:
        r = p["纺锤"]
        out["截面"] = apply(
            rings,
            {
                k: ([v[0], v[1] * scale] if isinstance(v, list) else v * scale)
                for k, v in r.items()
            },
        )
    return out
