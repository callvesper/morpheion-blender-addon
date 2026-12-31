# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Layered iris detail in material space, and colour or attenuation along a swept UV."""

import math

from .core import check
from .pigment import code
from .routes import number


def root_settings(kind, raw):
    check(
        kind == "发丝"
        and type(raw) is dict
        and set(raw) <= {"根长", "梢长", "根色", "根染", "根透", "梢透", "边透", "散丝", "股数"},
        "根梢只适用于沿束 UV 的发丝",
    )
    bounds = {
        k: number(raw.get(k, v), 0.0, 1.0, k)
        for k, v in (("根染", 0.44), ("根透", 0.0), ("梢透", 0.0), ("边透", 0.0), ("散丝", 0.34))
    }
    base = number(raw.get("根长", 0.22), 0.001, 0.95, "根长")
    end = number(raw.get("梢长", 0.24), 0.001, 0.95, "梢长")
    check(base + end <= 1.0, "根染区与梢部互相重叠")
    count = raw.get("股数", 17)
    check(type(count) is int and 2 <= count <= 156, "股数应是 2 至 156 的整数")
    return dict(根长=base, 梢长=end, 根色=code(raw.get("根色", "#a27f9d")), 股数=count, **bounds)


def aperture_settings(kind, raw):
    check(
        kind == "虹膜"
        and type(raw) is dict
        and set(raw) <= {"瓣数", "瓣纹", "外环", "上影", "下光", "瞳深", "光弧", "弧色"},
        "虹彩需要虹膜材质和光带参数",
    )
    count = raw.get("瓣数", 11)
    check(type(count) is int and 3 <= count <= 64, "瓣数应为 3 至 64 的整数")
    values = {
        k: number(raw.get(k, v), 0.0, hi, k)
        for k, v, hi in (
            ("瓣纹", 0.74, 1.0),
            ("上影", 0.52, 1.0),
            ("外环", 0.44, 1.0),
            ("下光", 0.73, 2.0),
            ("瞳深", 0.92, 1.0),
            ("光弧", 0.4, 2.0),
        )
    }
    return dict(瓣数=count, 弧色=code(raw.get("弧色", "#ffcff9")), **values)


def edges(g, col, alpha):
    k = g.cfg["根梢"]
    # Use only complete periods in U. Keep an unbroken middle region on the strand.
    unit = g.mul(g.u, k["股数"])
    perturb = g.wave(g.add(g.mul(g.u, 5), g.mul(g.v, 0.39)))
    warp = g.mul(0.12, g.wave(g.add(g.mul(g.v, 1.5), g.mul(g.u, 3))))
    f = g.wave(g.add(unit, warp, g.mul(perturb, 0.16)))
    h = g.wave(g.add(g.mul(g.u, k["股数"] * 2 + 1), g.mul(g.v, 0.63)))
    d = g.scale(g.add(g.mul(0.57, f), g.mul(0.28, h), g.mul(0.15, perturb)), 0.5, 0.5)
    grain = g.value("散丝", k["散丝"])
    roll = g.inv(g.mul(grain, d, 0.7))
    base = g.smooth(g.v, g.mul(roll, k["根长"]), 0.0)
    tip = g.smooth(g.inv(g.v), g.mul(roll, k["梢长"]), 0.0)
    hue = g.tone("根部过渡色", k["根色"])
    weight = g.mul(g.value("根染", k["根染"]), base)
    col = g.mix(col, hue, weight)
    ribbon = g.mul(grain, g.band(d, 0.76, 0.19), g.scale(base, 0.52, 0.24))
    col = g.mix(col, g.decor, ribbon)
    if k["根透"] + k["梢透"] + k["边透"] > 0:
        shade = g.add(g.mul(base, g.value("根透", k["根透"])), g.mul(tip, g.value("梢透", k["梢透"])))
        margin = g.mul(g.pow(g.graze, 1.8), g.value("边透", k["边透"]))
        alpha = g.mul(g.opacity if alpha is None else alpha, g.inv(shade), g.inv(margin))
    return col, alpha


def iris(g, x, y, radius, phi, dark, pupil):
    s = g.cfg["虹彩"]
    # Generated coordinates come from the unposed globe. No offsets to the centre or gaze.
    arc = g.tone("虹彩弧色", s["弧色"])
    light = g.smooth(y, 0.32, -0.65)
    col = g.mix(g.dark, g.base, g.smooth(y, 0.48, -0.34))
    col = g.mix(col, g.decor, g.mul(0.78, light))
    shade = g.mul(g.smooth(y, -0.34, 0.28), g.value("上影", s["上影"]))
    col = g.mix(col, g.dark, shade)
    inner = g.smooth(radius, pupil - 0.025, pupil + 0.18)
    outer = g.smooth(radius, 1.01, 0.83)
    zone = g.mul(inner, outer)
    p = g.mul(phi, s["瓣数"] / math.tau)
    w = g.mul(0.11, g.wave(g.mul(radius, 1.7)))
    a = g.wave(g.add(p, w))
    b = g.wave(g.sub(p, w))
    arch = g.scale(a, 0.13, 0.57)
    fold = g.band(radius, arch, 0.15)
    pair = g.mul(g.band(b, 0.0, 0.2), g.smooth(radius, 0.37, 0.81))
    lace = g.add(fold, g.mul(pair, 0.64))
    detail = g.value("瓣纹", s["瓣纹"])
    col = g.mix(col, g.dark, g.mul(lace, detail, zone, 0.43))
    line = g.band(g.wave(g.add(g.mul(phi, (s["瓣数"] * 5 + 1) / math.tau), g.mul(0.24, a))), 0.0, 0.45)
    col = g.mix(col, arc, g.mul(zone, line, light, 0.39, detail))
    # Broken annular light. The falloff suppresses the core and the limbus.
    pool = g.mul(g.band(radius, 0.62, 0.42), g.smooth(y, 0.035, -0.64), g.band(x, 0.0, 0.84), zone)
    glint = g.mul(g.value("下光", s["下光"]), pool, g.scale(b, 0.31, 1.12))
    col = g.vec("ADD", col, g.tint(arc, glint))
    halo = g.mul(g.band(radius, 0.395, 0.108), g.smooth(y, 0.095, -0.41), zone, detail)
    col = g.light(col, g.decor, g.mul(halo, 0.28))
    col = g.mix(col, g.dark, g.mul(g.value("虹膜外环", s["外环"]), g.smooth(radius, 0.825, 0.993)))
    border = g.smooth(radius, pupil + 0.138, pupil - 0.065)
    col = g.mix(col, dark, g.mul(g.value("瞳深", s["瞳深"]), border))
    # Asymmetric reflected sky, in addition to the original recipe's point lights.
    shine = g.mul(
        g.band(g.add(y, g.mul(0.19, g.sq(x)), g.mul(0.125, x)), 0.087, 0.052),
        g.smooth(x, -0.85, -0.64),
        g.smooth(x, 0.65, 0.47),
    )
    broken = g.add(g.band(x, -0.4, 0.26), g.mul(0.44, g.band(x, 0.29, 0.18)))
    col = g.vec("ADD", col, g.tint(g.bright, g.mul(g.value("光弧", s["光弧"]), shine, broken)))
    return col
