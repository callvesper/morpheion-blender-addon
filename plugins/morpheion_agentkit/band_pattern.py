# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Ink masks in rest-surface millimetres. No bitmap or global image lookups."""

from .band_metric import UV


def ornament(g):
    cfg = g.cfg["纹路"]
    raw = g.new("UVMap", uv_map=UV, label="沿线距离与进深").outputs[0]
    x, y, _ = g.split(raw)
    on = g.smooth(x, -0.6, -0.1)
    axis = cfg["方向"] == "片轴"
    s = g.add(g.fn("DIVIDE", x, g.value("花距 mm", cfg["间距mm"])), g.value("纹路相位", cfg["相位"]))
    r = g.fn("DIVIDE", g.ab(y), g.value("内宽 mm", cfg["宽度mm"]))
    bend = g.value("纹路摆幅", cfg["摆幅"])
    weight = g.value("纹路强度", cfg["强度"])
    curve = g.mul(bend, g.scale(g.wave(g.add(s, 0.25)), 0.46, 0.5))
    edge = g.smooth(r, 0.045, 0.005)
    shape = cfg["结构"]
    if shape == "弧花":
        # Two scallops, a row of nested kites and a tiny bead at the crest.
        arc = g.add(0.10, curve)
        span = g.sub(r, arc)
        wires = g.add(g.mul(0.33, g.band(span, 0.0, 0.035)), g.mul(0.27, g.band(span, 0.085, 0.018)))
        h = g.ab(g.wave(g.mul(s, 0.5)))
        petals = g.add(g.mul(0.87, h), g.mul(0.9, g.ab(g.sub(span, 0.28))))
        diamond = g.band(petals, 0.32, 0.029)
        heart = g.smooth(petals, 0.15, 0.0)
        points = g.smooth(g.mul(g.ab(g.wave(s)), g.ab(g.sub(span, 0.05))), 0.018, 0.001)
        spark = g.mul(points, g.band(span, 0.05, 0.36), g.smooth(h, 0.52, 0.01))
        petals2 = g.mul(
            g.smooth(g.ab(g.sub(g.ab(g.wave(s)), g.mul(0.63, span))), 0.075, 0.0), g.band(span, 0.41, 0.37)
        )
        lace = g.mul(
            0.22,
            g.smooth(g.ab(g.wave(g.add(h, g.scale(span, 1.3, 0.44)))), 0.158, 0.0),
            g.band(span, 0.23, 0.30),
        )
        ink = g.add(
            wires,
            g.mul(0.53, diamond),
            g.mul(0.8, heart),
            g.mul(1.12, spark),
            g.mul(0.53, edge),
            g.mul(0.27, petals2),
            lace,
        )
    elif shape == "双线":
        r0 = g.sub(r, g.mul(curve, 0.19))
        pearl = g.smooth(g.add(g.ab(g.wave(g.mul(s, 0.5))), g.mul(2.0, g.ab(g.sub(r0, 0.20)))), 0.24, 0.05)
        ink = g.add(g.mul(0.56, edge), g.mul(0.39, g.band(r0, 0.11, 0.025)), g.mul(0.73, pearl))
    else:
        # Alternating bright knots on a pair of curling wires. The pattern
        # remains continuous across consecutive rows even at a moving tip.
        t = g.add(s, g.mul(bend, 0.16, g.wave(r)))
        a = g.ab(g.wave(g.add(t, g.mul(0.48, r))))
        b = g.ab(g.wave(g.sub(t, g.mul(0.48, r))))
        low, high = g.fn("MINIMUM", a, b), g.fn("MAXIMUM", a, b)
        line = g.smooth(low, 0.131, 0.014)
        flare = g.smooth(g.mul(low, high), 0.058, 0.001)
        point = g.pow(g.smooth(high, 0.74, 0.0), 2.3)
        scale = g.scale(g.wave(g.scale(s, 0.279, g.mul(0.138, r))), 0.31, 0.69)
        ink = g.mul(scale, g.add(g.mul(0.35, line), g.mul(0.39, flare), g.mul(1.78, point)))
    if not axis:
        ink = g.mul(ink, g.smooth(r, 1.0, 0.71))
    return g.mul(on, weight, ink)
