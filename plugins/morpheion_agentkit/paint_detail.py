# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rest-coordinate highlights. Every scalar is editable in the native shader graph."""

from .core import check
from .routes import number

ALLOWED = ("发丝", "晶片", "轻纱", "织物", "花瓣")
PARAMETERS = {
    "浓度": (1.0, 0.0, 3.0),
    "密度": (1.0, 0.15, 4.0),
    "扰动": (0.41, 0.0, 1.0),
    "辉点": (0.84, 0.0, 3.0),
    "相位": (0.0, -100.0, 100.0),
}


def options(style, raw):
    check(
        style in ALLOWED and type(raw) is dict and raw.keys() <= PARAMETERS.keys(),
        "细纹需要带 UV 的发丝、晶片、花瓣或织物，参数为浓度、密度、扰动、辉点与相位",
    )
    return {k: number(raw.get(k, default), a, b, "细纹" + k) for k, (default, a, b) in PARAMETERS.items()}


def tint(g, col, power, alpha):
    # Add an emissive component without clipping the high part before bloom.
    lit = g.vec("ADD", col, g.tint(g.bright, power))
    if alpha is not None:
        alpha = g.add(alpha, g.mul(power, 0.32))
    return lit, alpha


def stripe(g, col, alpha, amount, density, warp, fire, phase):
    # Evaluate a periodic pair of coordinates on a circle instead of repeating
    # a flattened texture at the longitudinal seam. The distance down the
    # strand only changes the envelope, so glints follow deformation.
    u, v = g.u, g.v
    circle = g.wave(u), g.wave(g.add(u, 0.25))

    def marker(x, y, r, z):
        return g.xyz(g.mul(x, r), g.mul(y, r), g.scale(v, z, phase))

    flow = g.noise(marker(*circle, 3.14, 2.14), 1.0, 2.1)
    twist = g.add(u, g.mul(0.052, warp, g.sub(flow, 0.5)), g.mul(phase, 0.113))
    a, b = g.wave(twist), g.wave(g.add(twist, 0.25))
    fine = g.noise(marker(a, b, 11.1, 2.05), density, 1.82)
    broad = g.noise(marker(a, b, 3.1, 1.45), density, 1.36)
    vlight = g.add(v, g.mul(0.38, warp, g.sub(broad, 0.5)), g.mul(0.27, warp, g.sub(flow, 0.5)))
    striae = g.add(g.mul(g.smooth(fine, 0.553, 0.742), 0.67), g.mul(g.smooth(broad, 0.57, 0.76), 0.45))
    shine = g.add(
        g.mul(g.band(vlight, 0.29, 0.119), 0.78),
        g.mul(g.band(vlight, 0.644, 0.121), 0.52),
        g.mul(g.pow(g.half, 13), 0.72),
        g.mul(g.smooth(v, 0.89, 0.97), 0.35),
    )
    mask = g.mul(g.smooth(v, 0.0, 0.09), g.smooth(v, 1.0, 0.96))
    fiber = g.pow(g.smooth(fine, 0.552, 0.742), 2.1)
    dark = g.mul(g.smooth(broad, 0.42, 0.21), g.smooth(fine, 0.51, 0.19), amount, mask)
    col = g.mix(col, g.dark, g.mul(0.29, dark))
    bright = g.add(
        g.mul(fiber, g.scale(broad, 0.33, 0.11)),
        g.mul(striae, shine, fire),
        g.mul(g.pow(g.graze, 1.76), g.scale(fine, 0.51, -0.05)),
    )
    cold = g.mul(g.smooth(fine, 0.49, 0.68), amount, mask, g.scale(shine, 0.2, 0.085))
    col = g.light(col, g.decor, cold)
    return tint(g, col, g.mul(bright, mask, amount), alpha)


def cut(g, col, alpha, amount, density, warp, fire, phase):
    # Curving facets fold across the width. Both sides of a thin leaf use
    # a periodic cross-section. Woven sheets get a different interior scale.
    leaf = g.kind in ("晶片", "花瓣")
    u = g.wave(g.add(g.u, 0.25)) if leaf else g.u
    v = g.v
    metric = not leaf and "纹路" in g.cfg
    if metric:
        from .band_metric import UV

        config = g.cfg["纹路"]
        tex = g.new("UVMap", uv_map=UV, label="静止细纹距离").outputs[0]
        arc, reach, _ = g.split(tex)
        along = g.fn("DIVIDE", arc, g.value("花距 mm", config["间距mm"]))
        inward = g.fn("DIVIDE", reach, g.value("内宽 mm", config["宽度mm"]))
        pos = g.xyz(g.mul(0.46, along), g.mul(0.60, inward), phase)
    else:
        pos = g.xyz(g.mul(u, 1.12 if leaf else 7.37), g.mul(v, 3.5 if leaf else 6.82), phase)
    grain = g.noise(pos, 2.04, 1.62)
    haze = g.noise(pos, 0.64, 2.3)
    curl = g.mul(warp, g.sub(haze, 0.5))
    if metric:
        x = g.mul(density, g.add(g.mul(along, 1.69), g.mul(1.46, curl)))
        y = g.add(phase, g.mul(density, g.add(g.mul(inward, 1.46), g.mul(curl, 1.35))))
    else:
        x = g.mul(density, g.add(g.mul(u, 1.67 if leaf else 13.0), g.mul(1.29, curl)))
        y = g.add(
            phase,
            g.mul(density, g.add(g.mul(v, 5.3 if leaf else 9.7), g.mul(g.sq(u), 0.38), g.mul(curl, 1.21))),
        )
    # Two oblique wavefronts form asymmetric diamonds. Keep separate phases
    # at each crossing, so highlights can be broken into short segments.
    a = g.wave(g.add(g.mul(0.5, x), g.mul(0.5, y)))
    b = g.wave(g.sub(g.mul(0.5, x), g.mul(0.5, y)))
    ax, ay = g.ab(a), g.ab(b)
    low = g.fn("MINIMUM", ax, ay)
    high = g.fn("MAXIMUM", ax, ay)
    fac = g.smooth(g.mul(a, b), -0.055, 0.055)
    balance = g.mul(g.sub(fac, 0.5), g.sub(ax, ay))
    illum = g.clamp(g.add(0.44, balance, g.mul(0.39, g.sub(grain, 0.5))))
    if leaf:
        edge = g.smooth(g.ab(u), 0.25, 0.987)
        tip = g.smooth(v, 0.42, 0.998)
        body = g.add(0.21, g.mul(edge, 0.41), g.mul(tip, 0.48), g.mul(g.band(u, 0.09, 0.22), 0.2))
    elif metric:
        fade = g.smooth(inward, 1.84, 0.054)
        body = g.mul(
            g.smooth(arc, -0.6, -0.1), g.add(0.063, g.mul(0.86, fade), g.mul(0.072, g.pow(g.graze, 1.45)))
        )
    else:
        across = g.fn("MINIMUM", u, g.inv(u))
        along = g.fn("MINIMUM", v, g.inv(v))
        band = g.fn("MINIMUM", across, along)
        body = g.add(0.099, g.mul(0.92, g.smooth(band, 0.251, 0.015)), g.mul(0.13, g.pow(g.graze, 1.45)))
    split = g.scale(g.smooth(g.add(haze, g.mul(0.5, g.sub(grain, 0.5))), 0.405, 0.716), 1.27, 0.075)
    focus = g.mul(body, split, amount)
    opal = g.mul(focus, g.smooth(illum, 0.49, 0.79))
    shadow = g.mul(focus, g.smooth(illum, 0.44, 0.08))
    col = g.mix(col, g.dark, g.clamp(g.mul(shadow, 0.41)))
    col = g.light(col, g.decor, g.mul(opal, 0.262))
    net = g.smooth(low, 0.093, 0.007)
    arc = g.smooth(g.mul(low, high), 0.029, 0.001)
    crest = g.pow(g.smooth(high, 0.80, 0.0), 2.4)
    seed = g.smooth(grain, 0.475, 0.726)
    blaze = g.mul(fire, g.add(g.mul(arc, 0.46), g.mul(crest, 1.94), g.mul(seed, g.pow(illum, 3), 0.54)))
    glint = g.add(g.mul(net, 0.238), blaze, g.mul(g.pow(illum, 4), 0.197))
    return tint(g, col, g.mul(focus, glint), alpha)


def detail(g, col, alpha):
    config = g.cfg["细纹"]
    knobs = [g.value("细纹" + k, config[k]) for k in PARAMETERS]
    fn = stripe if g.kind == "发丝" else cut
    return fn(g, col, alpha, *knobs)


def example():
    from .band_case import example as bands

    b = bands()["试片"]
    return dict(
        试片={
            "珠边纱": dict(b["下缘褶布"], 细纹=dict(浓度=1.22)),
            "织锦": dict(b["双线布"], 细纹=dict(浓度=0.88, 相位=0.3)),
            "光羽": dict(b["沿轴弯片"], 细纹=dict(浓度=0.95, 密度=0.82)),
            "丝缕": dict(样式="发丝", UV="试片坐标", 细纹=dict(浓度=1.13, 密度=0.8)),
            "花脉": dict(
                b["沿轴弯片"],
                样式="花瓣",
                基色="#ee9585",
                暗色="#904661",
                纹色="#fbb5a4",
                细纹=dict(浓度=0.72, 密度=0.81, 相位=0.5),
            ),
        }
    )
