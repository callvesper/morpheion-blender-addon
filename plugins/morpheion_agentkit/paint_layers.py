# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rest-space pigments and optical glints defined analytically on animated surfaces."""

import math

import numpy as np

from .band_pattern import ornament
from .core import check


def layers(g, col):
    if not g.cfg["色层"]:
        return col
    x, y, z = g.split(g.local)
    sym = g.ab(x)
    shade = g.scale(g.power, 0.43, 0.57)
    for s in g.cfg["色层"]:
        cx, cy, cz = s["中心mm"]
        rx, ry, rz = s["半径mm"]
        u = g.scale(sym if s["镜像"] else x, 1 / rx, -cx / rx)
        v = g.scale(y, 1 / ry, -cy / ry)
        h = g.sub(z, cz)
        if s["弧高mm"]:
            h = g.scale(g.sq(u), -s["弧高mm"], h)
        if s["斜高mm"]:
            h = g.scale(u, -s["斜高mm"], h)
        if s["尖峰mm"]:
            h = g.scale(g.band(g.ab(u), 0.27, 0.24), -s["尖峰mm"], h)
        w = g.mul(h, 1 / rz)
        b = g.sq(u) if s["横向指数"] == 2 else g.pow(g.ab(u), s["横向指数"])
        dose = g.smooth(g.add(b, g.sq(v), g.sq(w)), 1.0, 1.0 - s["羽化"])
        col = g.mix(
            col,
            g.tint(g.tone("色 · " + s["名称"], s["色号"]), g.mul(shade, s["明度"])),
            g.mul(dose, g.value("量 · " + s["名称"], s["浓度"])),
        )
    return col


def skin(g):
    tone = g.mix(g.dark, g.base, g.power)
    col = layers(g, tone)
    shine = g.mul(g.pow(g.half, 32), g.gloss, g.scale(g.shade, 0.75, 0.25))
    rim = g.mul(g.edge, g.rim)
    soft = g.mul(g.shade, g.pow(g.graze, 1.25), g.art, 0.24)
    return g.light(col, g.bright, g.add(shine, rim, soft))


def metal(g):
    pearl = g.kind == "珠玉"
    s = g.vec("DOT_PRODUCT", g.n, (0.27, -0.45, 0.851))
    f = g.scale(g.wave(g.add(g.mul(s, 1.35 if pearl else 1.79), g.mul(g.face, 0.37))), 0.5, 0.5)
    grade = g.scale(f, 0.42, g.mul(g.power, 0.58))
    col = g.mix(g.dark, g.base, grade)
    col = g.mix(col, g.decor, g.mul(g.art, g.pow(f, 4), 0.56))
    if pearl:
        col = g.light(col, g.decor, g.mul(g.smooth(s, 0.01, -0.89), 0.75, g.art))
    narrow = g.pow(g.half, 112 if pearl else 62)
    bar = g.pow(g.band(s, 0.508, 0.16), 4)
    shine = g.mul(g.gloss, g.add(narrow, g.mul(0.65, bar), g.mul(g.pow(f, 9), 0.35)))
    result = g.light(col, g.bright, g.add(shine, g.mul(g.pow(g.graze, 1.5), g.edge)))
    return layers(g, result)


def glow(g, col, tint, power):
    return g.vec("ADD", col, g.tint(tint, power))


def eye(g):
    b = g.cfg["眼球"]
    distance = b["虹膜半径mm"]
    yaw, pitch = np.deg2rad(b["角度"])
    ahead = np.array([math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    right = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.cross(ahead, right)
    offset = g.vec("SUBTRACT", g.local, b["中心mm"])
    x, y, z = [g.vec("DOT_PRODUCT", offset, t / distance) for t in (right, up, ahead)]
    radius = g.fn("SQRT", g.add(g.sq(x), g.sq(y)))
    phi = g.fn("ARCTAN2", y, x)
    iris = g.mul(g.smooth(radius, 1.018, 0.97), g.smooth(z, 0.0, 0.08))
    dark = g.tone("瞳孔", b["瞳色"])
    white = g.tone("巩膜", b["眼白"])
    pupil = b["瞳孔比例"]
    if "虹彩" in g.cfg:
        from .grade_accent import iris as draw_iris

        col = draw_iris(g, x, y, radius, phi, dark, pupil)
    else:
        col = g.mix(g.dark, g.base, g.smooth(y, 0.325, -0.47))
        col = g.mix(col, g.decor, g.mul(g.smooth(y, 0.05, -0.93), 0.86))
        # Radial fibres converge towards the pupil without an atan seam.
        wave = g.wave(g.scale(phi, 53 / math.tau, g.mul(0.17, g.wave(g.mul(radius, 2.5)))))
        strands = g.scale(g.wave(g.mul(phi, 139 / math.tau)), 0.23, g.scale(wave, 0.26, 0.5))
        mask = g.mul(g.smooth(radius, pupil - 0.04, pupil + 0.13), g.smooth(radius, 1.0, 0.68))
        col = g.mix(col, g.dark, g.mul(strands, mask, g.art, 0.40))
        col = g.mix(col, g.dark, g.mul(0.81, g.smooth(radius, 0.79, 1.0)))
        flare = g.mul(g.band(radius, 0.69, 0.35), g.band(x, 0, 0.79), g.smooth(y, 0, -0.66), g.art)
        col = glow(g, col, g.decor, g.mul(flare, g.scale(strands, 1.35, 0.78)))
        facets = g.ab(g.wave(g.scale(phi, 12 / math.tau, g.mul(0.11, g.wave(g.mul(radius, 3.0))))))
        col = g.mix(col, g.dark, g.mul(0.37, g.smooth(facets, 0.17, 0.025), mask))
        col = g.mix(col, dark, g.mul(0.86, g.smooth(radius, pupil + 0.13, pupil - 0.04)))
        col = g.mix(col, g.dark, g.mul(0.64, g.smooth(y, -0.025, 0.35)))
    if "睑影" not in b:
        white = g.mix(white, g.dark, g.mul(0.62, g.smooth(y, -0.25, 0.47)))
    white = g.tint(white, g.scale(g.power, 0.26, 0.74))
    col = g.mix(white, col, iris)
    col = g.tint(col, g.scale(g.power, 0.16, 0.84))
    if "睑影" in b:
        # The lid uses the head frame. Iris and reflections stay in rest space.
        shadow = b["睑影"]
        rot = g.new("VectorRotate", offset, rotation_type="EULER_XYZ", label="眼睑坐标")
        g.put(rot.inputs["Rotation"], g.xyz(*(g.value("转视" + k, 0.0) for k in "XYZ")))
        u, _, h = g.split(rot.outputs[0])
        u = g.mul(u, 1 / distance)

        def height(co):
            return g.scale(u, g.scale(u, co[2], co[1]), co[0])

        opened = height(shadow["张开"])
        seam = g.scale(
            g.value("睑影闭合", 0.0), g.sub(height(shadow["闭合"]), opened), opened
        )
        shade = g.smooth(g.sub(seam, g.mul(h, 1 / distance)), shadow["羽化"], 0.0)
        col = g.mix(col, g.dark, g.mul(shade, g.value("睑影深度", shadow["深度"])))
    for i, (a, bv, r, amount) in enumerate(b["光点"]):
        m = g.add(g.sq(g.sub(x, a)), g.sq(g.sub(y, bv)))
        bright = g.mul(
            g.smooth(m, r * r, 0.39 * r * r), g.value(f"光点 {i + 1}", amount)
        )
        col = glow(g, col, g.bright, g.mul(iris, bright))
    return glow(
        g,
        col,
        g.bright,
        g.add(g.mul(g.pow(g.half, 100), g.gloss), g.mul(g.edge, g.rim)),
    )


def hair(g):
    u, v = g.u, g.v
    # Periodic coordinate for strand marks on tubes. Longitudinal light moves
    # under the real view and main light while the strand pattern stays fixed.
    a = g.wave(u)
    b = g.wave(g.add(u, 0.25))
    pos = g.xyz(g.mul(a, 2.7), g.mul(b, 2.7), g.mul(v, 3.1))
    streak = g.noise(pos, 3.05 * g.freq, 2)
    fine = g.noise(pos, 9.71 * g.freq, 1.32)
    base = g.mix(g.dark, g.base, g.power)
    base = g.mix(base, g.dark, g.mul(g.smooth(v, 0.31, 0.01), 0.36))
    base = g.mix(base, g.decor, g.mul(g.smooth(v, 0.58, 1.0), 0.42))
    base = g.tint(base, g.scale(g.add(g.mul(streak, 0.74), g.mul(fine, 0.26)), 0.66, 0.68))
    line = g.mul(g.smooth(streak, 0.51, 0.73), g.smooth(fine, 0.4, 0.7))
    glint = g.add(
        g.mul(g.pow(g.half, 19), 0.52),
        g.mul(g.band(v, 0.265, 0.132), 0.46),
        g.mul(g.band(v, 0.633, 0.20), 0.22),
    )
    base = g.light(base, g.decor, g.mul(g.art, line, g.scale(glint, 1.3, 0.37)))
    core = g.mul(g.clamp(glint), g.gloss, g.scale(streak, 1.4, 0.36))
    gleam = g.mul(g.pow(g.graze, 2.45), g.edge)
    return layers(g, glow(g, base, g.bright, g.add(core, gleam)))


def lattice(g, across, v, frequency):
    # Two intersecting arcs and compact four point highlights at their nodes.
    x = g.mul(across, frequency)
    a = g.ab(g.wave(g.add(x, v)))
    b = g.ab(g.wave(g.sub(x, v)))
    low, high = g.fn("MINIMUM", a, b), g.fn("MAXIMUM", a, b)
    lines = g.smooth(low, 0.102, 0.005)
    sparkle = g.smooth(g.mul(low, high), 0.028, 0.001)
    return lines, sparkle, g.pow(g.smooth(high, 0.71, 0.0), 2)


def wing(g):
    x = g.wave(g.add(g.u, 0.25))
    v = g.v
    d = g.ab(x)
    vein = g.smooth(d, 0.046, 0.001)
    edge = g.smooth(d, 0.892, 0.993)
    border = g.add(edge, g.mul(vein, 0.52), g.smooth(v, 0.941, 1.0))
    q = g.scale(g.pow(x, 2), 0.116, v)
    lines, star, dot = lattice(g, x, g.mul(q, 3.76 * g.freq), 0.695)
    strength = g.add(g.mul(g.smooth(d, 0.04, 0.95), 0.69), g.mul(g.smooth(v, 0.08, 0.42), 0.38))
    fine = g.noise(g.xyz(g.mul(x, 3.0), g.mul(v, 9.0), 0.23), 2.6 * g.freq, 2)
    streak = g.mul(g.smooth(fine, 0.59, 0.72), 0.44)
    light = g.clamp(g.add(g.mul(g.power, 0.43), g.mul(v, 0.28), g.mul(d, 0.19), g.mul(fine, 0.19)))
    col = g.mix(g.dark, g.base, light)
    col = g.mix(col, g.decor, g.mul(0.235, g.smooth(v, 0.24, 1.0)))
    lace = g.mul(g.art, strength, g.add(g.mul(0.43, lines), g.mul(0.27, star), g.mul(1.02, dot), streak))
    if "纹路" in g.cfg:
        knots = g.noise(g.xyz(g.mul(v, 4.1), g.mul(x, 1.7), 0.087), 1.45, 2.55)
        split = g.scale(g.smooth(knots, 0.37, 0.66), 0.91, 0.16)
        ridge = g.add(
            g.mul(g.smooth(d, 0.26, 0.98), 0.73),
            g.mul(g.band(d, 0.04, 0.155), 0.28),
            g.mul(g.smooth(v, 0.65, 0.98), 0.44),
        )
        emphasis = g.mul(split, g.scale(ridge, 0.61, 0.285))
        lace = g.add(
            g.mul(0.14, lace),
            g.mul(ornament(g), emphasis),
            g.mul(g.smooth(fine, 0.58, 0.79), g.art, strength, 0.54),
            g.mul(g.smooth(d, 0.69, 0.98), g.smooth(knots, 0.44, 0.76), 0.48),
        )
        col = g.light(col, g.decor, g.mul(0.16, g.smooth(v, 0.24, 0.84), knots))
    sheen = g.add(g.mul(g.gloss, g.pow(g.half, 24)), g.mul(g.edge, g.rim), g.mul(g.gloss, border))
    out = glow(g, col, g.bright, g.add(lace, sheen))
    alpha = g.add(g.mul(g.opacity, g.scale(light, 0.17, 0.80)), g.mul(0.28, border), lace)
    return layers(g, out), alpha


def silk(g):
    u, v = g.u, g.v
    du = g.fn("MINIMUM", u, g.inv(u))
    dv = g.fn("MINIMUM", v, g.inv(v))
    d = g.fn("MINIMUM", du, dv)
    # Edge ornaments follow the cut, fold marks follow the length.
    cloth = g.xyz(g.mul(40.0 * g.freq, u), g.mul(v, 6.0), 0.31)
    grain = g.noise(cloth, 1.0, 1.75)
    fold = g.scale(g.wave(g.scale(u, 12.0, g.mul(v, 0.30))), 0.5, 0.5)
    face = g.clamp(g.add(g.mul(g.power, 0.78), g.mul(grain, 0.15), g.mul(fold, 0.07)))
    col = g.mix(g.dark, g.base, face)
    col = g.mix(col, g.decor, g.mul(0.31, g.smooth(v, 0.32, 0.0)))
    col = g.tint(col, g.scale(grain, 0.27, 0.866))
    rim = g.smooth(d, 0.018, 0.001)
    border = g.band(d, 0.034, 0.006)
    a = g.mul(u, 4.0 * g.freq)
    veins, star, dot = lattice(g, a, g.scale(v, 7.0 * g.freq, g.mul(0.13, g.wave(a))), 1.0)
    pattern = g.add(g.mul(0.13, veins), g.mul(0.17, star), g.mul(1.12, dot))
    trim = g.mul(
        g.art, g.add(g.mul(0.32, rim), g.mul(0.15, border), g.mul(g.smooth(d, 0.092, 0.018), pattern))
    )
    if "纹路" in g.cfg:
        trim = g.add(g.mul(trim, 0.14), ornament(g))
    shine = g.mul(g.gloss, g.add(g.pow(g.half, 48), g.mul(0.32, fold, g.power)))
    col = glow(g, col, g.bright, g.add(trim, shine, g.mul(g.edge, g.rim)))
    return layers(g, col), g.add(g.opacity, g.mul(trim, 0.63), g.mul(g.graze, 0.14))


def petal(g):
    x = g.ab(g.wave(g.add(g.u, 0.25)))
    v = g.v
    halo = g.smooth(x, 0.78, 1.0)
    veins = g.smooth(g.ab(g.wave(g.add(g.mul(x, 2.0), g.mul(v, 0.16)))), 0.17, 0)
    light = g.add(g.mul(0.60, g.power), g.mul(0.40, g.inv(v)))
    col = g.mix(g.dark, g.base, light)
    col = g.mix(col, g.decor, g.smooth(v, 0.74, 0.07))
    shine = g.mul(g.gloss, g.pow(g.half, 28))
    bright = g.add(
        shine,
        g.mul(g.rim, g.edge),
        g.mul(g.art, g.add(g.mul(0.58, halo), g.mul(0.16, veins), g.mul(0.28, g.smooth(v, 0.84, 1.0)))),
    )
    if "纹路" in g.cfg:
        bright = g.add(bright, ornament(g))
    return layers(g, glow(g, col, g.bright, bright))


def finish(graph, recipe, bounds):
    g = graph
    g.begin(recipe, bounds)
    style = recipe["样式"]
    alpha = None
    if style == "晶片":
        col, alpha = wing(g)
    elif style in ("织物", "轻纱"):
        col, alpha = silk(g)
    elif style in ("金属", "珠玉"):
        col = metal(g)
    elif style == "虹膜":
        col = eye(g)
    elif style == "发丝":
        col = hair(g)
    elif style == "花瓣":
        col = petal(g)
    else:
        check(style in ("柔光", "细线"), "未知表面样式")
        col = skin(g)
    if "细纹" in recipe:
        from .paint_detail import detail

        col, alpha = detail(g, col, alpha)
    if "丝光" in recipe or "光阶" in recipe:
        from .grade_light import fibers, zones

        if "丝光" in recipe:
            col = fibers(g, col)
        if "光阶" in recipe:
            col = zones(g, col)
    if "根梢" in recipe:
        from .grade_accent import edges

        col, alpha = edges(g, col, alpha)
    if "透光" in recipe:
        from .transmission import finish as optical

        optical(g, col, alpha if alpha is not None else g.opacity)
    else:
        g.end(col, alpha)
