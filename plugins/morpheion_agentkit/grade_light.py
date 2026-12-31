# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Optional directional sheen follows the actual UV tangent of a deforming bundle."""

import numpy as np


def zones(g, col):
    s = g.cfg["光阶"]
    mid = s["分界"]
    fall = s["过渡"]
    shade = g.inv(g.smooth(g.shade, mid - fall, mid + fall))
    base = g.tint(col, g.inv(g.mul(shade, g.value("光阶深度", s["深度"]))))
    if s["暗调量"]:
        base = g.mix(base, g.tone("暗调", s["暗调"]), g.mul(shade, g.value("暗调量", s["暗调量"])))
    if s["反光"]:
        axis = np.asarray(g.cfg["光源轴"], float)
        axis /= np.linalg.norm(axis)
        side = g.smooth(g.vec("DOT_PRODUCT", g.n, -axis), -0.12, 0.57)
        glow = g.mul(g.pow(g.graze, 1.94), g.value("反光", s["反光"]), g.scale(side, 0.86, 0.14))
        base = g.vec("ADD", base, g.tint(g.tone("背光色", s["背光色"]), glow))
    if s["描边"]:
        line = g.mul(g.pow(g.graze, s["边幂"]), g.value("轮廓描边", s["描边"]))
        base = g.mix(base, g.tone("边色", s["边色"]), line)
    return base


def fibers(g, col):
    s = g.cfg["丝光"]
    tangent = g.new("Tangent", label="跨束方向", direction_type="UV_MAP", uv_map=g.cfg["UV"]).outputs[0]
    along = g.vec("NORMALIZE", g.vec("CROSS_PRODUCT", g.n, tangent))
    axis = np.asarray(g.cfg["光源轴"], float)
    axis /= np.linalg.norm(axis)
    half = g.vec("NORMALIZE", g.vec("ADD", g.eye, axis))
    # A periodic coordinate avoids introducing a second visible seam.
    phase = g.xyz(g.mul(g.wave(g.u), 6.1), g.mul(g.wave(g.add(g.u, 0.25)), 6.1), g.mul(g.v, 2.3))
    grain = g.noise(phase, 2.3, 1.7)
    grain2 = g.noise(phase, 0.57, 2.4)
    dot = g.add(g.vec("DOT_PRODUCT", half, along), g.mul(g.sub(grain2, 0.5), s["散射"], 0.35))
    broad = g.pow(g.clamp(g.inv(g.sq(dot))), s["宽带"])
    fine = g.pow(g.clamp(g.inv(g.sq(g.add(dot, s["偏角"])))), s["细带"])
    sparkle = g.smooth(grain, 0.43, 0.67)
    flash = g.mul(
        g.add(g.mul(0.48, broad), g.mul(0.84, fine)),
        g.scale(sparkle, 0.81, 0.19),
        g.scale(g.shade, 0.55, 0.45),
        g.value("丝光强度", s["强度"]),
    )
    diffuse = g.mix(g.dark, g.base, g.power)
    calm = g.mix(col, diffuse, g.value("压纹", s["压纹"]))
    calm = g.tint(calm, g.inv(g.mul(g.smooth(g.v, 0.19, 0.0), s["发根"])))
    calm = g.mix(calm, g.decor, g.mul(g.smooth(g.v, 0.69, 1.0), s["尖端"]))
    return g.vec("ADD", calm, g.tint(g.bright, flash))
