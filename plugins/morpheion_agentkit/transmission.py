# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Thin coloured glass and layered gauze. Preserve existing UV, lighting and band ornaments."""

import numpy as np

from .core import check
from .pigment import code
from .routes import number

GLASS = "薄玻璃"
VEIL = "纱"


def options(kind, raw):
    check(type(raw) is dict and raw.get("类型") in (GLASS, VEIL), "透光类型为薄玻璃或纱")
    mode = raw["类型"]
    glass = mode == GLASS
    check(kind in (("晶片", "花瓣") if glass else ("织物", "轻纱")), "薄玻璃需晶片或花瓣，纱需织物或轻纱")
    common = {"类型", "合成", "染色", "透色", "掠射", "留纹", "加密", "收边", "加密轴"}
    specific = (
        {"折射率", "粗糙", "玻璃量", "柔光", "雾面", "梢透"}
        if glass
        else {"纱密", "丝量", "透散", "绣线", "花数", "起伏", "镶边"}
    )
    check(set(raw) <= common | specific, "请核对透光参数和表面类型")
    stack = raw.get("合成", "混合")
    check(stack in ("混合", "叠显", "抖动"), "透光合成须为混合、叠显或抖动")

    def n(key, default, a=0.0, b=1.0):
        return number(raw.get(key, default), a, b, key)

    axis = raw.get("加密轴", "纵向")
    check(axis in ("纵向", "静止高度"), "加密轴只支持纵向或静止高度")

    def density(key, default):
        band = raw.get(key, default)
        check(type(band) is list and len(band) == 3, key + "需要起点、终点与浓度")
        lo, hi, amount = [number(x, 0, 1, key) for x in band]
        check(hi - lo >= 0.005, key + "终点需大于起点")
        return [lo, hi, amount]

    out = dict(
        类型=mode,
        合成=stack,
        染色=n("染色", 0.095 if glass else 0.012),
        透色=code(raw.get("透色", "#e5e0ff")),
        掠射=n("掠射", 0.52 if glass else 0.25),
        留纹=n("留纹", 0.80),
        加密=density("加密", [0.6, 0.88, 0.0]),
        收边=density("收边", [0.1, 0.38, 0.0]),
        加密轴=axis,
    )
    if glass:
        out.update(
            折射率=n("折射率", 1.41, 1.01, 2.2),
            粗糙=n("粗糙", 0.245, 0.015, 0.95),
            玻璃量=n("玻璃量", 0.22, 0.01, 0.95),
            柔光=n("柔光", 0.41, 0, 2.0),
            雾面=n("雾面", 0.12),
            梢透=n("梢透", 0.16),
        )
    else:
        from .locks import count

        out.update(
            纱密=n("纱密", 1.0, 0.12, 3.0),
            丝量=n("丝量", 0.25),
            透散=n("透散", 0.14, 0.0, 0.8),
            绣线=n("绣线", 0.42, 0.0, 1.5),
            花数=count(raw.get("花数", 11), 2, 64, "花数"),
            起伏=n("起伏", 0.12),
            镶边=n("镶边", 0.0, 0.0, 1.5),
        )
    return out


def feather(g, col, alpha, s):
    # Use the actual Fresnel term. A broad reflected strip follows the curved normal.
    ior = g.value("薄片折射率", s["折射率"])
    rough = g.value("薄片粗糙", s["粗糙"])
    fresnel = g.new("Fresnel", ior, label="斜视反射").outputs[0]
    reflected = g.vec("REFLECT", g.vec("SCALE", g.eye, None, None, -1.0), g.n)
    pole = np.array([0.24, -0.25, 0.938])
    sweep = g.vec("DOT_PRODUCT", reflected, pole / np.linalg.norm(pole))
    width = g.scale(rough, 0.61, 0.098)
    across = g.wave(g.add(g.u, 0.25))
    contour = g.ab(across)
    speck = g.noise(g.xyz(g.mul(across, 1.18), g.mul(g.v, 2.86), 0.2), 1.30, 1.28)
    drift = g.scale(g.sub(speck, 0.5), 0.32, 0.28)
    strip = g.band(sweep, drift, width)
    sheen = g.mul(
        g.add(g.mul(strip, 0.68), g.mul(g.pow(g.half, 14), 0.38), g.mul(g.rim, 0.73)),
        g.value("宽柔反光", s["柔光"]),
    )
    border = g.clamp(g.add(g.smooth(contour, 0.88, 0.999), g.mul(g.band(contour, 0.0, 0.042), 0.53)))
    soft = g.clamp(g.add(g.mul(fresnel, 0.76), g.mul(border, 0.32), g.mul(g.rim, 0.12)))
    pearl = g.mul(g.scale(speck, 0.40, 0.60), g.value("雾面散色", s["雾面"]))
    tint = g.mix(col, g.mix(g.base, g.decor, g.power), pearl)
    tint = g.vec("ADD", tint, g.tint(g.bright, g.add(sheen, g.mul(fresnel, 0.31))))
    # Separate the base coverage from the existing vein and glint coverage.
    marks = g.clamp(g.sub(alpha, g.mul(g.opacity, 0.876)))
    fade = g.mul(g.value("梢端透光", s["梢透"]), g.smooth(g.v, 0.23, 1.0))
    base = g.mul(g.opacity, g.inv(fade), g.scale(speck, 0.19, 0.91))
    shape = g.add(
        g.mul(soft, g.value("掠射留色", s["掠射"])),
        g.mul(marks, g.value("细纹留色", s["留纹"])),
        g.mul(sheen, 0.21),
    )
    cover = g.add(base, g.mul(g.inv(base), g.clamp(shape)))
    surface = g.new("BsdfGlass", g.tone("透光色", s["透色"]), rough, ior, label="雾面薄玻璃").outputs[0]
    weight = g.value("玻璃量", s["玻璃量"])
    return tint, cover, surface, weight


def gauze(g, col, alpha, s):
    # Use smooth low-contrast fibre bands to keep distant layers from aliasing.
    freq = g.value("纱密", s["纱密"])
    warp = g.mul(g.u, 47.0, freq)
    weft = g.mul(g.v, 83.0, freq)
    grain = g.noise(g.xyz(warp, weft, 0.4), 0.62, 1.18)
    cross = g.mul(g.wave(warp), g.wave(g.add(weft, grain)))
    fiber = g.add(g.mul(0.74, g.sub(grain, 0.5)), g.mul(cross, 0.125))
    folds = g.wave(g.add(g.mul(5.0, g.u), g.mul(0.15, g.wave(g.v))))
    base = g.mul(
        g.opacity,
        g.add(1.0, g.mul(fiber, g.value("经纬", s["丝量"])), g.mul(folds, g.value("褶影", s["起伏"]))),
    )
    marks = g.clamp(g.sub(alpha, g.add(g.opacity, g.mul(g.graze, 0.14))))
    bias = g.scale(g.pow(g.graze, 1.32), g.value("掠射留色", s["掠射"]), 0.0)
    fine = g.mul(g.value("细纹留色", s["留纹"]), marks)
    hem = 0.0
    if s["绣线"] > 0.0:
        # Link the scallops to V=0. An integer motif count closes cyclic U seams.
        x = g.mul(g.u, s["花数"])
        phase = g.wave(g.add(x, 0.25))
        reach = g.scale(phase, -0.019, 0.052)
        outer = g.band(g.v, reach, 0.006)
        inner = g.band(g.v, g.scale(reach, 0.55, 0.011), 0.0038)
        point = g.band(g.v, 0.079, 0.013)
        petal = g.mul(point, g.smooth(phase, -0.82, -0.98))
        hem = g.mul(
            g.add(g.mul(outer, 0.62), g.mul(inner, 0.47), g.mul(petal, 1.36)),
            g.value("沿边绣线", s["绣线"]),
        )
    if s["镶边"] > 0:
        # The selvage traces both ends of the same transverse coordinate.
        d = g.fn("MINIMUM", g.u, g.inv(g.u))
        branch = g.scale(g.wave(g.add(g.mul(g.v, s["花数"]), 0.25)), 0.012, 0.039)
        bud = g.mul(g.band(g.v, 0.024, 0.004), g.band(d, 0.064, 0.019))
        border = g.add(g.mul(g.band(d, 0.011, 0.008), 0.62), g.mul(g.band(d, branch, 0.007), 0.57), bud)
        hem = g.add(hem, g.mul(g.value("两侧镶边", s["镶边"]), border))
    lit = g.tint(col, g.scale(fiber, 0.12, 1.0))
    lit = g.vec("ADD", lit, g.tint(g.bright, g.mul(0.65, hem)))
    cover = g.add(base, g.mul(g.inv(base), g.clamp(g.add(bias, fine, hem))))
    back = g.new("BsdfTranslucent", g.mix(g.base, g.bright, 0.15), label="薄纱透散").outputs[0]
    return lit, cover, back, g.value("逆光透散", s["透散"])


def finish(g, col, alpha):
    s = g.cfg["透光"]
    main = feather if s["类型"] == GLASS else gauze
    col, cover, surface, weight = main(g, col, alpha, s)
    lo, hi, amount = s["加密"]
    cover = g.clamp(cover)
    end0, end1, seam = s["收边"]
    if amount or seam:
        reach = g.v
        if s["加密轴"] == "静止高度":
            tex = g.new("TexCoord", label="静止纹理坐标").outputs["Generated"]
            reach = g.split(tex)[2]
        if amount:
            support = g.mul(g.smooth(reach, lo, hi), g.value("加密量", amount))
            cover = g.add(cover, g.mul(g.inv(cover), support))
        if seam:
            support = g.mul(g.smooth(reach, end1, end0), g.value("收边量", seam))
            cover = g.add(cover, g.mul(g.inv(cover), support))
    if g.cfg["遮蔽"]:
        col = g.tint(col, g.ao)
    emitted = g.new("Emission", col, g.energy, label="柔光底层").outputs[0]
    coat = g.new("MixShader", weight, emitted, surface, label="表面与底色").outputs[0]
    through = g.mix((1.0, 1.0, 1.0), g.tone("透光色", s["透色"]), g.value("透光染色", s["染色"]))
    window = g.new("BsdfTransparent", through, label="透出背景").outputs[0]
    result = g.new("MixShader", cover, window, coat, label="分区透光").outputs[0]
    g.new("OutputMaterial", result)
    g.layout()
