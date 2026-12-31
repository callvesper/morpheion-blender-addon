# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Two measured, equal-length sections. No interpolation across a missing flank."""

import numpy as np

from .core import check
from .develop import offsets, BACK_LIMIT, RAYS
from .packet import surface_id
from .review_data import edge_stamp
from .routes import number
from .topology import distinct

SIDES = ("正向", "反向")
TINT = ((1.0, 0.34, 0.04, 1.0), (0.01, 0.76, 1.0, 1.0))
DARK = (0.018, 0.024, 0.045, 1.0)
WHITE = (0.98, 0.98, 1.0, 1.0)
STOP = (1.0, 0.075, 0.23, 1.0)


def direction(raw):
    v = np.asarray(raw, float)
    check(v.shape == (3,) and abs(np.linalg.norm(v) - 1) < 1e-6, "截面出向无效")
    return v


def interrupted(out, points, ref):
    """Validate partial traces separately. They never become full graph curves."""
    item = out["station"]
    data = item["展开"]
    requested = ref["指定射线"]
    check(
        data["缺测"] == "指定分侧截面未走全"
        and type(requested) is list and len(requested) == 2
        and all(type(i) is int and 0 <= i < RAYS for i in requested)
        and (requested[0] + RAYS // 2) % RAYS == requested[1]
        and set(requested).intersection(data["中断射线"]),
        "指定射线与缺测不符",
    )
    rows = item["中断来源"]
    check([r["射线号"] for r in rows] == data["中断射线"], "中断来源不符")
    normal = direction(ref["测站法向"])
    for rec in rows:
        i = rec["射线号"]
        if i not in requested:
            continue
        traveled = number(rec["已走mm"], 0, out["radius"] + 1e-7, "中断弧长")
        check(rec["原因"] in data["中断"], "中断原因不符")
        if not traveled and "路径mm" not in rec:
            continue
        poly = rec["路径mm"]
        check(type(poly) is list and 2 <= len(poly) <= 513, "中断路径点数错误")
        path = np.asarray(poly, float)
        check(
            path.shape == (len(poly), 3) and np.isfinite(path).all()
            and np.linalg.norm(path[0] - out["center"]) < 1e-6
            and np.linalg.norm(path[-1] - rec["止点mm"]) < 1e-6
            and abs(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() - traveled) < len(path) * 1e-6,
            "中断路径不符",
        )
        ends = distinct(rec["止边"], len(points), "止边")
        check(len(ends) == 2, "止边点数有误")
        a, b = points[ends]
        v = b - a
        t = np.clip((path[-1] - a) @ v / max(v @ v, 1e-20), 0, 1)
        check(np.linalg.norm(path[-1] - a - t * v) < 1e-6, "中断止点不在止边")
        if rec["原因"] == "面片折返":
            ids = distinct(rec["折返面"], len(points), "折返面")
            check(len(ids) == 3 and set(ends) <= set(ids), "折返面与止边不符")
            a, b, c = points[ids]
            f = np.cross(b - a, c - a)
            dot = float(f @ normal) / max(np.linalg.norm(f), 1e-25)
            check(dot <= BACK_LIMIT + 1e-7 and abs(dot - rec["法向点积"]) < 1e-6, "折返面方向不符")
        out["stops"].append((requested.index(i), path))
    for field, name in (("止边", "中断止边"), ("折返面", "折返面点")):
        ids = {k for r in rows if r["射线号"] in requested for k in r.get(field, [])}
        if ids:
            out["ids"][name] = distinct(sorted(ids), len(points), name)
    if "分侧截面" not in ref:
        check(ref["未取原因"] == "两侧均在 30° 内的完整邻向不可用", "邻向缺测原因不符")
        return
    shift = ref["偏移格"]
    check(type(shift) is int and 1 <= abs(shift) <= 2, "邻向格数不符")
    parts = [ref["分侧截面"][s] for s in SIDES]
    check(
        all(p["射线号"] == (i + shift) % RAYS and p["射线号"] not in data["中断射线"]
            for p, i in zip(parts, requested)),
        "邻向射线不符",
    )
    reference = np.array([direction(v) for v in ref["指定出向"]])
    check(reference.shape == (2, 3), "指定出向数量不符")
    angles = offsets(reference, np.array([direction(p["出向"]) for p in parts]), normal)
    check(
        angles is not None and all(0 < a * np.sign(shift) <= 30.0001 for a in angles)
        and len(ref["偏角度"]) == 2
        and np.allclose(angles, ref["偏角度"], atol=1e-4, rtol=0),
        "邻向偏角不符",
    )


def layer(raw, mesh):
    check(
        raw["类型"] == "截面" and type(raw["指纹"]) is dict and type(raw["连边摘要"]) is dict,
        "需要测站定位",
    )
    p = mesh["v"]
    key = surface_id(p, mesh["f"])
    edges = edge_stamp(mesh["e"])
    side = next(
        (
            name
            for name in ("原网", "密网")
            if raw["指纹"].get(name) == key and raw["连边摘要"].get(name) == edges
        ),
        None,
    )
    check(side, "测站已过期，请选对应网格并恢复静止")
    center, index = raw["点档"]
    ids = distinct([center], len(p), "测站")
    item = raw["测站"][side]
    check(
        type(index) is int and 0 <= index < 5 and item["点号"] == center and item["档"] == index,
        "点档不符",
    )
    radius = number(item["半径mm"], 0.01, 80, "尺度")
    out = dict(
        side=side,
        ids={"截面测站": ids},
        peak=center,
        center=p[center].copy(),
        radius=radius,
        station=item,
        curves=[],
        stops=[],
    )
    for key in ("原窗残差mm", "沿面残差mm"):
        if item[key] is not None:
            number(item[key], 0, 1.0e6, key)
    if "另尺度参考" in item:
        alt = item["另尺度参考"]
        number(alt["另测半径mm"], 0.001, 1000, "另测半径")
        number(alt["残差mm"], 0, 1.0e6, "另测残差")
    data = item["展开"]
    if data["缺测"]:
        check(type(data["缺测"]) is str and len(data["缺测"]) < 100, "缺测原因无效")
        if "邻向参考" not in item:
            return out
        interrupted(out, p, item["邻向参考"])
        data = item["邻向参考"]
        if "分侧截面" not in data:
            return out
    else:
        check("邻向参考" not in item, "完整截面不应有替代读数")
        number(data["展开残差mm"], 0, 1.0e6, "展开残差")
        number(data["最大折转度"], 0, 180, "折转")
        check(type(data["有效方向"]) is int and 18 <= data["有效方向"] <= 24, "展开方向数不符")
    normal = np.asarray(data["测站法向"], float)
    check(normal.shape == (3,) and abs(np.linalg.norm(normal) - 1) < 1.0e-6, "测站法向无效")
    parts = data["分侧截面"]
    for name in SIDES:
        section = parts[name]
        check(type(section["射线号"]) is int and 0 <= section["射线号"] < 24, "分侧射线错误")
        poly = section["截面点mm"]
        check(type(poly) is list and 2 <= len(poly) <= 513, "截面点数无效")
        path = np.asarray(poly, float)
        check(
            path.shape == (len(poly), 3)
            and np.isfinite(path).all()
            and np.linalg.norm(path[0] - p[center]) < 1.0e-6,
            "截面起点与测站不符",
        )
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc = np.r_[0.0, np.cumsum(steps)]
        check(
            abs(arc[-1] - radius) < 1.0e-6 * len(path) and section["弧长mm"] == radius,
            "截面弧长与尺度不符",
        )
        relative = path - path[0]
        chord = np.linalg.norm(relative[-1])
        check(chord > 1.0e-8 and abs(chord - section["弦长mm"]) < 1.0e-6, "截面弦长错误")
        sag = np.linalg.norm(np.cross(relative, relative[-1] / chord), axis=1).max()
        check(
            abs(sag - section["弦高mm"]) < 2.0e-6 and len(section["法向高度mm"]) == 4,
            "截面弦高或剖面点数错误",
        )
        heights = relative @ normal
        check(
            np.allclose(
                np.interp(np.arange(1, 5) * radius / 4, arc, heights),
                section["法向高度mm"],
                rtol=0,
                atol=len(poly) * 1.0e-6,
            ),
            "截面法向高度不符",
        )
        out["curves"].append((path, arc, heights))
    check(
        0 <= parts["正向"]["射线号"] < 24
        and (parts["正向"]["射线号"] + 12) % 24 == parts["反向"]["射线号"],
        "分侧方向不相对",
    )
    return out


def visible(cfg, i):
    return cfg.section == "双侧" or cfg.section == SIDES[i]


def draw(c, state, offset):
    import gpu
    from gpu_extras.batch import batch_for_shader

    cfg = c.window_manager.morpheion_agentkit_review
    if cfg.section == "隐藏":
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    shader.bind()
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    rv = c.region_data
    shift = max(0.002 / state["unit"], rv.view_distance * 0.0007)
    traces = [(i, v[0], TINT[i]) for i, v in enumerate(state["curves"])]
    traces.extend((i, path, STOP) for i, path in state["stops"])
    for i, path, tint in traces:
        if not visible(cfg, i):
            continue
        xyz = offset(rv, path / state["unit"], shift)
        line = batch_for_shader(shader, "LINE_STRIP", {"pos": xyz})
        for width, col in ((5.0, DARK), (3.0, tint)):
            shader.uniform_float("lineWidth", width)
            shader.uniform_float("color", col)
            line.draw(shader)
    dot = gpu.shader.from_builtin("UNIFORM_COLOR")
    for i, path in state["stops"]:
        if visible(cfg, i):
            end = offset(rv, path[-1:] / state["unit"], shift * 1.5)
            dot.bind()
            gpu.state.point_size_set(11.0)
            dot.uniform_float("color", STOP)
            batch_for_shader(dot, "POINTS", {"pos": end}).draw(dot)
    pt = batch_for_shader(dot, "POINTS", {"pos": offset(rv, state["center"][None], shift * 1.5)})
    dot.bind()
    for size, col in ((16, DARK), (10, WHITE)):
        gpu.state.point_size_set(size)
        dot.uniform_float("color", col)
        pt.draw(dot)


def graph(c, state):
    """Height against signed arc distance. Both axes use the same scale."""
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader

    cfg = c.window_manager.morpheion_agentkit_review
    if not state["curves"] or cfg.section == "隐藏" or min(c.region.width, c.region.height) < 425:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    def polygon(points, color):
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, "TRI_FAN", {"pos": points}).draw(shader)

    def box(x, y, w, h, color):
        polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color)

    def line(a, b, width, color):
        v = b - a
        n = width * np.array([-v[1], v[0]]) / max(1.0e-10, np.linalg.norm(v))
        polygon((a - n, a + n, b + n, b - n), color)

    def label(x, y, s, color):
        blf.size(0, 13)
        blf.color(0, *color)
        blf.position(0, round(x), round(y), 0)
        blf.draw(0, s)

    origin = np.array([212.0, 193.0])
    width = 127.0
    radius = state["station"]["半径mm"]
    scale = width / radius
    tone = (0.21, 0.27, 0.37, 1.0)
    box(64, 30, 296, 330, DARK)
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        box(origin[0] - width, origin[1] + width * t, 2 * width, 1, tone)
        box(origin[0] + width * t, origin[1] - width, 1, 2 * width, tone)
    for i, (_, arc, heights) in enumerate(state["curves"]):
        if not visible(cfg, i):
            continue
        xy = origin + np.column_stack((arc * (-1 if i else 1), heights)) * scale
        for a, b in zip(xy, xy[1:]):
            line(a, b, 1.45, TINT[i])
        box(*(xy[-1] - 3), 6, 6, TINT[i])
    box(*(origin - 3), 6, 6, WHITE)
    ref = state["station"].get("邻向参考")
    if ref:
        a, b = ref["偏角度"]
        label(84, 334, f"邻向参考  {a:+.2f}° / {b:+.2f}°  ·  mm", WHITE)
    else:
        label(84, 334, "法向高度 / 弧长   ·   等比例 mm", WHITE)
    label(84, 43, f"−{radius:.3g}", TINT[1])
    label(209, 43, "0", WHITE)
    label(301, 43, f"+{radius:.3g}", TINT[0])


def panel(ui, box, settings, state, button):
    item = state["station"]
    data = item["展开"]
    box.label(text=f"点 {item['点号']} · 档 {item['档']} · {item['半径mm']:.4g} mm")
    for key, name in (("原窗", "原窗"), ("沿面", "沿面")):
        value = item[key + "残差mm"]
        box.label(text=name + (" · 缺测" if value is None else f" {value:.5g} mm"))
    if item.get("另尺度参考"):
        alt = item["另尺度参考"]
        box.label(text=f"另测 {alt['另测半径mm']:.4g} mm · {alt['残差mm']:.5g} mm")
    if data["缺测"]:
        box.label(text="展开 · " + data["缺测"], icon="ERROR")
        ref = item.get("邻向参考")
        if ref:
            for rec in item["中断来源"]:
                if rec["射线号"] in ref["指定射线"]:
                    box.label(text=f"红 · {rec['射线号']} 号 {rec['原因']} · {rec['已走mm']:.4g} mm")
            if "分侧截面" in ref:
                box.label(text="邻向参考 · 原向仍缺测")
                for key, col, angle in zip(SIDES, ("橙", "青"), ref["偏角度"]):
                    part = ref["分侧截面"][key]
                    box.label(text=f"{col} {part['射线号']} 号 {angle:+.2f}° · 弦高 {part['弦高mm']:.4g} mm")
            else:
                box.label(text="30° 内无完整邻向")
            ui.prop(settings, "section", expand=True)
    else:
        box.label(text=f"展开 {data['展开残差mm']:.5g} mm · {data['有效方向']}/24 向")
        box.label(text=f"最大折转 {data['最大折转度']:.3g}°")
        for key, col in zip(SIDES, ("橙", "青")):
            box.label(text=f"{key} · {col} · 弦高 {data['分侧截面'][key]['弦高mm']:.5g} mm")
        ui.prop(settings, "section", expand=True)
    row = ui.row(align=True)
    button(row, "聚焦测站", "FOCUS")
    button(row, "选测站", "截面测站")
    if "中断止边" in state["ids"]:
        row = ui.row(align=True)
        button(row, "选止边两端", "中断止边")
        if "折返面点" in state["ids"]:
            button(row, "选折返面点", "折返面点")
    button(ui, "还原选区", "RESTORE")
    ui.prop(settings, "xray", text="透显截面")
    ui.label(text="白点为测站，折转仅供复查")
