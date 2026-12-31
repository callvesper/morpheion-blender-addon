# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Public material recipes. Colours are sRGB codes, spatial coordinates are local rest mm."""

from .core import check
from .locks import label
from .routes import number
from .swatch import color

# Base tint, shaded tint, gloss tint, pattern tint. Defaults are deliberately
# shared by the independent study, panel, CLI and script API.
PAINTS = {
    "柔光": ("#efbe9d", "#af6662", "#ffebd8", "#f28c7e", 0.20, 0.16, 0.25, 1.0),
    "细线": ("#422f44", "#150f23", "#b88080", "#73495a", 0.12, 0.05, 0.20, 1.0),
    "发丝": ("#86452c", "#291937", "#ffdaae", "#f19c6e", 0.36, 0.29, 0.66, 1.0),
    "织物": ("#4eacc2", "#1d364c", "#f8efde", "#c0faff", 0.20, 0.14, 0.45, 1.0),
    "轻纱": ("#80b5ab", "#234951", "#fffbeb", "#b6fff2", 0.24, 0.24, 0.8, 0.58),
    "晶片": ("#418cba", "#1b3263", "#eafffb", "#9af1ff", 0.44, 0.39, 0.86, 0.94),
    "金属": ("#ebbd7e", "#6e3440", "#fffbd3", "#f8dab4", 0.86, 0.35, 0.60, 1.0),
    "珠玉": ("#197069", "#201b3e", "#fffceb", "#78ffce", 0.70, 0.44, 0.8, 1.0),
    "花瓣": ("#f0aaa0", "#a24952", "#fff2cc", "#ffd995", 0.44, 0.25, 0.65, 1.0),
    "虹膜": ("#367579", "#142138", "#fffbf3", "#7de1b4", 0.36, 0.08, 0.82, 1.0),
}
UV_TYPES = {"发丝", "织物", "轻纱", "晶片", "花瓣"}


def code(x):
    color(x)
    return x.lower()


def triple(x, lo, hi):
    check(type(x) is list and len(x) == 3, "需要三个局部毫米数")
    return [number(y, lo, hi, "坐标") for y in x]


def spot(raw):
    keys = {"名称", "色号", "中心mm", "半径mm"}
    check(
        type(raw) is dict
        and keys
        <= raw.keys()
        <= keys | {"镜像", "浓度", "羽化", "弧高mm", "斜高mm", "明度", "尖峰mm", "横向指数"},
        "随形色层需要名称、颜色、中心与半径",
    )
    check(type(raw.get("镜像", False)) is bool, "镜像选项须为布尔值")
    return dict(
        名称=label(raw["名称"]),
        色号=code(raw["色号"]),
        中心mm=triple(raw["中心mm"], -1.0e6, 1.0e6),
        半径mm=triple(raw["半径mm"], 0.001, 1.0e6),
        镜像=raw.get("镜像", False),
        浓度=number(raw.get("浓度", 1.0), 0.0, 1.0, "浓度"),
        羽化=number(raw.get("羽化", 1.0), 0.001, 1.0, "羽化"),
        弧高mm=number(raw.get("弧高mm", 0.0), -1.0e5, 1.0e5, "弧高mm"),
        斜高mm=number(raw.get("斜高mm", 0.0), -1.0e5, 1.0e5, "斜高mm"),
        尖峰mm=number(raw.get("尖峰mm", 0.0), -1.0e5, 1.0e5, "尖峰mm"),
        横向指数=number(raw.get("横向指数", 2.0), 1.0, 16.0, "横向指数"),
        明度=number(raw.get("明度", 1.0), 0.0, 8.0, "色层明度"),
    )


def globe(raw):
    allowed = {"中心mm", "角度", "虹膜半径mm", "瞳孔比例", "眼白", "瞳色", "光点", "睑影"}
    check(type(raw) is dict and raw.keys() <= allowed and "虹膜半径mm" in raw, "虹膜须给出半径")
    q = raw.get("角度", [0.0, 0.0])
    check(type(q) is list and len(q) == 2, "需要横向与仰角")
    dots = raw.get(
        "光点", [[-0.36, 0.47, 0.123, 1.7], [0.16, 0.35, 0.045, 0.9], [-0.04, -0.68, 0.075, 0.68]]
    )
    check(
        type(dots) is list and len(dots) <= 8 and all(type(a) is list and len(a) == 4 for a in dots),
        "光点格式为横纵、半径和亮度",
    )
    params = {}
    if "睑影" in raw:
        shadow = raw["睑影"]
        check(
            type(shadow) is dict and set(shadow) == {"张开", "闭合", "羽化", "深度"},
            "睑影需要张开与闭合曲线、羽化和深度",
        )
        params["睑影"] = {
            "张开": triple(shadow["张开"], -10, 10),
            "闭合": triple(shadow["闭合"], -10, 10),
            "羽化": number(shadow["羽化"], 0.001, 5, "羽化"),
            "深度": number(shadow["深度"], 0, 1, "深度"),
        }
    return dict(
        **params,
        中心mm=triple(raw.get("中心mm", [0.0] * 3), -1.0e6, 1.0e6),
        角度=[number(x, -180.0, 180.0, "角度") for x in q],
        虹膜半径mm=number(raw["虹膜半径mm"], 0.01, 1.0e5, "虹膜半径mm"),
        瞳孔比例=number(raw.get("瞳孔比例", 0.35), 0.05, 0.95, "瞳孔比例"),
        眼白=code(raw.get("眼白", "#fff9f2")),
        瞳色=code(raw.get("瞳色", "#160d26")),
        光点=[
            [
                number(x, -2, 2, "横向"),
                number(y, -2, 2, "纵向"),
                number(r, 0.001, 2, "半径"),
                number(a, 0.01, 10, "明度"),
            ]
            for x, y, r, a in dots
        ],
    )


def recipe(spec):
    colors = ["基色", "暗色", "高光色", "纹色"]
    scalars = ["光泽", "轮廓", "纹样", "不透明度"]
    check(
        type(spec) is dict
        and "样式" in spec
        and type(spec["样式"]) is str
        and spec["样式"] in PAINTS
        and spec.keys()
        <= set(colors + scalars)
        | {
            "样式",
            "UV",
            "色层",
            "眼球",
            "明度",
            "暗部下限",
            "频率",
            "光源轴",
            "遮蔽",
            "透明方式",
            "纹路",
            "细纹",
            "丝光",
            "根梢",
            "虹彩",
            "透光",
            "光阶",
        },
        "不支持的材质样式或参数",
    )
    kind = spec["样式"]
    default = PAINTS[kind]
    cfg = {k: code(spec.get(k, v)) for k, v in zip(colors, default[:4], strict=True)}
    for k, v in zip(scalars, default[4:], strict=True):
        cfg[k] = number(spec.get(k, v), 0.01 if k == "不透明度" else 0, 1 if k == "不透明度" else 4, k)
    default_mode = "混合" if kind == "轻纱" and cfg["不透明度"] < 1.0 else "抖动"
    if "透光" in spec:
        from .transmission import options as optical

        cfg["透光"] = optical(kind, spec["透光"])
        default_mode = "抖动" if cfg["透光"]["合成"] == "抖动" else "混合"
        check(
            cfg["不透明度"] < 1.0 and spec.get("透明方式", default_mode) == default_mode,
            "透光需指定小于 1 的不透明度和一致的合成方式",
        )
    system = spec.get("透明方式", default_mode)
    check(
        system in ("混合", "抖动") and (system == "抖动" or cfg["不透明度"] < 1.0),
        "明确透明方式，混合仅供透明材质",
    )
    cfg["透明方式"] = system
    if "根梢" in spec:
        from .grade_accent import root_settings

        cfg["根梢"] = root_settings(kind, spec["根梢"])
    if "虹彩" in spec:
        from .grade_accent import aperture_settings

        cfg["虹彩"] = aperture_settings(kind, spec["虹彩"])
    if "光阶" in spec or "丝光" in spec:
        from .grade import shading, sheen

        if "光阶" in spec:
            cfg["光阶"] = shading(spec["光阶"])
        if "丝光" in spec:
            cfg["丝光"] = sheen(kind, spec["丝光"])
    if "细纹" in spec:
        from .paint_detail import options as fine_detail

        cfg["细纹"] = fine_detail(kind, spec["细纹"])
    if "纹路" in spec:
        from .band_metric import options

        check(kind in ("织物", "轻纱", "晶片", "花瓣"), "纹路适用于规则织物、晶片与花瓣")
        cfg["纹路"] = options(spec["纹路"])
        check((cfg["纹路"]["方向"] == "片轴") == (kind in ("晶片", "花瓣")), "片类纹路用片轴，裁片选一边")
    uv = spec.get("UV", "")
    check(type(uv) is str and bool(uv) == (kind in UV_TYPES), "仅带纹理样式需要明确的 UV 层")
    layers = spec.get("色层", [])
    check(type(layers) is list and len(layers) <= 32, "色层数量超过 32")
    spots = [spot(x) for x in layers]
    check(len({x["名称"] for x in spots}) == len(spots), "色层名称重复")
    axis = triple(spec.get("光源轴", [-0.48, -0.64, 0.60]), -1.0e4, 1.0e4)
    check(sum(i * i for i in axis) > 1.0e-12, "光源轴无效")
    if kind == "虹膜":
        check(not spots, "虹膜使用独立球面色层")
        cfg["眼球"] = globe(spec.get("眼球"))
    else:
        check("眼球" not in spec, "非球面样式不接受眼球参数")
    return dict(
        cfg,
        样式=kind,
        UV=label(uv) if uv else "",
        色层=spots,
        光源轴=axis,
        明度=number(spec.get("明度", 1.0), 0.02, 10, "明度"),
        暗部下限=number(spec.get("暗部下限", 0.14), 0, 1, "暗部下限"),
        频率=number(spec.get("频率", 1.0), 0.02, 50, "频率"),
        遮蔽=number(spec.get("遮蔽", 0.25), 0, 1, "遮蔽"),
    )
