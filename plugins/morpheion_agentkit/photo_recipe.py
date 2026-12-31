# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Camera and light presets, in the same convention as the silhouette stations."""

import numpy as np

from .core import check
from .locks import count, label
from .pigment import code
from .routes import number, vec
from .silhouette import camera


def lens(row):
    check(
        type(row) is dict
        and {"名称", "中心mm", "角度", "画宽mm", "尺寸"}
        <= row.keys()
        <= {"名称", "中心mm", "角度", "转屏度", "画宽mm", "尺寸", "视距mm", "镜头", "镜移"},
        "需给出机位名称、中心、角度、画宽和尺寸",
    )
    mode = row.get("镜头", "正交")
    check(mode in ("正交", "透视"), "仅支持正交或透视")
    span = number(row["画宽mm"], 0.1, 5.0e5, "画宽mm")
    distance = number(row.get("视距mm", max(4.0 * span, 3000.0)), 1.0, 2.0e6, "视距mm")
    if mode == "透视":
        check(3.0 <= 36.0 * distance / span <= 1800.0, "透视焦距需在 3 到 1800 mm 之间")
    wh = row["尺寸"]
    check(type(wh) is list and len(wh) == 2, "需要像素宽和高")
    w, h = [count(x, 32, 8192, "画幅") for x in wh]
    check(w * h <= 33000000 and max(w, h) <= min(w, h) * 8, "画幅过大或过窄")
    return dict(
        名称=label(row["名称"]),
        中心mm=list(vec(row["中心mm"], 3, 1.0e6, "取景中心")),
        角度=list(vec(row["角度"], 2, 360, "偏航和俯仰")),
        转屏度=number(row.get("转屏度", 0.0), -360.0, 360.0, "转屏度"),
        镜头=mode,
        视距mm=distance,
        画宽mm=span,
        尺寸=[w, h],
        **({"镜移": vec(row["镜移"], 2, 10, "镜移")} if "镜移" in row else {}),
    )


def matrix(spec, unit):
    x, y, *_ = camera(spec)
    axis = np.cross(x, -y)
    view = np.eye(4)
    view[:3, :3] = np.column_stack((x, -y, axis))
    view[:3, 3] = (np.array(spec["中心mm"]) + axis * spec["视距mm"]) / number(
        unit, 1.0e-5, 1.0e9, "毫米单位"
    )
    return view


def lamp(raw):
    check(
        type(raw) is dict and {"方向", "能量"} <= raw.keys() <= {"方向", "能量", "色号", "角宽度", "投影"},
        "请提供受光方向与能量",
    )
    direction = list(vec(raw["方向"], 3, 1.0e4, "光源方向"))
    check(
        np.linalg.norm(direction) > 1.0e-6 and type(raw.get("投影", True)) is bool, "灯光方向或阴影开关有误"
    )
    return dict(
        方向=direction,
        能量=number(raw["能量"], 0, 64, "能量"),
        色号=code(raw.get("色号", "#ffffff")),
        角宽度=number(raw.get("角宽度", 12.0), 0.01, 160, "角宽度"),
        投影=raw.get("投影", True),
    )


def setup(row):
    keys = {"名称", "灯", "环境", "曝光", "背景", "辉光"}
    check(
        type(row) is dict
        and {"名称", "灯", "背景"} <= row.keys() <= keys
        and type(row["灯"]) is list
        and 1 <= len(row["灯"]) <= 10,
        "灯组需要名称、背景以及一至十盏灯",
    )
    q = row["背景"]
    check(
        type(q) is dict and {"底色"} <= q.keys() <= {"底色", "亮色", "中心", "星点", "渐变", "框光"},
        "请给出背景底色",
    )
    center = list(vec(q.get("中心", [0.5, 0.61]), 2, 3, "背景中心"))
    deco = dict(
        底色=code(q["底色"]),
        亮色=code(q.get("亮色", q["底色"])),
        中心=center,
        星点=number(q.get("星点", 0.0), 0.0, 6.0, "星点"),
        渐变=number(q.get("渐变", 0.63), 0.05, 3.0, "渐变"),
        框光=number(q.get("框光", 0.0), 0.0, 3.0, "框光"),
    )
    return dict(
        名称=label(row["名称"]),
        灯=[lamp(s) for s in row["灯"]],
        背景=deco,
        曝光=number(row.get("曝光", 0.0), -8.0, 8.0, "曝光"),
        环境=code(row.get("环境", "#272136")),
        辉光=number(row.get("辉光", 0.0), 0.0, 2.0, "辉光"),
    )


def recipe(spec):
    check(
        type(spec) is dict
        and {"机位", "灯组"} <= spec.keys() <= {"机位", "灯组", "采样", "名称"}
        and type(spec["机位"]) is list
        and 1 <= len(spec["机位"]) <= 96
        and type(spec["灯组"]) is list
        and 1 <= len(spec["灯组"]) <= 10,
        "排序列出机位及灯组",
    )
    lenses = [lens(row) for row in spec["机位"]]
    sets = [setup(row) for row in spec["灯组"]]
    for arr in (lenses, sets):
        check(len(arr) == len({r["名称"] for r in arr}), "机位或灯组重名")
    return dict(
        名称=label(spec.get("名称", "配色摄影")),
        采样=count(spec.get("采样", 24), 1, 256, "采样"),
        机位=lenses,
        灯组=sets,
    )


def light(direction, power, col, wide, shade=True):
    return dict(方向=direction, 能量=power, 色号=col, 角宽度=wide, 投影=shade)


def schemes():
    return [
        dict(
            名称="正面柔光",
            灯=[
                light([-0.48, -0.64, 0.60], 2.65, "#fff3ed", 16.0),
                light([0.85, -0.7, 0.13], 1.06, "#e4ebff", 30, False),
                light([-0.46, 0.63, 0.62], 2.86, "#eedfff", 18.0),
                light([0.02, -1.0, 0.3], 1.23, "#fff4f7", 35, False),
            ],
            背景=dict(底色="#55536b", 亮色="#9791aa"),
        ),
        dict(
            名称="夜色逆光",
            灯=[
                light([0.24, -0.64, 0.41], 2.39, "#efeefe", 11.0),
                light([0.52, 0.48, 0.43], 4.65, "#c6b9ff", 9.0),
                light([-0.79, 0.55, 0.16], 3.33, "#d1efff", 15.0),
                light([-0.6, -1.0, 0.22], 0.73, "#bfb5ff", 35, False),
            ],
            背景=dict(底色="#151528", 亮色="#4b446b", 星点=0.57, 框光=0.35),
            辉光=0.12,
        ),
        dict(
            名称="暖色侧光",
            灯=[
                light([1.0, -0.23, 0.55], 2.85, "#ffdec5", 16.0),
                light([-0.37, -0.9, 0.32], 1.48, "#e8e8ff", 28.0, False),
                light([-0.6, 0.41, 0.34], 3.03, "#ffd6d1", 9.0),
            ],
            背景=dict(底色="#40313b", 亮色="#9d7867"),
        ),
    ]


def example(center=(0, 0, 0), width=1120.0):
    return dict(
        机位=[
            dict(名称=k, 中心mm=list(center), 角度=a, 画宽mm=width, 尺寸=[1080, 580], 镜头=m)
            for k, a, m in [("正面", [0, 0], "正交"), ("斜面", [23, 9], "透视")]
        ],
        灯组=schemes(),
        采样=16,
    )
