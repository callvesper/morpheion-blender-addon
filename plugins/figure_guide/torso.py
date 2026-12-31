# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Translate front/back offsets into one reversible native section stroke."""

from math import hypot

from .guide import name, number, require

ZONES = ("骨盆", "腰腹", "胸廓")
STATIONS = (("臀峰", "髂嵴"), ("下腹", "腰线"), ("肋弓", "胸下", "胸峰", "上胸"))


def center_shift(height, current, target):
    """Vertical center displacement, positive up. Both percentages run down from shoulders."""
    require(number(height) and height > 0 and all(number(v) and 0 < v < 100 for v in (current, target)),
            "需要肩髋垂高和从肩向下的两个百分比")
    return height * (current - target) / 100


def stroke(preset, gains=(1, 1, 1)):
    return _stroke(preset, gains, ZONES, STATIONS)


LEG_ZONES = ("小腿", "膝部", "大腿")
LEG_STATIONS = (("踝上", "小腿下段", "小腿腹"), ("膝下", "膝心", "膝上"),
                ("大腿下段", "大腿腹", "大腿上段"))


def _side(preset):
    require(type(preset) is dict and preset.get("侧") in ("+X", "-X"), "侧需要 +X 或 -X")
    return 1 if preset["侧"] == "+X" else -1


def leg(preset, gains=(1, 1, 1)):
    return _stroke(preset, gains, LEG_ZONES, LEG_STATIONS, _side(preset))


ARM_ZONES = ("前臂", "肘部", "上臂")
ARM_STATIONS = (("腕上", "前臂腹", "前臂上段"), ("肘下", "肘心", "肘上"),
                ("上臂下段", "上臂腹", "三角肌下缘"))


def arm(preset, gains=(1, 1, 1)):
    sign = _side(preset)
    data = preset.copy()
    wrist, shoulder = data.pop("腕点", None), data.pop("肩点", None)
    for point in (wrist, shoulder):
        require(type(point) is list and len(point) == 3 and
                all(number(x) and abs(x) <= 1e6 for x in point), "腕点与肩点需要三维毫米坐标")
    axis = [b - a for a, b in zip(wrist, shoulder)]
    length = hypot(*axis)
    require(length > 1e-4 and axis[2] > length * 1e-4, "站姿肩点须高于腕点")
    pen = _stroke(data, gains, ARM_ZONES, ARM_STATIONS, sign)
    require(0 <= data["下界"] < data["上界"] <= length, "截面带须落在腕肩轴长度内")
    # Project world +Y into the plane normal to the arm to preserve anterior/posterior.
    x, y, z = [v / length for v in axis]
    pen["截面变形"].update(原点=wrist.copy(), 轴向=[x, y, z], 宽向=[z, 0, -x])
    return pen


PRESETS = {"躯干": (stroke, ZONES), "下肢": (leg, LEG_ZONES), "上肢": (arm, ARM_ZONES)}


def _stroke(preset, gains, zones, stations, sign=0):
    fields = {"名称", "选点", "下界", "上界", "限移", "截面"}
    if sign:
        fields.add("侧")
    require(type(preset) is dict and fields <= preset.keys() <= fields | {"保护"}
            and name(preset["名称"]), "截面预制字段错误")
    seed, pins = preset["选点"], preset.get("保护", [])
    require(type(seed) is int and seed >= 0 and type(pins) is list
            and all(type(i) is int and i >= 0 for i in pins), "选点与保护需用原网格点号")
    require(isinstance(gains, (tuple, list)) and len(gains) == 3 and all(number(v) and 0 <= v <= 1 for v in gains),
            "请按" + "、".join(zones) + "顺序给三个 0 到 1 的强度")
    limit = preset["限移"]
    require(number(limit) and 1e-7 <= limit <= 1e5, "限移需要正毫米数")
    marks = preset["截面"]
    keys = [k for group in stations for k in group]
    require(type(marks) is dict and set(marks) == set(keys), "截面需要 " + "、".join(keys))
    labels = "高度、内缘、外缘、向前、向后" if sign else "高度、全宽差、向前、向后"
    if stations is ARM_STATIONS:
        labels = labels.replace("高度", "距腕轴长")
    rows = [[preset["下界"], 0, 0, 0, 0]]
    for factor, group in zip(gains, stations):
        for key in group:
            r = marks[key]
            require(type(r) is list and len(r) == (5 if sign else 4) and all(number(x) for x in r),
                    key + " 需要 " + labels)
            if sign:
                z, inner, outer, front, back = r
                width, shift = inner + outer, sign * (outer - inner) / 2
            else:
                z, width, front, back = r
                shift = 0
            # -Y is anterior. Positive front and back both expand the envelope.
            rows.append([z, width * factor, (front + back) * factor, shift * factor,
                         (back - front) * factor / 2])
    rows.append([preset["上界"], 0, 0, 0, 0])
    require(all(number(x) and abs(x) <= 1e6 for row in rows for x in row)
            and all(b[0] - a[0] > 1e-4 for a, b in zip(rows, rows[1:])),
            "下界、各站与上界须按轴向位置递增，毫米值须在 ±1000000 内")
    return dict(截面变形=dict(选点=seed, 增量=rows, 限移=limit, 保护=pins.copy()))
