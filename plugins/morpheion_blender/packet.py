# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Portable material point selections. Addresses include point order and world geometry."""

from hashlib import sha256

import numpy as np

from .core import check
from .routes import canonical


def surface_id(points, faces):
    h = sha256()
    for data, dtype in ((points, "<f8"), (faces, "<i8")):
        array = np.ascontiguousarray(data, dtype=dtype)
        if dtype == "<f8":
            # Native coordinates can contain -0.0. The identity world transform
            # in the viewport yields +0.0 instead. Keep all nonzero bits exact.
            array = array + 0.0
        h.update(str(array.shape).encode())
        h.update(array)
    return h.hexdigest()


def ticket(kind, label, stamp, points, omitted=0):
    record = dict(版本=1, 类型=kind, 名称=label, 定位指纹=stamp, 点号=points, 省略=omitted)
    return dict(**record, 校验=sha256(canonical(record).encode()).hexdigest())


def unpack(report, number, points, faces):
    check(type(report) is dict and type(number) is int, "需要选区报告")
    records = report.get("选区", [report])
    check(type(records) is list and 1 <= number <= len(records), "没有这个序号的可定位区域")
    obj = records[number - 1]
    check(
        type(obj) is dict and set(obj) == {"版本", "类型", "名称", "定位指纹", "点号", "省略", "校验"},
        "选区记录格式无效",
    )
    values = dict(obj)
    digest = values.pop("校验")
    check(
        type(obj["版本"]) is int
        and obj["版本"] == 1
        and obj["类型"]
        in (
            "格纹",
            "动作峰边",
            "动作峰点",
            "面角疑点",
            "细检",
            "测站缺测",
            "截面测站",
            "中断止边",
            "折返面点",
            "必留中点",
            "过渡中点",
            "回传超差",
            "回传保护",
            "保护失准",
            "回传峰点",
            "动作误带",
            "静区偏移",
            "笔外偏移",
            "保护偏移",
            "笔迹残差",
            "求值超差",
            "邻件偏移",
        )
        and type(obj["名称"]) is str
        and obj["名称"].isprintable()
        and 0 < len(obj["名称"]) <= 240
        and type(obj["省略"]) is int
        and 0 <= obj["省略"] <= len(points),
        "选区类型、标签或数量无效",
    )
    ids = obj["点号"]
    check(
        type(ids) is list
        and 0 < len(ids) <= 1024
        and all(type(i) is int and 0 <= i < len(points) for i in ids)
        and len(set(ids)) == len(ids),
        "选区点号无效或重复",
    )
    check(digest == sha256(canonical(values).encode()).hexdigest(), "选区校验失败")
    check(surface_id(points, faces) == obj["定位指纹"], "选区已过期，请恢复原求值面或重新检查")
    return obj


def pose_tickets(report):
    out = []

    def add(kind, label, name, r):
        if r["超差点"]:
            out.append(ticket(kind, label, report["静止指纹"][name], r["点号"], r["省略"]))

    peak = report.get("扫段", {}).get("折角差度")
    if peak and peak["峰边点号"]:
        name = report["部件"]
        out.append(
            ticket(
                "动作峰边", peak["姿势"]["名称"] + " · " + name, report["静止指纹"][name], peak["峰边点号"]
            )
        )
    for r in report["误带"]:
        add("动作误带", r["部件"] + " · " + r["形态"], r["部件"], r)
    for row in report["分档"]:
        for name, data in row.get("面角", {}).items():
            if data.get("点号"):
                out.append(ticket("面角疑点", row["名称"] + " · " + name, report["静止指纹"][name],
                                  data["点号"], data["省略点数"]))
        measured = row.get("试笔", {})
        for key, kind in (
            ("无笔静区", "静区偏移"),
            ("有笔静区", "静区偏移"),
            ("笔外", "笔外偏移"),
            ("保护", "保护偏移"),
            ("笔迹残差", "笔迹残差"),
        ):
            if measured:
                add(kind, row["名称"] + " · " + key, report["部件"], measured[key])
        for name, data in row.get("静区超差", {}).items():
            if name != report.get("部件"):
                add("静区偏移", row["名称"] + " · " + name, name, data)
        for name, data in row.get("求值超差", {}).items():
            add("求值超差", row["名称"] + " · " + name, name, data)
        for name, data in measured.get("邻件偏移", {}).items():
            add("邻件偏移", row["名称"] + " · " + name, name, data)
    return out
