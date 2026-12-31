# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Fold a fully replayed stroke stack into one independent indexed trial mesh."""

import numpy as np

from .atelier import component
from .core import check
from .function_mesh import pack, unpack, check_quads
from .loft import build
from .pose import stamp, plan
from .profile_stroke import swept
from .series import Stack


def imprint(doc, control, ops, part=None):
    plan(doc, control)
    name = control["主件"] if part is None else part
    item = component(doc, name)
    shape = item["形体"]
    mesh = build(shape)[0]
    source = shape["函数面"]
    info, p, faces, uv = unpack(source, corners=True)
    check(np.array_equal(p, mesh["v"]), "直建源坐标与笔序基准不同")
    log = Stack(mesh).apply(ops)
    q = log.mesh["v"].copy()
    ids = np.flatnonzero(np.any(q != p, axis=1))
    check(len(ids) > 0, "定形后没有变化")
    check_quads(q, faces[faces[:, 0] == 4, 1:])
    steps = len(log.past)
    pens = [e["pen"] for e in log.effective]
    for i, event in enumerate(log.effective, 1):
        audit = event["row"]["复查"]
        check(not audit["提示"], f"第 {i} 笔需要复查 " + "、".join(audit["提示"]))
        check(
            all(np.array_equal(q[k], event["goals"][k]) for k in event["pins"]),
            f"后笔移动了第 {i} 笔的保护点",
        )
    log.seek(0)
    check(np.array_equal(log.mesh["v"], p), "笔序撤回不一致")
    log.seek(steps)
    check(np.array_equal(log.mesh["v"], q), "笔序恢复不一致")
    replay = Stack(mesh).apply(pens)
    check(np.array_equal(replay.mesh["v"], q), "定形笔序复算有差异")
    net, swept_volume = swept(p, q, mesh["f"])
    data = (
        np.ascontiguousarray(q, "<f8").tobytes() + faces.tobytes() + (b"" if uv is None else uv.tobytes())
    )
    parent = stamp(dict(直建=source["摘要"], 笔序=pens))
    updated = pack(dict(info, 源摘要=parent), data)
    _, readback, index, texture = unpack(updated, corners=True)
    check(
        np.array_equal(readback, q)
        and np.array_equal(index, faces)
        and (
            (texture is None and uv is None)
            or (texture is not None and uv is not None and texture.tobytes() == uv.tobytes())
        ),
        "定形回读时坐标、面或角点 UV 变化",
    )
    result = dict(
        doc, 部件=[dict(r, 形体=dict(函数面=updated)) if r["名称"] == name else r for r in doc["部件"]]
    )
    fresh = dict(control, 来源=stamp(result))
    plan(result, fresh)
    note = dict(
        部件=name,
        影响点=len(ids),
        原点数=len(p),
        保护区点数=len(p) - len(ids),
        面数=len(faces),
        角点UV数=0 if uv is None else len(uv),
        累计峰移mm=round(float(np.linalg.norm(q[ids] - p[ids], axis=1).max()), 8),
        净扫量mm3=round(net, 9),
        绝对扫量mm3=round(swept_volume, 9),
        操作数=len(ops),
        留笔=len(pens),
        重放一致=True,
        撤回恢复一致=True,
        面序与角点UV一致=True,
        形态位移不变=True,
        逐笔=[e["row"] for e in log.effective],
        重放笔=pens,
    )
    return result, fresh, ids.tolist(), note


def gauges(items, labels):
    """Select per-pose orthographic gauges. Static only unless explicitly requested."""
    if items is None:
        return {}
    check(type(items) is list and 1 <= len(items) <= 24, "定形轮廓需要 1–24 个标尺")
    names = set()
    result = {}
    for item in items:
        check(
            type(item) is dict
            and type(item.get("名称")) is str
            and 0 < len(item["名称"]) <= 48
            and item["名称"] not in names,
            "轮廓标尺名称无效或重复",
        )
        names.add(item["名称"])
        spec = item.copy()
        poses = spec.pop("姿势", ["静止"])
        check(
            type(poses) is list
            and poses
            and all(type(k) is str and k in labels for k in poses)
            and len(poses) == len(set(poses)),
            "轮廓姿势无效或重复",
        )
        check(type(spec.get("行")) is list and 1 <= len(spec["行"]) <= 512, "轮廓标尺需要 1–512 个采样行")
        for pose in poses:
            result.setdefault(pose, []).append(spec)
    check(
        sum(len(s["行"]) for group in result.values() for s in group) <= 2048,
        "定形轮廓超过 2048 行，请拆分",
    )
    return result


def profiles(p, f, specs):
    from .silhouette import gap_profile, measure, turns
    from .routes import number

    out = {}
    for spec in specs:
        rows = measure(p, f, spec)
        data = dict(
            缺测行=[r["行"] for r in rows if r["横坐标px"] is None], 横坐标px=[r["横坐标px"] for r in rows]
        )
        if "限移mm" in spec:
            data["限移mm"] = number(spec["限移mm"], 0, 1.0e6, "轮廓限移")
        data["像素每mm"] = spec.get("像素每mm", 1)
        if spec.get("读间隙"):
            data["间隙"] = gap_profile(rows, data["像素每mm"])
        if spec.get("读转角"):
            data["转角"] = turns(rows, spec.get("侧", "双"))
        out[spec["名称"]] = data
    return out


def difference(a, b):
    check(a.keys() == b.keys(), "轮廓读数不全")
    out = {}
    for name, prev in a.items():
        curr = b[name]
        bad = sorted(set(prev["缺测行"] + curr["缺测行"]))
        key = dict(缺测行=bad)
        if not bad:
            delta = np.array(curr["横坐标px"]) - np.array(prev["横坐标px"])
            peak = float(np.abs(delta).max() / curr["像素每mm"])
            key["峰移mm"] = round(peak, 7)
            if "限移mm" in curr:
                key["超限"] = peak > curr["限移mm"] + 1.0e-8
        if "转角" in prev:
            key.update(原转角=prev["转角"], 试转角=curr["转角"])
        if "间隙" in prev:
            key.update(原间隙=prev["间隙"], 试间隙=curr["间隙"])
        out[name] = key
    return out
