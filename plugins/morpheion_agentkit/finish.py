# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Validated local repairs. Every material displacement is recomputed at replay."""

from copy import deepcopy
from hashlib import sha256
import numpy as np

from .core import check
from .function_mesh import check_quads
from .jet import ease
from .micro import build, compensate
from .landform import Patch
from .profile_stroke import swept
from .routes import canonical, number
from .strain import Meter
from .surface import mesh_key


def signature(request, ix, p, q):
    h = sha256(canonical(request).encode())
    h.update(np.ascontiguousarray(ix, dtype="<i8"))
    h.update(np.rint((q - p) * 1e7).astype("<i8"))
    return h.hexdigest()


def guard(patch, pins):
    within = patch.distance / patch.radius
    weight = 1 - ease((within - 0.4) / 0.6)
    weight[patch.bad] = 0.0
    # Taper at the open rim and the facing cutoff as well as at the brush rim.
    a, b = patch.edges.T
    border = patch.sheet[a] != patch.sheet[b]
    weight[patch.edges[border].ravel()] = 0.0
    mask = np.isin(patch.ix, pins) & patch.sheet
    for point in patch.p[mask]:
        weight *= ease(np.linalg.norm(patch.p - point, axis=1) / (0.23 * patch.radius))
    return weight


def finish(mesh, spec):
    raw = deepcopy(spec)
    replay = "精修笔" in raw
    if replay:
        check(set(raw) == {"精修笔"} and type(raw["精修笔"]) is dict, "精修重放笔格式无效")
        data = raw["精修笔"]
        check(
            set(data) == {"版本", "网格指纹", "请求", "位移摘要"}
            and type(data["版本"]) is int
            and data["版本"] == 1
            and data["网格指纹"] == mesh_key(mesh),
            "精修笔已过期或版本错误",
        )
        raw = data["请求"]
    ribbon = type(raw) is dict and raw.get("精修") == "曲带"
    depth = type(raw) is dict and raw.get("精修") == "散点纵深"
    fields = {"精修", "定位", "半径", "横向", "强度", "限移", "保护", "保持体量", "补量mm3"}
    if depth:
        fields = fields.difference({"横向", "补量mm3"}).union({"深度场", "保护缓冲mm", "补偿带"})
    if ribbon:
        fields = fields.difference({"补量mm3"}).union({"带宽", "平顺尺度"})
    check(
        type(raw) is dict and {"精修", "定位", "半径"} <= set(raw) <= fields,
        "精修笔需要方式、定位与半径",
    )
    mode = raw["精修"]
    preserve = raw.get("保持体量", False)
    check(type(preserve) is bool, "保持体量用布尔值")
    k = raw["定位"]
    patch = Patch(mesh, k, raw["半径"])
    amount = number(raw.get("强度", 1.0), 0.001, 1.0, "强度")
    limit = number(raw.get("限移", 1.0), 1e-5, 3.0, "限移")
    pins = raw.get("保护", [])
    check(
        type(pins) is list
        and len(pins) <= 32
        and all(type(i) is int and 0 <= i < len(mesh["v"]) for i in pins)
        and len(set(pins)) == len(pins)
        and (depth or k not in pins),
        "保护点号无效或与中心重复",
    )
    weight = None if depth else guard(patch, pins)
    p = patch.p
    if depth:
        from .local_depth import field_stroke, compensation

        check(preserve or "补偿带" not in raw, "补偿带需要开启保持体量")
        weight, delta, field, extra = field_stroke(patch, raw, pins)
        if preserve:
            delta, direction, ring = compensation(raw, patch, weight, field, delta)
            extra["补偿点数"] = int((ring > 0).sum())
        bridge = None
    elif ribbon:
        from .ribbon import Ribbon

        strip = Ribbon(patch, raw)
        baseline = strip.metrics(p)
        weight *= strip.envelope()
        delta = strip.displacement() * weight[:, None]
        bridge = None
        extra = dict(横向=strip.frame[0].round(8).tolist(), 曲带前=baseline)
    else:
        delta, bridge, extra = build(patch, weight, raw)
    peak = float(np.linalg.norm(delta, axis=1).max(initial=0.0))
    check(peak * amount > 1.0e-6, "本笔没有可测位移")
    meter = Meter(p, patch.f)
    gain = min(amount, limit / peak)
    reasons = []
    if bridge is not None:
        baseline = bridge.metrics(p)
        check(not baseline["两侧缺测"], "中心两侧采样不足")
    if preserve and not depth:
        ring = weight * (patch.d / patch.radius) ** 2
        direction = ring[:, None] * patch.n
        check(ring.sum() > 0.01, "没有补偿外圈")
    for _ in range(10):
        q = p + gain * delta
        if mode == "体量补偿":
            check(gain == 1, "补量超限，请扩大半径或减少补量")
        if preserve:
            q = compensate(p, patch.f, q, direction, 0.0)
        actual_peak = float(np.linalg.norm(q - p, axis=1).max())
        moved = (q != p).any(1)
        check(moved.any() and peak * gain > 1.0e-6, "许可范围内位移过小")
        row, _ = meter.measure(q, actual_peak, np.pi * patch.radius**2, patch.ix)
        fail = list(row["超限"])
        if mode in ("抚平", "顺接", "填沟", "削峰", "曲带", "散点纵深") and row["增角度"] > 3.0:
            fail.append("修平新增折角超过3度")
        if actual_peak > limit + 1e-8:
            fail.append("限移")
        if bridge is not None:
            second = bridge.metrics(q)
            if second["两侧缺测"] or second["内区均方根mm"] >= baseline["内区均方根mm"]:
                fail.append("目标区未改善")
        if ribbon:
            after = strip.metrics(q)
            extra["曲带后"] = after
            if after["变化率均方根"] >= baseline["变化率均方根"]:
                fail.append("剖面曲率变化率没有改善")
            if after["变化率峰值"] > baseline["变化率峰值"]:
                fail.append("剖面曲率变化率峰值增加")
        if not fail and "四边形" in mesh:
            actual = mesh["v"].copy()
            actual[patch.ix] = q
            try:
                check_quads(actual, mesh["四边形"])
            except ValueError:
                fail.append("四边形翻折")
        if not fail:
            break
        reasons.append(fail)
        gain *= 0.75
    else:
        raise ValueError("没有通过的精修强度，" + "、".join(reasons[-1]))
    check(np.array_equal(p[weight == 0], q[weight == 0]), "静区或保护点移动")
    row.update(
        精修=mode, 实用强度=round(gain, 8), 请求强度=amount, 试降原因=reasons, 保持体量=preserve, **extra
    )
    if bridge is not None:
        row.update(
            横向=bridge.frame[0].round(7).tolist(), 侧面样本=bridge.sides, 顺接前=baseline, 顺接后=second
        )
        if bridge.fold is not None:
            _, angle, offset, ratio = bridge.fold
            row.update(
                短折顺接=dict(
                    折线偏置mm=round(float(offset * patch.radius), 7),
                    横向=(np.cos(angle) * bridge.frame[0] + np.sin(angle) * bridge.frame[1])
                    .round(7)
                    .tolist(),
                    解释比=round(ratio, 6),
                )
            )
    digest = signature(raw, patch.ix, p, q)
    pen = dict(精修笔=dict(版本=1, 网格指纹=mesh_key(mesh), 请求=raw, 位移摘要=digest))
    if replay:
        check(pen == spec, "精修重放摘要变化")
    return patch, q, row, pen, [k], pins


def replay(mesh, spec):
    patch, q, row, pen, ids, pins = finish(mesh, spec)
    v = mesh["v"].copy()
    v[patch.ix] = q
    check(pen == spec, "精修配方需要完整重放笔")
    net, absolute = swept(patch.p, q, patch.f)
    return dict(
        质量=row,
        保护点=pins,
        净扫量mm3=round(net, 9),
        绝对扫量mm3=round(absolute, 9),
        控点=[dict(点=i, 实移mm=(v[i] - mesh["v"][i]).round(8).tolist(), 吸附距离mm=0.0) for i in ids],
    ), v
