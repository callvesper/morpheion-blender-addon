# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Profile controls in world mm, with a swept-volume budget on the changed triangles."""

import numpy as np
from .core import check
from .routes import number, vec


def axis(v):
    d = np.asarray(vec(v, 3, 1e6, "方向"))
    length = np.linalg.norm(d)
    check(length > 1e-9, "方向不能为零")
    return d / length


def expand(mesh, request):
    if "塑形" not in request:
        return request
    spec = request.pop("塑形")
    check(type(spec) is dict and "控点" not in request, "塑形与直接控点二选一")
    kind = spec.get("方式")
    ids = spec.get("点号")
    check(
        type(ids) is list
        and 2 <= len(ids) <= 16
        and all(type(i) is int and 0 <= i < len(mesh["v"]) for i in ids)
        and len(set(ids)) == len(ids),
        "塑形需要 2–16 个不同材料点",
    )
    p = mesh["v"][ids]
    keys = set(spec) - {"方式", "点号"}
    if kind == "曲线":
        check(keys in ({"推量"}, {"推量", "方向"}), "曲线用起、中、末三段推量，可指定方向")
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        check(np.all(np.diff(arc) > 1e-8), "曲线路径退化")
        a, b, c = vec(spec["推量"], 3, 3, "推量")
        t = arc / arc[-1]
        height = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
        if "方向" not in spec:
            request["控点"] = [dict(定位=i, 法向=float(h)) for i, h in zip(ids, height)]
            return request
        delta = height[:, None] * axis(spec["方向"])
    else:
        check(kind in ("截面", "定向") and keys == {"中心", "方向", "比例"}, "截面或定向需要中心、方向和比例")
        rel = p - np.array(vec(spec["中心"], 3, 1e6, "中心"))
        d = axis(spec["方向"])
        along = (rel @ d)[:, None] * d
        delta = (rel - along if kind == "截面" else along) * (number(spec["比例"], 0.1, 2, "比例") - 1)
    request["控点"] = [dict(定位=i, 位移=v.tolist()) for i, v in zip(ids, delta)]
    return request


def swept(p, q, f):
    # The oriented area is quadratic in time. Simpson integration is exact
    # for linear vertex paths, including patches with stationary borders.
    v = (q - p)[f].mean(1)

    def flux(x):
        a, b, c = x[f].transpose(1, 0, 2)
        return np.einsum("ij,ij->i", np.cross(b - a, c - a), v)

    values = (flux(p) + 4 * flux((p + q) * 0.5) + flux(q)) / 12
    return float(values.sum()), float(np.abs(values).sum())
