# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Batch projection of authored material handles on the original surface."""

from copy import deepcopy
import numpy as np

from .core import check
from .finish import signature
from .function_mesh import check_quads
from .strain import Meter, hinge_stencil
from .surface import mesh_key


def objective(p, f, active):
    ids, coeff = hinge_stencil(p, f, active.astype(float))
    check(len(ids) > 0, "没有可优化的内边")
    # For one triangle pair the stencil maps a displacement to its transverse
    # slope jump. Normalise each equation, then use a diagonal majorizer.
    length = np.linalg.norm(coeff, axis=1)
    coeff /= length[:, None]
    index = ids.ravel()
    diagonal = np.bincount(index, weights=(coeff**2).ravel(), minlength=len(p))

    def gradient(d, limit):
        jumps = np.einsum("ij,ijk->ik", coeff, d[ids])
        if limit is not None:
            # Penalise the excess slope first. Keep a small quadratic term
            # below the threshold to avoid a plateau of adjacent hinges.
            size = np.linalg.norm(jumps, axis=1) * length
            excess = np.maximum(0, 1 - np.deg2rad(limit) / np.maximum(size, 1e-12))
            jumps *= (0.015 + 0.985 * excess)[:, None]
        diff = coeff[:, :, None] * jumps[:, None, :]
        return np.column_stack(
            [np.bincount(index, weights=v, minlength=len(p)) for v in diff.reshape(-1, 3).T]
        )

    return gradient, diagonal


def optimize(mesh, history, preview):
    check(
        2 <= len(history) <= 16 and not any("联解笔" in e["pen"] for e in history),
        "联解需要 2–16 笔，不能嵌套",
    )
    check(
        not any(e["row"].get("保持体量") or e["row"].get("精修") == "体量补偿" for e in history),
        "联解无法保持指定体量，请在联解后补量",
    )
    ix = np.unique(np.concatenate([e["ix"] for e in history]))
    check(len(ix) <= 150000, "联解区域超过十五万点，拆开远隔的笔区")
    rev = np.full(len(mesh["v"]), -1)
    rev[ix] = np.arange(len(ix))
    f = rev[mesh["f"]]
    f = f[(f >= 0).all(1)]
    p = mesh["v"][ix]
    initial = preview[ix] - p
    active = np.zeros(len(ix), bool)
    amplitude = np.zeros(len(ix))
    goals = {}
    targets = set()
    pins = set()
    for entry in history:
        indices = rev[entry["ids"]]
        active[indices] = True
        amplitude[indices] += np.linalg.norm(entry["new"] - entry["old"], axis=1)
        targets.update(entry["targets"])
        pins.update(entry["pins"])
        for i, value in entry["goals"].items():
            check(
                i not in goals or np.linalg.norm(value - goals[i]) < 1e-8,
                f"点 {i} 有相互冲突的目标或保护，无法同时满足",
            )
            goals[i] = value
    fixed = sorted(goals)
    pos = rev[fixed]
    keep = pos >= 0
    pos = pos[keep]
    anchors = np.asarray([goals[i] for i in fixed])[keep]
    wanted = anchors - p[pos]
    error = float(np.linalg.norm(initial[pos] - wanted, axis=1).max())
    peak = max(
        float(np.linalg.norm(wanted, axis=1).max()),
        max(float(np.linalg.norm(e["new"] - e["old"], axis=1).max()) for e in history),
    )
    check(1e-7 < peak <= 3.000001, "联解目标越界")
    free = active.copy()
    free[pos] = False
    check(free.any(), "没有可优化的自由点")
    derivative, diag = objective(p, f, free)
    hard = initial.copy()
    hard[pos] = wanted
    # Bound the correction to its original support. A zero outside every
    # stroke or a material anchor is never a free degree of freedom.
    budget = (np.minimum(peak, 0.65 * amplitude + 0.04 * np.sqrt(peak * amplitude)))[:, None]

    def project(d):
        diff = d - initial
        v = initial + diff * np.minimum(
            1, budget / np.maximum(1e-12, np.linalg.norm(diff, axis=1, keepdims=True))
        )
        v *= np.minimum(1, peak / np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True)))
        v[~free] = hard[~free]
        return v

    meter = Meter(p, f)
    coverage = sum(np.pi * e["radius"] ** 2 * max(len(e["targets"]), 1) for e in history)
    start, _ = meter.measure(p + initial, peak, coverage, ix)
    chosen = None

    def test(d, penalty):
        nonlocal chosen
        q = p + d
        q[pos] = anchors
        row, _ = meter.measure(q, peak, coverage, ix)
        if row["超限"] or row["折角差度"] > max(3.0, start["折角差度"]):
            return
        if len(mesh.get("四边形", [])):
            points = mesh["v"].copy()
            points[ix] = q
            try:
                check_quads(points, mesh["四边形"])
            except ValueError:
                return
        drift = float(np.linalg.norm(q - preview[ix], axis=1).max())
        cost = row["代价"] + 0.15 * drift / peak
        if chosen is None or cost < chosen[0]:
            chosen = cost, q, dict(row, 保形系数=penalty, 最大调整mm=round(drift, 8))

    if error < 1e-9:
        test(initial, None)
    cutoff = max(0.15, min(1.8, start["折角差度"] * 0.75))
    for strength, cap in ((0.08, None), (0.012, None), (0.002, None), (0.00025, cutoff)):
        state = prev = project(hard)
        damping = strength * np.maximum(1.0, diag)[:, None]
        step = 1 / (4 * diag[:, None] + damping)
        for i in range(90):
            extrapolate = state + (i / (i + 3)) * (state - prev)
            grad = derivative(extrapolate, cap) + damping * (extrapolate - initial)
            prev, state = state, project(extrapolate - step * grad)
        test(state, strength)
    check(chosen is not None, "各档联解均超限，保留逐笔结果")
    _, q, result = chosen
    check(np.array_equal(q[pos], anchors) and np.array_equal(q[~active], p[~active]), "联解约束失效")
    check(result["保形系数"] is not None, "未找到优于原笔的联解，原序列未改动")
    ops = [deepcopy(e["pen"]) for e in history]
    pen = dict(联解笔=dict(版本=1, 网格指纹=mesh_key(mesh), 笔序=ops, 位移摘要=signature(ops, ix, p, q)))
    result.update(
        联解笔数=len(history),
        联解前折角差度=start["折角差度"],
        联解前曲率差每mm=start["曲率差每mm"],
        原目标误差mm=round(error, 9),
        最大目标误差mm=0.0,
        静区峰移mm=0.0,
    )
    moved = np.any(p != q, axis=1)
    ids = ix[moved]
    return dict(
        ix=ix,
        ids=ids,
        old=p[moved],
        new=q[moved],
        pen=pen,
        row=result,
        raw=pen,
        targets=sorted(targets),
        pins=sorted(pins),
        anchors=set(goals),
        goals=goals,
        radius=max(e["radius"] for e in history),
    )


def read(mesh, pen):
    from .series import Stack

    data = pen["联解笔"]
    check(
        set(pen) == {"联解笔"}
        and type(data) is dict
        and set(data) == {"版本", "网格指纹", "笔序", "位移摘要"}
        and type(data["版本"]) is int
        and data["版本"] == 1
        and mesh_key(mesh) == data["网格指纹"],
        "联解版本或网格指纹已变化",
    )
    parts = data["笔序"]
    check(
        type(parts) is list
        and 2 <= len(parts) <= 16
        and all(type(op) is dict and set(op) in ({"自适应"}, {"精修笔"}) for op in parts),
        "联解仅接受有序单笔重放",
    )
    stack = Stack(mesh).apply(parts)
    entry = optimize(mesh, stack.past, stack.mesh["v"])
    check(entry["pen"] == pen, "联解笔重放不一致")
    return entry


def replay(mesh, pen):
    entry = read(mesh, pen)
    v = mesh["v"].copy()
    v[entry["ids"]] = entry["new"]
    return dict(
        控点=[
            dict(点=i, 实移mm=(v[i] - mesh["v"][i]).round(8).tolist(), 吸附距离mm=0.0)
            for i in entry["targets"]
        ],
        保护点=entry["pins"],
        质量=entry["row"],
    ), v
