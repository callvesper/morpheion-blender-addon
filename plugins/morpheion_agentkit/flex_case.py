# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Reusable off-axis skin trials; no scene or role lookup."""

import numpy as np

from .bend_case import Case, turn
from .bend_case import example as two_bones
from .core import check
from .flex_arc import Series
from .flex_plan import Study, plan
from .hinge_case import tapered

RADII = {"弯膝": 18.0, "屈肘": 11.0, "屈踝": 15.0, "斜指节": 7.3}


def patch(name, proximal, distal, center, shaft, inside, r, angle):
    from .routes import number

    r = number(r, 0.02, 1.0e4, "参考半径")
    a = number(angle, 1.0, 155.0, "弯角")
    lift = 1.0 - float(np.cos(np.deg2rad(a * 0.5)))
    levels = [
        [-4.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-3.0, 0.042, 0.037, 0.035, 0.02, 0.04, 0.03],
        [-1.65, 0.075, 0.073, 0.049, 0.04, 0.12, 0.07],
        [-0.65, 0.07, 0.065, 0.066, 0.075, 0.63, 0.22],
        [0.0, 0.065, 0.066, 0.064, 0.09, 1.06, 0.42],
        [0.72, 0.073, 0.066, 0.071, 0.074, 0.67, 0.30],
        [1.58, 0.08, 0.069, 0.09, 0.052, 0.22, 0.12],
        [3.0, 0.042, 0.032, 0.04, 0.025, 0.04, 0.03],
        [4.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    table = np.asarray(levels) * r
    table[:, 4:] *= lift
    return dict(
        名称=name,
        近端骨=proximal,
        远端骨=distal,
        中心mm=list(center),
        骨向=list(shaft),
        弯向=list(inside),
        核心mm=r,
        轮廓mm=table.tolist(),
        弯角=a,
        过渡mm=r * 2.7,
        层距mm=r * 0.56,
        滑移mm=[r * 0.073, r * 0.031],
        测站mm=[r * j for j in (-2.0, -0.85, 0.0, 0.85, 2.0)],
        局部垫=[[-0.45 * r, 0.82 * r, 0.65, 0.40, -0.62, 0.46, 0.07 * r]],
        限移mm=r * 0.82,
    )


def example(kind="弯膝"):
    check(kind in RADII, "请选择弯膝、屈肘、屈踝或斜指节")
    mat = tapered() if kind == "斜指节" else two_bones(kind)
    spec = mat["参数"]
    arc = patch(
        "关节试片",
        "近端",
        "远端",
        spec["中心mm"],
        spec["骨向"],
        spec["弯向"],
        RADII[kind],
        max(mat["弯角度"]),
    )
    arc.update(保护组="保护材料", 影响组="作用材料")
    doc = dict(
        名称="屈伸截面",
        关节=[arc],
        应变=dict(迭代=28, 下限=0.58, 上限=1.54, 保持=0.015, 限移mm=RADII[kind] * 0.25, 法向=0.025),
        材料误差mm=0.001,
    )
    return dict(试片=mat, 对象=kind, 配方=doc)


def linked(spec):
    """Attach a calibrated two-link example without any dependence on a production armature."""
    from copy import deepcopy

    from .flex_link import RollingPair, axis_rotation, packet

    kit = deepcopy(spec)
    trial = Case(kit["试片"])
    radius = RADII[kit["对象"]]
    doc = kit["配方"]
    cfg = doc["关节"][0]
    if kit["对象"] == "斜指节":
        cfg["轴线偏移mm"] = [[-radius, 0., 0.], [0., 0.1, -0.2],
                           [1.5 * radius, 0., 0.25], [3. * radius, 0., 0.]]
    centre = trial.center
    shaft = np.asarray(cfg["骨向"])
    shaft = shaft / np.linalg.norm(shaft)
    limit = float(max(trial.angles))
    rows = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.28 * limit, 0.35, -2.8, 0.034 * radius, 0.005 * radius],
        [0.62 * limit, 1.7, -2.4, 0.084 * radius, 0.006 * radius],
        [limit, 2.1, -1.8, 0.122 * radius, 0.0],
    ]
    pair = RollingPair(
        (centre - shaft * radius * 5).tolist(),
        centre.tolist(),
        (centre + shaft * radius * 5).tolist(),
        cfg["骨向"],
        cfg["弯向"],
        rows,
    )
    ticks = np.arange(1.0, len(trial.angles) + 0.1, 0.5)
    data = {"近端": [], "远端": []}
    for t in ticks:
        angle = float(np.interp(t, np.arange(1.0, len(trial.angles) + 1), trial.angles))
        root = axis_rotation(2, 1.6 * angle / limit)
        a, b = pair.forward(pair.root.tolist(), root, angle)
        data["近端"].append(a)
        data["远端"].append(b)
    cfg.update(
        关节误差mm=0.13 * radius,
        外托轨=[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [limit, 0.64 * limit, 0.018 * radius, 0.03 * radius, 0.02 * radius, 0.013 * radius],
        ],
    )
    doc["运动轨"] = packet(
        ticks,
        data,
        split="近端",
        source="独立试片的合成控制表",
        limits=[dict(近端骨="近端", 远端骨="远端", 中心mm=centre.tolist(), 限移mm=0.13 * radius)],
        max_turn=52.0,
        max_step=180.0,
    )
    doc["跨区应变"] = [
        dict(
            名称="跨段",
            中心mm=centre.tolist(),
            半宽mm=[3 * radius] * 3,
            缓冲mm=[radius] * 3,
            保护组="保护材料",
            应变=dict(下限=0.60, 上限=1.58, 迭代=8, 保持=0.01, 法向=0.05, 限移mm=0.05 * radius),
        )
    ]
    doc["形态预算"] = 64
    return kit


def study(raw, detail=False):
    check(type(raw) is dict and set(raw) == {"试片", "对象", "配方"}, "需要显式指定试片和配方")
    source = Case(raw["试片"])
    check(source.spec["名称"] == raw["对象"], "试片名与对象不符")
    lock = np.zeros(len(source.p))
    lock[source.frozen] = 1.0
    doc = plan(raw["配方"])
    groups = {"保护材料": lock, "作用材料": source.influence}
    chain = Series(
        source.p, source.f, doc["关节"], groups=groups, strain=doc["应变"], regions=doc.get("跨区应变")
    )
    if "运动轨" in doc:
        from .flex_link import unpack

        tracks = unpack(doc["运动轨"])
        stamps = doc["运动轨"]["时刻"]
        check(
            set(tracks) == {"近端", "远端"} and stamps[0] == 1 and stamps[-1] == len(source.angles),
            "试片需覆盖近端和远端的完整运动",
        )
    frames = range(1, len(source.angles) + 1)
    from .flex_plan import sample_frames

    idle, times = sample_frames(doc, frames)
    check(abs(source.angles[idle - 1]) < 1.0e-6, "静帧需要绑定姿势")
    gauge = Study(chain, doc, times)
    rows = []
    for t, angle in enumerate(source.angles, 1):
        x = turn(source.center, source.axis, angle)
        p = source.p
        live = p + source.w[:, None] * (p @ x[:3, :3].T + x[:3, 3] - p)
        old = live
        base = {"近端": np.eye(4), "远端": x}
        pose = base
        if "运动轨" in doc:
            pose = {k: v[stamps.index(t)] for k, v in tracks.items()}
            pp = [p @ pose[k][:3, :3].T + pose[k][:3, 3] for k in ("近端", "远端")]
            live = pp[0] + source.w[:, None] * (pp[1] - pp[0])
        q, poses = chain.solve(live, pose)
        check(
            np.array_equal(q[chain.frozen], live[chain.frozen])
            and np.array_equal(q[source.frozen], live[source.frozen]),
            "试片保护点变化",
        )
        gauge.read(t, old, q, poses, source=base)
        if "运动轨" in doc and t + 0.5 in stamps:
            half = {k: v[stamps.index(t + 0.5)] for k, v in tracks.items()}
            a, b = (p @ half[k][:3, :3].T + half[k][:3, 3] for k in ("近端", "远端"))
            y, _ = chain.solve(a + source.w[:, None] * (b - a), half)
            gauge.sample_area(t + 0.5, y)
        rows.append(q)
    return dict(
        gauge.result(detail),
        首尾一致=bool(np.max(np.abs(rows[0] - rows[-1])) < 1.0e-6),
        保护峰差mm=0.0,
        对象=raw["对象"],
    )
