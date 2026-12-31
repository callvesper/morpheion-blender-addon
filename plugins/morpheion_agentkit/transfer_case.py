# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Curtain, weighted strip and an independent guard on an empty stage."""

import numpy as np

from .orn_mount import hinge
from .transfer import knot


def example(mode="径向"):
    key = "衣件 · 短帘"
    path = []
    root = [0, 0, 146]
    for t, degree, lift in [
        (1, 0, 0),
        (4.5, 3.2, 4.5),
        (8.25, -5.8, 12.0),
        (10, 4.2, 8.0),
        (14, -2.7, 3.0),
        (17, 0.0, 0.0),
    ]:
        old = hinge(np.array(root), [1.0, 0.0, 0.0], degree * 0.22)
        new = hinge(np.array(root), [1.0, 0.0, 0.0], degree)
        axis = [0.0, 0.0, -1.0] if mode == "轴向" else [1.0, 0.0, 0.0]
        path.append(knot(t, root, axis, old, new, [0.0, 0.0, -63.0], [lift, -0.64 * lift, 0.25 * lift]))
    spec = dict(
        名称="悬帘转移",
        成员=[key, "侧压条"],
        邻件=["横梁"],
        方式=mode,
        作用段mm=([118, 238] if mode == "球面" else [60, 192]),
        远端段mm=[225, 365],
        轨迹=path,
        时段=[[1, 17, 2], [7, 9, 4]],
        限移mm=47,
        主伸缩范围=[0.63, 1.47],
        单位帧限移mm=38,
        守点={key: list(range(29))},
    )
    return dict(对象=key, 配方=spec)


def build(c):
    import bpy

    from . import hem_case, hem_scene
    from .interpose_case import box
    from .lock_mesh import bake

    obj = hem_case.scene(c)
    hem_scene.evaluate(c, obj, hem_case.example()["配方"], install=True)
    trim, p = box(c, "侧压条", [-177, 0, -46], [9, 5, 62])
    seq = []
    for t in np.linspace(0, 1, 17):
        v = np.sin(np.pi * t * 2.0)
        seq.append(p + [v * 8, v * 22, 5 * v])
    bake(trim, np.array(seq), 1000.0)
    guard, _ = box(c, "横梁", [0, 0, 177], [190, 10, 9])
    guard.color = (0.26, 0.29, 0.31, 1.0)
    obj.color = (0.14, 0.47, 0.65, 1.0)
    trim.color = (0.66, 0.22, 0.07, 1.0)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    c.view_layer.objects.active = obj
    c.scene.frame_set(1)
    return obj
