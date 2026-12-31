# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A backing moving across a hemmed curtain and a second unselected support."""

import numpy as np

from .core import check


def example(motion=True, *, joined=False):
    spec = dict(
        名称="活动承托",
        裁片="前片",
        承载="移动球",
        邻件=["旁柱"],
        保护行=5,
        过渡行=3,
        点距mm=0.65,
        预留mm=1.15,
        主伸缩范围=[0.54, 1.7],
        半径mm=77.0,
        限移mm=34.0,
    )
    if motion:
        spec.update(时间半窗帧=2.45, 时段=[1, 17, 2], 加密时段=[[8, 10, 4]], 留键容差mm=0.017)
    if joined:
        spec.update(名称="双片短帘", 裁片="左片", 联片=["右片"])
    return dict(对象="衣件 · 短帘", 配方=spec)


def pattern(moving=True):
    from . import hem_case

    raw = hem_case.pattern(0.52 if moving else 0.0)
    src = raw["裁片"][0]
    grid = src["引导"]
    raw["裁片"] = [
        dict(src, 名称="左片", 引导=[r[:8] for r in grid]),
        dict(src, 名称="右片", 引导=[r[7:] for r in grid]),
    ]
    raw["缝合"] = [dict(甲=["左片", "右"], 乙=["右片", "左"])]
    return raw


def build(c, motion=True, hemmed=True, *, joined=False):
    import bpy

    from . import hem_case, hem_scene
    from .cloth import Cloth
    from .live import array

    if joined:
        from .cloth_mesh import build as cut
        from .lock_mesh import bake

        c.scene.frame_start = 1
        c.scene.frame_end = 17 if motion else 1
        c.scene.unit_settings.scale_length = 1.0
        raw = pattern(motion)
        cloth = Cloth(raw)
        o, _ = cut(c, raw)
        ids = cloth.idx["左片"]
        if motion:
            bake(o, hem_case.motion(cloth), 1000.0)
    else:
        o = hem_case.scene(c, motion)
        if hemmed:
            hem_scene.evaluate(c, o, hem_case.example(motion)["配方"], install=True)
        ids = Cloth(hem_case.pattern(0.52 if motion else 0.0)).idx["前片"]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=44, ring_count=24, radius=0.046)
    ball = c.active_object
    ball.name = "移动球"
    ball.color = (0.60, 0.26, 0.095, 1.0)
    o.color = (0.17, 0.43, 0.69, 1.0)
    for i in range(1, 18) if motion else [1]:
        c.scene.frame_set(i)
        p = array(o.evaluated_get(c.evaluated_depsgraph_get()).data.vertices, "co", 3)[ids]
        a = (i - 1.0) / 16 if motion else 0.5
        center = p[15, 14].astype(float)
        ball.location = center + np.array(
            [0.023 * np.sin(2.0 * np.pi * a), 0.057 - 0.021 * np.sin(np.pi * a) ** 2, 0]
        )
        if motion:
            ball.keyframe_insert(data_path="location", frame=i)
    if motion:
        for fc in ball.animation_data.action.fcurves:
            for pt in fc.keyframe_points:
                pt.interpolation = "LINEAR"
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32, radius=0.012, depth=0.196, location=(0.168, 0.02, -0.019)
    )
    column = c.active_object
    column.name = "旁柱"
    column.color = (0.31, 0.53, 0.31, 1.0)
    bpy.ops.object.select_all(action="DESELECT")
    c.view_layer.objects.active = o
    o.select_set(True)
    c.scene.frame_set(1)
    check(ball.name == "移动球" and o.name == "衣件 · 短帘" and column.name == "旁柱", "同名试件")
    return o, ball, column
