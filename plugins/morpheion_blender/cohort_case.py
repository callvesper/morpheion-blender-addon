# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Regression bench. Correcting only the lid transfers a collision to its moving badge."""

import numpy as np

from .flow_grid import apply
from .orn_mount import hinge


def example():
    g = dict(
        名称="折页组",
        参照=["转门"],
        随行=["铭牌", "引导轴"],
        骨架="摆轴",
        骨名="FKO_圆轴",
        时段=[[1, 3, 8]],
        拟合容差mm=2.2,
        角限度=10.0,
        限移mm=20.0,
    )
    return dict(名称="带铭牌转门", 组=[g])


def build(c):
    import bpy

    from .interpose_case import box
    from .lock_mesh import bake
    from .orn_rig import channels

    s = c.scene
    s.frame_start = 1
    s.frame_end = 3
    s.unit_settings.scale_length = 1.0
    arm = bpy.data.armatures.new("摆轴")
    rig = bpy.data.objects.new("摆轴", arm)
    s.collection.objects.link(rig)
    c.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for k in ("圆轴", "标轴"):
            b = arm.edit_bones.new("FKO_" + k)
            b.head = (0.0, 0.0, 0.0)
            b.tail = (0.0, 0.02, 0.0)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    motion = np.array([hinge(np.zeros(3), [0.0, 0.0, 1.0], a) for a in (-35.0, 35.0, -35.0)])
    # Independent z motion on the badge survives installation of the shared rigid correction.
    carrier = np.repeat(np.eye(4)[None], 3, axis=0)
    carrier[1, 2, 3] = 1.7
    channels(
        rig,
        {k: ([0.0, 0.0, 0.0], [0.0, 20.0, 0.0], None) for k in ("圆轴", "标轴")},
        {"圆轴": motion, "标轴": carrier},
        1000.0,
    )
    rig.select_set(False)
    rig.hide_set(True)
    door, p = box(c, "转门", [87.0, 0.0, 0.5], [5.0, 9.0, 4.0])
    badge, q = box(c, "铭牌", [100.5, 0.5, 1.0], [3.4, 6.0, 2.0])
    box(c, "销座", [71.0, 0.0, -1.0], [3.0, 4.0, 8.0])
    axis = np.array([[100.5, 0.0, -1.0], [100.5, 0.0, 3.0]])
    mesh = bpy.data.meshes.new("引导轴")
    mesh.from_pydata((axis / 1000).tolist(), [[0, 1]], [])
    mesh.update()
    guide = bpy.data.objects.new("引导轴", mesh)
    c.scene.collection.objects.link(guide)
    guide.hide_render = True
    guide.hide_set(True)
    for o, base in [(door, p), (badge, q), (guide, axis)]:
        bake(o, np.array([apply(m, base) for m in motion]), 1000.0)
        if o != door:
            g = o.vertex_groups.new(name="FKO_标轴")
            g.add(list(range(len(base))), 1.0, "REPLACE")
            o.modifiers.new("铭牌独立活动", "ARMATURE").object = rig
    door.select_set(True)
    badge.select_set(True)
    c.view_layer.objects.active = door
    c.scene.frame_set(1, subframe=0.375)
    return dict(转门=door, 铭牌=badge, 引导轴=guide, 摆轴=rig)


def contact(c, objects):
    from .contact_scene import native

    group = {k: objects[k] for k in ("转门", "铭牌")}
    group["销座"] = c.scene.objects["销座"]
    report = native(c, group, dict(时段=[[1, 3, 16]])).inspect()
    pairs = sorted({tuple(q["对象"]) for r in report["逐帧"] for q in r["位置"]})
    return dict(**report["统计"], 涉及配对=[list(x) for x in pairs])
