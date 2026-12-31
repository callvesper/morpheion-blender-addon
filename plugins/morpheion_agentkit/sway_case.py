# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Independent cantilever strip with a nearby fixed rail."""

import numpy as np

from .orn_mount import hinge


def example():
    spec = dict(
        名称="弹性片",
        成员=["薄片"],
        邻件=["横挡"],
        方式="轴向",
        作用段mm=[43.0, 308.0],
        柔摆=dict(
            骨架="试架",
            骨名="FKO_摆杆",
            静锚mm=[0, 0, 158],
            静梢mm=[0, 0, -150],
            静轴=[0, 0, -1],
            信号时段=[1, 33, 2],
            频率Hz=3.1,
            阻尼比=0.74,
            响应倍数=0.57,
            限幅mm=38.0,
            缓冲Hz=3.3,
            缓冲阻尼比=0.79,
            收束帧=4,
        ),
        时段=[[1, 33, 2], [8, 11, 4]],
        限移mm=40.0,
        主伸缩范围=[0.63, 1.37],
        单位帧限移mm=24.0,
        守点={"薄片": list(range(33))},
    )
    return dict(对象="薄片", 配方=spec)


def track(times):
    phase = (np.asarray(times) - 1.0) / 32.0
    angle = np.sin(phase * 4 * np.pi) * np.sin(phase * np.pi) ** 2 * 16.0
    return np.array([hinge(np.array([0, 0, 158.0]), [0.0, 1.0, 0.0], a) for a in angle])


def build(c):
    import bpy

    from .cloth_pattern import quads
    from .interpose_case import box
    from .orn_rig import channels

    c.scene.unit_settings.scale_length = 1.0
    c.scene.frame_start = 1
    c.scene.frame_end = 33
    c.scene.render.fps = 24
    c.scene.render.fps_base = 1.0
    arm = bpy.data.armatures.new("枢轴")
    rig = bpy.data.objects.new("试架", arm)
    c.scene.collection.objects.link(rig)
    c.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        b = arm.edit_bones.new("FKO_摆杆")
        b.head = (0.0, 0.0, 0.158)
        b.tail = (0.0, 0.0, -0.15)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    channels(
        rig,
        {"摆杆": ([0.0, 0.0, 158.0], [0.0, 0.0, -150.0], None)},
        {"摆杆": track(np.arange(1, 34))},
        1000.0,
    )
    rig.select_set(False)
    rig.hide_set(True)
    n, m = 33, 11
    v, x = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1.0, 1.0, m), indexing="ij")
    points = np.stack(
        [(36.0 + 26.0 * v) * x, 5.0 * v * np.cos(x * np.pi), 158.0 - 308.0 * v], axis=-1
    ).reshape(-1, 3)
    data = bpy.data.meshes.new("随动三角网")
    data.from_pydata((points / 1000.0).tolist(), [], quads(np.arange(n * m).reshape(n, m)).tolist())
    data.update()
    o = bpy.data.objects.new("薄片", data)
    c.scene.collection.objects.link(o)
    g = o.vertex_groups.new(name="FKO_摆杆")
    g.add(list(range(len(points))), 1.0, "REPLACE")
    o.modifiers.new("试架", "ARMATURE").object = rig
    o.color = (0.17, 0.58, 0.42, 1.0)
    rail, _ = box(c, "横挡", [0.0, 0.0, 179.0], [125.0, 14.0, 8.0])
    rail.color = (0.71, 0.24, 0.12, 1.0)
    c.view_layer.objects.active = o
    o.select_set(True)
    c.scene.frame_set(1)
    return o, rig, rail
