# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""An indicator that passes a stop twice and loses a pin once. All four integer poses look safe."""

from .core import check

NAMES = ["探片", "止挡", "座", "扣"]


def example():
    return dict(时段=[[1, 4, 4]], 装配=[dict(名称="导销", 要求="必接", 配对=[[["扣", "轴头"], "座"]])])


def part(tag, center, radii):
    x, y, z = radii
    return dict(
        名=tag, 形="珠", 中心=center, 横轴=[x, 0.0, 0.0], 纵轴=[0.0, y, 0.0], 半厚=z, 环分=18, 纬分=10
    )


def move(o, keys):
    for frame, x, z in keys:
        o.location.x = x / 1000.0
        o.location.z = z / 1000.0
        o.keyframe_insert(data_path="location", frame=frame)
    for fc in o.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
        fc.update()


def bind(c, obj):
    import bpy
    import numpy as np

    from .orn_rig import channels

    arm = bpy.data.armatures.new("滑槽")
    rig = bpy.data.objects.new("滑槽", arm)
    c.scene.collection.objects.link(rig)
    c.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        b = arm.edit_bones.new("FKO_滑杆")
        b.head = (0.0, 0.0, 0.0)
        b.tail = (0.0, 0.02, 0.0)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    g = obj.vertex_groups.new(name="FKO_滑杆")
    g.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    d = obj.modifiers.new("探片驱动", "ARMATURE")
    d.object = rig
    m = np.repeat(np.eye(4)[None], 4, axis=0)
    m[:, 0, 3] = [-40, 40, -14, -40]
    channels(rig, {"滑杆": ([0.0, 0.0, 0.0], [0.0, 20.0, 0.0], None)}, {"滑杆": m}, 1000.0)
    rig.select_set(False)
    rig.hide_set(True)


def detour():
    return dict(
        名称="绕过止挡",
        帧率=24,
        起帧=1,
        信号=[0.0, 1.0, 1.0, 0.0],
        响应=[dict(骨名="FKO_滑杆", 支点mm=[0.0, 0.0, 0.0], 门限=[0.0, 1.0], 平移mm=[0.0, 40.0, 0.0])],
    )


def build(c):
    from . import orn_mesh

    specs = [
        [part("端头", [0, 1, 0], [5, 8, 6])],
        [part("挡头", [1.0, -0.2, 0.1], [4, 5, 12])],
        [part("联接孔", [0, 10, 36], [7, 8, 5])],
        [part("轴头", [0, 10, 41], [3, 5, 5]), part("末珠", [17, 10, 42], [3, 5, 3])],
    ]
    c.scene.frame_start = 1
    c.scene.frame_end = 4
    c.scene.unit_settings.scale_length = 1.0
    objects = {}
    for key, raw in zip(NAMES, specs, strict=True):
        o, _ = orn_mesh.build(c, dict(组名=key, 零件=raw))
        o.name = key
        check(o.name == key, "请使用空白场景")
        objects[key] = o
        o.select_set(True)
    c.scene.render.fps = 24
    c.scene.render.fps_base = 1.0
    bind(c, objects["探片"])
    for o in objects.values():
        o.select_set(True)
    c.view_layer.objects.active = objects["探片"]
    move(objects["扣"], [(1, 0, 0), (3, 0, 0), (3.25, 0, 16), (3.5, 0, 0), (4, 0, 0)])
    c.scene.frame_set(1, subframe=0.125)
    return objects


def dense(c):
    """24 disjoint upright triangles cut the same face. One pair per part."""
    import bpy

    items = {}

    def piece(name, v):
        m = bpy.data.meshes.new(name)
        m.from_pydata(v, [], [(0, 1, 2)])
        m.update()
        o = bpy.data.objects.new(name, m)
        c.scene.collection.objects.link(o)
        items[name] = o

    piece("底板", [(-0.2, -0.2, 0), (0.2, -0.2, 0), (0, 0.34, 0)])
    for i in range(24):
        y = (i - 11.5) * 0.007
        piece(f"栅{i + 1:02}", [(-0.01, y, -0.01), (0.01, y, -0.01), (0.002, y, 0.01)])
    return items
