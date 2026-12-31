# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Two independent misses between absolute keys. A swinging shutter and a cloth cover."""

import numpy as np

from .flow_grid import apply
from .orn_mount import hinge


def example():
    return dict(
        名称="铰板与盖布",
        补样=[
            dict(
                对象="转板",
                承载="铰轴",
                方式="随骨",
                骨名="FKO_转轴",
                时段=[[1, 3, 8]],
                容差mm=0.18,
                限移mm=35.0,
            ),
            dict(
                对象="盖布",
                承载="托台",
                方式="随面",
                时段=[[1, 3, 4]],
                保护组="边排",
                近距mm=6.0,
                远距mm=22.0,
                同移层数=2,
                面距mm=0.5,
                扩散半径mm=14.0,
                避让限移mm=2.0,
                容差mm=0.2,
                限移mm=9.0,
            ),
        ],
    )


def box(c, key, center, radii):
    import bpy

    mesh = bpy.data.meshes.new(key)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    p = np.array([[x, y, z] for z in (0, 1) for x, y in corners])
    p = np.asarray(center) + (p * 2 - 1) * np.asarray(radii)
    f = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)]
    mesh.from_pydata((p / 1000.0).tolist(), [], f)
    mesh.update()
    obj = bpy.data.objects.new(key, mesh)
    c.scene.collection.objects.link(obj)
    return obj, p


def build(c):
    import bpy

    from . import cloth_mesh as cloth
    from .lock_mesh import bake
    from .orn_rig import channels

    c.scene.frame_start = 1
    c.scene.frame_end = 3
    c.scene.unit_settings.scale_length = 1.0
    arm = bpy.data.armatures.new("铰轴")
    rig = bpy.data.objects.new("铰轴", arm)
    c.scene.collection.objects.link(rig)
    c.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        b = arm.edit_bones.new("FKO_转轴")
        b.head = (0, 0, 0)
        b.tail = (0, 0.02, 0)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    origin = np.zeros(3)
    seq = np.array([hinge(origin, [0.0, 0.0, 1.0], x) for x in (-39.0, 39.0, -39.0)])
    channels(rig, {"转轴": ([0.0, 0.0, 0.0], [0.0, 20.0, 0.0], None)}, {"转轴": seq}, 1000.0)
    rig.select_set(False)
    rig.hide_set(True)
    door, p = box(c, "转板", [88.0, 0.0, 0.0], [8.0, 14.0, 3.0])
    bake(door, np.array([apply(m, p) for m in seq]), 1000.0)
    box(c, "止销", [67.0, 0.5, -1.0], [4.0, 4.0, 9.0])
    table, _ = box(c, "托台", [-61.0, 0.0, -9.0], [21.0, 24.0, 9.0])
    for t, h in [(1, 0.0), (1.5, 4.5), (2, 0.0), (2.5, 5.5), (3, 0.0)]:
        table.location.z = h / 1000.0
        table.keyframe_insert(data_path="location", frame=t)
    for fc in table.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
        fc.update()
    rows = [[[x, y, 3.0] for x in np.linspace(-100.0, -22.0, 7).tolist()] for y in [-12.0, -4.0, 4.0, 12.0]]
    item = dict(名称="盖布", 引导=rows, 固定行=1, 加密=[2, 4])
    spec = dict(名称="盖布", 厚度mm=0.5, 裁片=[item])
    fabric = cloth.Cloth(spec)
    cover, _ = cloth.build(c, spec)
    cover.name = "盖布"
    g = cover.vertex_groups.new(name="边排")
    ids = np.flatnonzero((fabric.skin[:, 0] <= -99.0) | (fabric.skin[:, 0] >= -23.0))
    g.add(ids.tolist(), 1.0, "REPLACE")
    bake(cover, np.repeat(fabric.skin[None], 3, axis=0), 1000.0)
    cover[cloth.CHECK] = cloth.status(cover)
    door.select_set(True)
    cover.select_set(True)
    c.view_layer.objects.active = cover
    c.scene.frame_set(1, subframe=0.25)
    return dict(盖布=cover, 转板=door, 托台=table, 铰轴=rig)


def collision(c, objects):
    from .contact_scene import native

    group = {k: o for k, o in objects.items() if o.type == "MESH"}
    group["止销"] = c.scene.objects["止销"]
    return native(c, group, dict(时段=[[1, 3, 16]])).inspect()
