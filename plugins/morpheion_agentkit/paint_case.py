# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Portable material study, using explicit samples and an untouched linked duplicate."""

from .core import check
from .locks import label
from .pigment import PAINTS, UV_TYPES, recipe
from .pose import stamp

UV = "试片坐标"
MASTER = "原材料"
TWIN = "共用网格 · 留样"


def example():
    result = {}
    for kind in PAINTS:
        values = dict(样式=kind, UV=UV if kind in UV_TYPES else "")
        if kind == "虹膜":
            values.update(眼球=dict(虹膜半径mm=93.0))
        if kind == "柔光":
            values.update(
                色层=[
                    dict(名称="雾点", 色号="#ef6d6d", 中心mm=[75, -110, 0], 半径mm=[70, 80, 49], 镜像=True)
                ]
            )
        result[kind] = values
    return dict(试片=result)


def programs(doc):
    check(
        type(doc) is dict
        and set(doc) == {"试片"}
        and type(doc["试片"]) is dict
        and 1 <= len(doc["试片"]) <= 12,
        "需要一至十二种明确的材质试片",
    )
    brushes = {label(k): recipe(s) for k, s in doc["试片"].items()}
    check(
        all(not s["UV"] or s["UV"] == UV for s in brushes.values()) and TWIN not in brushes,
        "独立试片纹理层名为 " + UV,
    )
    return brushes


def plan(brushes):
    return dict(材质=brushes, 指派=[dict(对象=k, 槽=0, 原材质=MASTER, 使用=k) for k in brushes])


def build(c, brushes):
    import bpy
    import numpy as np

    from .live import array

    check(not c.scene.objects and MASTER not in bpy.data.materials, "请先明确新建空场景")
    unit = c.scene.unit_settings.scale_length * 1000.0
    w = min(5, len(brushes))
    h = (len(brushes) + w - 1) // w
    shared = bpy.data.materials.new(MASTER)
    samples = {}
    for i, k in enumerate(brushes):
        offset = ((i % w - 0.5 * (w - 1)) * 342 / unit, 0.0, (0.5 * (h - 1) - i // w) * 342 / unit)
        if "纹路" in brushes[k]:
            from .band_case import surface

            o = surface(c, k, brushes[k], unit, offset)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=64, ring_count=32, radius=156 / unit, location=offset
            )
            o = c.active_object
        o.name = k
        o.data.name = "试片 · " + k
        o.data.uv_layers.active.name = UV
        o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))
        o.data.materials.append(shared)
        check(o.name == k and o.material_slots[0].link == "DATA", "原名或槽位变化")
        samples[k] = o
    first = next(iter(samples.values()))
    linked = "纹路" not in brushes[first.name]
    # A moving key and a linked duplicate make data-level overwrite detectable.
    first.shape_key_add(name="原样", from_mix=False)
    key = first.shape_key_add(name="压扁", from_mix=False)
    p = array(first.data.vertices, "co", 3)
    p[:, 2] *= 0.82
    p[:, 0] *= 1.06
    key.data.foreach_set("co", p.ravel())
    for frame, value in ((1, 0.0), (5, 1.0), (9, 0.0)):
        key.value = value
        key.keyframe_insert(data_path="value", frame=frame)
    twin = first.copy()
    if not linked:
        twin.data = first.data.copy()
    twin.name = TWIN
    c.scene.collection.objects.link(twin)
    twin.hide_render = True
    twin.hide_set(True)
    c.scene.frame_start = 1
    c.scene.frame_end = 9
    c.scene.frame_set(1)
    for o in c.selected_objects:
        o.select_set(False)
    first.select_set(True)
    c.view_layer.objects.active = first
    check(
        (first.data == twin.data) == linked and first.data.users == (2 if linked else 1),
        "未建立共享或独立留样",
    )
    return first


def state(c, brushes):
    from .workbench import fingerprint

    return stamp(
        [
            [
                k,
                fingerprint(c.scene.objects[k].data),
                [[s.link, s.material.name] for s in c.scene.objects[k].material_slots],
            ]
            for k in [*brushes, TWIN]
        ]
    )


def timeline(c, brushes):
    from .live import array, fingerprint

    first = c.scene.objects[next(iter(brushes))]
    twin = c.scene.objects[TWIN]
    old = c.scene.frame_current
    records = []
    try:
        for t in range(1, 10):
            c.scene.frame_set(t)
            dg = c.evaluated_depsgraph_get()

            def geo(o):
                return fingerprint(array(o.evaluated_get(dg).data.vertices, "co", 3))

            entry = [geo(c.scene.objects[k]) for k in brushes]
            check(
                entry[0] == geo(twin)
                and twin.material_slots[0].link == "DATA"
                and twin.material_slots[0].material.name == MASTER
                and (first.data == twin.data) == ("纹路" not in brushes[first.name]),
                "共享网格受影响",
            )
            records.append(entry)
    finally:
        c.scene.frame_set(old)
    check(records[0] == records[-1] != records[4], "需要实际活动的往返形态")
    return stamp(records)
