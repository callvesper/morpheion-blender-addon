# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read explicitly selected Blender trajectories. No saved data or key edits."""

import numpy as np

from .balance import solve, timing
from .contact_plan import name, split
from .core import check
from .inertia import Surface
from .live import array
from .routes import number, vec


def read(c, raw, detail=False):
    import bpy

    check(
        type(raw) is dict and {"frames", "bodies", "supports", "mu", "band_mm"} <= raw.keys() and "fps" not in raw,
        "场景取样需给 frames、bodies、supports、mu、band_mm，帧率由工程读取",
    )
    original = c.scene
    chosen = bpy.data.scenes.get(name(raw.get("scene", original.name)))
    check(chosen is not None and c.mode == "OBJECT", "指定场景缺失或不在物体模式")
    layer = c.window.view_layer
    frame = chosen.frame_current, chosen.frame_subframe
    try:
        if chosen != original:
            c.window.scene = chosen
        return capture(c, raw, detail)
    finally:
        chosen.frame_set(frame[0], subframe=frame[1])
        if c.scene != original:
            c.window.scene = original
            c.window.view_layer = layer


def capture(c, raw, detail):
    scene = c.scene
    unit = scene.unit_settings.scale_length * 1000
    fps = scene.render.fps / scene.render.fps_base
    doc = dict(raw, fps=fps, bodies={}, supports={})
    doc.pop("scene", None)
    frames, _, stride, _ = timing(doc)
    floor = number(doc.get("floor_mm", 0), -1e7, 1e7, "floor_mm")
    band = number(doc["band_mm"], 0, 1e5, "band_mm")
    check(frames[0] >= scene.frame_start and frames[-1] <= scene.frame_end, "采样超出工程帧段")
    selected, surfaces, anchors = {}, {}, {}
    for category in ("bodies", "supports"):
        seen = set()
        table = raw[category]
        check(type(table) is dict and 1 <= len(table) <= (256 if category == "bodies" else 32), "检查分组数量")
        for key, item in table.items():
            name(key)
            check(type(item) is dict, "逐件指定受力输入")
            if category == "bodies":
                record = dict(kg=number(item.get("kg"), 1e-9, 1e8, "kg"), center_mm=[])
                if "object" in item:
                    check(
                        set(item) <= {"kg", "object", "bone", "bind", "offset_mm", "radii_mm", "axes_mm"}
                        and not ("axes_mm" in item and "radii_mm" in item)
                        and type(item.get("bind", False)) is bool
                        and (not item.get("bind") or "bone" in item),
                        "质点或椭球仅可指定对象、骨、静置坐标、偏移及半轴",
                    )
                    ob = c.view_layer.objects.get(name(item["object"]))
                    check(ob is not None, "未找到质量挂点 " + key)
                    bone = name(item["bone"]) if "bone" in item else None
                    check(not bone or (ob.type == "ARMATURE" and bone in ob.pose.bones), "挂点骨不存在")
                    p = vec(item.get("offset_mm", [0, 0, 0]), 3, 1e7, "offset_mm")
                    radius = np.array(vec(item.get("radii_mm", [0, 0, 0]), 3, 1e6, "radii_mm"))
                    check((radius >= 0).all(), "半轴不能为负")
                    axes = np.diag(radius / np.sqrt(5))
                    if "axes_mm" in item:
                        axes = np.array(vec(item["axes_mm"], 9, 1e6, "axes_mm")).reshape(3, 3)
                    anchors[key] = ob, bone, item.get("bind"), np.array(p) / unit, axes
                    record["axes_mm"] = []
                else:
                    check(set(item) == {"meshes", "kg"}, "面质量需给 kg 和 meshes")
                    surfaces[key] = Surface(stride)
                    record["cross_mm2"] = []
            else:
                check(
                    "meshes" in item and item.keys() <= {"meshes", "active", "share", "share_keys"},
                    "支撑面需给 meshes，可给 active、share、share_keys",
                )
                record = {k: v for k, v in item.items() if k != "meshes"}
                record.update(points_mm=[], ids=[])
            doc[category][key] = record
            if "meshes" in item:
                objects = item["meshes"]
                check(type(objects) is list and 1 <= len(objects) <= 512, "需要非空网格名列表")
                for ident in objects:
                    obj = c.view_layer.objects.get(name(ident))
                    check(
                        obj is not None and obj.type == "MESH" and ident not in seen, "分组重复或网格缺失 " + ident
                    )
                    selected[ident] = obj
                    seen.add(ident)
    topology, start = {}, {}
    for i, t in enumerate(frames):
        first, sub = split(float(t))
        scene.frame_set(first, subframe=sub)
        check(abs(scene.frame_current_final - t) < 1e-5, "场景时钟不符，请检查重映射")
        dg = c.evaluated_depsgraph_get()
        for key, (ob, bone, bind, p, axes) in anchors.items():
            obj = ob.evaluated_get(dg)
            transform = obj.matrix_world.copy()
            if bone:
                transform @= obj.pose.bones[bone].matrix
                if bind:
                    transform @= obj.data.bones[bone].matrix_local.inverted()
            m = np.asarray(transform)
            body = doc["bodies"][key]
            body["center_mm"].append((m[:3, :3] @ p + m[:3, 3]) * unit)
            body["axes_mm"].append(axes @ m[:3, :3].T)
        geometry = {}
        for ident, obj in selected.items():
            ev = obj.evaluated_get(dg)
            mesh = ev.data
            check(len(mesh.vertices) and len(mesh.polygons), "求值空网格 " + ident)
            layout = (
                len(mesh.vertices),
                array(mesh.loops, "vertex_index", 1, "i").tobytes(),
                array(mesh.polygons, "loop_total", 1, "i").tobytes(),
            )
            check(topology.setdefault(ident, layout) == layout, "求值点序或面序改变 " + ident)
            if not i:
                start[ident] = array(mesh.loop_triangles, "vertices", 3, "i")
            m = np.asarray(ev.matrix_world)
            v = array(mesh.vertices, "co", 3).astype(float)
            geometry[ident] = (v @ m[:3, :3].T + m[:3, 3]) * unit
        for key, surface in surfaces.items():
            blocks, faces, offset = [], [], 0
            for ident in raw["bodies"][key]["meshes"]:
                blocks.append(geometry[ident])
                faces.append(start[ident] + offset)
                offset += len(geometry[ident])
            center, h = surface.sample(np.vstack(blocks), np.vstack(faces))
            doc["bodies"][key]["center_mm"].append(center)
            doc["bodies"][key]["cross_mm2"].append(h)
        for key, rec in doc["supports"].items():
            points = np.vstack([geometry[ident] for ident in raw["supports"][key]["meshes"]])
            ids = np.flatnonzero(points[:, 2] <= floor + band)
            if not len(ids):
                ids = np.array([points[:, 2].argmin()])
            rec["ids"].append(ids)
            rec["points_mm"].append(points[ids])
    result = solve(doc, detail)
    result.update(scene=scene.name, fps=fps, vertices={k: v[0] for k, v in topology.items()})
    return result
