# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Blender-native meshes and editable poly guides. No implicit source scene."""

from . import json_io as json
from hashlib import sha256

import bpy
import numpy as np

from .core import check
from .live import array, guide_owner
from .lock_guard import guard
from .locks import describe
from .routes import canonical
from .workbench import fingerprint

OWNER = "morpheion_agentkit.locks.1"
GUIDE = "发型引导"
SOURCE = "发束配方"
BACK = "发束上次"
CHECK = "发束指纹"
UV = "束根至梢"


def number_array(values):
    return np.ascontiguousarray(values, dtype="f").ravel()


def buffers(locks):
    points, indices, sizes, uvs = [], [], [], []
    shift = 0
    for t in locks:
        points.append(t.points)
        indices.append(t.index + shift)
        sizes.append(t.sizes)
        uvs.append(t.uv)
        shift += len(t.points)
    return np.vstack(points), np.concatenate(indices), np.concatenate(sizes), np.vstack(uvs)


def populate(data, locks, unit):
    p, index, sizes, uv = buffers(locks)
    data.vertices.add(len(p))
    data.vertices.foreach_set("co", number_array(p / unit))
    data.loops.add(len(index))
    data.loops.foreach_set("vertex_index", index.astype("i"))
    data.polygons.add(len(sizes))
    data.polygons.foreach_set("loop_start", (np.cumsum(sizes) - sizes).astype("i"))
    data.polygons.foreach_set("use_smooth", np.ones(len(sizes), dtype=bool))
    data.update(calc_edges=True)
    check(not data.validate(verbose=False), "网格回读被自动修改")
    layer = data.uv_layers.new(name=UV)
    layer.uv.foreach_set("vector", number_array(uv))
    data.update()


def enc(keys, unit):
    return np.column_stack(
        [keys[:, :3] / unit, np.ones(len(keys)), keys[:, 3] / 2.0, np.radians(keys[:, 5])]
    ).astype("f")


def put(spline, rows):
    spline.points.foreach_set("co", number_array(rows[:, :4]))
    spline.points.foreach_set("radius", number_array(rows[:, 4]))
    spline.points.foreach_set("tilt", number_array(rows[:, 5]))


def take(spline):
    return np.hstack([array(spline.points, key, n) for key, n in (("co", 4), ("radius", 1), ("tilt", 1))])


def author(data, locks, unit):
    data.dimensions = "3D"
    for t in locks:
        sp = data.splines.new("POLY")
        sp.points.add(len(t.keys) - 1)
        rows = enc(t.keys, unit)
        put(sp, rows)
        check(np.array_equal(take(sp), rows), "控制点超出原生范围")
    data.update_tag()


def status(obj):
    image = canonical([obj.get(SOURCE), obj.get(BACK), obj.get("发束单位"), fingerprint(obj.data)])
    return sha256(image.encode()).hexdigest()


def build(c, layers, collection=None):
    check(c.mode == "OBJECT", "请先回物体模式")
    unit = 1000.0 * c.scene.unit_settings.scale_length
    place = collection or c.scene.collection
    result = {}
    pending = []
    try:
        for name, locks in layers.items():
            m = bpy.data.meshes.new("发层 · " + name)
            pending.append((bpy.data.meshes, m))
            populate(m, locks, unit)
            guard(m, locks, unit)
            cv = bpy.data.curves.new("引导 · " + name, "CURVE")
            pending.append((bpy.data.curves, cv))
            author(cv, locks, unit)
            obj = bpy.data.objects.new(m.name, m)
            pending.append((bpy.data.objects, obj))
            guide = bpy.data.objects.new(cv.name, cv)
            pending.append((bpy.data.objects, guide))
            for o in (obj, guide):
                o["生成器"] = OWNER
                o["层"] = name
                place.objects.link(o)
            guide.hide_render = True
            guide.show_in_front = True
            guide.hide_set(True)
            obj[GUIDE] = guide
            obj["发束单位"] = unit
            obj[SOURCE] = canonical(dict(束组=[t.spec for t in locks]))
            start = 0
            for t in locks:
                end = start + len(t.points)
                obj.vertex_groups.new(name=t.name).add(list(range(start, end)), 1.0, "REPLACE")
                start = end
            obj[CHECK] = status(obj)
            result[name] = (obj, guide)
        c.view_layer.update()
        return result
    except Exception:
        for seq, item in reversed(pending):
            seq.remove(item, do_unlink=True)
        raise


def pair(c):
    ob = c.active_object
    check(c.mode == "OBJECT" and ob and ob.get("生成器") == OWNER, "请在物体模式选择发层或引导")
    if ob.type == "CURVE":
        ob = guide_owner(c, ob, GUIDE, "找不到唯一关联发层")
    guide = ob.get(GUIDE)
    check(
        ob.type == "MESH"
        and guide
        and guide.type == "CURVE"
        and guide.name in c.view_layer.objects
        and ob.name in c.view_layer.objects
        and ob.get("生成器") == guide.get("生成器") == OWNER
        and ob.get("层") == guide.get("层"),
        "引导和发层不匹配",
    )
    return ob, guide


def read(obj, guide, unit, undo=False):
    check(status(obj) == obj.get(CHECK), "发层或配方已手改，已保留原状")
    check(
        abs(obj["发束单位"] - unit) < 1.0e-9
        and np.allclose(np.array(obj.matrix_world), np.array(guide.matrix_world), rtol=0, atol=1.0e-7),
        "发层与引导的变换或单位不同",
    )
    spec = json.loads(obj[SOURCE])
    curves = guide.data.splines
    check(len(curves) == len(spec["束组"]) and guide.data.dimensions == "3D", "引导数或维度变化")
    for entry, sp in zip(spec["束组"], curves):
        check("实测环" not in entry, "实测环请用梳理或沿束，保留截面原样")
        old = np.array(entry["路径"], dtype=float)
        check(
            sp.type == "POLY" and not sp.use_cyclic_u and len(sp.points) == len(old), "请保留原有折线结构"
        )
        ref = enc(old, unit)
        rows = take(sp)
        n = entry.get("固定点", 1)
        check(np.array_equal(rows[:n], ref[:n]), entry["名称"] + " · 发根受保护")
        check((rows[:, 3] == 1.0).all() and np.isfinite(rows).all(), "引导权重或数据无效")
        if not np.array_equal(ref, rows):
            check(not undo, "引导还有未应用的改动")
            new = old.copy()
            diff = rows != ref
            new[:, :3] = np.where(diff[:, :3], rows[:, :3].astype(float) * unit, old[:, :3])
            new[diff[:, 4], 4] *= rows[diff[:, 4], 4].astype(float) / ref[diff[:, 4], 4]
            new[diff[:, 4], 3] = 2.0 * rows[diff[:, 4], 4]
            new[diff[:, 5], 5] = np.degrees(rows[diff[:, 5], 5].astype(float))
            entry.setdefault("根基", entry["路径"])
            entry["路径"] = new.tolist()
    if undo:
        check(BACK in obj, "没有可撤回的改动")
        spec = json.loads(obj[BACK])
    return spec


def edit(c, undo=False):
    obj, guide = pair(c)
    unit = 1000.0 * c.scene.unit_settings.scale_length
    check(
        all(
            o.data.users == 1
            and not o.library
            and not o.data.library
            and not o.data.shape_keys
            and not o.modifiers
            and not o.data.animation_data
            and not o.constraints
            and not o.animation_data
            for o in (obj, guide)
        ),
        "共享、绑定或带动画的层请导出静态配方另建",
    )
    spec = read(obj, guide, unit, undo)
    old = obj[SOURCE]
    check(canonical(spec) != old, "引导未变化")
    layer = describe(spec)
    check(list(layer) == [obj["层"]], "层不对应")
    locks = layer[obj["层"]]
    points, index, sizes, uv = buffers(locks)
    mesh = obj.data
    check(
        len(mesh.vertices) == len(points)
        and np.array_equal(index, array(mesh.loops, "vertex_index", 1, "i").ravel())
        and np.array_equal(sizes, array(mesh.polygons, "loop_total", 1, "i").ravel()),
        "发束拓扑已改",
    )
    data = mesh.uv_layers[UV].uv
    saved = (array(mesh.vertices, "co", 3), array(data, "vector", 2), [take(s) for s in guide.data.splines])
    before = {k: obj.get(k) for k in (SOURCE, CHECK, BACK)}

    def change(coords, texture, arrays):
        mesh.vertices.foreach_set("co", number_array(coords))
        data.foreach_set("vector", number_array(texture))
        for spline, values in zip(guide.data.splines, arrays, strict=True):
            put(spline, values)
            check(np.array_equal(take(spline), values), "引导回读不一致")
        guide.data.update_tag()
        mesh.update()

    try:
        change(points / unit, uv, [enc(t.keys, unit) for t in locks])
        guard(mesh, locks, unit)
        obj[SOURCE] = canonical(spec)
        if undo:
            del obj[BACK]
        else:
            obj[BACK] = old
        obj[CHECK] = status(obj)
        c.view_layer.update()
    except Exception:
        change(*saved)
        for k, v in before.items():
            if v is not None:
                obj[k] = v
            elif k in obj:
                del obj[k]
        raise
    return obj


def bake(obj, seq, unit):
    """Use absolute shape keys and a single evaluation curve. Input stays editable separately."""
    check(not obj.data.shape_keys and len(seq) > 1, "请在新层录制")
    check(obj.type in ("LATTICE", "MESH"), "只录制格架和网格")
    obj.shape_key_add(name="静止引导", from_mix=False)
    keys = obj.data.shape_keys
    keys.use_relative = False
    keys.key_blocks[0].interpolation = "KEY_LINEAR"
    for i, points in enumerate(seq, 1):
        block = obj.shape_key_add(name=f"动态 {i:03}", from_mix=False)
        block.interpolation = "KEY_LINEAR"
        block.data.foreach_set("co", number_array(points / unit))
        keys.eval_time = block.frame
        check(keys.keyframe_insert(data_path="eval_time", frame=i), "打帧失败")
    for fc in keys.animation_data.action.fcurves:
        for p in fc.keyframe_points:
            p.interpolation = "LINEAR"
    if obj.type == "MESH" and obj.get("生成器") == OWNER:
        obj[CHECK] = status(obj)
