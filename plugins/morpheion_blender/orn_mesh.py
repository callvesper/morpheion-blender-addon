# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Native mesh and independent controls. Preserve the original on failed edits."""

from . import json_io as json

import bpy
import numpy as np

from .continuity import self_crossings
from .core import check
from .live import array, guide_owner
from .lock_guard import tree
from .lock_mesh import number_array
from .ornament import Assembly
from .pose import stamp
from .routes import canonical
from .workbench import fingerprint

OWNER = "morpheion_agentkit.ornament.1"
SOURCE = "饰组配方"
CHECK = "饰组指纹"
GUIDE = "饰组引导"
BACK = "饰组上次"
UNIT = "饰组单位"
UV = "饰组坐标"
ORDER = "控制序"
LAYER = "饰件编号"


def status(obj):
    m = obj.data
    ids = array(m.attributes[LAYER].data, "value", 1, "i").ravel()
    return stamp([obj[SOURCE], obj.get(BACK), obj[UNIT], fingerprint(m), ids.tolist()])


def triangles(mesh):
    return array(mesh.loop_triangles, "vertices", 3, "i")


def inspect(group, p, tri, *, isolate=(), single=True):
    """Self tests are per solid. Fittings may nest inside each other unless isolated."""
    check(p.shape == (group.n, 3) and np.isfinite(p).all(), "求值点数或坐标无效")
    a, b, c = p[tri].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    check(areas.min() > 1.0e-9, "存在退化的三角面")
    offset = 0
    layers = {}
    for part in group.parts.values():
        i, j = offset, offset + part.triangles
        offset = j
        span = group.spans[part.name]
        local = tri[i:j] - span.start
        check(
            len(local) == j - i and local.min() == 0 and local.max() == span.stop - span.start - 1,
            "零件三角剖分顺序不同 " + part.name,
        )
        if single:
            row = self_crossings(dict(v=p[span], f=local), limit=1)
            check(row["严格相穿对"] == 0, f"{part.name} 内部相穿 {row['严格相穿对']} 对")
        layers.setdefault(part.layer, []).append(tri[i:j])
    check(offset == len(tri), "三角面数量变化")
    boxes = {}
    for left, right in isolate:
        for layer in (left, right):
            if layer not in boxes:
                ids, f = np.unique(np.vstack(layers[layer]), return_inverse=True)
                boxes[layer] = tree(p[ids], f.reshape(-1, 3))
        hits = boxes[left].overlap(boxes[right])
        check(not hits, f"隔离层 {left} / {right} 相交 {len(hits)} 对")
    return float(areas.min() * 0.5)


def contacts(group, p, tri, joints):
    """Check required physical contact or conservative sampled proximity of named pairs."""
    if not joints:
        return 0.0
    offset = 0
    spans = {}
    for key, part in group.parts.items():
        spans[key] = slice(offset, offset + part.triangles)
        offset += part.triangles
    trees = {}
    peak = 0.0
    for a, b, limit in joints:
        for k in (a, b):
            if k not in trees:
                sl = group.spans[k]
                f = tri[spans[k]] - sl.start
                check(f.min() >= 0 and f.max() < sl.stop - sl.start, "连接检查面序不符")
                trees[k] = tree(p[sl], f)
        if trees[a].overlap(trees[b]):
            continue
        if not limit:
            raise ValueError(f"连接 {a} / {b} 未接触")
        gap = min(
            min(trees[l].find_nearest(pt)[3] for pt in p[group.spans[r]]) for l, r in ((a, b), (b, a))
        )
        check(gap <= limit + 1.0e-6, f"连接 {a} / {b} 点到面间距 {gap:.6f} mm 超过 {limit}")
        peak = max(peak, gap)
    return float(peak)


def populate(mesh, group, unit):
    faces, sizes, smooth, uv, slots = group.buffers()
    mesh.vertices.add(group.n)
    mesh.vertices.foreach_set("co", number_array(group.points / unit))
    mesh.loops.add(len(faces))
    mesh.loops.foreach_set("vertex_index", faces.astype("i"))
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", (sizes.cumsum() - sizes).astype("i"))
    mesh.polygons.foreach_set("use_smooth", smooth)
    mesh.polygons.foreach_set("material_index", slots.astype("i"))
    mesh.update(calc_edges=True)
    check(not mesh.validate(verbose=False), "网格有退化，已拒绝自动修改")
    layer = mesh.uv_layers.new(name=UV)
    layer.uv.foreach_set("vector", number_array(uv))
    index = mesh.attributes.new(LAYER, "INT", "FACE")
    ids = np.repeat(np.arange(len(group.parts)), [len(p.sizes) for p in group.parts.values()])
    index.data.foreach_set("value", ids.astype("i"))
    mesh.update()
    return inspect(group, array(mesh.vertices, "co", 3).astype(float) * unit, triangles(mesh))


def build(c, raw, collection=None, materials=None):
    check(c.mode == "OBJECT", "请先退出编辑模式")
    group = Assembly(raw)
    unit = c.scene.unit_settings.scale_length * 1000.0
    root = collection or c.scene.collection
    created = []
    try:

        def new(lib, name, *args):
            item = lib.new(name, *args)
            created.append((lib, item))
            return item

        if materials is None:
            materials = {k: new(bpy.data.materials, k) for k in group.slots}
            tones = (
                (0.36, 0.62, 0.72),
                (0.78, 0.66, 0.39),
                (0.54, 0.48, 0.74),
                (0.67, 0.76, 0.84),
                (0.42, 0.53, 0.68),
            )
            for i, material in enumerate(materials.values()):
                material.diffuse_color = (*tones[i % len(tones)], 1.0)
        check(all(k in materials for k in group.slots), "材质槽不全")
        m = new(bpy.data.meshes, "饰件 · " + group.name)
        for key in group.slots:
            m.materials.append(materials[key])
        populate(m, group, unit)
        h = new(bpy.data.meshes, "引导 · " + group.name)
        h.from_pydata((group.controls / unit).tolist(), group.edges.tolist(), [])
        h.attributes.new(ORDER, "INT", "POINT").data.foreach_set(
            "value", np.arange(len(group.controls), dtype="i")
        )
        h.update()
        obj = new(bpy.data.objects, m.name, m)
        guide = new(bpy.data.objects, h.name, h)
        for o in (obj, guide):
            root.objects.link(o)
            o["生成器"] = OWNER
            o["饰组"] = group.name
        guide["线框"] = True
        guide.hide_render = True
        guide.show_in_front = True
        guide.display_type = "WIRE"
        guide.hide_set(True)
        obj[GUIDE] = guide
        obj[UNIT] = unit
        obj[SOURCE] = canonical(raw)
        obj[CHECK] = status(obj)
        start = 0
        for name, p in group.parts.items():
            end = start + len(p.guide)
            span = group.spans[name]
            obj.vertex_groups.new(name=name).add(list(range(span.start, span.stop)), 1.0, "REPLACE")
            guide.vertex_groups.new(name=name).add(list(range(start, end)), 1.0, "REPLACE")
            start = end
        return obj, guide
    except Exception:
        for lib, item in reversed(created):
            lib.remove(item, do_unlink=True)
        raise


def pair(c):
    obj = c.active_object
    check(c.mode == "OBJECT" and obj and obj.get("生成器") == OWNER, "在物体模式选取饰组或引导")
    if obj.get("线框"):
        obj = guide_owner(c, obj, GUIDE, "引导没有唯一关联的饰组")
    guide = obj.get(GUIDE)
    check(
        guide
        and guide != obj
        and guide.get("线框")
        and obj.get("饰组") == guide.get("饰组")
        and all(
            o.name in c.view_layer.objects and o.type == "MESH" and o.get("生成器") == OWNER
            for o in (obj, guide)
        ),
        "未找到匹配的饰组",
    )
    return obj, guide


def read(c, undo=False):
    obj, guide = pair(c)
    unit = c.scene.unit_settings.scale_length * 1000.0
    check(
        unit == obj[UNIT] and np.array_equal(np.array(obj.matrix_world), np.array(guide.matrix_world)),
        "引导与网格相对变换或单位改变",
    )
    check(obj[CHECK] == status(obj), "饰组网格、UV 或配方变化，保留手改")
    group = Assembly(json.loads(obj[SOURCE]))
    h = guide.data
    check(
        len(h.vertices) == len(group.controls)
        and not h.polygons
        and ORDER in h.attributes
        and np.array_equal(
            array(h.attributes[ORDER].data, "value", 1, "i").ravel(), np.arange(len(group.controls))
        )
        and np.array_equal(array(h.edges, "vertices", 2, "i"), group.edges),
        "引导点序或连线改变",
    )
    p = array(h.vertices, "co", 3)
    changed = (p != (group.controls / unit).astype("f")).any(axis=1)
    if undo:
        check(not changed.any() and BACK in obj, "没有可撤回的结果或有未应用的修改")
        return json.loads(obj[BACK])
    keys = group.controls.copy()
    keys[changed] = p[changed].astype(float) * unit
    pos = 0
    items = []
    for t in group.parts.values():
        nxt = pos + len(t.guide)
        items.append(t.replace(keys[pos:nxt]) if changed[pos:nxt].any() else t.spec)
        pos = nxt
    return dict(组名=group.name, 零件=items)


def editable(pair):
    return all(
        not (
            o.library
            or o.data.library
            or o.data.shape_keys
            or o.parent
            or o.modifiers
            or o.constraints
            or o.animation_data
            or o.data.animation_data
        )
        and o.data.users == 1
        for o in pair
    )


def edit(c, undo=False):
    obj, guide = pair(c)
    check(editable((obj, guide)), "绑定、动画或共享件请先另建静态副本")
    raw = read(c, undo)
    text = canonical(raw)
    previous = obj[SOURCE]
    check(text != previous, "引导未改动")
    group = Assembly(raw)
    m = obj.data
    unit = obj[UNIT]
    check(
        len(group.controls) == len(guide.data.vertices)
        and group.n == len(m.vertices)
        and np.array_equal(array(m.loops, "vertex_index", 1, "i").ravel(), group.buffers()[0]),
        "零件拓扑有改动",
    )
    old = (array(m.vertices, "co", 3), array(guide.data.vertices, "co", 3))
    saved = {k: obj.get(k) for k in (CHECK, SOURCE, BACK)}

    def change(p, h):
        m.vertices.foreach_set("co", number_array(p))
        guide.data.vertices.foreach_set("co", number_array(h))
        m.update()
        guide.data.update()
        c.view_layer.update()

    try:
        change(group.points / unit, group.controls / unit)
        inspect(group, array(m.vertices, "co", 3).astype(float) * unit, triangles(m))
        obj[SOURCE] = text
        if undo:
            del obj[BACK]
        else:
            obj[BACK] = previous
        obj[CHECK] = status(obj)
        check(canonical(read(c)) == text, "引导读回不同")
    except Exception:
        change(*old)
        for k, v in saved.items():
            if v is not None:
                obj[k] = v
            elif k in obj:
                del obj[k]
        raise
    return obj
