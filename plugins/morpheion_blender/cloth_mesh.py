# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Native editable garment studies. Guard original geometry and commit changed coordinates atomically."""

from . import json_io as json

import bpy
import numpy as np

from .cloth import Cloth
from .cloth_fit import Support, avoid
from .cloth_pattern import quads
from .continuity import self_crossings
from .core import check
from .live import array, guide_owner
from .lock_guard import evaluated
from .lock_mesh import number_array
from .pose import stamp
from .routes import canonical
from .workbench import fingerprint

OWNER = "morpheion_agentkit.cloth.1"
SOURCE = "裁片配方"
BACK = "裁片上次"
CHECK = "裁片指纹"
GUIDE = "裁片引导"
UV = "裁片坐标"
THICK = "外扩厚度mm"
OFFSET = "引导偏移mm"
MARGIN = "避让距离mm"


def status(obj):
    return stamp([obj[SOURCE], obj.get(BACK), obj["裁片单位"], fingerprint(obj.data)])


def guard(mesh, unit):
    p = array(mesh.vertices, "co", 3).astype(float) * unit
    f = array(mesh.loop_triangles, "vertices", 3, "i")
    result = self_crossings(dict(v=p, f=f), limit=1)
    check(result["严格相穿对"] == 0, f"裁片相穿 {result['严格相穿对']} 对，请检查厚度、偏移和折叠")
    return result


def mesh(data, p, q, unit, uv=None, flat=0):
    data.vertices.add(len(p))
    data.vertices.foreach_set("co", number_array(p / unit))
    data.loops.add(4 * len(q))
    data.loops.foreach_set("vertex_index", q.astype("i").ravel())
    data.polygons.add(len(q))
    data.polygons.foreach_set("loop_start", 4 * np.arange(len(q), dtype="i"))
    data.polygons.foreach_set("use_smooth", np.arange(len(q)) < len(q) - flat)
    data.update(calc_edges=True)
    check(not data.validate(verbose=False), "裁片网格被自动修正")
    if uv is not None:
        layer = data.uv_layers.new(name=UV)
        layer.uv.foreach_set("vector", number_array(uv))
        data.update()


def structure(cloth):
    rows = []
    idx = []
    n = 0
    for t in cloth.charts.values():
        p = t.guide.reshape(-1, 3)
        rows.append(p)
        idx.append(quads(np.arange(n, n + len(p)).reshape(t.guide.shape[:2])))
        n += len(p)
    return np.vstack(rows), np.vstack(idx)


def build(c, spec, collection=None):
    check(c.mode == "OBJECT", "请先退出编辑模式")
    cloth = Cloth(spec)
    unit = c.scene.unit_settings.scale_length * 1000.0
    root = collection or c.scene.collection
    added = []

    def add(name, p, q, uv=None, flat=0):
        data = bpy.data.meshes.new(name)
        added.append((bpy.data.meshes, data))
        mesh(data, p, q, unit, uv, flat)
        if uv is not None:
            guard(data, unit)
        obj = bpy.data.objects.new(name, data)
        added.append((bpy.data.objects, obj))
        root.objects.link(obj)
        obj["生成器"] = OWNER
        obj["衣件"] = cloth.name
        return obj

    try:
        obj = add(
            "衣件 · " + cloth.name,
            cloth.skin,
            cloth.faces,
            cloth.uv,
            len(cloth.boundary) if cloth.thickness else 0,
        )
        guide = add("裁片引导 · " + cloth.name, *structure(cloth))
        guide["引导网格"] = True
        guide.hide_render = True
        guide.display_type = "WIRE"
        guide.show_in_front = True
        guide.hide_set(True)
        obj[GUIDE] = guide
        obj[SOURCE] = canonical(spec)
        obj["裁片单位"] = unit
        for key, val, low, high in (
            (THICK, cloth.thickness, 0.0, 50.0),
            (OFFSET, cloth.clearance, -500.0, 500.0),
            (MARGIN, 1.0, 0.001, 500.0),
        ):
            obj[key] = val
            obj.id_properties_ui(key).update(min=low, max=high, precision=3)
        for name, ids in cloth.idx.items():
            n = np.unique(ids)
            if cloth.thickness:
                n = np.r_[n, n + cloth.n]
            obj.vertex_groups.new(name="片 · " + name).add(n.tolist(), 1.0, "REPLACE")
        if cloth.pin.any():
            obj.vertex_groups.new(name="内面固定").add(np.flatnonzero(cloth.pin).tolist(), 1.0, "REPLACE")
        obj[CHECK] = status(obj)
        c.view_layer.update()
        return obj, guide
    except Exception:
        for library, block in reversed(added):
            library.remove(block, do_unlink=True)
        raise


def pair(c):
    ob = c.active_object
    check(c.mode == "OBJECT" and ob and ob.get("生成器") == OWNER, "在物体模式选取衣件或引导")
    if ob.get("引导网格"):
        ob = guide_owner(c, ob, GUIDE, "引导对应多个衣件或未连接")
    guide = ob.get(GUIDE)
    check(
        guide
        and guide != ob
        and guide.get("引导网格")
        and all(
            t.type == "MESH" and t.name in c.view_layer.objects and t.get("生成器") == OWNER
            for t in (ob, guide)
        )
        and ob.get("衣件") == guide.get("衣件"),
        "衣件和引导不匹配",
    )
    return ob, guide


def read(c, *, undo=False):
    obj, guide = pair(c)
    unit = 1000.0 * c.scene.unit_settings.scale_length
    check(
        unit == obj["裁片单位"]
        and np.array_equal(np.asarray(obj.matrix_world), np.asarray(guide.matrix_world)),
        "单位或两者相对变换发生变化",
    )
    check(status(obj) == obj[CHECK], "网格、UV 或原始裁片配方已改，保留手改")
    spec = json.loads(obj[SOURCE])
    cloth = Cloth(spec)
    origin, q = structure(cloth)
    data = guide.data
    check(
        len(data.vertices) == len(origin)
        and np.all(array(data.polygons, "loop_total", 1, "i") == 4)
        and np.array_equal(q.ravel(), array(data.loops, "vertex_index", 1, "i").ravel())
        and len(data.edges)
        == sum(2 * t.guide.size // 3 - sum(t.guide.shape[:2]) for t in cloth.charts.values()),
        "引导的点面次序发生变化",
    )
    v = array(data.vertices, "co", 3)
    moved = np.any(v != (origin / unit).astype("f"), axis=1)
    offset = 0
    for s, block in zip(spec["裁片"], cloth.charts.values(), strict=True):
        rows, cols = block.guide.shape[:2]
        n = rows * cols
        active = moved[offset : offset + n]
        check(not active[: block.pinned * cols].any(), block.name + " 固定引导点已移动")
        if active.any():
            coords = block.guide.copy().reshape(-1, 3)
            coords[active] = v[offset : offset + n][active].astype(float) * unit
            s["引导"] = coords.reshape(rows, cols, 3).tolist()
        offset += n
    changed = moved.any() or obj[THICK] != cloth.thickness or obj[OFFSET] != cloth.clearance
    if undo:
        check(not changed and BACK in obj, "请先处理未应用的修改或确认有可撤回结果")
        return json.loads(obj[BACK])
    if changed and cloth.pin.any() and "固定基准mm" not in spec:
        # A change outside the pins can still rotate the pinned edge normals.
        spec["固定基准mm"] = cloth.rest[cloth.pin].tolist()
    if obj[THICK] != cloth.thickness:
        spec["厚度mm"] = obj[THICK]
    if obj[OFFSET] != cloth.clearance:
        spec["间隙mm"] = obj[OFFSET]
    return spec


def support(c, obj, guide, unit, closed):
    selected = [o for o in c.selected_objects if o not in (obj, guide)]
    check(len(selected) == 1 and selected[0].type == "MESH", "请另选一件承载网格，最后选衣件")
    return Support(*evaluated(selected[0], c.evaluated_depsgraph_get(), unit), closed=closed)


def measure(c):
    obj, guide = pair(c)
    unit = c.scene.unit_settings.scale_length * 1000.0
    shell = evaluated(obj, c.evaluated_depsgraph_get(), unit)
    return support(c, obj, guide, unit, False).measure(*shell)


def inspect_shell(c, gap, levels=6):
    from .cloth_clearance import clearance

    obj, guide = pair(c)
    unit = c.scene.unit_settings.scale_length * 1000.0
    other = support(c, obj, guide, unit, True)
    shell = evaluated(obj, c.evaluated_depsgraph_get(), unit)
    return clearance(other, *shell, gap, levels=levels)


def edit(c, undo=False, fit=False, relax=False, *, grade=None, whole=None, log=None):
    obj, guide = pair(c)
    unit = c.scene.unit_settings.scale_length * 1000.0
    check(
        all(
            t.data.users == 1
            and not t.library
            and not t.data.library
            and not t.data.shape_keys
            and not t.modifiers
            and not t.constraints
            and not t.parent
            and not t.data.animation_data
            and not t.animation_data
            for t in (obj, guide)
        ),
        "共享、绑定或带动画的衣件请从引导另建静态副本",
    )
    check(
        sum(map(bool, (undo, fit, relax, grade is not None, whole is not None))) <= 1,
        "一次只能执行一项裁片修改",
    )
    spec = read(c, undo=undo)
    cloth = Cloth(spec)
    old = obj[SOURCE]
    pins = np.flatnonzero(cloth.pin)
    if len(pins):
        check(
            np.array_equal(array(obj.data.vertices, "co", 3)[pins], (cloth.rest[pins] / unit).astype("f")),
            "固定内面点偏移，保留原件",
        )
    report = {}
    if grade is not None:
        from .cloth_grade import EaseField

        check(np.array_equal(np.asarray(obj.matrix_world), np.eye(4)), "按截面放量需先应用物体变换")
        spec, report = EaseField(grade).tailor(spec)
        cloth = Cloth(spec)
    if whole is not None:
        from .cloth_clearance import adjust

        check(np.array_equal(np.asarray(obj.matrix_world), np.eye(4)), "整面避让需先应用物体变换")
        support_mesh = support(c, obj, guide, unit, True)
        cloth, spec, report = adjust(cloth, spec, support_mesh, obj[MARGIN], **whole)
    if relax:
        from .cloth_relax import fit as adjust

        cloth, spec, _ = adjust(json.loads(old), spec)
    if fit:
        check(np.array_equal(np.asarray(obj.matrix_world), np.eye(4)), "静态避让只接受已应用变换的衣件")
        support_mesh = support(c, obj, guide, unit, True)
        cloth, spec, _ = avoid(cloth, spec, support_mesh, obj[MARGIN])
    check(canonical(spec) != old, "当前引导、参数和位置没有改动")
    data = obj.data
    check(
        len(data.vertices) == len(cloth.skin)
        and np.array_equal(array(data.loops, "vertex_index", 1, "i").ravel(), cloth.faces.ravel()),
        "厚度在有无包边之间切换时需另建静态副本",
    )
    layer = data.uv_layers[UV].uv
    saved = (array(data.vertices, "co", 3), array(layer, "vector", 2), array(guide.data.vertices, "co", 3))
    props = {k: obj.get(k) for k in (BACK, SOURCE, CHECK, THICK, OFFSET)}

    def change(p, uv, coordinates):
        data.vertices.foreach_set("co", number_array(p))
        layer.foreach_set("vector", number_array(uv))
        guide.data.vertices.foreach_set("co", number_array(coordinates))
        data.update()
        guide.data.update()

    try:
        points = structure(cloth)[0] / unit
        change(cloth.skin / unit, cloth.uv, points)
        guard(data, unit)
        if whole is not None:
            from .cloth_clearance import clearance

            c.view_layer.update()
            shell = evaluated(obj, c.evaluated_depsgraph_get(), unit)
            actual = clearance(support_mesh, *shell, obj[MARGIN], levels=whole.get("levels", 6))
            check(actual["通过"], "回读时整面间隙没有达标，保留原件")
            report = dict(report, 实网=actual)
        if fit:
            c.view_layer.update()
            result = support_mesh.measure(*evaluated(obj, c.evaluated_depsgraph_get(), unit))
            check(
                not result["相交候选对"] and result["最小有向距mm"] >= obj[MARGIN] - 0.0005,
                "实际网格仍有冲突，保留原形",
            )
        obj[SOURCE] = canonical(spec)
        if undo:
            del obj[BACK]
        else:
            obj[BACK] = old
        obj[THICK] = cloth.thickness
        obj[OFFSET] = cloth.clearance
        obj[CHECK] = status(obj)
        check(canonical(read(c)) == obj[SOURCE], "应用后引导或输入不一致")
        if log is not None:
            log.update(report)
    except Exception:
        change(*saved)
        for key, value in props.items():
            if value is not None:
                obj[key] = value
            elif key in obj:
                del obj[key]
        raise
    return obj
