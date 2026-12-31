# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Install an editable native Blender lattice from a sampled trilinear deformation field."""

import bpy
import numpy as np

from .core import check
from .live import array
from .lock_mesh import bake


def install(c, grid, frames, targets, name, collection=None):
    """Author only new data, and remove any new links if construction fails."""
    check(len(frames) > 1 and len(targets) > 0 and c.mode == "OBJECT", "格架需要新部件和多帧控制点")
    check(
        all(
            obj.type in ("MESH", "CURVE") and not obj.library and not obj.data.library and not obj.modifiers
            for obj in targets
        ),
        "仅安装在尚未添加修改器的独立网格或曲线",
    )
    unit = c.scene.unit_settings.scale_length * 1000.0
    grid.check(frames)
    for obj in targets:
        if obj.type == "MESH":
            p = array(obj.data.vertices, "co", 3).astype(float) * unit
            check(
                (p >= grid.lo - 0.0003).all() and (p <= grid.hi + 0.0003).all(), "发层超出格架 " + obj.name
            )
    return _attach(c, grid, frames, targets, name, collection, unit)


def overlay(c, grid, points, targets, name, collection=None):
    """Append one reversible world-space lattice after an explicit native lattice.
    Validate the current frame. The caller must measure all poses on its own timeline.
    """
    from .lock_guard import evaluated

    check(
        c.mode == "OBJECT"
        and targets
        and len(set(targets)) == len(targets)
        and any(o.type == "MESH" for o in targets),
        "外层格架需要唯一的显式网格，可同时传入曲线",
    )
    check(
        all(
            o.type in ("MESH", "CURVE")
            and not o.library
            and not o.data.library
            and o.name in c.scene.objects
            and len(o.modifiers) == 1
            and o.modifiers[0].type == "LATTICE"
            and o.modifiers[0].show_viewport
            and o.modifiers[0].show_render
            and o.modifiers[0].object
            and o.modifiers[0].object.get("生成器") == "morpheion_agentkit.flow_grid.1"
            for o in targets
        ),
        "外层避让仅限已装入一层原生动态格架的本地件",
    )
    check(len({o.modifiers[0].object for o in targets}) == 1, "外层避让要求同一动态格架")
    unit = c.scene.unit_settings.scale_length * 1000.0
    frames = [np.array(points, float)]
    grid.check(frames)
    dg = c.evaluated_depsgraph_get()
    for o in targets:
        if o.type == "MESH":
            p, _ = evaluated(o, dg, unit)
            check(
                np.all(p >= grid.lo - 0.0003) and np.all(p <= grid.hi + 0.0003),
                "当前帧求值网格超出外层格架 " + o.name,
            )
    return _attach(c, grid, frames, targets, name, collection, unit)


def _attach(c, grid, frames, targets, name, collection, unit):
    data = bpy.data.lattices.new(name)
    obj = None
    added = []
    try:
        data.points_u, data.points_v, data.points_w = map(int, grid.shape)
        data.interpolation_type_u = data.interpolation_type_v = data.interpolation_type_w = "KEY_LINEAR"
        obj = bpy.data.objects.new(name, data)
        (collection or c.scene.collection).objects.link(obj)
        obj.location = grid.center / unit
        obj.scale = grid.step / unit
        measured = array(data.points, "co_deform", 3) * grid.step + grid.center
        check(np.max(abs(measured - grid.rest)) < 1.0e-5, "格架坐标或点序不符")
        controls = (np.asarray(frames) - grid.center) / grid.step
        if len(frames) > 1:
            bake(obj, controls, 1.0)
        else:
            data.points.foreach_set("co_deform", np.ascontiguousarray(controls[0], dtype="f").ravel())
            data.update_tag()
        for target in targets:
            mod = target.modifiers.new(name=name, type="LATTICE")
            added.append((target, mod))
            mod.object = obj
        obj["生成器"] = "morpheion_agentkit.flow_grid.1" if len(frames) > 1 else "morpheion_agentkit.flow_overlay.1"
        obj["原点mm"] = grid.center.tolist()
        obj["间距mm"] = grid.step.tolist()
        obj.hide_render = True
        obj.hide_set(True)
        c.view_layer.update()
        return obj
    except Exception:
        for target, mod in reversed(added):
            target.modifiers.remove(mod)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.lattices.remove(data)
        raise
