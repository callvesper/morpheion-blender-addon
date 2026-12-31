# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""An additional linear displacement stream, after any verified inbetween correction."""

from . import json_io as json

import bpy
import numpy as np

from . import cloth_mesh as link
from . import interpose_delta as delta
from . import interpose_keys as ik
from .core import check
from .live import array
from .pose import stamp
from .workbench import fingerprint

ATTR = "造型台改摆"


def reference(c, o, installed, *, upper=False):
    check(
        c.mode == "OBJECT"
        and o
        and o.type == "MESH"
        and c.view_layer.objects.get(o.name) == o
        and o.get("生成器") == link.OWNER
        and link.SOURCE in o
        and link.GUIDE in o
        and not o.hide_render
        and not (
            o.library
            or o.override_library
            or o.data.library
            or o.data.override_library
            or o.parent
            or o.constraints
            or o.animation_data
            or o.data.animation_data
            or o.show_only_shape_key
        )
        and o.data.users == 1,
        "需要独立、可见、无父级和约束的造型台裁片",
    )
    unit = c.scene.unit_settings.scale_length * 1000.0
    source = o[link.SOURCE]
    guide = o[link.GUIDE]
    mode = bool(o.data.shape_keys)
    prior = ik.ATTR in o
    check(
        len(o.modifiers) == int(installed) + int(prior) + int(upper)
        and (ATTR in o) == installed
        and (mode or not prior),
        "仅支持裁片或已有间帧补样的裁片。请先撤回顶层改摆",
    )
    check(
        guide
        and guide.type == "MESH"
        and guide.get("生成器") == link.OWNER
        and guide.get("引导网格")
        and guide.get("衣件") == o["衣件"]
        and o["裁片单位"] == unit
        and 1.0e-6 <= unit <= 1.0e8
        and not o.data.is_editmode,
        "引导、单位或对象不符",
    )
    r = c.scene.render
    m = np.asarray(o.matrix_world, dtype=float)
    check(
        np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), rtol=0, atol=2.0e-6)
        and np.linalg.det(m[:3, :3]) > 0
        and r.frame_map_new == r.frame_map_old,
        "请先应用尺度并关闭时间重映射",
    )
    base = (
        ik.identity(o)
        if mode
        else dict(对象=o.name, 数据=o.data.name, 变换=m.tolist(), 网格=fingerprint(o.data))
    )
    old = None
    if prior:
        if installed or upper:
            pack = json.loads(o[ik.ATTR])
            data = pack["数据"]
            mod = o.modifiers[0]
            check(
                stamp(data) == pack["校验"]
                and data["原件"] == base
                and data["补量"] == delta.describe(*delta.channel(o, mod)),
                "原有间帧修正发生变化",
            )
        else:
            data = ik.record(o)
        check(data["单位"] == unit and o.name in data["成员"], "原补样记录不符")
        old = stamp(data)
    return dict(
        本体=base,
        单位=unit,
        补样=old,
        裁片=stamp(source),
        引导=[guide.name, fingerprint(guide.data)],
        帧率=r.fps / r.fps_base,
        衣件=o["衣件"],
    )


def channel(o, level=-1):
    mod, graph, helper, keys = info = delta.channel(o, o.modifiers[level])
    check(
        not (
            helper.data.library
            or helper.asset_data
            or keys.library
            or helper.data.use_fake_user
            or keys.use_fake_user
        )
        and not (
            helper.data.uv_layers
            or helper.data.edges
            or helper.data.shape_keys.animation_data.use_tweak_mode
        )
        and keys.animation_data.action_extrapolation == "HOLD"
        and keys.animation_data.action_slot,
        "改摆位移轨已改动",
    )
    return info


def state(o, level=-1):
    info = channel(o, level)
    keys = info[-1]
    return dict(delta.describe(*info), 锁定=[k.lock_shape for k in keys.key_blocks])


def remove(o):
    mod, graph, helper, keys = channel(o)
    delta.clear(o, mod, graph, helper, helper.data, keys.animation_data.action)
    if ATTR in o:
        del o[ATTR]


def create(c, o, times, weights, unit, *, label="改摆", group="摆缘"):
    """The caller owns the record and removes only the exact stream it installed."""
    check(len(times) == len(weights) and len(times) > 0, "增量时刻不完整")
    mesh = work = graph = mod = act = None
    try:
        mesh = bpy.data.meshes.new(group + " · " + o.name)
        mesh.vertices.add(len(o.data.vertices))
        mesh.update()
        work = bpy.data.objects.new(group + " · " + o.name, mesh)
        work.hide_render = True
        work.shape_key_add(name="原位", from_mix=False)
        keys = mesh.shape_keys
        act = bpy.data.actions.new(label + " · " + o.name)
        keys.animation_data_create().action = act
        for i, (t, d) in enumerate(zip(times, weights, strict=True)):
            key = work.shape_key_add(name=f"{group} {t:g}", from_mix=False)
            shift = np.ascontiguousarray(d / unit, dtype="f")
            key.points.foreach_set("co", shift.ravel())
            check(np.array_equal(shift, array(key.points, "co", 3)), "位移轨读回失败")
            fc = act.fcurves.new(data_path=key.path_from_id("value"), index=0, action_group=group)
            fc.extrapolation = "CONSTANT"
            pts = fc.keyframe_points
            cut = [(times[k], float(i == k)) for k in range(max(i - 1, 0), min(i + 2, len(times)))]
            pts.add(len(cut))
            pts.foreach_set("co", np.asarray(cut, dtype="f").ravel())
            for p in pts:
                p.interpolation = "LINEAR"
            fc.update()
        if not keys.animation_data.action_slot:
            keys.animation_data.action = act
        mesh.update()
        graph = bpy.data.node_groups.new(group + " · " + o.name, "GeometryNodeTree")
        delta.wire(graph, work)
        mod = o.modifiers.new("造型台 · " + label, "NODES")
        mod.node_group = graph
        c.view_layer.update()
        return state(o)
    except Exception:
        delta.clear(o, mod, graph, work, mesh, act)
        raise
