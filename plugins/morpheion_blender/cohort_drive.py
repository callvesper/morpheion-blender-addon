# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Native, shared, reversible adjustment after the members' existing deformations."""

import bpy
import numpy as np
from mathutils import Matrix

from .core import check
from .interpose_delta import graph_hash
from .response_curves import signature
from .workbench import fingerprint


def identity(o, installed=False, *, upper=False):
    check(
        o.type == "MESH"
        and len(o.data.vertices) > 0
        and not (
            o.library
            or o.data.library
            or o.override_library
            or o.data.override_library
            or o.parent
            or o.animation_data
            or o.constraints
            or o.data.animation_data
        )
        and np.array_equal(np.asarray(o.matrix_world), np.eye(4)),
        "请应用同移成员的物体变换，并使用本地、无父级与物体动画的网格 " + o.name,
    )
    mods = list(o.modifiers)
    if installed:
        mods = mods[:-2] if upper else mods[:-1]
    check(
        all(
            m.type in ("LATTICE", "ARMATURE") and m.object and m.show_viewport and m.show_render
            for m in mods
        ),
        "随行件当前只接受有效骨架或格架修改器 " + o.name,
    )
    keys = o.data.shape_keys
    action = None
    if keys and keys.animation_data:
        d = keys.animation_data
        check(
            d.action and d.action_slot and not (d.drivers or d.nla_tracks or d.use_tweak_mode),
            "形态动画来源不唯一",
        )
        action = signature(d.action, keys)[0]
    return dict(
        对象=o.name,
        数据=o.data.name,
        网格=fingerprint(o.data),
        动作=action,
        键序=[[k.name, k.frame] for k in keys.key_blocks] if keys else None,
        上游=[[m.name, m.type, m.object.name, m.vertex_group, m.invert_vertex_group] for m in mods],
    )


def wire(g, control):
    g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def node(kind, label, x, y):
        n = g.nodes.new(kind)
        n.name = n.label = label
        n.location = x, y
        return n

    src = node("NodeGroupInput", "原动作", -320, 240)
    dst = node("NodeGroupOutput", "输出", 240, 240)
    info = node("GeometryNodeObjectInfo", "组轨迹", -320, -20)
    info.transform_space = "ORIGINAL"
    info.inputs["Object"].default_value = control
    x = node("GeometryNodeTransform", "整体变换", -40, 240)
    link = g.links.new
    link(src.outputs["Geometry"], x.inputs["Geometry"])
    x.mode = "MATRIX"
    link(info.outputs["Transform"], x.inputs["Transform"])
    link(x.outputs["Geometry"], dst.inputs["Geometry"])


def animate(act, times, frames, unit):
    quats = np.array([list(Matrix(m[:3, :3].tolist()).to_quaternion()) for m in frames])
    check(quats[:, 0].min() > 0.5, "补量旋转过大，请拆段")
    shifts = np.array([m[:3, 3] for m in frames]) / unit
    for key, data in (("location", shifts), ("rotation_quaternion", quats)):
        for i, col in enumerate(data.T):
            f = act.fcurves.new(data_path=key, index=i, action_group="同移")
            pts = f.keyframe_points
            pts.add(len(col))
            co = np.ascontiguousarray(np.column_stack([times, col]), dtype="f")
            pts.foreach_set("co", co.ravel())
            for p in pts:
                p.interpolation = "LINEAR"
            f.update()


def clear(mods, g, work, a):
    for o, mod in mods:
        o.modifiers.remove(mod)
    if g is not None:
        bpy.data.node_groups.remove(g, do_unlink=False)
    if work is not None:
        bpy.data.objects.remove(work, do_unlink=False)
    if a is not None:
        bpy.data.actions.remove(a, do_unlink=False)


def create(c, items, rule, frames):
    g = work = a = None
    mods = []
    try:
        work = bpy.data.objects.new("同移轨 · " + rule.name, None)
        work.rotation_mode = "QUATERNION"
        a = bpy.data.actions.new("共用偏移 · " + rule.name)
        animate(a, rule.times, frames, c.scene.unit_settings.scale_length * 1000.0)
        work.animation_data_create().action = a
        g = bpy.data.node_groups.new("同移 · " + rule.name, "GeometryNodeTree")
        wire(g, work)
        for k in rule.members:
            o = items[k]
            mod = o.modifiers.new("同移 · " + rule.name, "NODES")
            mods.append((o, mod))
            mod.node_group = g
        c.view_layer.update()
        return mods, g, work, a
    except Exception:
        clear(mods, g, work, a)
        raise


def attached(group, *, above=()):
    mods = []
    graph = None
    for o in group:
        j = 2 if o in above else 1
        check(len(o.modifiers) >= j and o.modifiers[-j].type == "NODES", "缺少同移修改器 " + o.name)
        m = o.modifiers[-j]
        if not mods:
            graph = m.node_group
        check(
            graph and m.node_group == graph and m.show_viewport and m.show_render and not m.keys(),
            "同移组分离、修改或停用",
        )
        mods.append((o, m))
    check(
        graph.users == len(mods) and not graph.use_fake_user and "组轨迹" in graph.nodes,
        "同移节点另有用户或被编辑",
    )
    work = graph.nodes["组轨迹"].inputs["Object"].default_value
    check(
        work
        and work.type == "EMPTY"
        and work.users == 1
        and not work.use_fake_user
        and not work.users_collection
        and not work.parent
        and not work.constraints
        and not work.keys()
        and not work.library
        and work.rotation_mode == "QUATERNION"
        and list(work.scale) == [1.0] * 3
        and list(work.delta_scale) == [1.0] * 3
        and not any(work.delta_location)
        and list(work.delta_rotation_quaternion) == [1.0, 0.0, 0.0, 0.0],
        "共用轨迹被编辑或另有使用者",
    )
    d = work.animation_data
    check(
        d
        and d.action
        and not (d.drivers or d.nla_tracks or d.use_tweak_mode)
        and d.action_influence == 1.0
        and d.action_blend_type == "REPLACE"
        and d.action_extrapolation == "HOLD",
        "轨迹曲线被改",
    )
    return mods, graph, work, d.action


def state(parts):
    mods, g, work, a = parts
    return dict(
        轨迹=work.name,
        节点=graph_hash(g, counts=(4, 3)),
        动作=signature(a, work)[0],
        修改器=[[obj.name, m.name] for obj, m in mods],
    )
