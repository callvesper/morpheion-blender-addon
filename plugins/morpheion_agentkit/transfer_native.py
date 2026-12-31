# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A shared Geometry Nodes field. One seven-point control mesh and one linear clock."""

import bpy
import numpy as np

from . import interpose_keys
from .core import check
from .interpose_delta import graph_hash
from .lock_mesh import number_array
from .pose import stamp


def curve(helper, plan, unit):
    data = plan.data.copy()
    data[:, [0, 2, 3]] /= unit
    helper.data.vertices.foreach_set("co", number_array(data[0]))
    helper.data.update()
    helper.shape_key_add(name="静止", from_mix=False)
    keys = helper.data.shape_keys
    keys.use_relative = False
    keys.key_blocks[0].interpolation = "KEY_LINEAR"
    times = []
    for row, t in zip(data, plan.knots, strict=True):
        block = helper.shape_key_add(name=f"转移 {t:.4f}", from_mix=False)
        block.interpolation = "KEY_LINEAR"
        block.data.foreach_set("co", number_array(row))
        times.append((t, block.frame))
    keys.eval_time = times[0][1]
    return keys, times


def wire(g, helper, plan, unit):
    g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def node(kind, txt, x, y):
        ob = g.nodes.new(kind)
        ob.name = ob.label = txt
        ob.location = x, y
        return ob

    link = g.links.new
    source = node("NodeGroupInput", "原动作", 930, 540)
    final = node("NodeGroupOutput", "随动网格", 1510, 540)
    apply = node("GeometryNodeSetPosition", "叠加转移", 1250, 540)
    link(source.outputs[0], apply.inputs["Geometry"])
    link(apply.outputs["Geometry"], final.inputs[0])
    pos = node("GeometryNodeInputPosition", "面上位置", -1280, -20).outputs["Position"]
    info = node("GeometryNodeObjectInfo", "转移轨", -1280, 440)
    info.transform_space = "ORIGINAL"
    info.inputs["Object"].default_value = helper

    def take(i, title):
        n = node("GeometryNodeSampleIndex", title, -1020, 670 - 262 * i)
        n.data_type = "FLOAT_VECTOR"
        n.domain = "POINT"
        n.clamp = False
        n.inputs["Index"].default_value = i
        link(info.outputs["Geometry"], n.inputs["Geometry"])
        link(pos, n.inputs["Value"])
        return n.outputs["Value"]

    def v(op, title, x, y, a, b=None):
        opnode = node("ShaderNodeVectorMath", title, x, y)
        opnode.operation = op
        link(a, opnode.inputs[0])
        if b is not None:
            link(b, opnode.inputs["Scale" if op == "SCALE" else 1])
        return opnode.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT") else "Vector"]

    def ramp(title, span, invert, x, y):
        node1 = node("ShaderNodeMapRange", title, x, y)
        node1.data_type = "FLOAT"
        node1.interpolation_type = "SMOOTHERSTEP"
        node1.clamp = True
        link(distance, node1.inputs[0])
        node1.inputs[1].default_value = span[0] / unit
        node1.inputs[2].default_value = span[1] / unit
        node1.inputs[3].default_value = 1.0 if invert else 0.0
        node1.inputs[4].default_value = 0.0 if invert else 1.0
        return node1.outputs["Result"]

    diff = v("SUBTRACT", "相对锚点", -765, 600, pos, take(0, "根部锚点"))
    if plan.mode != "球面":
        axis = v("NORMALIZE", "同向单位轴", -765, 370, take(1, "轴向"))
        depth = v("DOT_PRODUCT", "轴向位置", -558, 400, diff, axis)
        if plan.mode == "径向":
            along = v("SCALE", "轴上分量", -354, 385, axis, depth)
            delta = v("SUBTRACT", "横向距离向量", -152, 580, diff, along)
            distance = v("LENGTH", "到轴距离", 48, 560, delta)
        else:
            distance = depth
    else:
        distance = v("LENGTH", "到锚距离", -560, 550, diff)
    weight = ramp("根部保护", plan.active, False, 360, 540)
    base = v("SUBTRACT", "相对中心", -735, 90, pos, take(2, "原中心"))
    move = take(3, "平移")
    combine = node("ShaderNodeCombineXYZ", "转动改量", 110, -260)
    for j, title in enumerate("XYZ"):
        row = take(4 + j, title + " 行")
        entry = v("DOT_PRODUCT", title + " 投影", -310, -210 - j * 226, row, base)
        link(entry, combine.inputs[j])
    change = combine.outputs[0]
    if plan.outer is not None:
        end = ramp("远端留向", plan.outer, True, 360, 58)
        change = v("SCALE", "释放角度", 571, -147, change, end)
    full = v("ADD", "合入平移", 776, 20, move, change)
    step = v("SCALE", "锚点向外传播", 1000, 157, full, weight)
    link(step, apply.inputs["Offset"])


def clear(mods, g, work, mesh, a):
    for o, m in mods:
        o.modifiers.remove(m)
    if g is not None:
        bpy.data.node_groups.remove(g, do_unlink=False)
    if work is not None:
        bpy.data.objects.remove(work, do_unlink=False)
    if mesh is not None:
        bpy.data.meshes.remove(mesh, do_unlink=False)
    if a is not None:
        bpy.data.actions.remove(a, do_unlink=False)


def inspect(items):
    group = None
    mods = []
    for o in items.values():
        check(o.modifiers and o.modifiers[-1].type == "NODES", "缺少末端转移修改器 " + o.name)
        m = o.modifiers[-1]
        if group is None:
            group = m.node_group
        check(
            group and m.node_group == group and m.show_viewport and m.show_render and not m.keys(),
            "转移组分离、停用或新增参数 " + o.name,
        )
        mods.append((o, m))
    check(
        group and group.users == len(items) and not group.use_fake_user and "转移轨" in group.nodes,
        "转移节点另有用户或被编辑",
    )
    work = group.nodes["转移轨"].inputs["Object"].default_value
    check(
        work
        and work.type == "MESH"
        and work.users == 1
        and not work.users_collection
        and work.hide_render
        and not (
            work.use_fake_user
            or work.modifiers
            or work.keys()
            or work.asset_data
            or work.data.keys()
            or work.data.use_fake_user
        )
        and work.data.users == 1
        and len(work.data.vertices) == 7
        and not work.data.edges
        and not work.data.polygons
        and np.array_equal(np.asarray(work.matrix_world), np.eye(4)),
        "转移控制网格不符或另有用户",
    )
    keys, fc = interpose_keys.track(work)
    check(
        not keys.use_fake_user and not keys.library and not keys.keys() and len(keys.key_blocks) >= 3,
        "转移轨键组变化",
    )
    action = keys.animation_data.action
    return mods, group, work, work.data, action


def state(items):
    mods, g, work, mesh, act = inspect(items)
    settings = [
        [
            n.name,
            getattr(n, "operation", None),
            getattr(n, "interpolation_type", None),
            getattr(n, "use_clamp", None),
        ]
        for n in g.nodes
    ]
    return dict(
        节点=stamp([graph_hash(g, counts=(len(g.nodes), len(g.links))), settings]),
        轨迹=interpose_keys.identity(work),
        修改器=[[o.name, m.name] for o, m in mods],
    )


def create(c, items, plan, unit):
    group = work = mesh = a = None
    mods = []
    try:
        mesh = bpy.data.meshes.new("转移参数 · " + plan.name)
        mesh.vertices.add(7)
        work = bpy.data.objects.new("引导轨 · " + plan.name, mesh)
        work.hide_render = True
        keys, times = curve(work, plan, unit)
        a = bpy.data.actions.new("转移时间 · " + plan.name)
        keys.animation_data_create().action = a
        fc = a.fcurves.new(data_path="eval_time", index=0, action_group="跟随")
        fc.extrapolation = "CONSTANT"
        pts = fc.keyframe_points
        pts.add(len(times))
        pts.foreach_set("co", np.asarray(times, dtype="f").ravel())
        for p in pts:
            p.interpolation = "LINEAR"
        fc.update()
        if not keys.animation_data.action_slot:
            keys.animation_data.action = a
        group = bpy.data.node_groups.new("转移 · " + plan.name, "GeometryNodeTree")
        wire(group, work, plan, unit)
        for o in items.values():
            mod = o.modifiers.new("造型台 · 转移", "NODES")
            mods.append((o, mod))
            mod.node_group = group
        c.view_layer.update()
        return state(items)
    except Exception:
        clear(mods, group, work, mesh, a)
        raise
