# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Point-wise, additive motion. The original shape-key stack remains byte-for-byte intact."""

import bpy
import numpy as np

from .core import check
from .live import array
from .pose import stamp
from .response_curves import signature
from .workbench import fingerprint


def wire(graph, work):
    graph.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    graph.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def add(kind, name, x, y):
        node = graph.nodes.new(kind)
        node.name = node.label = name
        node.location = x, y
        return node

    src = add("NodeGroupInput", "原生形态", -280, 310)
    dst = add("NodeGroupOutput", "输出", 300, 310)
    place = add("GeometryNodeSetPosition", "加上补量", 30, 310)
    info = add("GeometryNodeObjectInfo", "补量轨", -610, 20)
    info.transform_space = "ORIGINAL"
    info.inputs["Object"].default_value = work
    pos = add("GeometryNodeInputPosition", "逐点位移", -610, -260)
    idx = add("GeometryNodeInputIndex", "原点号", -610, -350)
    sample = add("GeometryNodeSampleIndex", "同号采样", -280, 10)
    sample.data_type = "FLOAT_VECTOR"
    sample.domain = "POINT"
    link = graph.links.new
    link(src.outputs["Geometry"], place.inputs["Geometry"])
    link(info.outputs["Geometry"], sample.inputs["Geometry"])
    link(pos.outputs["Position"], sample.inputs["Value"])
    link(idx.outputs["Index"], sample.inputs["Index"])
    link(sample.outputs["Value"], place.inputs["Offset"])
    link(place.outputs["Geometry"], dst.inputs["Geometry"])


def graph_hash(g, *, counts=(7, 6)):
    def value(slot):
        v = getattr(slot, "default_value", None)
        if v is None or type(v) in (int, float, bool, str):
            return v
        if isinstance(v, bpy.types.ID):
            return [v.id_type, v.name]
        return list(v)

    check(
        (len(g.nodes), len(g.links)) == counts
        and not g.animation_data
        and not g.library
        and not g.asset_data
        and not g.keys(),
        "补样节点数量、链接或属性有变化",
    )
    rows = []
    for node in g.nodes:
        entries = [[i.identifier, value(i)] for i in node.inputs]
        props = [
            getattr(node, p, None)
            for p in ("data_type", "domain", "clamp", "transform_space", "is_active_output")
        ]
        if node.bl_idname == "GeometryNodeTransform":
            props.append(node.mode)
        rows.append([node.name, node.bl_idname, node.mute, entries, props])
    links = sorted(
        [
            line.from_node.name,
            line.from_socket.identifier,
            line.to_node.name,
            line.to_socket.identifier,
            line.is_muted,
        ]
        for line in g.links
    )
    interface = [[s.name, s.in_out, s.identifier, s.socket_type] for s in g.interface.items_tree]
    return stamp([g.name, rows, links, interface])


def patch(o):
    check(len(o.modifiers) == 1 and o.modifiers[0].type == "NODES", "补样修改器被移除或插入其他修改器")
    return channel(o, o.modifiers[0])


def channel(o, mod):
    """Read one named additive overlay. The caller must validate modifier order."""
    check(mod and mod.type == "NODES" and o.modifiers.get(mod.name) == mod, "节点不属于目标对象")
    g = mod.node_group
    check(
        g
        and mod.show_viewport
        and mod.show_render
        and not mod.keys()
        and g.users == 1
        and not g.use_fake_user
        and "补量轨" in g.nodes,
        "节点组被替换、停用或另有用户",
    )
    arm = g.nodes["补量轨"].inputs["Object"].default_value
    check(
        arm
        and arm.type == "MESH"
        and arm.users == 1
        and not arm.users_collection
        and not arm.library
        and not (
            arm.parent
            or arm.constraints
            or arm.animation_data
            or arm.modifiers
            or arm.use_fake_user
            or arm.keys()
        )
        and arm.hide_render
        and arm.data.users == 1
        and not arm.data.keys()
        and not arm.data.animation_data
        and not arm.data.materials
        and not arm.data.polygons
        and len(arm.data.vertices) == len(o.data.vertices),
        "逐点补量对象被编辑或共享",
    )
    keys = arm.data.shape_keys
    check(
        keys
        and keys.users == 1
        and keys.use_relative
        and not keys.keys()
        and keys.animation_data
        and keys.animation_data.action
        and not (keys.animation_data.nla_tracks or keys.animation_data.drivers)
        and keys.animation_data.action_influence == 1.0
        and keys.animation_data.action_blend_type == "REPLACE"
        and not arm.show_only_shape_key,
        "补量形态或驱动改变",
    )
    return mod, g, arm, keys


def read(o):
    return describe(*patch(o))


def describe(mod, g, helper, keys):
    return dict(
        修改器=mod.name,
        节点=graph_hash(g),
        轨迹=helper.name,
        数据=helper.data.name,
        形态=keys.name,
        仅作节点输入=not helper.users_collection,
        变换=np.asarray(helper.matrix_world).tolist(),
        指纹=fingerprint(helper.data),
        动作=signature(keys.animation_data.action, keys)[0],
    )


def clear(o, mod, graph, work, mesh, act):
    if mod is not None:
        o.modifiers.remove(mod)
    if graph is not None:
        bpy.data.node_groups.remove(graph, do_unlink=False)
    if work is not None:
        bpy.data.objects.remove(work, do_unlink=True)
    if mesh is not None:
        bpy.data.meshes.remove(mesh, do_unlink=False)
    if act is not None:
        bpy.data.actions.remove(act, do_unlink=False)


def remove(o):
    mod, graph, work, keys = patch(o)
    clear(o, mod, graph, work, work.data, keys.animation_data.action)


def create(c, target, rows, trial):
    o = target.o
    mesh = work = graph = mod = act = None
    try:
        mesh = bpy.data.meshes.new("补量 · " + o.name)
        mesh.vertices.add(len(o.data.vertices))
        mesh.update()
        work = bpy.data.objects.new("补量 · " + o.name, mesh)
        # The node owns this datablock directly. Never add it to the stage or any shared scene.
        work.hide_render = True
        work.shape_key_add(name="零位", from_mix=False)
        keys = mesh.shape_keys
        act = bpy.data.actions.new("间帧 · " + o.name)
        keys.animation_data_create().action = act
        names = []
        for row in rows:
            i = row["起帧"]
            times = [i, *row["留键"], i + 1]
            for a, t, b in zip(times, times[1:], times[2:]):
                key = work.shape_key_add(name=f"增量 {t}", from_mix=False)
                names.append(key.name)
                shift = target.local_delta(trial[t] - target.raw[t])
                key.points.foreach_set("co", shift.ravel())
                check(np.array_equal(shift, array(key.points, "co", 3)), "补量坐标写后变化")
                path = key.path_from_id("value")
                fc = act.fcurves.new(data_path=path, index=0, action_group="间帧补量")
                pts = fc.keyframe_points
                pts.add(3)
                pts.foreach_set("co", np.asarray([a, 0.0, t, 1.0, b, 0.0], dtype="f"))
                for p in pts:
                    p.interpolation = "LINEAR"
                fc.update()
        check(names and len(names) == len(act.fcurves), "曲线不完整")
        if not keys.animation_data.action_slot:
            keys.animation_data.action = act
        mesh.update()
        graph = bpy.data.node_groups.new("逐点补量 · " + o.name, "GeometryNodeTree")
        wire(graph, work)
        mod = o.modifiers.new("间帧补样", "NODES")
        mod.node_group = graph
        c.view_layer.update()
        read(o)
        return names
    except Exception:
        clear(o, mod, graph, work, mesh, act)
        raise
