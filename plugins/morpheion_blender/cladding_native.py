# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Link an editable polygon layer to positions of an evaluated mesh without altering the latter."""

from . import json_io as json

import bpy
import numpy as np

from . import cloth_mesh, paint_bind, paint_native, photo_mount
from .cladding import LINK, OTHER, UV
from .cloth import Cloth
from .core import check
from .interpose_delta import graph_hash
from .live import array, fingerprint
from .lock_guard import evaluated
from .pose import stamp
from .workbench import fingerprint as mesh_key

ATTR = "造型台覆层"


def addresses(mesh):
    return array(mesh.polygons, "loop_total", 1, "i").ravel(), array(
        mesh.loops, "vertex_index", 1, "i"
    ).ravel()


def surface(source, plan):
    base = source.data
    counts, vid = addresses(base)
    uv = base.uv_layers.get(plan.uv) if plan.uv else base.uv_layers.active
    check(uv and len(uv.uv) == len(vid), "请指定有效的承载 UV 层")
    heavy = None
    if plan.mode != "法线":
        check(
            source.get("生成器") == cloth_mesh.OWNER and cloth_mesh.SOURCE in source, "请选择造型台厚裁片"
        )
        heavy = Cloth(json.loads(source[cloth_mesh.SOURCE]))
    plan.select(counts, vid, array(uv.uv, "vector", 2), cloth=heavy)
    plan.loops = fingerprint(vid)
    plan.sizes = fingerprint(counts)
    plan.reference = stamp(
        [
            source.name,
            source.data.name,
            len(base.vertices),
            plan.loops,
            plan.sizes,
            uv.name,
            fingerprint(plan.coordinates),
            fingerprint(plan.source),
        ]
    )
    return plan


def sample(dg, source, plan, unit):
    obj = source.evaluated_get(dg)
    mesh = obj.data
    counts, vid = addresses(mesh)
    check(
        len(mesh.vertices) == len(source.data.vertices)
        and fingerprint(counts) == plan.sizes
        and fingerprint(vid) == plan.loops,
        "求值后的承载拓扑发生变化",
    )
    m = np.array(obj.matrix_world)
    r = m[:3, :3]
    check(np.linalg.det(r) > 0 and np.allclose(r.T @ r, np.eye(3), rtol=0, atol=3.0e-6), "请先应用承载缩放")
    n = array(mesh.vertices, "normal", 3) @ r.T if plan.paired is None else None
    p, f = evaluated(source, dg, unit)
    return plan.place(p, n), p, f


def wire(g, target, plan, unit):
    g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def node(kind, key, x, y):
        o = g.nodes.new(kind)
        o.name = o.label = key
        o.location = x, y
        return o

    root = node("NodeGroupInput", "原面与点序", -590, 515)
    dst = node("NodeGroupOutput", "覆层", 770, 470)
    setpos = node("GeometryNodeSetPosition", "随面定位", 520, 480)
    info = node("GeometryNodeObjectInfo", "指定承载", -1060, 300)
    info.transform_space = "RELATIVE"
    info.inputs["Object"].default_value = target
    pos = node("GeometryNodeInputPosition", "承载位置", -1040, 15)
    link = g.links.new
    link(root.outputs["Geometry"], setpos.inputs["Geometry"])
    link(setpos.outputs["Geometry"], dst.inputs["Geometry"])

    def pick(field, label, y, coord):
        idx = node("GeometryNodeInputNamedAttribute", label + "号", -810, y)
        idx.data_type = "INT"
        idx.inputs["Name"].default_value = field
        take = node("GeometryNodeSampleIndex", label, -560, y)
        take.data_type = "FLOAT_VECTOR"
        take.domain = "POINT"
        take.clamp = False
        link(info.outputs["Geometry"], take.inputs["Geometry"])
        link(idx.outputs["Attribute"], take.inputs["Index"])
        link(coord, take.inputs["Value"])
        return take.outputs["Value"]

    def vector(op, label, x, y, *values):
        ob = node("ShaderNodeVectorMath", label, x, y)
        ob.operation = op
        for i, v in enumerate(values):
            link(v, ob.inputs[i])
        return ob

    center = pick(LINK, "表面点", 220, pos.outputs["Position"])
    if plan.paired is not None:
        other = pick(OTHER, "对应点", -80, pos.outputs["Position"])
        n = vector("SUBTRACT", "内外朝向", -330, 35, center, other).outputs[0]
    else:
        real = node("GeometryNodeInputNormal", "承载法向", -1040, -240)
        n = pick(LINK, "法向", -80, real.outputs[0])
    unit_n = vector("NORMALIZE", "单位方向", -130, 35, n)
    step = vector("SCALE", "离面距离", 60, 105, unit_n.outputs[0])
    step.inputs["Scale"].default_value = plan.offset / unit
    dest = vector("ADD", "合并偏移", 275, 190, center, step.outputs[0])
    link(dest.outputs[0], setpos.inputs["Position"])


def write_mesh(mesh, plan, xyz, unit):
    mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(xyz / unit, dtype="f").ravel())
    mesh.loops.add(len(plan.faces))
    mesh.loops.foreach_set("vertex_index", plan.faces)
    mesh.polygons.add(len(plan.counts))
    mesh.polygons.foreach_set(
        "loop_start", np.ascontiguousarray(np.cumsum(plan.counts) - plan.counts, dtype="i")
    )
    mesh.polygons.foreach_set("use_smooth", np.ones(len(plan.counts), dtype="?"))
    mesh.update(calc_edges=True)
    check(not mesh.validate(verbose=False), "覆层原面关系无效")
    for key, v in [(LINK, plan.source), (OTHER, plan.paired)]:
        if v is not None:
            attr = mesh.attributes.new(key, "INT", "POINT")
            attr.data.foreach_set("value", v)
    layer = mesh.uv_layers.new(name=UV)
    layer.uv.foreach_set("vector", plan.coordinates.ravel())
    mesh.update()


def build(c, source, plan, xyz, unit):
    return attach(c, source, plan, xyz, unit, write_mesh, wire, "造型台 · 覆层")


def attach(c, source, plan, xyz, unit, write, connect, title):
    check(
        plan.object not in bpy.data.objects and plan.group not in bpy.data.collections,
        "已有同名覆层或集合，换名或先撤回",
    )
    group = mesh = o = graph = material = None
    try:
        group = bpy.data.collections.new(plan.group)
        mesh = bpy.data.meshes.new(plan.object)
        write(mesh, plan, xyz, unit)
        o = bpy.data.objects.new(plan.object, mesh)
        group.objects.link(o)
        matname = plan.object
        material = paint_native.build(matname, plan.material)
        mesh.materials.append(material)
        graph = bpy.data.node_groups.new(plan.group, "GeometryNodeTree")
        connect(graph, source, plan, unit)
        o.modifiers.new(title, "NODES").node_group = graph
        homes = photo_mount.attach(c, group)
        return o, homes
    except Exception:
        release(o, group, mesh, graph, material)
        raise


def release(o, group, mesh, graph, mat):
    if o:
        bpy.data.objects.remove(o, do_unlink=True)
    if mesh:
        bpy.data.meshes.remove(mesh, do_unlink=False)
    if graph:
        bpy.data.node_groups.remove(graph, do_unlink=False)
    if mat:
        bpy.data.materials.remove(mat, do_unlink=False)
    if group:
        bpy.data.collections.remove(group, do_unlink=False)


def remove(c, o, homes):
    group = o.users_collection[0]
    mesh = o.data
    graph = o.modifiers[0].node_group
    mat = mesh.materials[0]
    photo_mount.detach(c, group, homes)
    release(o, group, mesh, graph, mat)
    c.view_layer.update()


def asset(c, o, homes, *, record=ATTR):
    check(
        c.mode == "OBJECT"
        and o
        and o.type == "MESH"
        and o.mode == "OBJECT"
        and not (
            o.library
            or o.override_library
            or o.animation_data
            or o.parent
            or o.constraints
            or o.asset_data
            or o.use_fake_user
            or o.hide_render
            or o.hide_viewport
        )
        and len(o.users_collection) == 1
        and o.users == 1
        and len(o.modifiers) == 1
        and np.array_equal(np.asarray(o.matrix_world), np.eye(4))
        and len(o.material_slots) == 1
        and o.material_slots[0].link == "DATA"
        and not o.vertex_groups
        and set(o.keys()) <= {record},
        "请保留手改、另有用户或挂点的覆层",
    )
    group = o.users_collection[0]
    check(
        len(group.objects) == 1 and not group.keys() and not (group.hide_select or group.hide_render),
        "覆层集合有修改",
    )
    photo_mount.audit(c, group, homes)
    mesh = o.data
    check(
        mesh.users == 1
        and not (
            mesh.keys()
            or mesh.animation_data
            or mesh.shape_keys
            or mesh.library
            or mesh.asset_data
            or mesh.use_fake_user
        ),
        "保留编辑过的覆层网格",
    )
    mod = o.modifiers[0]
    check(
        mod.type == "NODES" and mod.show_viewport and mod.show_render and not mod.keys() and mod.node_group,
        "覆层修改器改变",
    )
    g = mod.node_group
    check(g.users == 1 and not g.use_fake_user and "指定承载" in g.nodes, "保留另有使用者的覆层节点")
    source = g.nodes["指定承载"].inputs["Object"].default_value
    check(
        source
        and source != o
        and source.type == "MESH"
        and c.view_layer.objects.get(source.name) == source,
        "承载引用变化",
    )
    attrs = []
    for key in [LINK, OTHER]:
        z = mesh.attributes.get(key)
        if z:
            attrs.append((key, fingerprint(array(z.data, "value", 1, "i"))))
    mat = mesh.materials[0]
    check(mat and mat.users == 1, "覆层材质被移除或另有用户")
    gm = graph_hash(g, counts=(len(g.nodes), len(g.links)))
    return stamp(
        [
            group.name,
            o.name,
            mesh.name,
            mesh_key(mesh),
            attrs,
            mod.name,
            gm,
            sorted((node.name, node.bl_idname, getattr(node, "operation", None)) for node in g.nodes),
            mat.name,
            paint_bind.signature(mat),
        ]
    ), source
