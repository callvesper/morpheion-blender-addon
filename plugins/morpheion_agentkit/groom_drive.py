# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Put reversible bind-space offsets on existing lock meshes and poly guides, before their lattices."""

import bpy
import numpy as np

from . import interpose_delta as delta
from . import lock_mesh
from .core import check
from .live import array
from .pose import stamp
from .workbench import fingerprint


def lattice(mod):
    v = mod.object
    check(
        mod.type == "LATTICE" and v and v.type == "LATTICE" and mod.show_viewport and mod.show_render,
        "只支持原有的已启用格架",
    )
    return [
        mod.type,
        mod.name,
        v.name,
        v.data.name,
        mod.strength,
        mod.vertex_group,
        mod.invert_vertex_group,
    ]


def identity(c, obj, active):
    data = obj.data
    check(
        obj.get("生成器") == lock_mesh.OWNER
        and obj.type in ("MESH", "CURVE")
        and not obj.library
        and not data.library
        and not obj.override_library
        and data.users == 1
        and not obj.animation_data
        and not obj.constraints
        and not data.animation_data
        and not data.shape_keys
        and c.view_layer.objects.get(obj.name) == obj,
        "请使用本地独占发层和折线引导，不可另有形态键、驱动、约束或物体动画",
    )
    mods = list(obj.modifiers)[int(active) :]
    check(all(m.type == "LATTICE" for m in mods), "梳理仅前置于格架或用于静止发层")
    return dict(
        物体=obj.name,
        数据=data.name,
        层=obj["层"],
        类型=obj.type,
        格架=[lattice(m) for m in mods],
        网格=fingerprint(data),
        材质=[m.name if m else None for m in data.materials],
        原记录=stamp([obj.get(k) for k in (lock_mesh.SOURCE, lock_mesh.BACK, lock_mesh.CHECK, "发束单位")]),
        父级=[obj.parent.name if obj.parent else None, obj.parent_type, obj.parent_bone],
        父逆=np.asarray(obj.matrix_parent_inverse).tolist(),
        局部=np.asarray(obj.matrix_basis).tolist(),
    )


def paired(c, mesh, unit, active):
    check(
        mesh.type == "MESH"
        and mesh.get("发束单位") == unit
        and lock_mesh.SOURCE in mesh
        and lock_mesh.GUIDE in mesh,
        "需要原单位的发束网格",
    )
    guide = mesh[lock_mesh.GUIDE]
    check(
        guide
        and guide.type == "CURVE"
        and guide.get("层") == mesh.get("层")
        and guide.data.dimensions == "3D"
        and np.allclose(np.asarray(mesh.matrix_world), np.asarray(guide.matrix_world), atol=2.0e-7, rtol=0),
        "层与引导身份或变换不匹配",
    )
    return guide, [identity(c, o, active) for o in (mesh, guide)]


def installed(o):
    check(len(o.modifiers) > 0 and o.modifiers[0].type == "NODES", "梳理节点已移动或丢失")
    mod = o.modifiers[0]
    graph = mod.node_group
    check(
        graph
        and mod.show_render
        and mod.show_viewport
        and not mod.keys()
        and graph.users == 1
        and not graph.use_fake_user
        and "补量轨" in graph.nodes,
        "请保留梳理节点的设置、顺序和独占关系",
    )
    ref = graph.nodes["补量轨"]
    check("Object" in ref.inputs, "补量对象插口缺失")
    helper = ref.inputs["Object"].default_value
    check(
        helper
        and helper.type == "MESH"
        and not helper.use_fake_user
        and not helper.asset_data
        and not helper.animation_data
        and not helper.library
        and not helper.parent
        and not helper.modifiers
        and not helper.constraints
        and helper.users == 1
        and not helper.users_collection
        and not helper.keys()
        and helper.hide_render,
        "补量网格被移用或已改动",
    )
    mesh = helper.data
    check(
        mesh
        and not mesh.shape_keys
        and not mesh.library
        and not mesh.animation_data
        and not mesh.materials
        and not mesh.keys()
        and not mesh.edges
        and not mesh.polygons
        and mesh.users == 1
        and not mesh.use_fake_user
        and not mesh.asset_data
        and all(
            a.name
            in {
                "position",
                ".select_vert",
                "sharp_face",
                "material_index",
                ".edge_verts",
                ".corner_vert",
                ".corner_edge",
            }
            for a in mesh.attributes
        ),
        "补量被另用、添加属性或已编辑",
    )
    tag = dict(
        修改器=mod.name,
        节点=delta.graph_hash(graph, counts=(8, 7) if o.type == "CURVE" else (7, 6)),
        辅助=helper.name,
        数据=mesh.name,
        变换=np.asarray(helper.matrix_basis).tolist(),
        逐点=fingerprint(mesh),
    )
    return tag, (o, mod, graph, helper, mesh, None)


def create(o, shift):
    mesh = helper = graph = mod = None
    try:
        mesh = bpy.data.meshes.new("梳理差值 · " + o.name)
        mesh.vertices.add(len(shift))
        mesh.vertices.foreach_set("co", np.ascontiguousarray(shift, dtype="f").ravel())
        mesh.update()
        check(np.array_equal(array(mesh.vertices, "co", 3), shift), "逐点补量写后变化")
        helper = bpy.data.objects.new("梳理差值 · " + o.name, mesh)
        helper.hide_render = True
        graph = bpy.data.node_groups.new("梳理 · " + o.name, "GeometryNodeTree")
        delta.wire(graph, helper)
        if o.type == "CURVE":
            # Keep the source POLY splines editable. Later legacy lattice modifiers require
            # an edge mesh at this point or a deforming guide evaluates to empty geometry.
            check(
                not o.data.extrude
                and not o.data.bevel_depth
                and not o.data.bevel_object
                and not o.data.taper_object,
                "请使用没有倒角、挤出或轮廓对象的折线引导",
            )
            target = graph.nodes["输出"]
            dst = target.inputs["Geometry"]
            link = dst.links[0]
            src = link.from_socket
            graph.links.remove(link)
            edges = graph.nodes.new("GeometryNodeCurveToMesh")
            edges.name = edges.label = "引导折线"
            edges.location = 300, 310
            target.location = 560, 310
            graph.links.new(src, edges.inputs["Curve"])
            graph.links.new(edges.outputs["Mesh"], dst)
        mod = o.modifiers.new("发束梳理", "NODES")
        mod.node_group = graph
        if len(o.modifiers) > 1:
            o.modifiers.move(len(o.modifiers) - 1, 0)
        return installed(o)
    except Exception:
        delta.clear(o, mod, graph, helper, mesh, None)
        raise
