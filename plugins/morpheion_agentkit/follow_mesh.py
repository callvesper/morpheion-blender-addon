# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Native post-armature interpolation of inserted vertices from the unchanged material prefix."""

from contextlib import contextmanager
import numpy as np

from .core import check


def supports(path):
    check(path.count > path.n and not path.movable().any(), "随面要求只增点且原点不动")
    rows = [path.describe(i) for i in range(path.n, path.count)]
    width = max(map(len, rows))
    check(
        1 <= width <= 16 and all(1 <= len(row) <= width for row in rows), "随面支持每个新增点至多 16 个原点"
    )
    ids = np.zeros((len(rows), width), dtype="<i4")
    values = np.zeros((len(rows), width), float)
    for i, row in enumerate(rows):
        for j, (k, weight) in enumerate(sorted(row, key=lambda v: (-v[1], v[0]))):
            ids[i, j] = k
            values[i, j] = weight
    check(
        np.all((ids >= 0) & (ids < path.n))
        and values.min() >= 0.0
        and np.max(abs(values.sum(1) - 1.0)) < 1.0e-9,
        "随面来源或权重无效",
    )
    return ids, values


def construct(target, path, graph, trace):
    ids, weights = supports(path)
    mesh = target.data
    check(len(mesh.vertices) == path.count, "随面点数不符")
    graph.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    graph.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def node(kind, title, x, y):
        item = graph.nodes.new(kind)
        item.label = title
        item.location = (x, y)
        return item

    def connect(value, slot):
        graph.links.new(value, slot)

    def field(name, values, kind, x, y):
        label = "随面_" + name
        check(mesh.attributes.get(label) is None, "随面属性重名")
        attr = mesh.attributes.new(name=label, type=kind, domain="POINT")
        trace.append(label)
        data = np.zeros(path.count, dtype={"INT": "i", "FLOAT": "f", "BOOLEAN": "?"}[kind])
        data[path.n :] = values
        attr.data.foreach_set("value", data)
        result = node("GeometryNodeInputNamedAttribute", name, x, y)
        result.data_type = kind
        result.inputs["Name"].default_value = label
        return result.outputs["Attribute"]

    def combine(mode, a, b, x, y):
        v = node("ShaderNodeVectorMath", dict(ADD="累加", SUBTRACT="相对首点", SCALE="加权")[mode], x, y)
        v.operation = mode
        connect(a, v.inputs[0])
        connect(b, v.inputs["Scale"] if mode == "SCALE" else v.inputs[1])
        return v.outputs["Vector"]

    source = node("NodeGroupInput", "骨架求值", -1100, 400).outputs["Geometry"]
    position = node("GeometryNodeInputPosition", "原顶点位置", -1090, 260).outputs["Position"]
    # Work relative to the strongest source, reducing cancellation at large coordinates.
    for j in range(ids.shape[1]):
        y = -390 * j
        addr = field("源" + str(j), ids[:, j], "INT", -1090, y)
        sample = node("GeometryNodeSampleIndex", "原材料点 " + str(j), -830, y)
        sample.data_type = "FLOAT_VECTOR"
        sample.domain = "POINT"
        sample.clamp = False
        connect(source, sample.inputs["Geometry"])
        connect(position, sample.inputs["Value"])
        connect(addr, sample.inputs["Index"])
        v = sample.outputs["Value"]
        if j == 0:
            anchor = accum = v
        else:
            w = field("权" + str(j), weights[:, j], "FLOAT", -600, y - 160)
            d = combine("SUBTRACT", v, anchor, -600, y + 40)
            delta = combine("SCALE", d, w, -370, y)
            accum = combine("ADD", accum, delta, -130 + 190 * j, 0)
    x = 60 + 190 * ids.shape[1]
    mask = field("新增", True, "BOOLEAN", x - 200, 400)
    place = node("GeometryNodeSetPosition", "仅约束新增点", x, 230)
    connect(source, place.inputs["Geometry"])
    connect(mask, place.inputs["Selection"])
    connect(accum, place.inputs["Position"])
    out = node("NodeGroupOutput", "材料面", x + 240, 230)
    connect(place.outputs["Geometry"], out.inputs["Geometry"])
    graph["原点数"] = path.n
    graph["新增点数"] = path.count - path.n
    graph["最大来源数"] = ids.shape[1]
    mesh.update()


@contextmanager
def attach(c, target, path):
    if path is None:
        yield None
        return
    import bpy

    trace = []
    mod = None
    graph = bpy.data.node_groups.new("随面 · 增点约束", "GeometryNodeTree")
    try:
        construct(target, path, graph, trace)
        mod = target.modifiers.new("随面 · 增点约束", "NODES")
        mod.node_group = graph
        c.view_layer.update()
        check(
            len(target.modifiers) == 2
            and target.modifiers[0].type == "ARMATURE"
            and target.modifiers[1] == mod,
            "随面应在骨架后求值",
        )
        yield graph
    finally:
        if mod is not None:
            target.modifiers.remove(mod)
        bpy.data.node_groups.remove(graph)
        for name in trace:
            if target.data.attributes.get(name):
                target.data.attributes.remove(target.data.attributes[name])
        c.view_layer.update()
