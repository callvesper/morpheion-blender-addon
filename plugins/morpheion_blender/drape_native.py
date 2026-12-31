# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Live positions from an indexed rail. Only the new panel owns attributes and a modifier."""

import bpy
import numpy as np

from . import band_metric
from . import cladding_native as mount
from .core import check
from .drape import DX, DY, REST, SAMPLES, UV, X, Y
from .live import array, fingerprint
from .lock_guard import evaluated
from .pose import stamp

ATTR = "造型台叠片"


def surface(source, plan):
    counts, ids = mount.addresses(source.data)
    size = len(source.data.vertices)
    check(plan.last < size and len(counts), "脊线点号超过承载或承载无面")
    plan.loops = fingerprint(ids)
    plan.sizes = fingerprint(counts)
    plan.reference = stamp([source.name, source.data.name, size, plan.loops, plan.sizes])
    return plan


def sample(dg, source, plan, unit):
    mesh = source.evaluated_get(dg).data
    counts, ids = mount.addresses(mesh)
    check(
        len(mesh.vertices) == len(source.data.vertices)
        and fingerprint(ids) == plan.loops
        and fingerprint(counts) == plan.sizes,
        "叠片承载求值后点面顺序变化",
    )
    p, f = evaluated(source, dg, unit)
    return plan.place(p), p, f


def write_mesh(mesh, plan, xyz, unit):
    mesh.from_pydata((xyz / unit).tolist(), [], plan.quads.tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(plan.counts), dtype="?"))
    mesh.update()
    check(not mesh.validate(verbose=False), "叠片网格非法")
    for key, (kind, a) in plan.attributes(xyz, unit).items():
        attr = mesh.attributes.new(key, kind, "POINT")
        name = "vector" if kind == "FLOAT_VECTOR" else "value"
        attr.data.foreach_set(name, np.ascontiguousarray(a, dtype="i" if kind == "INT" else "f").ravel())
    layer = mesh.uv_layers.new(name=UV)
    layer.uv.foreach_set("vector", plan.uv.ravel())
    band = plan.material.get("纹路")
    if band:
        uv, details = band_metric.measure(xyz, plan.faces, plan.counts, plan.uv, band["方向"])
        check(details["略过角数"] == 0, "叠片纹路未覆盖全部角点")
        layer = mesh.uv_layers.new(name=band_metric.UV)
        layer.uv.foreach_set("vector", uv.ravel())
        mesh.uv_layers.active_index = 0
    mesh.update()


def wire(g, source, plan, unit):
    g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    link = g.links.new

    def node(kind, name, x, y):
        item = g.nodes.new(kind)
        item.name = item.label = name
        item.location = x, y
        return item

    src = node("NodeGroupInput", "另件网格", 940, 1340)
    dst = node("NodeGroupOutput", "随线叠片", 1480, 1260)
    info = node("GeometryNodeObjectInfo", "指定承载", -1810, 1160)
    info.transform_space = "RELATIVE"
    info.inputs["Object"].default_value = source
    pos = node("GeometryNodeInputPosition", "读取原位置", -1800, 820)

    def value(port, v):
        if isinstance(v, bpy.types.NodeSocket):
            link(v, port)
        else:
            port.default_value = v

    def attr(key, kind, x, y):
        read = node("GeometryNodeInputNamedAttribute", key, x, y)
        read.data_type = kind
        read.inputs["Name"].default_value = key
        return read.outputs["Attribute"]

    def vec(op, name, x, y, a, b=None):
        f = node("ShaderNodeVectorMath", name, x, y)
        f.operation = op
        value(f.inputs[0], a)
        if b is not None:
            value(f.inputs["Scale"] if op == "SCALE" else f.inputs[1], b)
        return f.outputs["Value"] if op == "DOT_PRODUCT" else f.outputs[0]

    def pick(name, index, y):
        n = node("GeometryNodeSampleIndex", name, -1230, y)
        n.data_type = "FLOAT_VECTOR"
        n.domain = "POINT"
        n.clamp = False
        link(info.outputs["Geometry"], n.inputs["Geometry"])
        link(pos.outputs["Position"], n.inputs["Value"])
        value(n.inputs["Index"], index)
        return n.outputs["Value"]

    def sample(key, y):
        a = pick("取" + key + "始", attr(key + "始", "INT", -1520, y), y)
        b = pick("取" + key + "终", attr(key + "终", "INT", -1520, y - 260), y - 260)
        sub = vec("SUBTRACT", key + "差", -982, y - 80, b, a)
        t = attr(key + "份", "FLOAT", -982, y - 314)
        v = vec("SCALE", key + "插值", -785, y - 184, sub, t)
        return vec("ADD", key + "位置", -570, y - 55, a, v)

    center, prior, next_point = [sample(key, 1200 - 595 * i) for i, key in enumerate(SAMPLES)]
    if plan.pair is not None:
        a, b = [pick("取横点" + str(i), int(k), -610 - i * 280) for i, k in enumerate(plan.pair)]
        across = vec("SUBTRACT", "导向差", -960, -728, b, a)
        x = vec("NORMALIZE", "实测横向", -723, -712, across)
    else:
        x = plan.x.tolist()
    direction = vec("SUBTRACT", "前后差", -310, 407, next_point, prior)
    raw = vec("CROSS_PRODUCT", "离面方向", -90, 407, direction, x)
    normal = vec("NORMALIZE", "单位法线", 120, 404, raw)
    dx = vec("SCALE", "横向展开", 90, 943, x, attr(X, "FLOAT", -130, 796))
    dy = vec("SCALE", "离面与褶", 340, 414, normal, attr(Y, "FLOAT", 120, 229))
    v = vec("ADD", "截面位置", 354, 1030, center, dx)
    q = vec("ADD", "立体位置", 570, 990, v, dy)
    if plan.drop:
        # Read the support angle in the live geometry node tree, with no timeline bake.
        d = plan.drop
        a, b = [pick("仰角参考" + str(i), int(k), -1310 - i * 280) for i, k in enumerate(d.ends)]
        delta = vec("SUBTRACT", "仰角参考段", -957, -1344, b, a)
        tilted = vec("CROSS_PRODUCT", "共同垂向", -724, -1242, delta, x)
        axis = vec("NORMALIZE", "单位垂向", -506, -1230, tilted)
        dot = vec("DOT_PRODUCT", "朝上量", -289, -1357, axis, d.up.tolist())
        ramp = node("ShaderNodeMapRange", "渐放", -59, -1347)
        ramp.data_type = "FLOAT"
        ramp.interpolation_type = "SMOOTHSTEP"
        ramp.clamp = True
        link(dot, ramp.inputs[0])
        for idx, value0 in enumerate((d.start, d.stop, 0.0, 1.0), 1):
            ramp.inputs[idx].default_value = float(value0)
        shift = vec("SCALE", "收梢", 201, -510, x, attr(DX, "FLOAT", -20, -556))
        sag = vec("SCALE", "垂梢", 201, -835, axis, attr(DY, "FLOAT", -20, -870))
        diff = vec("ADD", "弯弧", 416, -565, shift, sag)
        effect = vec("SCALE", "仰角权重", 668, -382, diff, ramp.outputs[0])
        q = vec("ADD", "自由边", 848, 460, q, effect)
    offset = vec("SUBTRACT", "保留编辑增量", 826, 959, q, attr(REST, "FLOAT_VECTOR", 563, 741))
    place = node("GeometryNodeSetPosition", "施加随动", 1190, 1250)
    link(src.outputs["Geometry"], place.inputs["Geometry"])
    link(offset, place.inputs["Offset"])
    link(place.outputs["Geometry"], dst.inputs["Geometry"])


def build(c, source, plan, xyz, unit):
    return mount.attach(c, source, plan, xyz, unit, write_mesh, wire, "造型台 · 叠片")


def asset(c, o, homes):
    base, source = mount.asset(c, o, homes, record=ATTR)
    keys = [(REST, "FLOAT_VECTOR"), (X, "FLOAT"), (Y, "FLOAT")]
    for key in SAMPLES:
        keys += [(key + "始", "INT"), (key + "终", "INT"), (key + "份", "FLOAT")]
    extra = []
    if DX in o.data.attributes or DY in o.data.attributes:
        keys.extend([(DX, "FLOAT"), (DY, "FLOAT")])
        ramp = o.modifiers[0].node_group.nodes.get("渐放")
        check(ramp and ramp.bl_idname == "ShaderNodeMapRange", "下垂节点变化")
        extra.append(ramp.interpolation_type)
    result = []
    for key, kind in keys:
        attr = o.data.attributes.get(key)
        check(attr and attr.data_type == kind and attr.domain == "POINT", "叠片点属性被编辑 " + key)
        if kind == "FLOAT_VECTOR":
            seq = array(attr.data, "vector", 3)
        else:
            seq = array(attr.data, "value", 1, "i" if kind == "INT" else "f")
        result.append([key, fingerprint(seq)])
    return stamp([base, result, extra]), source


remove = mount.remove
