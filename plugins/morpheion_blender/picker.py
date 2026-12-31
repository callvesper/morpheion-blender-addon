# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Select real source vertices only when evaluated point order is unambiguous."""

from . import json_io as json

import bpy
import numpy as np

from . import banding, packet, surface_panel
from .core import check
from .live import Frame, array

_selection = None
writing = False


@bpy.app.handlers.persistent
def clear(*args):
    global _selection
    _selection = None


def current(c):
    obj = c.active_object
    if (
        _selection
        and obj
        and obj.type == "MESH"
        and c.mode == "OBJECT"
        and _selection["key"] == (surface_panel.key(c), obj.data.as_pointer())
    ):
        return _selection


def masks(data):
    return [array(seq, "select", 1, "?").ravel() for seq in (data.vertices, data.edges, data.polygons)]


def write(c, data, values):
    # foreach_set(select) emits a geometry update. Consume only this
    # synchronous notification; every subsequent operation verifies the mesh.
    global writing
    writing = True
    try:
        for seq, mask in zip((data.vertices, data.edges, data.polygons), values):
            seq.foreach_set("select", mask)
        c.view_layer.update()
    finally:
        writing = False


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def commit_selection(c, obj, data, before, after, stamp):
    try:
        write(c, data, after)
        check(obj.data == data and same(masks(data), after), "网格选区回读失败")
        mesh = Frame(c).surface(obj.name)
        check(packet.surface_id(mesh["v"], mesh["f"]) == stamp, "选点时求值面变化，请重新检查")
    except Exception:
        if obj.data == data and all(
            len(seq) == len(mask) for seq, mask in zip((data.vertices, data.edges, data.polygons), before)
        ):
            write(c, data, before)
        clear()
        raise


def window_ticket(s, state, mesh):
    key = s.layer
    check(key in ("OLD", "NEW") and key in state["layers"], "切换到有效原笔或试算再定位")
    specs = json.loads(s.windows)
    if type(specs) is dict:
        specs = [specs]
    check(
        type(specs) is list and 1 <= len(specs) <= 16 and s.index <= len(specs), "请给出有效的格纹窗口和序号"
    )
    spec = specs[s.index - 1]
    base = mesh["v"], mesh["f"]
    if key == "NEW" and state["measured"] is not None:
        after = state["measured"]
    else:
        p = mesh["v"].copy()
        p[state["ix"]] = state["layers"][key]
        after = p, mesh["f"]
    row = banding.compare(*after, [spec], base, locate=True)[0]
    check(not row["缺测"], "窗口缺测，请更换位置")
    axis = s.band
    if axis == "AUTO":
        axis = max(("横带", "竖带"), key=lambda k: row[k]["新增"]["峰值度每mm"])
    hit = row[axis]["新增"]
    check(hit.get("点号"), "本方向没有新增窄带")
    return packet.ticket("格纹", row["名称"] + " · " + axis, packet.surface_id(*base), hit["点号"])


def operate(c, s, action, state=None):
    global _selection
    obj = c.active_object
    check(obj and obj.type == "MESH" and obj.select_get() and c.mode == "OBJECT", "物体模式选中一个网格")
    data = obj.data
    check(
        not obj.modifiers and data.users == 1 and data.is_editable and not data.is_editmode,
        "选区需要可编辑的单用户网格且无修改器，避免点序不一致",
    )
    frame = Frame(c)
    mesh = frame.surface(obj.name)
    p, f = mesh["v"], mesh["f"]
    check(len(data.vertices) == len(p), "原面与求值面点数变化")
    previous = current(c)
    old = masks(data)
    if action == "RESTORE":
        check(previous and previous["stamp"] == packet.surface_id(p, f), "没有与当前求值面匹配的选区")
        check(same(old, previous["after"]), "选区已手动改变，不覆盖新选择")
        commit_selection(c, obj, data, old, previous["before"], previous["stamp"])
        clear()
        return
    if action == "BAND":
        item = window_ticket(s, state, mesh)
    elif action == "REVIEW":
        item = packet.unpack(state, 1, p, f)
    else:
        source = c.window_manager.clipboard
        check(0 < len(source) <= 12 * 1024 * 1024, "请先复制选区记录或座舱明细")
        item = packet.unpack(json.loads(source), s.index, p, f)
    ids = item["点号"]
    check(not array(data.vertices, "hide", 1, "?").ravel()[ids].any(), "目标含隐藏点，先检查可见性")
    selection = [np.zeros_like(x) for x in old]
    selection[0][ids] = True
    first = old
    if previous and previous["stamp"] == item["定位指纹"] and same(old, previous["after"]):
        first = previous["before"]
    commit_selection(c, obj, data, old, selection, item["定位指纹"])
    _selection = dict(
        key=(surface_panel.key(c), data.as_pointer()),
        stamp=item["定位指纹"],
        item=item,
        before=first,
        after=selection,
        xyz=(p[ids] / frame.units).astype("f"),
    )


def draw():
    c = bpy.context
    picked = current(c)
    if not picked or not c.region_data:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    test = gpu.state.depth_test_get()
    write = gpu.state.depth_mask_get()
    try:
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set("NONE")
        shader.bind()
        shader.uniform_float("color", (1.0, 0.26, 0.025, 1.0))
        gpu.state.point_size_set(7.0)
        batch_for_shader(shader, "POINTS", {"pos": picked["xyz"]}).draw(shader)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.depth_test_set(test)
        gpu.state.depth_mask_set(write)
