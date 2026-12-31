# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Display a measured closest pair or planar loop on explicitly selected evaluated meshes."""

from . import json_io as json
import bpy
import numpy as np
from bpy.props import EnumProperty, IntProperty, PointerProperty

from .core import check
from .live import Frame
from .recall_pose import signatures
from .routes import vec, number

_state = None
_handler = None


@bpy.app.handlers.persistent
def clear(*_):
    global _state
    _state = None


@bpy.app.handlers.persistent
def invalidate(scene, dg):
    if _state and any(
        (u.is_updated_geometry or u.is_updated_transform)
        and isinstance(u.id, (bpy.types.Mesh, bpy.types.Object, bpy.types.Key, bpy.types.Armature))
        for u in dg.updates
    ):
        clear()


def change(self, c):
    clear()
    if c and c.area:
        c.area.tag_redraw()


class Options(bpy.types.PropertyGroup):
    frame: IntProperty(name="档序", min=1, max=49, default=1, update=change)
    index: IntProperty(name="项序", min=1, max=256, default=1, update=change)
    mode: EnumProperty(
        name="读数",
        items=[("CONTACT", "最近点", ""), ("RING", "截面", ""), ("SITE", "标志", "")],
        update=change,
    )


def selected(c):
    objects = [o for o in c.selected_objects if o.type == "MESH" and o.get("部件")]
    parts = {o["部件"]: o for o in objects}
    check(
        objects and len(parts) == len(objects) and c.mode == "OBJECT",
        "请在物体模式明确选中量体部件，不可重名",
    )
    return parts


def identity(c):
    return (
        c.scene.as_pointer(),
        c.scene.unit_settings.scale_length,
        tuple(sorted(o.as_pointer() for o in c.selected_objects)),
        c.mode,
    )


def load(c, raw):
    s = c.window_manager.morpheion_agentkit_measure
    check(
        type(raw) is dict and type(raw.get("分档")) is list and s.frame <= len(raw["分档"]),
        "请使用量体回执并核对档序",
    )
    row = raw["分档"][s.frame - 1]
    parts = selected(c)
    check(
        all(row["求值摘要"].get(k) == v for k, v in signatures(c, parts).items()),
        "模型或姿势不是当前实测档",
    )
    mode = {"CONTACT": "贴合", "RING": "围量", "SITE": "标志"}[s.mode]
    entries = row.get(mode)
    check(type(entries) is dict and s.index <= len(entries), "该档没有这项读数")
    key = sorted(entries)[s.index - 1]
    entry = entries[key]
    unit = c.scene.unit_settings.scale_length * 1000
    content = []

    def coord(x):
        return np.asarray(vec(x, 3, 1.0e6, "实测坐标"), float)

    if mode == "贴合":
        points = np.array([coord(v) for v in entry["最近点mm"]])
        check(len(points) == len(entry["定位"]) == 2, "最近点需两个落点")
        value = number(entry["间距mm"], 0, 1.0e6, "间距")
        check(abs(np.linalg.norm(points[1] - points[0]) - value) < 1.0e-6, "贴合距离和端点不符")
        frame = Frame(c)
        for q, ref in zip(points, entry["定位"]):
            part = ref["部件"]
            check(part in parts, "请同时选中两侧部件")
            mesh = frame.surface(parts[part].name)
            t = ref["三角面"]
            check(
                type(t) is int and 0 <= t < len(mesh["f"]) and ref["点号"] == mesh["f"][t].tolist(),
                "求值三角面已变",
            )
            w = vec(ref["重心坐标"], 3, 1.000001, "落点权重")
            check(
                min(w) > -1.0e-6
                and abs(sum(w) - 1.0) < 1.0e-6
                and np.linalg.norm(w @ mesh["v"][mesh["f"][t]] - q) < 1.0e-6,
                "落点与实测三角面不符",
            )
            content.append(f"{part} · 面 {ref['多边面']}")
        content.append(f"间距 {value:.6f} mm")
    elif mode == "围量":
        check(entry.get("部件") in parts, "请选中截面所在部件")
        check("轮廓mm" in entry, "请用 量体 --明细 生成闭合轮廓")
        points = np.array([coord(x) for x in entry["轮廓mm"]])
        check(3 <= len(points) == entry["交点数"] <= 100000, "环的交点数不符")
        length = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum()
        check(abs(length - entry["周长mm"]) < 1.0e-6, "围长与轮廓不符")
        content = [f"周长 {length:.3f} mm", f"面积 {entry['面积mm2']:.3f} mm²"]
        points = np.vstack([points, points[0]])
    else:
        check(entry["部件"] in parts, "请选中标志所在部件")
        points = coord(entry["位置mm"])[None, :]
        content = [
            f"{entry['部件']} · {entry['点数']} 点",
            ", ".join("%.3f" % x for x in points[0]) + " mm",
        ]
    return dict(
        context=identity(c),
        pos=(points / unit).astype("f"),
        mode=mode,
        text=[row["名称"], f"{s.index}/{len(entries)} · {key}", *content],
    )


def active(c):
    return _state if _state and _state["context"] == identity(c) else None


def overlay():
    import gpu
    from gpu_extras.batch import batch_for_shader

    state = active(bpy.context)
    if not state:
        return
    points = state["pos"]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    depth = gpu.state.depth_test_get()
    width = gpu.state.line_width_get()
    try:
        gpu.state.depth_test_set("NONE")
        gpu.state.line_width_set(3)
        gpu.state.point_size_set(11)
        shader.bind()
        if len(points) > 1:
            shader.uniform_float("color", (0.1, 0.96, 0.76, 1))
            batch_for_shader(shader, "LINE_STRIP", {"pos": points}).draw(shader)
        if state["mode"] != "围量":
            for point, color in zip(points, ((1.0, 0.8, 0.04, 1), (0.95, 0.16, 0.48, 1))):
                shader.uniform_float("color", color)
                batch_for_shader(shader, "POINTS", {"pos": point[None, :]}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.line_width_set(width)
        gpu.state.point_size_set(1)


class Show(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_measure"
    bl_label = "读取量体"
    action: EnumProperty(items=[("LOAD", "载入", ""), ("CLEAR", "清除", "")])

    def execute(self, c):
        global _state
        clear()
        if self.action == "LOAD":
            try:
                text = c.window_manager.clipboard
                check(0 < len(text) <= 8 * 1024 * 1024, "请复制量体回执，最多 8 MiB")
                _state = load(c, json.loads(text))
            except (ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        if c.area:
            c.area.tag_redraw()
        return {"FINISHED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_measure"
    bl_category = "量体"
    bl_label = "量体 · 实测定位"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        cfg = c.window_manager.morpheion_agentkit_measure
        tools = ui.row(align=True)
        tools.operator(Show.bl_idname, text="读取剪贴板", icon="PASTEDOWN").action = "LOAD"
        tools.operator(Show.bl_idname, text="清除", icon="X").action = "CLEAR"
        ui.prop(cfg, "mode", expand=True)
        row = ui.row(align=True)
        row.prop(cfg, "frame")
        row.prop(cfg, "index")
        state = active(c)
        if state:
            box = ui.box()
            for line in state["text"]:
                box.label(text=line)
        else:
            ui.label(text="选中部件，粘贴量体回执")
            ui.label(text="项序按名称排序，从 1 开始")
            ui.label(text="截面请使用 --明细")


def register():
    global _handler
    for cls in (Options, Show, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_measure = PointerProperty(type=Options)
    _handler = bpy.types.SpaceView3D.draw_handler_add(overlay, (), "WINDOW", "POST_VIEW")
    bpy.app.handlers.depsgraph_update_post.append(invalidate)
    bpy.app.handlers.load_pre.append(clear)


def unregister():
    global _handler
    clear()
    bpy.app.handlers.load_pre.remove(clear)
    bpy.app.handlers.depsgraph_update_post.remove(invalidate)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    del bpy.types.WindowManager.morpheion_agentkit_measure
    for cls in (Panel, Show, Options):
        bpy.utils.unregister_class(cls)
