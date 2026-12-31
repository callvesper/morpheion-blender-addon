# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Inspect a pixel in a known camera view without touching the selected set."""

from . import json_io as json
import math

import bpy
from bpy.props import BoolProperty, IntProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d

from .core import check
from .pick_scene import stage
from .routes import canonical

ERRORS = (
    KeyError,
    TypeError,
    RuntimeError,
    ValueError,
    ReferenceError,
    IndexError,
    OverflowError,
    AttributeError,
)


def reset(o, c):
    if o.report and "逐点" in o.report:
        o.message = o.report = ""


def frame(c):
    check(c.area and c.area.type == "VIEW_3D", "请在摄影场景的 3D 视图取点")
    space = c.space_data
    r = next((r for r in c.area.regions if r.type == "WINDOW"), None)
    check(
        r
        and space.region_3d
        and space.region_3d.view_perspective == "CAMERA"
        and not space.region_quadviews
        and space.camera == c.scene.camera,
        "请先切到摄影场景的相机视图",
    )
    camera = c.scene.camera
    corners = [
        location_3d_to_region_2d(r, space.region_3d, camera.matrix_world @ v)
        for v in camera.data.view_frame(scene=c.scene)
    ]
    check(all(p is not None for p in corners), "相机画框投影无效")
    x = [r.x + float(p.x) for p in corners]
    y = [r.y + float(p.y) for p in corners]
    base = (min(x), min(y), max(x), max(y))
    check(base[2] - base[0] > 4 and base[3] - base[1] > 4, "请放大相机画框")
    return base


def screen(c, x, y):
    x0, y0, x1, y1 = frame(c)
    check(
        x0 <= x < x1
        and y0 < y <= y1
        and not any(
            r.type != "WINDOW"
            and r.width > 1
            and r.height > 1
            and r.x <= x < r.x + r.width
            and r.y <= y < r.y + r.height
            for r in c.area.regions
        ),
        "请点相机画框内的可见区域",
    )
    w, h = c.scene.render.resolution_x, c.scene.render.resolution_y
    return (math.floor((x - x0) * w / (x1 - x0)), math.floor((y1 - y) * h / (y1 - y0)))


def measure(c, o):
    return stage(c, list(c.selected_objects), [[o.px, o.py]], limit=6)


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.pick"
    bl_label = "实拍取面"
    bl_description = "按所选网格的当前求值复查像素，分出前后发束、装饰和面号"
    screen_pick: BoolProperty(default=False, options={"SKIP_SAVE"})
    focus: IntProperty(default=-1, min=-1, max=5, options={"SKIP_SAVE"})

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_photo
        try:
            result = measure(c, o)
            row = result["逐点"][0]
            if self.focus != -1:
                previous = json.loads(o.report) if o.report else {}
                check(
                    result == previous and self.focus < len(row["逐层"]),
                    "所选范围、机位、时刻或几何变化，请重新取面",
                )
                # Deliberately keep every occluding neighbour selected.
                target = row["逐层"][self.focus]
                obj = c.view_layer.objects[target["对象"]]
                if target["分段"]:
                    group = obj.vertex_groups.get(target["分段"])
                    check(group is not None, "原物体中未找到分段组")
                    obj.vertex_groups.active_index = group.index
                    if (
                        hasattr(c.window_manager, "morpheion_agentkit_groom")
                        and obj.get("生成器") == "morpheion_agentkit.locks.1"
                    ):
                        c.window_manager.morpheion_agentkit_groom.choice = ""
                c.view_layer.objects.active = obj
            o.message = f"F{sum(result['时刻']):g} · {row['结果']} · {row['总层数']} 层"
            o.report = canonical(result)
            return {"FINISHED"}
        except ERRORS as exc:
            o.report = ""
            o.message = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def invoke(self, c, e):
        if not self.screen_pick:
            return self.execute(c)
        try:
            frame(c)
            c.window_manager.modal_handler_add(self)
            c.window.cursor_modal_set("CROSSHAIR")
            c.area.header_text_set("点取当前相机画面 · Esc 或右键取消")
            return {"RUNNING_MODAL"}
        except ERRORS as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def cancel(self, c):
        c.window.cursor_modal_restore()
        if c.area:
            c.area.header_text_set(None)

    def modal(self, c, e):
        if e.type in {"RIGHTMOUSE", "ESC", "WINDOW_DEACTIVATE"}:
            self.cancel(c)
            return {"CANCELLED"}
        if e.type == "LEFTMOUSE" and e.value == "PRESS":
            self.cancel(c)
            try:
                o = c.window_manager.morpheion_agentkit_photo
                o.px, o.py = screen(c, e.mouse_x, e.mouse_y)
                return self.execute(c)
            except ERRORS as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        return {"RUNNING_MODAL"}


def controls(ui, o):
    row = ui.row(align=True)
    row.prop(o, "px")
    row.prop(o, "py")
    row = ui.row(align=True)
    row.operator(Action.bl_idname, text="查像素")
    row.operator(Action.bl_idname, text="点画面").screen_pick = True


def display(ui, data):
    row = data["逐点"][0]
    x, y = row["像素"]
    ui.label(text=f"上次 · {data['机位']['名称']} [{x}, {y}]")
    for i, h in enumerate(row["逐层"]):
        title = h["分段"] or h["对象"]
        ui.operator(Action.bl_idname, text=f"{i + 1} · {title}", icon="RESTRICT_SELECT_OFF").focus = i
        msg = f"面 {h['求值面号']} · +{h['距首层mm']:.3f} mm"
        ui.label(text=msg)
        if "环号" in h:
            rings = h["环号"]
            ui.label(text=f"{h['对象']} · 环 {min(rings)}–{max(rings)}")
    if row["遗漏层数"]:
        ui.label(text=f"另有 {row['遗漏层数']} 层")
    ui.label(text="限所选 · 不透明近似")
