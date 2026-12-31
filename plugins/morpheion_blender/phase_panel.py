# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Probe an explicit movement table. The only allowed scene change is navigation."""

from . import json_io as json
import math

import bpy
from bpy.props import EnumProperty, IntProperty, PointerProperty, StringProperty

from . import flex_scene
from .contact_panel import ERRORS, read, ready
from .core import check
from .phase import chain_plan, tracked
from .pose import stamp
from .routes import canonical


def clear(opt, c):
    opt.message = opt.stats = opt.key = opt.back = ""


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="相位表", subtype="FILE_PATH", update=clear)
    column: IntProperty(name="列号", min=1, max=32, default=1)
    message: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})
    key: StringProperty(options={"SKIP_SAVE"})
    back: StringProperty(options={"SKIP_SAVE"})


def scope(c):
    return [
        str(c.scene.as_pointer()),
        str(c.view_layer.as_pointer()),
        str(c.active_object.as_pointer()) if c.active_object else "",
    ]


def probe(c, opt):
    doc = read(opt.path)
    chain_plan(doc)
    obj = c.view_layer.objects.get(doc["对象"])
    check(obj and obj == c.active_object and obj.type == "MESH" and obj.select_get(), "须选中表内网格")
    row = flex_scene.track(c, doc["配方"], detail=True)
    info = tracked(doc, row)
    return info, stamp([scope(c), info])


def go(scene, t):
    frame = math.floor(t)
    scene.frame_set(frame, subframe=t - frame)
    check(abs(scene.frame_current_final - t) < 1e-5, "不能精确定位，检查场景的时间重映射")


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.phase"
    bl_label = "实测相位"
    bl_options = {"REGISTER"}

    action: EnumProperty(
        items=[
            ("CHECK", "复查", "按表内两端量链，对照各参照后按编号取中位"),
            ("GOTO", "定位峰差", "重新读取同一份输入与动作，定位所选列的最大中位绝对差"),
            ("BACK", "返回", "回到定位前的时刻"),
        ]
    )

    def execute(self, c):
        opt = c.window_manager.morpheion_agentkit_phase
        try:
            ready(c)
            check(c.scene.render.frame_map_old == c.scene.render.frame_map_new, "请先取消时间重映射")
            origin = c.scene.frame_current_final
            if self.action == "BACK":
                check(opt.back, "尚未定位")
                where, past, target = json.loads(opt.back)
                check(where == scope(c) and origin == target, "已切换对象、场景或帧，请重新复查")
                try:
                    go(c.scene, past)
                except ERRORS:
                    go(c.scene, origin)
                    raise
                opt.back = ""
                opt.message = f"已返回第 {past:g} 帧"
                return {"FINISHED"}
            info, key = probe(c, opt)
            check(c.scene.frame_current_final == origin, "复查前后时钟变化")
            rows = [[name, value["单位"], value["当前"]] for name, value in info["汇总"].items()]
            if self.action == "CHECK":
                clear(opt, c)
                opt.stats = canonical(rows)
                opt.key = key
                opt.column = min(len(rows), opt.column)
                opt.message = (
                    f"{info['采样数']} 帧 · {info['参照数']} 份参照 · {info['校准数']} 份校准"
                    if info["校准已声明"]
                    else f"{info['参照数']} 份参照 · 未声明校准编号"
                )
            else:
                check(key == opt.key and canonical(rows) == opt.stats, "输入或动作变化，请重新复查")
                check(opt.column <= len(rows), "所选列不存在")
                label, unit, row = rows[opt.column - 1]
                t = row["峰差时刻"]
                old = json.loads(opt.back) if opt.back else None
                before = old[1] if old and old[0] == scope(c) and old[2] == origin else origin
                try:
                    go(c.scene, t)
                except ERRORS:
                    go(c.scene, origin)
                    raise
                opt.back = canonical([scope(c), before, t])
                opt.message = f"{label} · 第 {t:g} 帧 · {row['峰差']:.3g} {unit}"
            return {"FINISHED"}
        except ERRORS as exc:
            if self.action != "BACK":
                opt.key = opt.stats = ""
            opt.message = str(exc)
            self.report({"ERROR"}, opt.message)
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_phase"
    bl_label = "实测相位"
    bl_category = "屈伸"
    bl_order = 70
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        opt = c.window_manager.morpheion_agentkit_phase
        ui = self.layout
        ui.prop(opt, "path")
        controls = ui.row(align=True)

        def button(k, text, active):
            cell = controls.row(align=True)
            cell.enabled = bool(active)
            cell.operator(Action.bl_idname, text=text).action = k

        button("CHECK", "复查", opt.path)
        button("GOTO", "峰差", opt.key)
        button("BACK", "返回", opt.back)
        if opt.message:
            ui.label(text=opt.message)
        if not opt.stats:
            ui.label(text="选中网格，提供带相位的量链表")
            return
        rows = json.loads(opt.stats)
        if len(rows) > 1:
            ui.prop(opt, "column", text=f"列号  1–{len(rows)}")
        if opt.column > len(rows):
            ui.label(text="请指定表内列", icon="ERROR")
            return
        name, unit, row = rows[opt.column - 1]
        box = ui.box()
        box.label(text=f"{name} · {unit}")
        box.label(text=f"均方根差中位 {row['均方根差中位']:.4g}")
        box.label(text=f"平均绝对差中位 {row['平均绝对差中位']:.4g}")
        box.label(text=f"峰差 {row['峰差']:.4g} · 第 {row['峰差时刻']:g} 帧")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_phase = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_phase
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
