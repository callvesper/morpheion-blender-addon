# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A joint correction for the active reference plus other explicitly selected meshes."""

from . import json_io as json

import bpy
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import cohort_scene as scene
from .cohort import Roster
from .contact_panel import ERRORS, read, ready
from .core import check
from .interpose_motion import seek
from .routes import canonical


def reset(o, c):
    o.token = o.stats = o.message = ""


def valid(self, obj):
    return obj.type == "ARMATURE"


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="同移表", subtype="FILE_PATH", update=reset)
    rig: PointerProperty(
        name="骨架", type=bpy.types.Object, poll=valid, update=reset, options={"SKIP_SAVE"}
    )
    bone: StringProperty(name="骨名", update=reset)
    start: IntProperty(name="从", min=-1000000, max=1000000, default=1, update=reset)
    end: IntProperty(name="到", min=-1000000, max=1000000, default=2, update=reset)
    steps: EnumProperty(
        name="每帧",
        items=[(str(i), str(i) + " 次", "取样") for i in (2, 4, 8, 16)],
        default="4",
        update=reset,
    )
    error: FloatProperty(name="残差 mm", default=0.5, min=0.0001, max=1000.0, precision=3, update=reset)
    move: FloatProperty(name="限移 mm", default=50.0, min=0.001, max=10000.0, precision=2, update=reset)
    message: StringProperty(options={"SKIP_SAVE"})
    token: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})


def inputs(c, raw):
    if set(raw) == {"配方", "对象"}:
        spec = raw["配方"]
        names = raw["对象"]
        check(type(names) is dict and len(names) <= 160, "同移对象清单异常")
    else:
        spec = raw
        plan = Roster(spec)
        names = {k: k for k in plan.rigs.union(plan.members)}
    return {k: c.view_layer.objects.get(v) for k, v in names.items()}, spec


def current(c, o):
    if o.path:
        return inputs(c, read(o.path))
    ref = c.active_object
    check(
        ref and ref.select_get() and ref.type == "MESH" and o.rig and o.bone, "请末选参照网格，并指定承载骨"
    )
    parts = sorted(m.name for m in c.selected_objects if m.type == "MESH" and m != ref)
    check(parts, "至少再选一个随行件")
    row = dict(
        名称="所选组合",
        骨架=o.rig.name,
        骨名=o.bone,
        参照=[ref.name],
        随行=parts,
        拟合容差mm=o.error,
        限移mm=o.move,
        时段=[[o.start, o.end, int(o.steps)]],
    )
    return inputs(c, dict(名称="所选同移", 组=[row]))


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.cohort"
    bl_label = "同移"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "临时装入后复原"),
            ("APPLY", "装入", "核对试算并使用共用轨迹"),
            ("VERIFY", "核对", "检查整批成员、节点与动作"),
            ("PEAK", "到峰帧", "定位最大位移"),
            ("DROP", "撤同移", "校验整批后移除同移层，保留已有形态与绑定"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_cohort
        try:
            ready(c)
            if self.action == "DROP":
                result = scene.revoke(c, c.active_object)
                reset(o, c)
                o.message = f"已撤回 {result['撤回组数']} 组"
                return {"FINISHED"}
            if self.action in ("TRIAL", "APPLY"):
                apply = self.action == "APPLY"
                check(not apply or o.token, "请先试算")
                objects, spec = current(c, o)
                r = scene.evaluate(c, objects, spec, install=apply, expected=o.token if apply else None)
                o.token = "" if apply else r["批次"]
                o.message = "已装入 · 请复查碰撞" if apply else "试算完成 · 已复原"
            else:
                r = scene.verify(c, c.active_object)
                o.message = "核对通过"
                if self.action == "PEAK":
                    t = max(r["组"].values(), key=lambda row: row["峰移mm"])["峰帧"]
                    seek(c, t)
                    o.message = f"已定位第 {t:g} 帧"
            o.stats = canonical(r["组"])
            return {"FINISHED"}
        except ERRORS as exc:
            reset(o, c)
            o.message = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_cohort"
    bl_label = "整组同移"
    bl_category = "同移"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_cohort
        ui = self.layout

        def button(row, job, name):
            row.operator(Action.bl_idname, text=name).action = job

        if c.active_object and scene.ATTR in c.active_object:
            ui.label(text=c.active_object.name)
            row = ui.row(align=True)
            button(row, "VERIFY", "核对")
            button(row, "PEAK", "到峰帧")
            button(ui, "DROP", "撤回整批同移")
        else:
            ui.prop(o, "path")
            if o.path:
                ui.label(text="使用文件内的分组与时段")
            else:
                ui.label(text="先选随行件，末选参照件")
                ui.prop(o, "rig")
                if o.rig:
                    ui.prop_search(o, "bone", o.rig.data, "bones")
                row = ui.row(align=True)
                row.prop(o, "start")
                row.prop(o, "end")
                ui.prop(o, "steps")
                ui.prop(o, "error")
                ui.prop(o, "move")
            row = ui.row(align=True)
            button(row, "TRIAL", "试算")
            right = row.row()
            right.enabled = bool(o.token)
            button(right, "APPLY", "装入")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            for k, r in list(json.loads(o.stats).items())[:4]:
                box = ui.box()
                box.label(text=f"{k} · {r['件数']} 件")
                box.label(text=f"参照残差 {r['拟合峰差mm']:.3f} mm")
                box.label(text=f"峰移 {r['峰移mm']:.3f} mm · {r['峰帧']:g} 帧")
        ui.label(text="另用碰撞复查邻件", icon="INFO")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_cohort = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_cohort
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
