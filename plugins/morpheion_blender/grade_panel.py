# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Inspect, audition and keep individual palette revisions. All changed materials remain editable."""

from . import json_io as json

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)

from . import grade_scene as scene
from . import paint_bind as paint
from .contact_panel import ERRORS, read, ready
from .core import check
from .routes import canonical, number


def reset(o, c):
    o.message = o.token = o.stats = ""


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="调色表", subtype="FILE_PATH", update=reset)
    ev: FloatProperty(name="曝光增量 EV", min=-4.0, max=4.0, default=0.0, precision=2, update=reset)
    next_layer: BoolProperty(
        name="接续", description="接续最上层调色，另存一层并保留旧材质", default=False, update=reset
    )
    divide: BoolProperty(
        name="仅当前槽",
        description="将活动对象的当前材质槽分成独立副本，保留同名的其他槽",
        default=False,
        update=reset,
    )
    optic: BoolProperty(
        name="透光",
        description="按样式为晶片与花瓣设置薄玻璃，或为织物与轻纱设置纱",
        default=False,
        update=reset,
    )
    coverage: FloatProperty(name="不透明度", min=0.01, max=0.99, default=0.38, precision=2, update=reset)
    method: EnumProperty(
        name="合成",
        items=[
            ("混合", "混合", "按对象混合，减少同物件重叠"),
            ("叠显", "叠显", "保留同物件重叠"),
            ("抖动", "抖动", "抖动透明，需足量采样"),
        ],
        default="混合",
        update=reset,
    )
    alias: StringProperty(name="另名", default="独立色", update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})


def inputs(c, raw):
    if type(raw) is dict and set(raw) == {"对象", "配方"}:
        check(type(raw["对象"]) is str and type(raw["配方"]) is dict, "请指定一个材质批次的成员")
        obj = c.view_layer.objects.get(raw["对象"])
        check(obj and obj.type == "MESH", "找不到指定网格")
        return obj, raw["配方"]
    return c.active_object, raw


def current(c, o):
    if o.path:
        obj, doc = inputs(c, read(o.path))
    else:
        obj = c.active_object
        check(
            obj and obj.type == "MESH" and obj.active_material and paint.TAG in obj.active_material,
            "请选择一件已配色的网格",
        )
        record = json.loads(obj.active_material[paint.TAG])
        alias = record["名称"]
        change = {}
        title = "选中材质曝光"
        if o.optic:
            kind = record["材料"]["样式"]
            check(kind in ("晶片", "花瓣", "织物", "轻纱"), "请选晶片、花瓣、织物或轻纱")
            effect = "薄玻璃" if kind in ("晶片", "花瓣") else "纱"
            change = dict(不透明度=o.coverage, 透光=dict(类型=effect, 合成=o.method))
            title = "选中材质 · " + effect
        doc = dict(名称=title, 调整=[dict(材质=[alias], 修改=change)])
        if o.divide:
            doc = dict(
                名称="分出当前材质槽",
                调整=[
                    dict(
                        材质=[alias],
                        修改=change,
                        分槽=dict(另名=o.alias, 槽位=[[obj.name, obj.active_material_index]]),
                    )
                ],
            )
        else:
            check(o.optic or abs(o.ev) > 1.0e-6, "请调整曝光、启用透光或提供调色表")
    check(type(doc) is dict, "需要调色表")
    if any(type(r) is dict and "分槽" in r for r in doc.get("调整", [])):
        from .grade_slot import expand

        doc = expand(paint.verify(c, obj), doc)
    if o.ev:
        doc = dict(doc, 曝光EV=number(doc.get("曝光EV", 0.0), -4.0, 4.0, "曝光EV") + o.ev)
    if o.next_layer and "接续" not in doc:
        doc = dict(doc, 接续=scene.verify(c, obj)["批次"])
    return obj, doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.grade"
    bl_label = "调色"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "检查调色表和全部涉及的对象槽，计算后恢复"),
            ("APPLY", "装入", "保留旧材质并切换同批受选材质槽"),
            ("VERIFY", "核对", "检查当前材质批次、原材质和引用"),
            ("DROP", "撤调色", "只撤顶层并恢复前一层材质"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_grade
        try:
            ready(c)
            if self.action in ("TRIAL", "APPLY"):
                obj, doc = current(c, o)
                install = self.action == "APPLY"
                check(not install or o.token, "请先试算")
                data = scene.evaluate(c, obj, doc, install=install, expected=o.token if install else None)
                o.token = "" if install else data["批次"]
                o.message = "已切换 · 原材料保留" if install else "试算已复原"
            elif self.action == "VERIFY":
                data = scene.verify(c, c.active_object)
                o.token = ""
                o.message = "原材料和调色均一致"
            else:
                data = scene.revoke(c, c.active_object)
                reset(o, c)
                o.message = f"已恢复 {data['恢复材质']} 种原材料"
                return {"FINISHED"}
            o.stats = canonical(data)
            return {"FINISHED"}
        except ERRORS as exc:
            reset(o, c)
            o.message = str(exc)
            self.report({"ERROR"}, o.message)
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_grade"
    bl_label = "材质调色"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "调色"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_grade
        ui = self.layout
        ui.prop(o, "path")
        line = ui.row(align=True)
        field = line.split(factor=0.73)
        field.prop(o, "ev")
        field.prop(o, "next_layer")

        def action(row, k, t):
            row.operator(Action.bl_idname, text=t).action = k

        row = ui.row(align=True)
        action(row, "TRIAL", "试算")
        sub = row.row()
        sub.enabled = bool(o.token)
        action(sub, "APPLY", "装入")
        row = ui.row(align=True)
        action(row, "VERIFY", "核对")
        action(row, "DROP", "撤调色")
        if not o.path:
            ui.prop(o, "divide")
            ui.prop(o, "optic")
            if o.optic:
                ui.prop(o, "coverage", slider=True)
                ui.prop(o, "method")
            if o.divide:
                ui.prop(o, "alias")
            else:
                ui.label(text="作用于该批次同名配方的所有槽")
            ob = c.active_object
            if ob and ob.type == "MESH" and ob.active_material:
                ui.label(text=ob.active_material.name)
        else:
            ui.label(text="含对象名时以调色表为准")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            data = json.loads(o.stats)
            box = ui.box()
            box.label(text=f"第 {data.get('层数', 1)} 层 · {data['名称']}")
            box.label(text=f"{len(data['分项'])} 种 · {data['改动物件数']} 件 · {data['改动槽数']} 槽")
            if "分槽" in data:
                box.label(text=f"分出 {data['分出槽数']} 槽 · 保留 {data['保护槽数']} 槽")
            for k, v in list(data["分项"].items())[:5]:
                box.label(text=f"{k} · {v['原明度']:.2f} → {v['现明度']:.2f}")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_grade = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_grade
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
