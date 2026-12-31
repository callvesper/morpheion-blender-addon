# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Build and inspect inner or outer layers from the supplied mesh or assembly table."""

from . import json_io as json

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)

from . import cladding_scene as scene
from .contact_panel import read
from .garment_actions import execute, reset, inputs as inputs
from .core import check
from .routes import number


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="覆层表", subtype="FILE_PATH", update=reset)
    amount: FloatProperty(name="距离倍数", default=1.0, min=0.01, max=20.0, update=reset)
    layer: StringProperty(name="名称", default="新覆层", update=reset)
    offset: FloatProperty(name="离面 mm", default=0.35, min=0.005, max=500.0, precision=3, update=reset)
    route: EnumProperty(
        name="依附",
        items=[
            ("内面", "厚片内面", "厚裁片内侧"),
            ("外面", "厚片外面", "厚裁片外侧"),
            ("法线", "网格法线", "普通网格沿点法线向外"),
        ],
        default="内面",
        update=reset,
    )
    gauze: BoolProperty(name="薄纱", default=False, update=reset)
    selected: BoolProperty(
        name="只取选面",
        default=False,
        description="退出编辑模式后使用保留的面选区，按法线向外",
        update=reset,
    )
    motion: BoolProperty(
        name="检查逐帧", default=True, description="按当前场景的首尾帧逐帧核对随动", update=reset
    )
    token: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})


def current(c, o):
    if o.path:
        target, doc = inputs(c, read(o.path))
        check(type(doc) is dict, "请指定覆层配方")
    else:
        target = c.active_object
        check(target and target.type == "MESH", "请选定承载网格")
        mat = dict(样式="轻纱", 不透明度=0.35, 透光=dict(类型="纱")) if o.gauze else dict(样式="织物")
        doc = dict(名称=o.layer, 方式=o.route, 离面mm=o.offset, 材料=mat)
        if o.motion:
            doc["时段"] = [[c.scene.frame_start, c.scene.frame_end, 1]]
        if o.route == "法线" and o.selected:
            spans = []
            for f in target.data.polygons:
                if not f.select:
                    continue
                if spans and spans[-1][1] == f.index:
                    spans[-1][1] += 1
                else:
                    spans.append([f.index, f.index + 1])
            check(spans, "请先选择承载网格上的面")
            doc["面段"] = spans
    if o.amount != 1.0:
        doc = dict(doc, 离面mm=number(doc.get("离面mm"), 0.005, 500.0, "离面mm") * o.amount)
    return target, doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.cladding"
    bl_label = "随面覆层"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "创建实际跟随层，采样，再撤回"),
            ("APPLY", "装入", "创建独立材料和随动网格"),
            ("CHECK", "复测", "重查全部样本及邻件"),
            ("SOURCE", "承载", "选中原承载网格"),
            ("DROP", "撤覆层", "撤去当前覆层并重新选中承载"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_cladding
        return execute(self, c, o, scene, current, "覆层", layer=True)


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_cladding"
    bl_label = "随面覆层"
    bl_category = "覆层"
    bl_region_type = "UI"
    bl_space_type = "VIEW_3D"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_cladding
        ui = self.layout
        ui.prop(o, "path")
        ui.prop(o, "amount")

        def button(row, key, title):
            row.operator(Action.bl_idname, text=title).action = key

        row = ui.row(align=True)
        button(row, "TRIAL", "试算")
        half = row.row()
        half.enabled = bool(o.token)
        button(half, "APPLY", "装入")
        row = ui.row(align=True)
        for key, title in (("CHECK", "复测"), ("SOURCE", "承载"), ("DROP", "撤覆层")):
            button(row, key, title)
        if not o.path:
            for k in ("layer", "route", "offset", "gauze", "motion"):
                ui.prop(o, k)
            if o.route == "法线":
                ui.prop(o, "selected")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            d = json.loads(o.stats)
            box = ui.box()
            box.label(text=d["目标"])
            box.label(text=d["承载"])
            box.label(text=f"{d['点数']} 点 · {d['面数']} 面 · {d['时刻']} 次")
            box.label(text=f"随面峰差 {d['随面峰差mm']:.6f} mm")
            box.label(text=f"邻件 {len(d['邻件'])} · 只核指定时刻")
            box.label(text="可在大纲视图分别显隐")


def register():
    for k in (Options, Action, Panel):
        bpy.utils.register_class(k)
    bpy.types.WindowManager.morpheion_agentkit_cladding = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_cladding
    for k in (Panel, Action, Options):
        bpy.utils.unregister_class(k)
