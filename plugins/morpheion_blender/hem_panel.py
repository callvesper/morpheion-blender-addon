# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Trial, inspect and roll back one free edge layer in the current scene."""

from . import json_io as json

import bpy
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import cloth_mesh
from . import hem_scene as scene
from .contact_panel import read
from .garment_actions import execute, reset, buttons, inputs as inputs
from .core import check
from .routes import number


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="改摆表", subtype="FILE_PATH", update=reset)
    amount: FloatProperty(name="强度", default=1.0, min=0.01, max=3.0, update=reset)
    keep: IntProperty(name="保护行", min=1, default=4, max=10000, update=reset)
    width: FloatProperty(name="末宽比", min=0.1, max=2.0, default=1.12, update=reset)
    tilt: FloatProperty(name="斜高 mm", min=-1500.0, max=1500.0, default=8.0, update=reset)
    push: FloatProperty(name="外拱 mm", min=-1500.0, max=1500.0, default=3.0, update=reset)
    limit: FloatProperty(name="限移 mm", min=0.01, max=5000.0, default=45.0, update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})


def current(c, o):
    if o.path:
        target, doc = inputs(c, read(o.path))
        check(type(doc) is dict, "需要改摆表")
    else:
        target = c.active_object
        check(target and target.type == "MESH" and cloth_mesh.SOURCE in target, "请选择衣件")
        source = json.loads(target[cloth_mesh.SOURCE])
        check(len(source["裁片"]) == 1, "多片衣件请用表指定裁片")
        doc = dict(
            名称="当前下摆",
            裁片=source["裁片"][0]["名称"],
            保护行=o.keep,
            纵向站=[[0, 1, 0, 0, 0], [1, o.width, 0, o.push, 0]],
            摆缘=dict(起点=0.28, 站=[[0, 0, 0, o.tilt], [1, 0, 0, -o.tilt]]),
            主伸缩范围=[0.5, 1.8],
            限移mm=o.limit,
        )
        if target.data.shape_keys:
            doc["时段"] = [c.scene.frame_start, c.scene.frame_end, 1]
    if o.amount != 1.0:
        doc = dict(doc, 强度=number(doc.get("强度", 1.0), 0.001, 3.0, "强度") * o.amount)
    return target, doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.hem"
    bl_label = "改摆"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "检查全部采样并恢复原衣与时钟"),
            ("APPLY", "装入", "保留原衣和间帧修正，另设下摆层"),
            ("CHECK", "复测", "从当前衣片重新检查所有已记时刻"),
            ("PEAK", "峰帧", "定位当前衣片改摆后的最大位移时刻"),
            ("DROP", "撤改摆", "只撤去本件的改摆层"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_hem
        return execute(self, c, o, scene, current, "改摆")


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_hem"
    bl_label = "裁片改摆"
    bl_category = "改摆"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_hem
        ui = self.layout
        buttons(ui, o, Action.bl_idname, "改摆")
        if o.path:
            ui.label(text="依表试算 · 复测与撤回用活动件")
        else:
            for k in ("keep", "width", "push", "tilt", "limit"):
                ui.prop(o, k)
            ui.label(text="单片 · 有绝对键时使用场景帧段")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            d = json.loads(o.stats)
            box = ui.box()
            box.label(text=d["目标"])
            box.label(text=f"{d['时刻']} 时刻 · {d['留键数']} 键 · 保护 {d['保护点数']} 点")
            box.label(text=f"峰移 {d['峰移mm']:.3f} mm · 第 {d['峰帧']:g} 帧")
            lo, hi = d["实测主伸缩"]
            box.label(text=f"主伸缩 {lo:.4f} ～ {hi:.4f}")
            box.label(text="请另查与其他部件的碰撞")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_hem = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_hem
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
