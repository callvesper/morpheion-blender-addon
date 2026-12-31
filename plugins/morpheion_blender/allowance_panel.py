# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Trial, inspect and roll back one dynamic garment allowance in the current scene."""

from . import json_io as json

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import allowance_scene as scene
from . import cloth_mesh
from .contact_panel import read
from .garment_actions import execute, reset, buttons, inputs as inputs
from .core import check
from .routes import number


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="适衣表", subtype="FILE_PATH", update=reset)
    amount: FloatProperty(name="预留倍数", default=1.0, min=0.1, max=3.0, update=reset)
    joined: BoolProperty(
        name="全件联片",
        description="跨缝传递放量，按各片固定范围中更严格的限制保护缝点",
        default=False,
        update=reset,
    )
    support: StringProperty(name="承载", update=reset)
    keep: IntProperty(name="保护行", min=1, default=5, max=10000, update=reset)
    radius: FloatProperty(name="扩散 mm", min=0.1, max=10000.0, default=77.0, update=reset)
    gap: FloatProperty(name="点距 mm", min=0, max=100.0, default=0.65, update=reset)
    span: FloatProperty(name="时间半窗 帧", min=0.0, max=16.0, default=2.45, update=reset)
    limit: FloatProperty(name="限移 mm", min=0.01, max=5000.0, default=34.0, update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})


def current(c, o):
    if o.path:
        target, doc = inputs(c, read(o.path))
        check(type(doc) is dict, "需要适衣表")
    else:
        target = c.active_object
        check(target and target.type == "MESH" and cloth_mesh.SOURCE in target, "请选择衣件")
        source = json.loads(target[cloth_mesh.SOURCE])
        check(o.joined or len(source["裁片"]) == 1, "多片衣件请用表或开启全件联片")
        doc = dict(
            名称="选中裁片放量",
            承载=o.support,
            裁片=source["裁片"][0]["名称"],
            保护行=o.keep,
            点距mm=o.gap,
            半径mm=o.radius,
            预留mm=1.15,
            限移mm=o.limit,
            主伸缩范围=[0.54, 1.7],
        )
        if o.joined:
            doc["联片"] = [part["名称"] for part in source["裁片"][1:]]
        if target.data.shape_keys:
            doc.update(时段=[c.scene.frame_start, c.scene.frame_end, 1], 时间半窗帧=o.span)
    if o.amount != 1.0:
        doc = dict(doc, 预留mm=number(doc.get("预留mm", 0.8), 0.01, 20.0, "预留mm") * o.amount)
    return target, doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.allowance"
    bl_label = "适衣"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "检查全部采样并恢复原衣与时钟"),
            ("APPLY", "装入", "保留原衣和间帧修正，按承载表面另设放量层"),
            ("CHECK", "复测", "从当前衣片重新检查所有已记时刻"),
            ("PEAK", "峰帧", "定位当前衣片适衣后的最大位移时刻"),
            ("DROP", "撤适衣", "只撤去本件的适衣层"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_allowance
        return execute(self, c, o, scene, current, "适衣", peak_key="峰移位置")


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_allowance"
    bl_label = "裁片适衣"
    bl_category = "适衣"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_allowance
        ui = self.layout
        buttons(ui, o, Action.bl_idname, "适衣")
        if o.path:
            ui.label(text="依表试算 · 复测与撤回用活动件")
        else:
            ui.prop_search(o, "support", c.view_layer, "objects", text="承载")
            for k in ("joined", "keep", "gap", "radius", "span", "limit"):
                ui.prop(o, k)
            ui.label(text="绝对键使用场景帧段")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            d = json.loads(o.stats)
            box = ui.box()
            box.label(text=d["目标"])
            if "联片" in d:
                box.label(text=f"{len(d['联片'])} 片 · {d['移动缝点数']} 个缝点随动")
            box.label(text=f"{d['采样时刻数']} 时刻 · {d['留键数']} 键 · 保护 {d['保护点数']} 点")
            box.label(text=f"峰移 {d['峰移mm']:.3f} mm · 第 {d['峰移位置'][0]:g} 帧")
            lo, hi = d["实测主伸缩"]
            box.label(text=f"主伸缩 {lo:.4f} ～ {hi:.4f}")
            box.label(text=f"原相交 {d['承载原相交时刻数']} 个时刻 · 现为 0")
            box.label(text=f"承载及 {len(d['邻件'])} 个邻件 · 限采样时刻")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_allowance = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_allowance
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
