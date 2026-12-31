# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Build and inspect inner or outer layers from the supplied mesh or assembly table."""

from . import json_io as json

import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    PointerProperty,
    StringProperty,
)

from . import cloth_mesh
from . import drape_scene as scene
from .cloth import Cloth
from .contact_panel import read
from .garment_actions import execute, reset, inputs as inputs
from .core import check
from .drape import Plan, ordered


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="叠片表", subtype="FILE_PATH", update=reset)
    amount: FloatProperty(name="横展倍数", default=1.0, min=0.05, max=8.0, update=reset)
    layer: StringProperty(name="名称", default="新叠片", update=reset)
    route: EnumProperty(
        name="脊线",
        items=[("裁片", "沿裁片", "指定片的纵向线"), ("选边", "沿选边", "退出编辑后读取已选的单条开边链")],
        default="裁片",
        update=reset,
    )
    chart: StringProperty(name="片名", description="只有一片时可空", update=reset)
    line: FloatProperty(name="裁片列比例", default=0.5, min=0.0, max=1.0, update=reset)
    reverse: BoolProperty(name="倒序", default=False, update=reset)
    axis: FloatVectorProperty(
        name="横向", subtype="DIRECTION", default=(1.0, 0.0, 0.0), size=3, update=reset
    )
    reach: FloatProperty(name="向右偏 mm", default=-28.0, min=-5000, max=5000, update=reset)
    breadth: FloatProperty(name="展宽 mm", default=82.0, min=2, max=10000, update=reset)
    height: FloatProperty(name="起边离面 mm", default=5.0, min=0.02, max=500, update=reset)
    fall: EnumProperty(
        name="下垂边",
        items=[
            ("NONE", "关闭", "按截面跟随"),
            ("L", "左缘", "沿横向负侧展开"),
            ("R", "右缘", "沿横向正侧展开"),
        ],
        default="NONE",
        update=reset,
    )
    threshold: FloatProperty(name="起弯 mm", default=27.0, min=0.0, max=10000.0, update=reset)
    radius: FloatProperty(name="半径 mm", default=66.0, min=0.1, max=10000.0, update=reset)
    angle: FloatProperty(name="限角 °", default=67.0, min=0.1, max=89.9, update=reset)
    gauze: BoolProperty(name="薄纱", default=True, update=reset)
    motion: BoolProperty(name="逐帧检查", default=True, update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})


def build(c, o, target):
    if o.route == "裁片":
        check(
            target.get("生成器") == cloth_mesh.OWNER and cloth_mesh.SOURCE in target,
            "请指定原裁片或切换到沿选边",
        )
        h = Cloth(json.loads(target[cloth_mesh.SOURCE]))
        key = o.chart or (next(iter(h.idx)) if len(h.idx) == 1 else None)
        check(key in h.idx, "请填写有效的片名")
        grid = h.idx[key]
        ids = grid[:, round((grid.shape[1] - 1) * o.line)].tolist()
    else:
        ids = ordered([tuple(e.vertices) for e in target.data.edges if e.select and not e.hide])
    if o.reverse:
        ids.reverse()
    mat = dict(样式="轻纱", 不透明度=0.45, 透光=dict(类型="纱")) if o.gauze else dict(样式="织物")
    seq = (
        [[c.scene.frame_start, c.scene.frame_end, 1]]
        if o.motion
        else [[c.scene.frame_current, c.scene.frame_current, 1]]
    )
    length = len(ids) - 1
    b, r, h = o.breadth, o.reach, o.height
    tip = min(0.012 * b, 1.0)
    stations = [
        [0, -0.04 * b, 0.04 * b, h, h, h, 0],
        [0.34 * length, 0.32 * r - 0.36 * b, 0.32 * r + 0.36 * b, h + 6, h + 8, h + 6, 1.6],
        [0.61 * length, 0.62 * r - 0.5 * b, 0.62 * r + 0.5 * b, h + 9, h + 13, h + 10, 3.2],
        [0.83 * length, 0.8 * r - 0.38 * b, 0.8 * r + 0.38 * b, h + 13, h + 17, h + 13, 3.7],
        [length, r - tip, r + tip, h + 13, h + 13, h + 13, 0.0],
    ]
    data = dict(
        名称=o.layer,
        脊线=ids,
        横向=list(o.axis),
        截面=stations,
        分段=[6, 20],
        褶形=[1.81, 22.0, 68.0],
        跨距=min(2.0, length),
        主伸缩范围=[0.5, 1.9],
        材料=mat,
        时段=seq,
    )
    if o.fall != "NONE":
        data["下垂"] = dict(
            参考段=[length // 5, length - length // 5],
            向侧=-1 if o.fall == "L" else 1,
            起弯mm=o.threshold,
            半径mm=o.radius,
            限角度=o.angle,
            中性高度mm=h + 8.0,
        )
    return data


def current(c, o):
    if o.path:
        target, doc = inputs(c, read(o.path))
    else:
        target = c.active_object
        check(target and target.type == "MESH", "请选定承载网格")
        doc = build(c, o, target)
    if o.amount != 1.0:
        Plan(doc)
        rows = np.array(doc["截面"], float)
        rows[:, 1:3] *= o.amount
        doc = dict(doc, 截面=rows.tolist())
    return target, doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.drape"
    bl_label = "随线叠片"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "创建实际跟随层，采样，再撤回"),
            ("APPLY", "装入", "创建独立材料和随动网格"),
            ("CHECK", "复测", "重查全部样本及邻件"),
            ("SOURCE", "承载", "选中原承载网格"),
            ("DROP", "撤叠片", "撤去当前叠片并重新选中承载"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_drape
        return execute(self, c, o, scene, current, "叠片", layer=True)


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_drape"
    bl_label = "随线叠片"
    bl_category = "叠片"
    bl_region_type = "UI"
    bl_space_type = "VIEW_3D"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_drape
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
        for key, title in (("CHECK", "复测"), ("SOURCE", "承载"), ("DROP", "撤叠片")):
            button(row, key, title)
        if not o.path:
            ui.prop(o, "layer")
            ui.prop(o, "route")
            if o.route == "裁片":
                ui.prop(o, "chart")
                ui.prop(o, "line")
            for k in ("reverse", "breadth", "reach", "height", "axis", "gauze", "motion"):
                ui.prop(o, k)
            ui.prop(o, "fall")
            if o.fall != "NONE":
                for k in ("threshold", "radius", "angle"):
                    ui.prop(o, k)
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            d = json.loads(o.stats)
            box = ui.box()
            box.label(text=d["目标"])
            box.label(text=d["承载"])
            box.label(text=f"{d['点数']} 点 · {d['面数']} 面 · {d['时刻']} 次")
            box.label(text=f"随面峰差 {d['随面峰差mm']:.6f} mm")
            left, right = d["实测主伸缩"]
            box.label(text=f"主伸缩 {left:.3f} 到 {right:.3f}")
            box.label(text=f"起边峰距 {d['起边点距mm'][1]:.3f} mm")
            box.label(text=f"邻件 {len(d['邻件'])} · 只核指定时刻")
            if d["下垂"]:
                box.label(text=f"垂梢 {d['下垂']['峰移mm']:.3f} mm · 第 {d['下垂']['峰时刻']:g} 帧")


def register():
    for k in (Options, Action, Panel):
        bpy.utils.register_class(k)
    bpy.types.WindowManager.morpheion_agentkit_drape = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_drape
    for k in (Panel, Action, Options):
        bpy.utils.unregister_class(k)
