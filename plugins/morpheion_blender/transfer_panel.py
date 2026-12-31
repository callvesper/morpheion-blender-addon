# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Trial, inspect and roll back one dynamic garment transfer in the current scene."""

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

from . import transfer_scene as scene
from .contact_panel import read
from .garment_actions import execute, reset, buttons
from .core import check


def rig(owner, obj):
    return obj.type == "ARMATURE"


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="转移表", subtype="FILE_PATH", update=reset)
    amount: FloatProperty(name="转移倍数", default=1.0, min=0.05, max=4.0, update=reset)
    method: EnumProperty(
        name="轨迹",
        items=[
            ("HAND", "三点摆动", "用中帧位移试做摆动"),
            ("SWAY", "柔摆", "从一根姿态骨的静梢读出阻尼跟随"),
            ("BONE", "读取骨差", "由原骨与目标骨计算同一时刻的世界变换差"),
        ],
        update=reset,
    )
    mode: EnumProperty(
        name="距离",
        items=[("径向", "径向", "至轴距离"), ("轴向", "轴向", "沿轴投影"), ("球面", "球面", "到锚点距离")],
        update=reset,
    )
    root: FloatVectorProperty(name="锚点 mm", size=3, update=reset)
    axis: FloatVectorProperty(name="轴向", size=3, default=(1.0, 0.0, 0.0), update=reset)
    limits: FloatVectorProperty(name="作用段 mm", size=2, default=(60.0, 192.0), update=reset)
    shift: FloatVectorProperty(name="中帧位移 mm", size=3, default=(0.0, -12.0, 0.0), update=reset)
    tip: FloatVectorProperty(name="静梢 mm", size=3, default=(0.0, 0.0, -150.0), update=reset)
    freq: FloatProperty(name="频率 Hz", default=3.1, min=0.01, max=480.0, update=reset)
    damping: FloatProperty(name="阻尼比", default=0.74, min=0, max=8, update=reset)
    factor: FloatProperty(name="响应倍数", default=0.57, min=0.001, max=8.0, update=reset)
    follow: FloatProperty(name="缓冲 Hz", default=3.3, min=0.0, max=480.0, update=reset)
    close: FloatProperty(name="收束帧", default=4.0, min=0.5, max=2048.0, update=reset)
    src: PointerProperty(
        name="原骨架", type=bpy.types.Object, poll=rig, update=reset, options={"SKIP_SAVE"}
    )
    dst: PointerProperty(
        name="目标架", type=bpy.types.Object, poll=rig, update=reset, options={"SKIP_SAVE"}
    )
    old: StringProperty(name="原骨", update=reset)
    new: StringProperty(name="目标骨", update=reset)
    tail: BoolProperty(name="以骨尾转动", default=True, update=reset)
    limit: FloatProperty(name="限移 mm", min=0.01, max=2.0e4, default=70.0, update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})


def inputs(c, raw):
    if type(raw) is dict and set(raw) == {"对象", "配方"}:
        check(type(raw["对象"]) is str and type(raw["配方"]) is dict, "请指定活动件和配方")
        ob = c.view_layer.objects.get(raw["对象"])
        check(ob and ob.type == "MESH", "目标不在视图层")
        return ob, raw["配方"]
    return c.active_object, raw


def auto(c, o, target):
    from .transfer import knot
    from .transfer_capture import capture

    group = sorted(ob.name for ob in c.selected_objects if ob.type == "MESH")
    check(target and target.name in group, "请选择网格，设定一件为活动件")
    a, b = c.scene.frame_start, c.scene.frame_end
    check(a < b, "请设置场景的起止帧")
    root = list(o.root)
    axis = list(o.axis)
    times = [[a, b, 2]]
    if o.method == "SWAY":
        check(o.src and o.old, "请指定柔摆骨架与骨名")
        src = dict(
            骨架=o.src.name,
            骨名=o.old,
            静锚mm=root,
            静梢mm=list(o.tip),
            静轴=axis,
            信号时段=times[0],
            频率Hz=o.freq,
            阻尼比=o.damping,
            响应倍数=o.factor,
            限幅mm=o.limit,
            缓冲Hz=o.follow,
            收束帧=o.close,
        )
        return dict(
            名称="选中组柔摆",
            成员=group,
            方式=o.mode,
            作用段mm=list(o.limits),
            限移mm=o.limit,
            时段=times,
            柔摆=src,
            主伸缩范围=[0.5, 1.8],
        )
    if o.method == "HAND":
        rows = [
            knot(t, root, axis, np.eye(4), np.eye(4), root, list(o.shift) if a < t < b else [0, 0, 0])
            for t in (a, (a + b) * 0.5, b)
        ]
    else:
        rows = capture(c, (o.src, o.old), (o.dst, o.new), times, root, axis, o.tail)
    return dict(
        名称="选中组转移",
        成员=group,
        方式=o.mode,
        作用段mm=list(o.limits),
        限移mm=o.limit,
        时段=times,
        轨迹=rows,
        主伸缩范围=[0.5, 1.8],
    )


def current(c, o):
    if o.path:
        target, doc = inputs(c, read(o.path))
    else:
        target = c.active_object
        doc = auto(c, o, target)
    if type(doc) is dict and "柔摆" in doc:
        from .sway import Motion

        Motion(doc)
    else:
        scene.Plan(doc)
    return target, dict(doc, 幅度=doc.get("幅度", 1.0) * o.amount)


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.transfer"
    bl_label = "转移"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "检查全部采样并恢复原衣与时钟"),
            ("APPLY", "装入", "保留上游动作，同组共用转移层"),
            ("CHECK", "复测", "从当前网格重新检查所有已记时刻"),
            ("PEAK", "峰帧", "定位当前网格转移后的最大位移时刻"),
            ("DROP", "撤转移", "同时撤去同批各件的转移层"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_transfer
        return execute(self, c, o, scene, current, "转移", transfer=True, omit="逐件读数")


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_transfer"
    bl_label = "动作转移"
    bl_category = "转移"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_transfer
        ui = self.layout
        buttons(ui, o, Action.bl_idname, "转移")
        if o.path:
            ui.label(text="依表试算 · 复测与撤回用活动件")
        else:
            for k in ("method", "mode", "root", "axis", "limits", "limit"):
                ui.prop(o, k)
            if o.method == "HAND":
                ui.prop(o, "shift")
            elif o.method == "SWAY":
                ui.prop(o, "src")
                if o.src:
                    ui.prop_search(o, "old", o.src.data, "bones")
                for prop in ("tip", "freq", "damping", "factor", "follow", "close"):
                    ui.prop(o, prop)
            else:
                for r, field in [("src", "old"), ("dst", "new")]:
                    ui.prop(o, r)
                    arm = getattr(o, r)
                    if arm:
                        ui.prop_search(o, field, arm.data, "bones")
                ui.prop(o, "tail")
            ui.label(text="选中网格 · 整帧和半帧")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            d = json.loads(o.stats)
            box = ui.box()
            box.label(text=f"{d['名称']} · {len(d['成员'])} 件")
            box.label(text=f"{d['时刻数']} 时刻 · {d['轨迹节点数']} 站")
            box.label(text=f"峰移 {d['峰移mm']:.2f} mm · 第 {d['峰帧']:g} 帧")
            if "柔摆" in d:
                x = d["柔摆"]
                box.label(text=f"{x['骨名']} · 控制峰移 {x['控制峰移mm']:.2f} mm")
            for k, v in d["分件"].items():
                box.label(text=k)
                box.label(text=f"主伸缩 {v['主伸缩下界']:.2f} ～ {v['主伸缩上界']:.2f}")
                box.label(text=f"至少 {v['锚定点数']} 点不动")
            if d["未查自身"]:
                box.label(text=f"{len(d['未查自身'])} 件未查自身")
            box.label(text=f"{len(d['邻件'])} 个邻件 · 限采样时刻")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_transfer = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_transfer
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
