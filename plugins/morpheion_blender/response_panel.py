# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Side panel for trial, confirmation, inspection and independent rollback."""

from . import json_io as json
from pathlib import Path

import bpy
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty

from . import response_scene as scene
from .core import check
from .response import tune
from .routes import canonical


def reset(self, c):
    self.receipt = self.report = self.message = ""


def armature(self, obj):
    return obj.type == "ARMATURE"


class Options(bpy.types.PropertyGroup):
    rig: PointerProperty(
        name="指定骨架", type=bpy.types.Object, poll=armature, update=reset, options={"SKIP_SAVE"}
    )
    source: StringProperty(name="响应表", subtype="FILE_PATH", update=reset)
    gain: FloatProperty(name="幅度", min=0.01, max=3.0, default=1.0, update=reset)
    delay: FloatProperty(name="延迟+", min=0, max=60.0, default=0.0, update=reset)
    speed: FloatProperty(name="频率倍率", min=0.1, max=3.0, default=1.0, update=reset)
    message: StringProperty(options={"SKIP_SAVE"})
    receipt: StringProperty(options={"SKIP_SAVE"})
    report: StringProperty(options={"SKIP_SAVE"})


def config(o):
    path = Path(bpy.path.abspath(o.source))
    check(
        o.source and path.is_file() and path.stat().st_size <= 24 * 1024**2,
        "请选择本地响应表（不超过 24 MiB）",
    )
    return tune(json.loads(path.read_bytes()), o.gain, o.delay, o.speed)


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.response"
    bl_label = "附骨联动"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "在动作副本上试算，随后回到原动作"),
            ("APPLY", "装入", "核对本次试算，保留原动作并切换到副本"),
            ("PEAK", "到峰帧", "检查联动后跳到响应值最大的整数帧"),
            ("READ", "核对", "检查基准、改键、静止骨与原生曲线"),
            ("BACK", "撤联动", "核对后切回原动作，移除联动副本"),
        ]
    )

    def execute(self, c):
        opt = c.window_manager.morpheion_agentkit_response
        rig = opt.rig or c.active_object
        try:
            check(rig and rig.type == "ARMATURE", "请指定骨架，或将骨架设为活动物体")
            kind = self.action
            if kind == "TRIAL":
                doc = scene.evaluate(c, rig, config(opt))
                opt.receipt = doc["试算校验"]
                opt.message = "试算完成 · 已复原"
            elif kind == "APPLY":
                check(opt.receipt, "请先试算当前表和骨架")
                doc = scene.evaluate(c, rig, config(opt), install=True, expected=opt.receipt)
                opt.receipt = ""
                opt.message = "已切换到联动副本"
            elif kind == "BACK":
                doc = scene.revoke(c, rig)
                opt.message = "已切回原动作"
                opt.receipt = ""
            else:
                doc = scene.verify(c, rig)
                opt.message = "原动作和副本一致通过核对"
                if kind == "PEAK":
                    t = max(doc["响应"].values(), key=lambda x: x["峰值"])["峰帧"]
                    c.scene.frame_set(t)
                    opt.message = "响应峰帧 " + str(t)
            opt.report = canonical(doc)
            return {"FINISHED"}
        except (
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            ValueError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as err:
            reset(opt, c)
            opt.message = str(err)
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_response"
    bl_label = "附骨联动"
    bl_category = "联动"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_response
        box = self.layout
        box.prop(o, "rig")
        rig = o.rig or c.active_object

        def button(row, action, text):
            row.operator(Action.bl_idname, text=text).action = action

        if not rig or rig.type != "ARMATURE":
            box.label(text="请指定骨架，或选中骨架")
            return
        box.label(text=rig.name)
        if scene.ATTR in rig:
            row = box.row(align=True)
            button(row, "READ", "核对")
            button(row, "PEAK", "到峰帧")
            button(box, "BACK", "撤联动")
        else:
            box.prop(o, "source")
            row = box.row(align=True)
            row.prop(o, "gain")
            row.prop(o, "delay")
            box.prop(o, "speed")
            row = box.row(align=True)
            button(row, "TRIAL", "试算")
            cell = row.row(align=True)
            cell.enabled = bool(o.receipt)
            button(cell, "APPLY", "装入副本")
        if o.message:
            box.label(text=o.message)
        if o.report:
            data = json.loads(o.report)
            info = box.box()
            info.label(text=f"{data['曲线数']} 条曲线 · 改 {data['改键数']} 键")
            for name, stats in list(data["响应"].items())[:5]:
                info.label(text=f"{name} · 峰帧 {stats['峰帧']}")
                info.label(text=f"每步 ≤ {stats['单步角上界度']:.2f}° · {stats['支点单步峰距mm']:.2f} mm")
        box.label(text="另查相交和遮挡", icon="INFO")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_response = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_response
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
