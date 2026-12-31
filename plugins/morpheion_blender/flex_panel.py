# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Audition a fitted joint section on a selected body or an explicit plan."""

from . import json_io as json

import bpy
from bpy.props import (
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    PointerProperty,
    StringProperty,
)

from . import flex_scene as scene
from .bend_scene import axis, source
from .contact_panel import ERRORS, read, ready
from .core import check
from .flex_case import patch
from .routes import canonical


def reset(o, c):
    o.message = o.stats = o.token = ""


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="轮廓或量链表", subtype="FILE_PATH", update=reset)
    static: FloatProperty(name="厚度倍率", min=0.0, max=2.0, default=1.0, precision=2, update=reset)
    motion: FloatProperty(name="屈伸倍率", min=0.0, max=2.0, default=1.0, precision=2, update=reset)
    bone: StringProperty(name="远端骨", update=reset)
    radius: FloatProperty(name="半径 mm", min=0.1, max=2500.0, default=20.0, precision=2, update=reset)
    direction: FloatVectorProperty(
        name="内弯方向", size=3, default=(0.0, 1.0, 0.0), precision=2, update=reset
    )
    peak: FloatProperty(name="目标角度", min=1.0, max=155.0, default=100.0, precision=1, update=reset)
    block: StringProperty(name="保护组", update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})


def inputs(c, doc):
    check(
        type(doc) is dict
        and {"对象", "配方"} <= doc.keys() <= {"对象", "配方", "试片"}
        and type(doc["对象"]) is str
        and type(doc["配方"]) is dict,
        "请指定对象与配方",
    )
    ob = c.view_layer.objects.get(doc["对象"])
    check(ob and ob.type == "MESH", "找不到指定网格")
    return ob, doc["配方"]


def request(c, o):
    if o.path:
        ob, raw = inputs(c, read(o.path))
        check(c.active_object == ob and ob.select_get(), "请先选中表内对象 " + ob.name)
        if "链" in raw:
            return raw
    else:
        _, rig = source(c)
        check(o.bone in rig.data.bones, "请选择远端骨")
        near, center, shaft = axis(rig, o.bone, 1000.0 * c.scene.unit_settings.scale_length)
        row = patch(
            "活动关节",
            near,
            o.bone,
            center.tolist(),
            shaft.tolist(),
            list(o.direction),
            o.radius,
            o.peak,
        )
        row.update(仅本骨组=True, 保护组=o.block)
        raw = dict(名称="选中关节", 关节=[row])
    from .flex_plan import plan

    raw = plan(raw)
    for row in raw["关节"]:
        row["倍率"] *= o.static
        row["弯曲倍率"] *= o.motion
    return raw


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.flex_arc"
    bl_label = "关节弧"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "求值全部原动作，检查指定测站，随后复位"),
            ("APPLY", "装入", "添加独立补量轨，逐帧回读并检查本体自穿"),
            ("VERIFY", "核对", "从编辑器重新量测已装入的整段动作"),
            ("DROP", "单撤", "先停用回读旧动作，再移除本层补量轨"),
            ("MEASURE", "量链", "从单独的跟踪表读取明确骨轴和对照事件"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_flex
        try:
            ready(c)
            if self.action in ("TRIAL", "APPLY", "MEASURE"):
                spec = request(c, o)
                if self.action == "MEASURE":
                    check("链" in spec, "请选择量链表")
                    data = scene.track(c, spec)
                    reset(o, c)
                    o.message = f"已量 {data['采样数']} 帧"
                    o.stats = canonical(dict(汇总=data["汇总"]))
                else:
                    check("关节" in spec, "请使用轮廓表或直接选择一根骨")
                    keep = self.action == "APPLY"
                    check(not keep or o.token, "请先试算")
                    data = scene.evaluate(c, spec, install=keep, expected=o.token if keep else None)
                    o.token = "" if keep else data["批次"]
                    o.message = "已装入 · 原形态保留" if keep else "已试算并复位"
                    o.stats = canonical(
                        {k: data[k] for k in ("分项", "帧数", "形态数", "作用点数", "保护点数","运动轨","中间帧数") if k in data}
                    )
            elif self.action == "VERIFY":
                data = scene.verify(c)
                reset(o, c)
                o.message = f"已核对 {data['帧数']} 帧和 {data['形态数']} 键"
            else:
                result = scene.revoke(c)
                reset(o, c)
                o.message = f"已单撤 {result['撤去形态数']} 键并复原"
            return {"FINISHED"}
        except ERRORS as exc:
            reset(o, c)
            o.message = str(exc)
            self.report({"ERROR"}, o.message)
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_flex_arc"
    bl_label = "关节弧"
    bl_category = "屈伸"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        o = c.window_manager.morpheion_agentkit_flex
        ui.prop(o, "path")
        row = ui.row(align=True)
        row.prop(o, "static", text="厚度")
        row.prop(o, "motion", text="屈伸")

        def act(line, key, caption):
            line.operator(Action.bl_idname, text=caption).action = key

        row = ui.row(align=True)
        act(row, "TRIAL", "试算")
        sub = row.row()
        sub.enabled = bool(o.token)
        act(sub, "APPLY", "装入")
        row = ui.row(align=True)
        act(row, "VERIFY", "核对")
        act(row, "DROP", "单撤")
        if o.path:
            act(ui, "MEASURE", "量链")
            ui.label(text="选中表内对象后操作")
        else:
            ob = c.active_object
            rig = ob.find_armature() if ob and ob.type == "MESH" else None
            if rig:
                ui.prop_search(o, "bone", rig.data, "bones")
                ui.prop_search(o, "block", ob, "vertex_groups")
            else:
                ui.prop(o, "bone")
                ui.prop(o, "block")
            ui.prop(o, "radius")
            ui.prop(o, "peak")
            ui.prop(o, "direction")
            ui.label(text="使用近远端骨组和首帧")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            data = json.loads(o.stats)
            box = ui.box()
            if "分项" in data:
                box.label(text=f"{data['帧数']} 帧 · {data['形态数']} 键")
                if "运动轨" in data:
                    info=data["运动轨"]
                    box.label(text=f"{len(info['接管骨'])} 接管骨 · {data['中间帧数']} 半帧")
                    box.label(text=f"运动 {info['作用点数']} · 补量 {data['作用点数']}")
                else:
                    box.label(text=f"作用 {data['作用点数']} · 保护 {data['保护点数']}")
                for name, m in list(data["分项"].items())[:6]:
                    box.label(text=f"{name} · {m['弯角度']:.1f}° · 第 {m['弯角帧']} 帧")
                    box.label(text=f"峰移 {m['峰移mm']:.2f} mm · 缺测 {m['缺测']}")
                    if "局部压缩" in m:
                        low = m["局部压缩"]
                        box.label(text=f"最小面比 {low['最小面积比']:.1%} · 第 {low['时刻']:g} 帧")
                        box.label(text="三角点 " + "  ".join(map(str, low["三角点"])))
                    span = m.get("沿段")
                    if span:
                        box.label(text=f"中线峰帧 {span['时刻']:g} · 有效 {span['有效']}/{span['总计']}")
                        for label, field in (("中线", "中线起伏mm"), ("厚度", "同帧厚度起伏mm")):
                            old = span.get("原" + label + "起伏mm")
                            before = "—" if old is None else f"{old:.2f}"
                            box.label(text=f"{label}起伏 {before} → {span[field]:.2f} mm")
            else:
                for name, m in list(data["汇总"].items())[:6]:
                    box.label(text=f"{name} · {m['弯角峰值度']:.1f}° · 第 {m['所在帧']:g} 帧")
                    box.label(text=f"中心偏离 {m['中心偏离峰值mm']:.4f} mm")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_flex = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_flex
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
