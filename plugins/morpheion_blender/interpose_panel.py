# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Apply a small selection or a local batch, and remove it without touching the original keys."""

import bpy
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import interpose_scene as edit
from .contact_panel import ERRORS, read, ready
from .core import check
from .interpose import Recipe
from .interpose_keys import ATTR
from .interpose_motion import seek
from .routes import canonical


def reset(o, c):
    o.token = o.message = o.last = ""


def support(self, ob):
    return ob.type in ("ARMATURE", "MESH")


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="补样表", subtype="FILE_PATH", update=reset)
    driver: PointerProperty(
        name="承载", type=bpy.types.Object, poll=support, update=reset, options={"SKIP_SAVE"}
    )
    bone: StringProperty(name="骨名", update=reset)
    protection: StringProperty(name="保护组", update=reset)
    start: IntProperty(name="从", min=-1000000, max=1000000, default=1, update=reset)
    end: IntProperty(name="到", min=-1000000, max=1000000, default=2, update=reset)
    count: EnumProperty(
        name="采样",
        items=[(str(i), str(i) + " 次 / 帧", "复查时刻密度") for i in (2, 4, 8, 16)],
        default="4",
        update=reset,
    )
    error: FloatProperty(name="容差 mm", min=0.001, max=20.0, default=0.16, precision=3, update=reset)
    limit: FloatProperty(name="限移 mm", min=0.001, max=500.0, default=12.0, precision=2, update=reset)
    layers: IntProperty(name="同移层数", min=1, max=16, default=1, update=reset)
    gap: FloatProperty(name="面距 mm", min=0.0, max=30.0, default=0.0, precision=3, update=reset)
    message: StringProperty(options={"SKIP_SAVE"})
    token: StringProperty(options={"SKIP_SAVE"})
    last: StringProperty(options={"SKIP_SAVE"})


def inputs(c, raw):
    if set(raw) == {"配方", "对象"}:
        spec = raw["配方"]
        names = raw["对象"]
        check(type(names) is dict and len(names) <= 128, "指定补样对象清单不正确")
    else:
        spec = raw
        r = Recipe(spec)
        names = {k: k for k in set(r.rules) | r.drivers}
    return {k: c.view_layer.objects.get(v) for k, v in names.items()}, spec


def chosen(c, o):
    if o.path:
        return inputs(c, read(o.path))
    target = c.active_object
    source = o.driver
    check(target and target.type == "MESH" and source, "请先选择要补样的网格，并指定承载物体")
    row = dict(
        对象=target.name,
        承载=source.name,
        时段=[[o.start, o.end, int(o.count)]],
        容差mm=o.error,
        限移mm=o.limit,
    )
    if o.protection:
        row["保护组"] = o.protection
    if source.type == "ARMATURE":
        row.update(方式="随骨", 骨名=o.bone)
    else:
        row.update(方式="随面", 同移层数=o.layers, 面距mm=o.gap)
    return inputs(c, dict(名称="间帧修正", 补样=[row]))


def brief(o, stats):
    main = max(stats, key=lambda k: stats[k]["峰移mm"])
    r = stats[main]
    o.last = canonical(
        [
            main,
            r["峰移mm"],
            r["峰帧"],
            sum(x["新增键数"] for x in stats.values()),
            max(x["取样峰差mm"] for x in stats.values()),
        ]
    )


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.interpose"
    bl_label = "间帧补样"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "临时装入、复测并清除"),
            ("ADD", "装入", "核对试算后创建独立补量，不改原绝对键"),
            ("READ", "核对", "检查原键、补量、曲线和节点"),
            ("PEAK", "峰帧", "核对后定位补量最大时刻"),
            ("DROP", "撤回", "核对整批，移除独立补量层"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_interpose
        try:
            ready(c)
            target = c.active_object
            if self.action in ("TRIAL", "ADD"):
                objects, spec = chosen(c, o)
                apply = self.action == "ADD"
                check(not apply or o.token, "请先试算")
                result = edit.evaluate(c, objects, spec, install=apply, expected=o.token if apply else None)
                brief(o, result["对象"])
                o.token = result["批次"] if result["新增键数"] and not apply else ""
                o.message = "已装入 · 选择成员可核对" if apply else "已试算并复原"
            elif self.action == "DROP":
                result = edit.revoke(c, target)
                reset(o, c)
                o.message = f"已撤回 {result['撤回件数']} 件"
            else:
                result = edit.verify(c, target)
                stats = result["成员"]
                brief(o, stats)
                o.message = "已核对原键和补量层"
                if self.action == "PEAK":
                    t = max(stats.values(), key=lambda r: r["峰移mm"])["峰帧"]
                    seek(c, t)
                    o.message = f"已定位第 {t:g} 帧"
            return {"FINISHED"}
        except ERRORS as exc:
            reset(o, c)
            o.message = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_interpose"
    bl_label = "间帧补样"
    bl_category = "补样"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        from . import json_io as json

        o = c.window_manager.morpheion_agentkit_interpose
        ui = self.layout
        target = c.active_object

        def action(row, mode, label):
            row.operator(Action.bl_idname, text=label).action = mode

        if target and ATTR in target:
            ui.label(text=target.name)
            row = ui.row(align=True)
            action(row, "READ", "核对")
            action(row, "PEAK", "峰帧")
            action(ui, "DROP", "撤回整批补样")
        else:
            ui.prop(o, "path")
            if not o.path:
                ui.label(text=target.name if target else "请选择目标")
                ui.prop(o, "driver")
                if o.driver and o.driver.type == "ARMATURE":
                    ui.prop_search(o, "bone", o.driver.data, "bones")
                elif o.driver:
                    ui.prop(o, "layers")
                    ui.prop(o, "gap")
                if target and target.type == "MESH":
                    ui.prop_search(o, "protection", target, "vertex_groups")
                row = ui.row(align=True)
                row.prop(o, "start")
                row.prop(o, "end")
                ui.prop(o, "count")
                row = ui.row(align=True)
                row.prop(o, "error")
                row.prop(o, "limit")
            else:
                ui.label(text="仅处理表内目标与承载")
            row = ui.row(align=True)
            action(row, "TRIAL", "试算")
            right = row.row()
            right.enabled = bool(o.token)
            action(right, "ADD", "装入")
        if o.message:
            ui.label(text=o.message)
        if o.last:
            name, delta, t, n, err = json.loads(o.last)
            info = ui.box()
            info.label(text=f"{name} · 峰帧 {t:g}")
            info.label(text=f"峰移 {delta:.3f} mm · {n} 键")
            info.label(text=f"取样峰差 {err:.4f} mm")
        ui.label(text="装入后另查邻件碰撞", icon="INFO")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_interpose = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_interpose
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
