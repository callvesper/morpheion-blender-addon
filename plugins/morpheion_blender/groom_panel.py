# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Non-destructive multi-layer grooming from explicit paths or selected layers."""

from . import json_io as json
from copy import deepcopy

import bpy
from bpy.props import (
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    PointerProperty,
    StringProperty,
)

from . import groom_scene as scene
from .contact_panel import ERRORS, read, ready
from .core import check
from .routes import canonical


def reset(o, c):
    o.token = o.stats = o.message = ""


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="梳理表", subtype="FILE_PATH", update=reset)
    gain: FloatProperty(name="强度倍数", min=0.01, max=2.0, default=1.0, precision=3, update=reset)
    choice: StringProperty(
        name="束名", description="留空采用当前活动顶点组", update=reset, options={"SKIP_SAVE"}
    )
    pos: FloatProperty(name="段位 %", min=1, max=100, default=56, precision=1, update=reset)
    radius: FloatProperty(name="半径 %", min=1, max=100, default=30, precision=1, update=reset)
    move: FloatVectorProperty(
        name="局部位移 mm", size=3, precision=2, min=-500, max=500, default=(0, 0, 0), update=reset
    )
    width: FloatProperty(name="宽比", min=0.05, max=4, default=1.0, precision=3, update=reset)
    depth: FloatProperty(name="厚比", min=0.05, max=4, default=1.0, precision=3, update=reset)
    roll: FloatProperty(name="捻角 °", min=-180, max=180, default=0.0, precision=1, update=reset)
    bound: FloatProperty(name="限移 mm", min=0.01, max=5000.0, default=25.0, precision=2, update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})


def inputs(c, raw):
    check(type(raw) is dict, "需要明确的梳理表")
    if set(raw) == {"对象", "配方"}:
        names = raw["对象"]
        check(
            type(names) is list and 1 <= len(names) <= 128 and all(type(k) is str and k for k in names),
            "需要明确的发层名",
        )
        objects = [c.view_layer.objects.get(k) for k in names]
        recipe = raw["配方"]
    else:
        objects = [o for o in c.selected_objects if o.type == "MESH"]
        recipe = raw
    check(type(recipe) is dict, "缺少配方")
    return objects, recipe


def direct(c, o):
    from .groom_along import stroke
    from .locks import Lock

    ob = c.active_object
    check(
        ob
        and ob.type == "MESH"
        and ob.select_get()
        and scene.lock_mesh.SOURCE in ob
        and ob.vertex_groups.active,
        "未提供梳理表，请在发层选择一个束名顶点组",
    )
    source = json.loads(ob[scene.lock_mesh.SOURCE])
    k = o.choice or ob.vertex_groups.active.name
    matches = [r for r in source["束组"] if r["名称"] == k]
    check(len(matches) == 1, "当前顶点组不是原始发束 " + k)
    doc = stroke(
        Lock(matches[0]), o.pos * 0.01, o.radius * 0.01, list(o.move), o.width, o.depth, o.roll, o.bound
    )
    return [ob], doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.groom"
    bl_label = "发束梳理"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("PROBE", "诊断", "只读检查发层、截面及表中指定的遮挡"),
            ("TRIAL", "试算", "按外部表或明确所选的发层计算并回退"),
            ("APPLY", "装入", "按刚才的试算结果将梳理节点插在格架之前"),
            ("VERIFY", "核对", "检查原层与补量，并在当前时刻复测前后关系"),
            ("DROP", "撤回", "整批移除梳理节点，保留格架与控制折线"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_groom
        a = self.action
        try:
            ready(c)
            if a == "PROBE":
                objects, spec = inputs(c, read(o.path) if o.path else {})
                r = scene.diagnose(c, objects, spec.get("层次", []))
                reset(o, c)
                o.message = f"只读诊断 · 帧 {r['帧']}"
            elif a in ("TRIAL", "APPLY"):
                objects, data = inputs(c, read(o.path)) if o.path else direct(c, o)
                spec = deepcopy(data)
                check(type(spec.get("强度", 1.0)) in (float, int), "强度无效")
                if o.gain != 1.0:
                    spec["强度"] = spec.get("强度", 1.0) * float(o.gain)
                save = a == "APPLY"
                check(not save or o.token, "请先试算")
                r = scene.evaluate(c, objects, spec, install=save, expected=o.token if save else None)
                o.token = "" if save else r["批次"]
                o.message = "已装入" if save else "试算完毕 · 已复原"
            elif a == "VERIFY":
                r = dict(scene.verify(c, c.active_object), 梳理后=scene.inspect(c, c.active_object))
                o.message = "节点一致 · 已复测当前帧"
            else:
                r = scene.revoke(c, c.active_object)
                reset(o, c)
                o.message = f"已撤回 {r['撤回层数']} 层"
                return {"FINISHED"}
            o.stats = canonical(r)
            return {"FINISHED"}
        except ERRORS as exc:
            reset(o, c)
            o.message = str(exc)
            self.report({"ERROR"}, o.message)
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_groom"
    bl_label = "发束梳理"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "梳理"

    def draw(self, c):
        ui = self.layout
        o = c.window_manager.morpheion_agentkit_groom
        ui.prop(o, "path")
        ui.prop(o, "gain")

        def button(row, k, t):
            row.operator(Action.bl_idname, text=t).action = k

        row = ui.row(align=True)
        button(row, "TRIAL", "试算")
        apply = row.row()
        apply.enabled = bool(o.token)
        button(apply, "APPLY", "装入")
        row = ui.row(align=True)
        row.enabled = c.active_object is not None and scene.ATTR in c.active_object
        button(row, "VERIFY", "核对")
        button(row, "DROP", "撤梳理")
        button(ui, "PROBE", "诊断发层与截面")
        if not o.path:
            ob = c.active_object
            box = ui.box()
            if ob and ob.type == "MESH" and scene.lock_mesh.SOURCE in ob:
                box.prop_search(o, "choice", ob, "vertex_groups", text="束名")
                if not o.choice and ob.vertex_groups.active:
                    box.label(text="当前组 · " + ob.vertex_groups.active.name)
                row = box.row(align=True)
                row.prop(o, "pos")
                row.prop(o, "radius")
                box.prop(o, "move")
                row = box.row(align=True)
                row.prop(o, "width")
                row.prop(o, "depth")
                row = box.row(align=True)
                row.prop(o, "roll")
                row.prop(o, "bound")
                box.label(text="从固定根末端沿自由段量到梢")
                box.label(text="到梢时保留末端效果 · 仅本束")
            else:
                box.label(text="选发层上的束名组或填梳理表")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            data = json.loads(o.stats)
            stats = list(data["分层"].values())
            box = ui.box()
            if "遮挡" in data:
                for k, d in list(data["分层"].items())[:5]:
                    box.label(text=f"{k} · {d['环序']} · {d.get('连通块', '?')} 块")
                    box.label(
                        text=f"配方 {int(d['配方'])} · 引导 {int(bool(d['引导']))} · 键 {int(d['形态键'])} · 格架 {len(d['格架'])}"
                    )
                    box.label(text=d.get("结构提示") or d.get("限制") or "可试算")
                    peaks = d.get("截面峰值", {})
                    if peaks:
                        for key in ("转折度", "曲率每mm", "捻转度", "宽差mm", "厚差mm"):
                            value, name, ring = max(
                                ((q[key][0], n, q[key][1]) for n, q in peaks.items() if q[key]),
                                default=(0, "", 0),
                            )
                            if name:
                                box.label(text=f"{key} {value:.2f} · {name} [{ring}]")
                if len(stats) > 5:
                    box.label(text=f"仅显示前 5 层，共 {len(stats)} 层")
                if not data["遮挡"]:
                    box.label(text="未指定视向和后层，遮挡未测")
                for k, v in (data["遮挡"] or {}).items():
                    box.label(text=f"{k} · 遮挡 {v['遮挡环数']} 环")
                return
            box.label(text=f"{len(stats)} 层 · {data['指定束数']} 束")
            box.label(text=f"峰移 {max(q['峰移mm'] for q in stats):.3f} mm")
            box.label(text=f"固定根点 {sum(q['固定根点'] for q in stats)}")
            for k, v in list(data["梳理后"].items())[:4]:
                n = data["梳理前"][k]["遮挡环数"]
                box.label(text=f"{k} · 遮挡 {n} → {v['遮挡环数']}")
        ui.label(text="表中有对象清单时以清单为准", icon="INFO")
        ui.label(text="装入后另验邻件与动作")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_groom = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_groom
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
