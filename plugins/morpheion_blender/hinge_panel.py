# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Blender sidebar for the current mesh and an explicitly configured material window."""

from . import json_io as json

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import bend_keys
from .bend_scene import source
from .core import check
from .hinge_keys import OWNER_HINGE
from .hinge_scene import evaluate, rollback
from .routes import canonical


class Options(bpy.types.PropertyGroup):
    distal: StringProperty(name="远端骨")
    influence: StringProperty(name="影响组")
    protect: StringProperty(name="保护组")
    size: FloatVectorProperty(name="范围 mm", size=3, min=0.001, max=10000.0, default=(50.0, 50.0, 36.0))
    angle: FloatProperty(name="折角度", min=1.0, max=175.0, default=38.0)
    margin: FloatProperty(
        name="原折余量", min=0.0, max=90.0, default=10.0, description="静止折角加余量和统一折角度取较大者"
    )
    rounds: IntProperty(name="迭代", min=0, max=96, default=36)
    limit: FloatProperty(name="限移 mm", min=0.001, max=1000.0, default=1.5)
    strain: FloatProperty(name="应变配比", min=0.0, max=6.0, default=1.0)
    rate: FloatProperty(name="步长", min=0.01, max=0.35, default=0.18)
    lower: FloatProperty(name="伸缩下限", min=0.05, max=1.0, default=0.6)
    upper: FloatProperty(name="伸缩上限", min=1.0, max=4.0, default=1.42)
    incoming: IntProperty(name="前帧数", default=2, min=1, max=1200)
    outgoing: IntProperty(name="后帧数", default=2, min=1, max=1200)
    parts: EnumProperty(
        name="采样", items=[("1", "整数帧", ""), ("2", "半帧", ""), ("4", "四分之一帧", "")], default="4"
    )
    press: FloatProperty(name="伸缩目标", default=0.52, min=0.01, max=1.0)
    surface: FloatProperty(name="面积目标", default=0.53, min=0.0, max=1.0)
    travel: FloatProperty(name="回传 mm", default=0.16, min=0.0001, max=1000.0)
    note: StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    target: StringProperty(options={"SKIP_SAVE", "HIDDEN"})


def token(obj):
    return canonical([obj.name, obj.as_pointer(), obj.data.as_pointer()])


def settings(c, recipe, options):
    cfg = c.window_manager.morpheion_agentkit_hinge
    cfg.distal = recipe["远端骨"]
    cfg.influence = recipe.get("影响组", "")
    cfg.protect = recipe.get("保护组", "")
    cfg.size = recipe["参数"]["范围mm"]
    for key, field in (
        ("折角度", "angle"),
        ("原折余量度", "margin"),
        ("迭代", "rounds"),
        ("限移mm", "limit"),
        ("应变配比", "strain"),
        ("步长", "rate"),
        ("下限", "lower"),
        ("上限", "upper"),
    ):
        if key in options:
            setattr(cfg, field, options[key])


def read(cfg):
    check(bool(cfg.distal), "请选择远端骨")
    patch = dict(
        远端骨=cfg.distal, 影响组=cfg.influence, 保护组=cfg.protect, 参数=dict(范围mm=list(cfg.size))
    )
    opts = dict(
        折角度=cfg.angle,
        原折余量度=cfg.margin,
        迭代=cfg.rounds,
        限移mm=cfg.limit,
        应变配比=cfg.strain,
        步长=cfg.rate,
        下限=cfg.lower,
        上限=cfg.upper,
    )
    return patch, opts


class Edit(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.hinge"
    bl_label = "折角约束"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[("SCAN", "诊断", ""), ("APPLY", "应用", ""), ("BACK", "撤回", ""), ("JUMP", "定位", "")]
    )

    def execute(self, c):
        try:
            obj, _ = source(c)
            cfg = c.window_manager.morpheion_agentkit_hinge
            cfg.target = token(obj)
            cfg.note = ""
            if self.action == "BACK":
                prior = rollback(c)
                lines = ["已退回上一补形层" if prior else "已恢复原蒙皮"]
            else:
                patch, params = read(cfg)
                result = evaluate(c, patch, params, install=self.action == "APPLY")
                worst = result["最重帧"]
                if self.action == "JUMP":
                    c.scene.frame_set(worst["帧"])
                edges = worst["原姿"]["最大超额"]["点号"]
                lines = [
                    f"最重帧 {worst['帧']} · 点 {edges[0]} / {edges[1]}",
                    f"峰角 {result['原折角峰度']:.1f}° → {result['新折角峰度']:.1f}°",
                    f"超限边 {worst['原姿']['超限边数']} → {worst['修正']['超限边数']}",
                    f"移动 {result['最大移动mm']:.3f} mm · {len(result['发生修正帧'])} 帧",
                ]
                if result["写入"]:
                    lines.append(f"原生峰差 {result['回装峰差mm']:.5f} mm")
                elif self.action == "APPLY":
                    lines.append("无可用增量，未写入")
            cfg.note = canonical(lines)
            self.report({"INFO"}, " · ".join(lines[:2]))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Stroke(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.relay"
    bl_label = "关节受压回传"
    bl_description = "使用当前帧作校准姿势，向单个形态键回传过渡段的压缩量。先诊断也可定位最重帧"
    bl_options = {"REGISTER", "UNDO"}
    write: BoolProperty(name="应用", default=False, options={"SKIP_SAVE"})

    def execute(self, c):
        from .relay_scene import evaluate as apply_stroke

        try:
            obj, _ = source(c)
            cfg = c.window_manager.morpheion_agentkit_hinge
            cfg.note = ""
            cfg.target = token(obj)
            patch, params = read(cfg)
            t = c.scene.frame_current
            controls = dict(
                起止=[t - cfg.incoming, t + cfg.outgoing],
                校准帧=t,
                分段=int(cfg.parts),
                回传=dict(下限=cfg.press, 面积下限=cfg.surface, 限移mm=cfg.travel),
            )
            result = apply_stroke(c, patch, params, controls, install=self.write)
            a = result["原姿"]
            b = result["采用"]
            lines = [
                f"校准 {t} 帧 · 复核 {result['采样数']} 个时刻",
                f"半长受压 {a['半长受压mm2']:.2f} → {b['半长受压mm2']:.2f} mm²",
                f"峰角 {a['峰角度']:.1f}° → {b['峰角度']:.1f}°",
                f"超限边 {a['超限边数']} → {b['超限边数']} · 回传 {100 * result['回传比例']:g}%",
                f"最大移动 {result['最大移动mm']:.4f} mm",
            ]
            if self.write:
                lines.append(
                    f"1 键 · 峰差 {result['过渡与整帧峰差mm']:.6f} mm"
                    if result["原生写入"]
                    else "无可用增量，未写入"
                )
            cfg.note = canonical(lines)
            self.report({"INFO"}, " · ".join(lines[:2]))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_hinge"
    bl_label = "关节 · 折角约束"
    bl_category = "关节"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        try:
            obj, rig = source(c)
            item = bend_keys.record(obj) if bend_keys.ATTR in obj else None
        except (ValueError, TypeError, AttributeError):
            ui.label(text="物体模式选线性蒙皮网格")
            return
        meta = item["参数"] if item else {}
        installed = meta.get("调用方") == OWNER_HINGE or meta.get("参数", {}).get("折角类型") == OWNER_HINGE
        special = meta.get("折角参数", meta.get("参数", {})).get("工程入口")
        cfg = c.window_manager.morpheion_agentkit_hinge
        if installed:
            if special:
                ui.label(text="请从工程入口撤回专用增量")
            else:
                ui.operator(Edit.bl_idname, text="撤回折角").action = "BACK"
        else:
            ui.prop_search(cfg, "distal", rig.data, "bones")
            ui.prop_search(cfg, "influence", obj, "vertex_groups")
            ui.prop_search(cfg, "protect", obj, "vertex_groups")
            ui.label(text="近端 / 远端 / 半径 · mm")
            row = ui.row(align=True)
            for i in range(3):
                row.prop(cfg, "size", index=i, text="")
            for left, right in (
                ("angle", "margin"),
                ("rounds", "limit"),
                ("strain", "rate"),
                ("lower", "upper"),
            ):
                row = ui.row(align=True)
                row.prop(cfg, left)
                row.prop(cfg, right)
            row = ui.row(align=True)
            for value, label in (("SCAN", "诊断"), ("JUMP", "定位"), ("APPLY", "追加" if item else "应用")):
                row.operator(Edit.bl_idname, text=label).action = value
            ui.label(text="单键回传 · 以当前帧校准")
            for left, right in (("incoming", "outgoing"), ("press", "surface"), ("travel", "parts")):
                row = ui.row(align=True)
                row.prop(cfg, left)
                row.prop(cfg, right)
            row = ui.row(align=True)
            row.operator(Stroke.bl_idname, text="试算回传").write = False
            row.operator(Stroke.bl_idname, text="单键回传").write = True
        if cfg.target == token(obj) and cfg.note:
            box = ui.box()
            for line in json.loads(cfg.note):
                box.label(text=line)


def register():
    for cls in (Options, Edit, Stroke, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_hinge = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_hinge
    for cls in (Panel, Stroke, Edit, Options):
        bpy.utils.unregister_class(cls)
