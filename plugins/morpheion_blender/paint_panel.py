# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Colour sampling, UV inspection and reversible object material overrides."""

from . import json_io as json
from pathlib import Path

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

from . import paint_bind
from .core import check
from .pigment import PAINTS, UV_TYPES
from .routes import canonical
from .swatch import color, hexcode
from .uv_metric import inspect


def source(c):
    ob = c.active_object
    check(ob and ob.type == "MESH" and ob.mode == "OBJECT" and ob.select_get(), "选择物体模式的网格")
    return ob


def palette(cfg, c):
    raw = PAINTS[cfg.style]
    for key, value in zip(("base", "shadow", "light", "marks"), raw[:4], strict=True):
        setattr(cfg, key, color(value))
    cfg.gloss, cfg.rim, cfg.pattern, cfg.alpha = raw[4:]
    cfg.note = ""


def channel(name, i):
    return FloatVectorProperty(
        name=name, subtype="COLOR", size=3, default=tuple(color(PAINTS["柔光"][i])), min=0, max=1
    )


class Options(bpy.types.PropertyGroup):
    style: EnumProperty(name="样式", items=[(k, k, "") for k in PAINTS], update=palette)
    base: channel("基色", 0)
    shadow: channel("暗色", 1)
    light: channel("高光色", 2)
    marks: channel("纹色", 3)
    gloss: FloatProperty(name="光泽", default=0.20, min=0, max=4)
    rim: FloatProperty(name="轮廓", default=0.16, min=0, max=4)
    pattern: FloatProperty(name="纹样", default=0.25, min=0, max=4)
    alpha: FloatProperty(name="不透明度", default=1, min=0.01, max=1)
    radius: FloatProperty(name="虹膜半径 mm", default=7.2, min=0.01, max=1.0e5)
    line: BoolProperty(name="按静止弧长排纹", default=False)
    border: EnumProperty(name="基准", items=[(k, k, "") for k in ("下缘", "上缘", "左缘", "右缘")])
    detail: EnumProperty(name="结构", items=[(k, k, "") for k in ("弧花", "晶格", "双线")])
    interval: FloatProperty(name="间距 mm", min=0.05, max=1.0e4, default=42.0)
    reach: FloatProperty(name="宽度 mm", min=0.05, max=1.0e4, default=23.0)
    phase: FloatProperty(name="相位", min=-1000, max=1000, default=0.0)
    amount: FloatProperty(name="强度", min=0, max=4, default=1.0)
    surface_detail: BoolProperty(name="随形细纹", default=False)
    detail_weight: FloatProperty(name="浓度", min=0, max=3, default=1)
    detail_scale: FloatProperty(name="密度", min=0.15, max=4, default=1)
    detail_warp: FloatProperty(name="扰动", min=0, max=1, default=0.41)
    detail_glow: FloatProperty(name="辉点", min=0, max=3, default=0.84)
    detail_phase: FloatProperty(name="相位", min=-100, max=100, default=0)
    image: StringProperty(name="取色图", subtype="FILE_PATH")
    x: IntProperty(name="左起 X", min=0, max=32767)
    y: IntProperty(name="上起 Y", min=0, max=32767)
    size: IntProperty(name="半径 px", min=0, max=512, default=2)
    level: FloatProperty(name="分位", min=0, max=1, default=0.5)
    dest: EnumProperty(
        name="写入",
        items=[
            ("base", "基色", ""),
            ("shadow", "暗色", ""),
            ("light", "高光色", ""),
            ("marks", "纹色", ""),
        ],
    )
    batch: StringProperty(name="清单", subtype="FILE_PATH")
    note: StringProperty(options={"SKIP_SAVE"})
    target: StringProperty(options={"SKIP_SAVE"})


def single(ob, o):
    check(len(ob.material_slots) > 0, "请先建立原材质槽")
    i = ob.active_material_index
    data = ob.material_slots[i].material
    entry = dict(
        样式=o.style,
        基色=hexcode(o.base),
        暗色=hexcode(o.shadow),
        高光色=hexcode(o.light),
        纹色=hexcode(o.marks),
        光泽=o.gloss,
        轮廓=o.rim,
        纹样=o.pattern,
        不透明度=o.alpha,
    )
    if o.style in UV_TYPES:
        uv = ob.data.uv_layers.active
        check(uv, "请选 UV 层")
        entry["UV"] = uv.name
        if o.surface_detail:
            entry["细纹"] = dict(
                浓度=o.detail_weight,
                密度=o.detail_scale,
                扰动=o.detail_warp,
                辉点=o.detail_glow,
                相位=o.detail_phase,
            )
    if o.line and o.style in ("织物", "轻纱", "晶片", "花瓣"):
        entry["纹路"] = dict(
            方向="片轴" if o.style in ("晶片", "花瓣") else o.border,
            结构=o.detail,
            间距mm=o.interval,
            宽度mm=o.reach,
            相位=o.phase,
            强度=o.amount,
        )
    if o.style == "虹膜":
        entry["眼球"] = dict(虹膜半径mm=o.radius)
    return dict(
        材质={o.style: entry},
        指派=[dict(对象=ob.name, 槽=i, 原材质=data.name if data else None, 使用=o.style)],
    )


class Edit(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.paint"
    bl_label = "造型台材质"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("LINE", "量纹路", "测量原图幅与沿线毫米差，不写入副本"),
            ("UV", "读 UV", "测量三角样本。复用格是抽样值"),
            ("PICK", "取色", "从左上起的零基坐标读取已选图像"),
            ("COAT", "应用当前槽", "仅更换物体级覆盖，保留共享网格"),
            ("BATCH", "应用清单", "清单必须明确包含当前物体，配色同时应用和撤回"),
            ("VERIFY", "核对", "检查整套材质、原槽及关联表面"),
            ("BACK", "整批撤回", "只有整套仍与记录一致时撤回"),
        ]
    )

    def execute(self, c):
        try:
            ob = source(c)
            o = c.window_manager.morpheion_agentkit_paint
            o.target = ob.name
            o.note = ""
            if self.action == "LINE":
                from .band_scene import estimate

                s = single(ob, o)["材质"][o.style]
                check("纹路" in s, "请启用弧长纹路")
                _, r = estimate(ob, c.scene.unit_settings.scale_length * 1000.0, s["UV"], s["纹路"]["方向"])
                t = r["量测"]
                lines = [
                    f"{t['方向']} · {t['规则岛']} 岛 · {t['参考线段']} 段",
                    f"原图幅峰差 {t['原图幅']['毫米峰差']:.4f} mm",
                    f"沿线峰差 {t['沿线']['毫米峰差']:.6f} mm",
                    f"略过 {t['略过角数']} 角 · 保留原 UV",
                ]
            elif self.action == "UV":
                layer = ob.data.uv_layers.active
                check(layer, "需要活动 UV 层")
                r = inspect(ob, layer.name, c.scene.unit_settings.scale_length * 1000.0, grid=48)
                coverage = r["图幅抽样"]
                lines = [
                    f"{layer.name} · {r['三角数']} 三角 · {r['岛数']} 岛",
                    f"退化 {r['UV退化数']} · 共边折返 {r['共边折返数']} · 接缝 {r['接缝边数']}",
                ]
                if "轴比" in r:
                    lines += [f"轴比中位 {r['轴比'][1]:.2f} · P95 {r['轴比'][2]:.2f}"]
                if "跳过" in coverage:
                    lines.append(coverage["跳过"])
                else:
                    lines.append(f"抽样复用格 {coverage['复用格数']} / {coverage['命中格数']}")
            elif self.action == "PICK":
                from .swatch_image import read

                check(o.image, "明确指定 PNG 或 JPEG")
                sample = read(
                    bpy.path.abspath(o.image),
                    [dict(名称="取色", 中心px=[o.x, o.y], 半径px=o.size, 分位=o.level)],
                )
                p = sample["色站"]["取色"]
                setattr(o, o.dest, p["线性RGB"])
                lines = [
                    f"{p['色号']} · 实取 {p['实取px']}",
                    f"有效 {p['有效像素']} / {p['圆内像素']} · 标准 sRGB",
                ]
            elif self.action == "BACK":
                r = paint_bind.revoke(c, ob)
                lines = [f"复原 {r['恢复对象数']} 件 · {r['恢复槽数']} 槽"]
            elif self.action == "VERIFY":
                r = paint_bind.verify(c, ob)
                lines = [f"读回一致 · {len(r['对象'])} 件 · {len(r['材质'])} 材质"]
            else:
                if self.action == "BATCH":
                    path = Path(bpy.path.abspath(o.batch))
                    check(
                        o.batch
                        and path.is_file()
                        and not path.is_symlink()
                        and path.suffix.lower() == ".json"
                        and path.stat().st_size <= 16 * 1024**2,
                        "请指定本地材质 JSON 清单",
                    )
                    plan = json.loads(path.read_bytes())
                    check(
                        type(plan) is dict
                        and type(plan.get("指派")) is list
                        and any(type(r) is dict and r.get("对象") == ob.name for r in plan["指派"]),
                        "清单未包含选中物体",
                    )
                else:
                    plan = single(ob, o)
                r = paint_bind.apply(c, plan)
                lines = [
                    f"已配色 {r['对象数']} 件 · {r['槽数']} 槽",
                    f"材质 {r['材质数']} · 节点 {r['节点数']}",
                ]
            o.note = canonical(lines)
            return {"FINISHED"}
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            AttributeError,
            OverflowError,
        ) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_paint"
    bl_label = "材质与取色"
    bl_category = "配色"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        try:
            ob = source(c)
        except ValueError:
            ui.label(text="选择物体模式的网格")
            return
        o = c.window_manager.morpheion_agentkit_paint
        ui.label(text=ob.name)
        ui.operator(Edit.bl_idname, text="检查活动 UV").action = "UV"
        if paint_bind.ATTR in ob:
            row = ui.row(align=True)
            row.operator(Edit.bl_idname, text="核对材质").action = "VERIFY"
            row.operator(Edit.bl_idname, text="整批撤回").action = "BACK"
        else:
            uv = ob.data.uv_layers.active
            ui.label(text=f"槽 {ob.active_material_index} · {uv.name if uv else '无 UV'}")
            ui.prop(o, "style")
            for a, b in (("base", "shadow"), ("light", "marks"), ("gloss", "rim"), ("pattern", "alpha")):
                row = ui.row(align=True)
                row.prop(o, a)
                row.prop(o, b)
            if o.style == "虹膜":
                ui.prop(o, "radius")
            ui.operator(Edit.bl_idname, text="应用当前槽").action = "COAT"
            box = ui.box()
            box.prop(o, "image")
            for a, b in (("x", "y"), ("size", "level")):
                row = box.row(align=True)
                row.prop(o, a)
                row.prop(o, b)
            row = box.row(align=True)
            row.prop(o, "dest", text="")
            row.operator(Edit.bl_idname, text="取色").action = "PICK"
            box = ui.box()
            box.prop(o, "batch")
            box.operator(Edit.bl_idname, text="应用清单").action = "BATCH"
            if o.style in ("织物", "轻纱", "晶片", "花瓣"):
                box = ui.box()
                box.prop(o, "line")
                if o.line:
                    row = box.row(align=True)
                    if o.style in ("织物", "轻纱"):
                        row.prop(o, "border", text="")
                    else:
                        row.label(text="片轴")
                    row.prop(o, "detail", text="")
                    for a, b in (("interval", "reach"), ("phase", "amount")):
                        row = box.row(align=True)
                        row.prop(o, a)
                        row.prop(o, b)
                    box.operator(Edit.bl_idname, text="量纹路").action = "LINE"
            if o.style in UV_TYPES:
                box = ui.box()
                box.prop(o, "surface_detail")
                if o.surface_detail:
                    for a, b in (("detail_weight", "detail_scale"), ("detail_warp", "detail_glow")):
                        row = box.row(align=True)
                        row.prop(o, a)
                        row.prop(o, b)
                    box.prop(o, "detail_phase")
        if o.target == ob.name and o.note:
            box = ui.box()
            for line in json.loads(o.note):
                box.label(text=line)


def register():
    for cls in (Options, Edit, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_paint = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_paint
    for cls in (Panel, Edit, Options):
        bpy.utils.unregister_class(cls)
