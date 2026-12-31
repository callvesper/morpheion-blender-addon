# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Operate on explicit selected geometry or on a supplied camera and lighting document."""

from . import json_io as json
from pathlib import Path

import bpy
import numpy as np
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import photo_cover, photo_profile, photo_scene, pick_panel
from .core import check
from .photo_frame import shoot
from .photo_recipe import example


class Options(bpy.types.PropertyGroup):
    px: IntProperty(name="列 px", min=0, max=8191, default=0, update=pick_panel.reset)
    py: IntProperty(name="行 px", min=0, max=8191, default=0, update=pick_panel.reset)
    input: StringProperty(name="摄影表", subtype="FILE_PATH")
    still: StringProperty(name="写入图", subtype="FILE_PATH")
    message: StringProperty(options={"SKIP_SAVE"})
    report: StringProperty(options={"SKIP_SAVE"})
    path: StringProperty(
        name="折线 px", description="按行排列的 [列,行] 数组，可用下方取点坐标加点", options={"SKIP_SAVE"}
    )
    radius: FloatProperty(name="半宽 px", default=8, min=0.01, max=8192)
    side: EnumProperty(items=[(k, k, "折线带内的原边") for k in ("唯一", "左", "右")], name="选边")
    row: FloatProperty(name="测行 %", default=50, min=0, max=99.999, precision=2)
    center: FloatProperty(name="中线 %", default=50, min=0, max=100, precision=2)


def framing(c):
    meshes = [
        o for o in c.selected_objects if o.type in ("MESH", "CURVE", "SURFACE", "FONT") and not o.hide_render
    ]
    check(meshes, "请选择可见的模型物体")
    dg = c.evaluated_depsgraph_get()
    boxes = []
    unit = c.scene.unit_settings.scale_length * 1000.0
    for source in meshes:
        obj = source.evaluated_get(dg)
        m = np.asarray(obj.matrix_world)
        boxes.append(np.asarray(obj.bound_box) @ m[:3, :3].T + m[:3, 3])
    p = np.concatenate(boxes) * unit
    span = float(np.max(np.ptp(p, axis=0))) * 1.43
    check(span > 0.1, "选择范围过小")
    doc = example(((p.min(0) + p.max(0)) / 2).tolist(), span)
    for row in doc["机位"]:
        row["尺寸"] = [1080, 1080]
    return doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.photo"
    bl_label = "摄影分场"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("MAKE", "所选取景", "按当前所选物件包围框创建摄影场景，保留原场景"),
            ("LOAD", "按表建景", "从明确给出的本地 JSON 文件创建摄影场景"),
            ("VIEW", "下一机位", "循环切换下一机位"),
            ("LIGHT", "下一灯组", "在当前机位循环切换受光"),
            ("READ", "检查设备", "检查画幅、设备改动和投影几何"),
            ("SIGHT", "测所选遮挡", "只测所选网格。画内格心，按不透明几何处理，读数以活动物体为主"),
            ("EDGE", "测轮廓边", "检查活动网格投影的转向边和开边，再用所有所选网格检查遮挡"),
            ("ADD_POINT", "记点", "把当前取面列、行加入屏幕折线"),
            ("CLEAR_PATH", "清空", "清除屏幕折线"),
            ("TRACE", "测局部轮廓", "沿折线逐行检查实际边和遮挡，间隔 3 至 256 行"),
            ("BACK", "撤摄影", "保留源场景，移除本次摄影分场"),
            ("STILL", "拍摄当前帧", "用 EEVEE 拍摄并保留同名 JSON，已有图像不覆盖"),
        ]
    )

    def execute(self, c):
        opt = c.window_manager.morpheion_agentkit_photo
        opt.message = ""
        opt.report = ""
        try:
            if self.action in ("MAKE", "LOAD"):
                if self.action == "MAKE":
                    spec = framing(c)
                else:
                    path = Path(bpy.path.abspath(opt.input))
                    check(
                        opt.input
                        and path.is_file()
                        and not path.is_symlink()
                        and path.suffix.lower() == ".json"
                        and path.stat().st_size <= 4 * 1024**2,
                        "请给出摄影 JSON 文件",
                    )
                    spec = json.loads(path.read_bytes())
                result = photo_scene.create(c, spec)
                opt.message = f"已单独取景 · 原场景保留 {result['原灯数']} 灯"
            elif self.action == "BACK":
                r = photo_scene.revoke(c)
                opt.message = "已回到 " + r["原场景"]
            elif self.action in {"ADD_POINT", "CLEAR_PATH"}:
                if self.action == "ADD_POINT":
                    pts = json.loads(opt.path or "[]")
                    check(type(pts) is list and len(pts) < 256, "折线请给最多 256 个点")
                    opt.path = json.dumps(pts + [[opt.px, opt.py]])
                else:
                    opt.path = ""
            elif self.action == "TRACE":
                pts = json.loads(opt.path or "[]")
                check(type(pts) is list and len(pts) >= 2, "请按行记下至少两点")
                a, b = sorted((pts[0][1], pts[-1][1]))
                check(
                    type(a) is int and type(b) is int and 2 <= b - a <= 255, "首末测行之间应包含 3 至 256 行"
                )
                active = c.active_object
                check(active and active in c.selected_objects, "最后选中需要测量的网格")
                data = photo_profile.stage(
                    c,
                    {o.name: [o] for o in c.selected_objects},
                    active.name,
                    list(range(a, b + 1)),
                    guide=dict(折线px=pts, 半宽px=opt.radius, 侧=opt.side),
                    read_turns=True,
                    strides=[6] if b - a >= 17 else None,
                )
                opt.report = json.dumps(data, ensure_ascii=False, allow_nan=False)
                opt.message = f"F{c.scene.frame_current} · 局部轮廓 {a}–{b} px"
            elif self.action == "EDGE":
                selection = list(c.selected_objects)
                active = c.active_object
                check(active and active in selection, "最后选中需要测量的网格")
                w, h = c.scene.render.resolution_x, c.scene.render.resolution_y
                data = photo_profile.stage(
                    c,
                    {o.name: [o] for o in selection},
                    active.name,
                    [h * opt.row * 0.01],
                    middle=w * opt.center * 0.01,
                )
                opt.report = json.dumps(data, ensure_ascii=False, allow_nan=False)
                opt.message = f"F{c.scene.frame_current} · 上次测行 {h * opt.row * 0.01:.2f} px"
            elif self.action == "SIGHT":
                selection = list(c.selected_objects)
                active = c.active_object
                check(
                    active and active in selection and 2 <= len(selection) <= 64,
                    "请选两个或以上的网格，最后选择测量对象",
                )
                data = photo_cover.stage(c, {o.name: [o] for o in selection}, long_side=640)
                line = data["分组"][active.name]
                data["活动物体"] = active.name
                opt.report = json.dumps(data, ensure_ascii=False, allow_nan=False)
                seen = line["独占前景率"]
                opt.message = f"F{c.scene.frame_current} · " + (
                    f"独占前景 {seen:.1%}" if seen is not None else "画内无样本"
                )
            elif self.action == "STILL":
                check(opt.still, "请先给出新的 PNG 路径")
                output = shoot(
                    c,
                    bpy.path.abspath(opt.still),
                    source=dict(工程=Path(bpy.data.filepath).name, 依据="当前内存中的摄影场景"),
                )
                opt.message = f"画面已核对 · {output['出图秒']:.2f} 秒"
            else:
                result = photo_scene.verify(c)
                a, b = result["当前"]
                plans = result["配方"]
                if self.action == "READ":
                    error = photo_scene._project(c.scene, plans["机位"][a])
                    opt.message = f"设备一致 · 投影差 {error:.5f} px"
                else:
                    r = photo_scene.switch(
                        c,
                        (a + (self.action == "VIEW")) % len(plans["机位"]),
                        (b + (self.action == "LIGHT")) % len(plans["灯组"]),
                    )
                    opt.message = r["机位"] + " · " + r["灯组"]
            return {"FINISHED"}
        except (
            KeyError,
            RuntimeError,
            OSError,
            ValueError,
            AttributeError,
            TypeError,
            IndexError,
            OverflowError,
        ) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_photo"
    bl_label = "机位与灯光"
    bl_category = "摄影"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_photo
        ui = self.layout
        ui.label(text=c.scene.name)

        def button(box, action, label):
            box.operator(Action.bl_idname, text=label).action = action

        if photo_scene.ATTR not in c.scene:
            button(ui, "MAKE", "按所选物体取景")
            ui.prop(o, "input")
            button(ui, "LOAD", "按表建摄影场景")
            ui.label(text="保留原场景 · 几何与动作共享")
        else:
            try:
                record = json.loads(c.scene[photo_scene.ATTR])["记录"]
                i, j = record["当前"]
                spec = record["配方"]
                ui.label(text=f"{i + 1} · {spec['机位'][i]['名称']}     {j + 1} · {spec['灯组'][j]['名称']}")
            except (TypeError, IndexError, KeyError, ValueError):
                ui.label(text="请保留已修改的摄影记录")
                return
            row = ui.row(align=True)
            button(row, "VIEW", "下一机位")
            button(row, "LIGHT", "下一灯组")
            row = ui.row(align=True)
            button(row, "READ", "检查设备")
            button(row, "BACK", "撤摄影")
            button(ui, "SIGHT", "测所选遮挡")
            button(ui, "EDGE", "测轮廓边")
            row = ui.row(align=True)
            row.prop(o, "row")
            row.prop(o, "center")
            box = ui.box()
            box.prop(o, "path")
            row = box.row(align=True)
            button(row, "ADD_POINT", "加入取面点")
            button(row, "CLEAR_PATH", "清空")
            row = box.row(align=True)
            row.prop(o, "side")
            row.prop(o, "radius")
            button(box, "TRACE", "测局部轮廓")
            pick_panel.controls(ui, o)
            ui.prop(o, "still")
            button(ui, "STILL", "拍摄当前帧")
            ui.label(text="数字键盘 0 查看相机取景")
        if o.message:
            info = ui.box()
            info.label(text=o.message)
            if o.report:
                data = json.loads(o.report)
                if "逐点" in data:
                    pick_panel.display(info, data)
                    return
                if "逐行" in data:
                    info.label(text=data["机位"] + " · " + data["主体"])
                    if "选边" in data:
                        info.label(text=" · ".join(f"{k} {n}" for k, n in data["状态计数"].items()))
                        metrics = data["转角"]["指定"]
                        peak = metrics["转角绝对峰值度"]
                        if peak is not None:
                            info.label(text=f"可见段逐行转角峰值 {peak:.2f}°")
                        if "错行复测" in metrics:
                            median = metrics["错行复测"][0]["中位数度"]
                            info.label(
                                text="错行复测缺测"
                                if median is None
                                else f"步距 6 px · 峰值中位数 {median:.2f}°"
                            )
                        return
                    for side in ("左", "右"):
                        part = data["逐行"][0][side]
                        x = part.get("横坐标px")
                        info.label(text=side + " · " + part["状态"] + ("" if x is None else f" {x:.2f} px"))
                    info.label(text="按不透明件测 · 限所选")
                    return
                subject = data["活动物体"]
                value = data["分组"][subject]
                info.label(text="上次测量 · " + data["机位"])
                info.label(text=subject)
                info.label(text=f"独占 {value['独占前景格']} / {value['投影格']} 格")
                info.label(text=f"并列 {value['前排并列格']} · 被挡 {value['被挡格']}")
                if value["出框顶点"]:
                    info.label(text="检测到画外顶点", icon="INFO")
                for name, area in sorted(value["首遮者"].items(), key=lambda x: -x[1])[:3]:
                    info.label(text=f"{area} 格 · {name}")
                info.label(text="按不透明件测 · 限所选")


def register():
    for cls in (Options, Action, pick_panel.Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_photo = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_photo
    for cls in (Panel, pick_panel.Action, Action, Options):
        bpy.utils.unregister_class(cls)
