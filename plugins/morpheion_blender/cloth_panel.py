# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicitly loaded chart groups. Editing affects just the selected pair."""

from . import json_io as json
from pathlib import Path

import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, StringProperty

from . import cloth_mesh as link
from .cloth import Cloth
from .core import check
from .lock_panel import select
from .routes import canonical


def load(c, spec):
    obj, guide = link.build(c, spec)
    select(c, obj)
    return obj, guide


class File(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_cloth_file"
    bl_label = "裁片配方"
    bl_options = {"UNDO"}
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    action: EnumProperty(
        items=[
            ("ADD", "读入", "新建独立衣件和网格引导"),
            ("SIZE", "按截面放量", "读入一组前后截面，保护固定行并更新位置"),
            ("SAVE", "另存", "把当前引导及参数写入新的 JSON"),
        ]
    )

    def invoke(self, c, event):
        c.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, c):
        try:
            path = Path(bpy.path.abspath(self.filepath))
            check(path.suffix.lower() == ".json" and not path.is_symlink(), "请选择 JSON 文件")
            if self.action in ("ADD", "SIZE"):
                check(path.is_file(), "找不到裁片配方")
                with path.open("rb") as stream:
                    content = stream.read(24 * 1024 * 1024 + 1)
                check(len(content) <= 24 * 1024 * 1024, "配方超过 24 MiB")
                if self.action == "SIZE":
                    report = {}
                    obj = link.edit(c, grade=json.loads(content), log=report)
                    select(c, obj)
                    obj[link.GUIDE].hide_set(True)
                    self.report(
                        {"INFO"}, f"改动 {report['改动点数']} 点，最大放量 {report['最大放量mm']:.4f} mm"
                    )
                else:
                    obj, _ = load(c, json.loads(content))
                    self.report({"INFO"}, "已新建 " + obj.name)
            else:
                spec = link.read(c)
                Cloth(spec)
                text = canonical(spec)
                check(len(text.encode()) <= 24 * 1024 * 1024, "配方超过 24 MiB")
                with path.open("x", encoding="utf8") as out:
                    out.write(text)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Modify(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_cloth"
    bl_label = "裁片编辑"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            ("GUIDE", "编辑引导", "选中线框，Tab 进入编辑模式。请保留点序、固定行和缝边"),
            ("MESH", "回到衣件", "收起引导并选中衣件"),
            ("DRAFT", "建静态副本", "按当前引导新建，不带父级、动画、材质或修改器"),
            ("APPLY", "更新衣件", "应用本次引导、厚度和偏移，保留一次撤回"),
            ("BACK", "撤回一笔", "还原上次应用前的衣件及引导"),
            ("CHECKFACE", "查整面", "测距离下界，顶点合格时继续检查面内"),
            ("MEASURE", "测间隙", "另选一件承载网格，最后选衣件。按外向面法线测当前帧"),
            ("RELAX", "松弛后应用", "无缝单片以原边长修正引导改动，保留固定行，随后请复查间隙"),
            ("FIT", "避让", "将静止内面推到指定间隙，检查外层和面内交叉，保留固定点"),
        ]
    )

    def execute(self, c):
        try:
            obj, guide = link.pair(c)
            action = self.action
            if action == "GUIDE":
                select(c, guide)
            elif action == "DRAFT":
                fresh, control = load(c, link.read(c))
                fresh.matrix_world = control.matrix_world = obj.matrix_world.copy()
            elif action == "CHECKFACE":
                score = link.inspect_shell(c, obj[link.MARGIN])
                self.report(
                    {"INFO"} if score["通过"] else {"WARNING"},
                    f"{score['结论']}，绝对间距下界 {score['绝对间距下界mm']:.4f} mm，采样最小有向距 {score['采样最小有向距mm']:.4f} mm，定位面 {score['定位面']}",
                )
            elif action == "MEASURE":
                result = link.measure(c)
                self.report(
                    {"INFO"},
                    f"最小有向距 {result['最小有向距mm']:.4f} mm  ·  负向 {result['负向点数']} 点  ·  相交候选 {result['相交候选对']} 对",
                )
            else:
                if action in ("APPLY", "BACK", "FIT", "RELAX"):
                    obj = link.edit(c, undo=action == "BACK", fit=action == "FIT", relax=action == "RELAX")
                if action != "FIT":
                    select(c, obj)
                guide.hide_set(True)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Refit(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_cloth_refit"
    bl_label = "整面避让"
    bl_options = {"REGISTER", "UNDO"}
    radius: FloatProperty(name="扩散半径 mm", min=0.01, max=20000.0, default=42.0)
    budget: FloatProperty(name="限移 mm", min=0.0, max=500.0, default=16.0)
    rounds: IntProperty(name="迭代上限", min=0, max=100, default=20)
    levels: IntProperty(name="细分级数", min=0, max=9, default=6)

    def invoke(self, c, event):
        return c.window_manager.invoke_props_dialog(self, width=320)

    def execute(self, c):
        try:
            report = {}
            obj = link.edit(
                c,
                whole=dict(radius=self.radius, budget=self.budget, rounds=self.rounds, levels=self.levels),
                log=report,
            )
            self.report(
                {"INFO"},
                f"实网间距下界 {report['实网']['绝对间距下界mm']:.4f} mm，移动 {report['改动点数']} 点",
            )
            obj[link.GUIDE].hide_set(True)
            c.view_layer.objects.active = obj
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_cloth"
    bl_label = "裁片与贴体"
    bl_category = "裁片"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        row = ui.row(align=True)
        row.operator(File.bl_idname, text="读入", icon="IMPORT").action = "ADD"
        try:
            obj, guide = link.pair(c)
        except (KeyError, AttributeError, ValueError, TypeError):
            ui.label(text="物体模式选衣件或引导")
            return
        row.operator(File.bl_idname, text="另存", icon="EXPORT").action = "SAVE"

        def button(row, action):
            row.operator(
                Modify.bl_idname,
                text={
                    "GUIDE": "编辑引导",
                    "MESH": "回到衣件",
                    "APPLY": "更新衣件",
                    "BACK": "撤回一笔",
                    "DRAFT": "建静态副本",
                    "MEASURE": "测间隙",
                    "CHECKFACE": "查整面",
                    "FIT": "避让",
                    "RELAX": "松弛后应用",
                }[action],
            ).action = action

        row = ui.row(align=True)
        button(row, "GUIDE")
        button(row, "MESH")
        button(ui, "DRAFT")
        locked = any(
            o.parent or o.modifiers or o.data.shape_keys or o.data.users != 1 for o in (obj, guide)
        )
        if locked:
            ui.label(text="绑定或共享件可另建静态副本")
        else:
            for key in (link.THICK, link.OFFSET):
                if key in obj:
                    ui.prop(obj, '["' + key + '"]', text=key)
            row = ui.row(align=True)
            button(row, "APPLY")
            col = row.column(align=True)
            col.enabled = link.BACK in obj
            button(col, "BACK")
        ui.separator()
        ui.label(text="先选承载网格，末选衣件")
        if not locked and link.MARGIN in obj:
            ui.prop(obj, '["' + link.MARGIN + '"]', text=link.MARGIN)
        row = ui.row(align=True)
        button(row, "MEASURE")
        if not locked:
            button(row, "FIT")
            button(ui, "RELAX")
            ui.operator(File.bl_idname, text="按截面放量", icon="IMPORT").action = "SIZE"
        elif link.MARGIN in obj:
            ui.prop(obj, '["' + link.MARGIN + '"]', text=link.MARGIN)
        row = ui.row(align=True)
        button(row, "CHECKFACE")
        if not locked:
            row.operator(Refit.bl_idname)


def register():
    for cls in (File, Modify, Refit, Panel):
        bpy.utils.register_class(cls)


def unregister():
    for cls in (Panel, Refit, Modify, File):
        bpy.utils.unregister_class(cls)
