# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Hair authoring for one explicitly chosen guide layer. Import only inert JSON."""

from . import json_io as json
from pathlib import Path

import bpy
from bpy.props import EnumProperty, StringProperty

from . import lock_mesh as link
from .core import check
from .locks import describe
from .routes import canonical


def select(c, obj):
    for item in c.selected_objects:
        item.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    c.view_layer.objects.active = obj


def import_data(c, spec):
    pairs = link.build(c, describe(spec))
    select(c, next(iter(pairs.values()))[0])
    return pairs


class File(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_locks_file"
    bl_label = "发束配方"
    bl_options = {"UNDO"}
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    action: EnumProperty(
        items=[("ADD", "读入", "新建独立发层和折线引导"), ("SAVE", "导出该层", "只写入新 JSON，保留原件")]
    )

    def invoke(self, c, event):
        c.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, c):
        try:
            path = Path(bpy.path.abspath(self.filepath))
            check(path.suffix.lower() == ".json" and not path.is_symlink(), "请选择 JSON 文件")
            if self.action == "ADD":
                check(path.is_file(), "找不到发束配方")
                size = 24 * 1024 * 1024
                with path.open("rb") as stream:
                    buf = stream.read(size + 1)
                    check(len(buf) <= size, "发束配方不能超过 24 MiB")
                pairs = import_data(c, json.loads(buf))
                self.report({"INFO"}, f"已新建 {len(pairs)} 个发层")
            else:
                ob, guide = link.pair(c)
                spec = link.read(ob, guide, c.scene.unit_settings.scale_length * 1000.0)
                describe(spec)
                with path.open("x", encoding="utf-8") as f:
                    f.write(canonical(spec))
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class Modify(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_locks"
    bl_label = "发束编辑"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            ("GUIDE", "显示引导", "选中三维折线，进入编辑模式后可移动、调半径、倾斜"),
            ("MESH", "回到发层", "隐藏引导，选中生成的网格"),
            ("APPLY", "更新发层", "应用引导变化，保留一次撤回"),
            ("BACK", "撤回一笔", "复原上一次更新前的网格和引导"),
            ("DRAFT", "静态副本", "按当前引导新建独立静态发层，不改原层"),
        ]
    )

    def execute(self, c):
        try:
            obj, guide = link.pair(c)
            if self.action == "GUIDE":
                select(c, guide)
            elif self.action == "DRAFT":
                spec = link.read(obj, guide, c.scene.unit_settings.scale_length * 1000.0)
                draft, control = next(iter(import_data(c, spec).values()))
                draft.matrix_world = control.matrix_world = obj.matrix_world.copy()
            else:
                if self.action in ("APPLY", "BACK"):
                    obj = link.edit(c, self.action == "BACK")
                select(c, obj)
                guide.hide_set(True)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class Support(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_locks_roots"
    bl_label = "检查发根"
    bl_description = "多选发层网格，末选承载网格。按当前帧接触实测，不更改模型"

    def execute(self, c):
        from .lock_guard import selected

        try:
            result = selected(c)
            bad = result["未接入"]
            self.report(
                {"WARNING"} if bad else {"INFO"},
                f"直接 {result['直接']}，经相邻束 {result['间接']}，未接入 {len(bad)} " + " ".join(bad[:4]),
            )
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_locks"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = "发束与发片"
    bl_category = "发束"

    def draw(self, c):
        ui = self.layout
        row = ui.row(align=True)
        row.operator(File.bl_idname, text="读入", icon="IMPORT").action = "ADD"
        row.operator(File.bl_idname, text="导出该层", icon="EXPORT").action = "SAVE"
        ob = c.active_object
        ok = ob is not None and ob.get("生成器") == link.OWNER
        ui.label(text=ob.get("层", "") if ok else "选择发层或引导", icon="CURVE_DATA")
        block = ui.column()
        block.enabled = ok and c.mode == "OBJECT"
        row = block.row(align=True)
        row.operator(Modify.bl_idname, text="显示引导").action = "GUIDE"
        row.operator(Modify.bl_idname, text="回到发层").action = "MESH"
        row = block.row(align=True)
        row.operator(Modify.bl_idname, text="更新发层", icon="FILE_REFRESH").action = "APPLY"
        row.operator(Modify.bl_idname, text="撤回一笔", icon="LOOP_BACK").action = "BACK"
        block.operator(Modify.bl_idname, text="由引导建静态副本", icon="DUPLICATE").action = "DRAFT"
        ui.label(text="Tab 编辑 · G 移动 · Alt S 宽厚")
        ui.label(text="Ctrl T 倾斜 · Tab 后更新")
        ui.label(text="发根受保护 · 动态层请用副本")
        ui.separator()
        ui.operator(Support.bl_idname)
        ui.label(text="多选发层，末选承载网格")


CLASSES = (File, Modify, Support, Panel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
