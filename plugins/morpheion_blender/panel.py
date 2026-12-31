# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Independent workbench import, UV editing and rollback."""

from pathlib import Path
from . import json_io as json
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from .core import check
from .routes import canonical


def install_loft(c, raw, replace, report):
    from .workbench import create, update

    if replace:
        ob = c.active_object
        update(c, ob, raw)
        report({"INFO"}, f"{ob.name} 已原位更新")
    else:
        group = create(c, raw)
        body = next(iter(group.parts.values()))
        # The view layer may still expose the old active object immediately after linking.
        c.view_layer.update()
        if body.name in c.view_layer.objects:
            for selected in c.selected_objects:
                selected.select_set(False)
            body.select_set(True)
            c.view_layer.objects.active = body
        report({"INFO"}, f"独立放样 {len(group.parts)} 件。选中主体可复制配方")


class Loft(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_loft"
    bl_label = "粘贴放样配方"
    bl_options = {"REGISTER", "UNDO"}
    recipe: StringProperty(name="截面配方")

    @classmethod
    def poll(cls, c):
        return c.mode == "OBJECT"

    action: EnumProperty(
        items=[("NEW", "新建", ""), ("UPDATE", "更新", ""), ("REVERT", "上次", ""), ("COPY", "复制", "")],
        default="NEW",
    )

    def execute(self, c):
        from .workbench import OWNER

        try:
            ob = c.active_object
            if self.action != "NEW":
                check(ob and ob.get("生成器") == OWNER and ob.get("放样配方"), "请选中放样主体")
            if self.action == "COPY":
                c.window_manager.clipboard = ob["放样配方"]
                return {"FINISHED"}
            if self.action == "REVERT":
                check(ob.get("上次放样配方"), "没有上一份放样配方")
                self.recipe = ob["上次放样配方"]
            if not self.recipe:
                self.recipe = c.window_manager.clipboard
            raw = json.loads(self.recipe)
            install_loft(c, raw, self.action != "NEW", self.report)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class FunctionImport(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_function_import"
    bl_label = "导入函数配方"
    bl_description = "从座舱生成的 JSON 读取独立试样。不会读取或执行 C++"
    bl_options = {"UNDO"}
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    replace: BoolProperty(name="原位更新单件", default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, c):
        return Loft.poll(c)

    def invoke(self, c, event):
        c.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, c):
        from .atelier import components

        try:
            path = Path(bpy.path.abspath(self.filepath))
            check(
                path.suffix.lower() == ".json" and path.is_file() and not path.is_symlink(),
                "请选座舱导出的 JSON 函数配方",
            )
            size = 24 * 1024 * 1024
            with path.open("rb") as f:
                data = f.read(size + 1)
            check(len(data) <= size, "配方超过 24 MiB，请拆件")
            raw = json.loads(data)
            check(any("函数面" in x["形体"] for x in components(raw)), "配方未包含函数件")
            install_loft(c, raw, self.replace, self.report)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class LocateLoft(bpy.types.Operator):
    bl_idname = "mesh.morpheion_agentkit_loft_locate"
    bl_label = "粘贴报告选点"
    bl_description = "读取座舱取点或图点结果，在同配方试样上选择对应顶点"
    bl_options = {"UNDO"}
    report_text: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, c):
        return (
            c.mode == "EDIT_MESH" and c.active_object is not None and bool(c.active_object.get("放样配方"))
        )

    def execute(self, c):
        from .workbench import select_report

        try:
            n = select_report(c, json.loads(self.report_text or c.window_manager.clipboard))
            self.report({"INFO"}, f"已选中 {n} 个材料点")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class LoftPick(bpy.types.Operator):
    bl_idname = "mesh.morpheion_agentkit_loft_pick"
    bl_label = "复制选点配方"
    bl_description = "给独立试样追加一笔，复制完整配方。回收手调只取选点目标，过渡由半径重新铺开"
    capture: BoolProperty(name="回收手调")

    @classmethod
    def poll(cls, c):
        return c.mode == "EDIT_MESH" and c.active_object and c.active_object.get("放样配方") is not None

    def execute(self, c):
        from .workbench import picked_recipe

        try:
            p = c.window_manager.morpheion_agentkit_station
            raw, info = picked_recipe(c, p.offset, p.reach, self.capture)
            c.window_manager.clipboard = canonical(raw)
            message = f"已复制 {len(info['控点'])} 个选点的新配方"
            if info.get("提示"):
                self.report({"WARNING"}, message + "，" + "、".join(info["提示"]))
            else:
                self.report({"INFO"}, message)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


def stages(name):
    from .workflow import GROUPS, STAGES
    labels = [row for _, batch in GROUPS[name] for row in batch]
    items = [(key, f"{i+1}  {step}", review) for i, (key, (step, _, review))
             in enumerate(zip(STAGES[name], labels, strict=True))]
    return EnumProperty(name="阶段", items=items, options={"SKIP_SAVE"})


class Settings(bpy.types.PropertyGroup):
    general: stages("general")
    character: stages("character")
    workflow: EnumProperty(
        name="建模流程",
        items=[("general", "通用", "按尺寸、形体和交付要求起稿"), ("character", "角色", "先做完整素体")],
        default="general",
        options={"SKIP_SAVE"},
    )
    offset: FloatProperty(name="法向 mm", default=0.1, min=-3, max=3, precision=4)
    reach: FloatProperty(name="半径 mm", default=5, min=0.05, max=80)


class StartGuide(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_start"
    bl_label = "从头起稿"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, c):
        from .workflow import GROUPS

        ui = self.layout
        settings = c.window_manager.morpheion_agentkit_station
        ui.prop(settings, "workflow", expand=True)
        from .workflow import STAGES
        key = settings.workflow
        rows = [(title, work, review) for title, group in GROUPS[key] for _, work, review in group]
        title, work, review = rows[STAGES[key].index(getattr(settings, key))]
        ui.prop(settings, key, text=title)
        width = max(9, int((c.region.width - 63) / (12.5 * c.preferences.system.ui_scale)))
        for heading, icon, text in (("工作", "EDITMODE_HLT", work), ("复查", "VIEWZOOM", review)):
            box = ui.box().column(align=True)
            box.label(text=heading, icon=icon)
            while text:
                cut = min(width, len(text))
                if len(text) - cut in (1, 2):
                    cut -= 3
                if text[cut:cut+1] in ("，", "。", "、"):
                    cut -= 1
                box.label(text=text[:cut])
                text = text[cut:]
        if key == "character":
            ui.label(text="素体复查后再做细节", icon="INFO")


def control_keys(ob):
    from .actuator import PREFIX

    if not (ob and ob.type == "MESH" and ob.get("控制样件")):
        return []
    return sorted(
        k
        for k in ob.keys()
        if k.startswith(PREFIX) and k[len(PREFIX) :].isidentifier() and type(ob[k]) is float
    )


class ResetControls(bpy.types.Operator):
    bl_idname = "object.morpheion_agentkit_reset_controls"
    bl_label = "复位选中件的形态"
    bl_description = "仅将当前主件的数字控制归零，保留转轴和动画数据"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, c):
        ob = c.active_object
        return c.mode == "OBJECT" and bool(control_keys(ob)) and not ob.library

    def execute(self, c):
        ob = c.active_object
        for key in control_keys(ob):
            ob[key] = 0.0
        ob.update_tag(refresh={"OBJECT"})
        c.view_layer.update()
        return {"FINISHED"}


class Controls(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_controls"
    bl_label = "动作 · 选中样件"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"

    @classmethod
    def poll(cls, c):
        ob = c.active_object
        return c.mode == "OBJECT" and bool(ob and ob.type == "MESH" and ob.get("控制样件"))

    def draw(self, c):
        from .actuator import PREFIX

        ob = c.active_object
        ui = self.layout
        keys = control_keys(ob)
        ui.label(text=ob.name)
        if keys:
            for key in keys:
                ui.prop(ob, '["' + key + '"]', text=key[len(PREFIX) :], slider=True)
            ui.operator(ResetControls.bl_idname)
        elif ob.data.shape_keys:
            ui.label(text="形态由主件联动")
        else:
            ui.prop(ob, "rotation_euler", text="局部转角")
        ui.label(text="组合姿势需单独检查穿插")


class Workbench(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_loft"
    bl_label = "独立试样"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"

    def draw(self, c):
        ui = self.layout
        if c.mode == "OBJECT":
            ui.operator(FunctionImport.bl_idname, text="导入函数配方")
            ui.operator(Loft.bl_idname, text="粘贴配方新建").action = "NEW"
            if c.active_object and c.active_object.get("放样配方") and not c.active_object.get("控制样件"):
                for key, label in (
                    ("UPDATE", "粘贴并更新"),
                    ("COPY", "复制当前配方"),
                    ("REVERT", "撤回上一次"),
                ):
                    ui.operator(Loft.bl_idname, text=label).action = key
                ui.operator(FunctionImport.bl_idname, text="从文件更新").replace = True
        elif c.mode == "EDIT_MESH":
            settings = c.window_manager.morpheion_agentkit_station
            ui.operator(LocateLoft.bl_idname)
            ui.prop(settings, "offset")
            ui.prop(settings, "reach")
            ui.operator(LoftPick.bl_idname, text="复制选点笔").capture = False
            ui.operator(LoftPick.bl_idname, text="回收手调").capture = True


classes = (
    StartGuide,
    Controls,
    ResetControls,
    Settings,
    Loft,
    FunctionImport,
    LocateLoft,
    LoftPick,
    Workbench,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_station = PointerProperty(type=Settings)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_station
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
