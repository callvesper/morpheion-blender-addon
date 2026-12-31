# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Optional user-facing controls for exported skin verification poses."""

import bpy
from bpy.props import IntProperty

from .rig_presets import ATTR, data, switch


class Recall(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_rig_pose"
    bl_label = "复现骨架姿势"
    bl_options = {"UNDO"}
    index: IntProperty(min=0, max=48)

    def execute(self, c):
        try:
            title = switch(c, self.index)
            self.report({"INFO"}, "已复现 " + title)
            return {"FINISHED"}
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_rig"
    bl_label = "已验骨架姿势"
    bl_category = "骨架复查"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, c):
        return c.mode == "OBJECT" and c.active_object is not None and ATTR in c.active_object

    def draw(self, c):
        ui = self.layout
        try:
            frames = data(c.active_object)["分档"]
            from . import rig_clock

            clock = rig_clock.data(c.active_object) if rig_clock.ATTR in c.active_object else None
            if clock:
                ui.label(text=f"共 {len(clock['状态'])} 帧 · 原生时间轴")
            for i, frame in enumerate(frames):
                title = f"{1 + i * clock['帧距']:03d}  " + frame["名称"] if clock else frame["名称"]
                ui.operator(
                    Recall.bl_idname, text=title, icon="LOOP_BACK" if not i else "POSE_HLT"
                ).index = i
        except (ValueError, KeyError, TypeError):
            ui.label(text="姿势记录异常，保留原件", icon="ERROR")


def register():
    bpy.utils.register_class(Recall)
    bpy.utils.register_class(Panel)


def unregister():
    bpy.utils.unregister_class(Panel)
    bpy.utils.unregister_class(Recall)
