# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Prepare a passive shot list in the current studio, optionally from the front triangle."""

from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty

from . import burst, burst_scene, photo_scene, pick_panel
from .core import check
from .pose import stamp
from .routes import canonical


def reset(o, c):
    o.checked = ""
    o.message = ""


class Options(bpy.types.PropertyGroup):
    factor: EnumProperty(
        name="每帧等分",
        items=[(str(k), str(k), "按工程时间取样") for k in (1, 2, 4, 8)],
        default="1",
        update=reset,
    )
    track: BoolProperty(name="跟踪摄影像素的前排三点", default=False, update=reset)
    path: StringProperty(name="连拍表", subtype="FILE_PATH")
    checked: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})


def plan(c, o):
    st = c.scene
    stage = photo_scene.verify(c)
    a, b = stage["当前"]
    spec = stage["配方"]
    camera = spec["机位"][a]["名称"]
    light = spec["灯组"][b]["名称"]
    first, last = (
        (st.frame_preview_start, st.frame_preview_end)
        if st.use_preview_range
        else (st.frame_start, st.frame_end)
    )
    names = sorted(x.name for x in c.selected_objects)
    check(names and all(x.type == "MESH" for x in c.selected_objects), "只选择需要复测的网格")
    probes = []
    live = None
    if o.track:
        live = pick_panel.measure(c, c.window_manager.morpheion_agentkit_photo)
        row = live["逐点"][0]
        check(row["结果"] == "独占", "摄影像素未命中或有共深面")
        hit = row["逐层"][0]
        probes = [["前排点 " + str(j + 1), hit["对象"], k] for j, k in enumerate(hit["点号"])]
    doc = burst.recipe(
        dict(
            名称=st.name,
            时段=[first, last, int(o.factor)],
            对象=names,
            机灯=[[first, camera, light]],
            观察点=probes,
        )
    )
    rr = st.render
    check(rr.frame_map_old == rr.frame_map_new and not rr.use_motion_blur, "请关闭时间重映射与运动模糊")
    info = burst.parameters(doc, spec, [st.frame_start, st.frame_end], rr.fps, rr.fps_base)
    status = stamp(
        [doc, info, stage["校验"], live, st.frame_current, st.frame_subframe, burst_scene.snapshot(c, doc)]
    )
    return doc, status, info["取景数"]


def export(c, o):
    doc, status, n = plan(c, o)
    check(status == o.checked, "取景、选择、时刻或网格变化，请重新核对")
    dst = Path(bpy.path.abspath(o.path)).absolute()
    check(
        o.path
        and dst.suffix.lower() == ".json"
        and dst.parent.is_dir()
        and not any(p.is_symlink() for p in (dst, *dst.parents))
        and not dst.exists(),
        "请给出新的本地 JSON 文件",
    )
    with dst.open("x", encoding="utf8") as f:
        f.write(canonical(doc) + "\n")
    return n


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.burst"
    bl_label = "连拍表"
    save: BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_burst
        try:
            if self.save:
                n = export(c, o)
                o.message = f"已另写表 · {n} 张 · 用座舱连拍"
            else:
                doc, key, n = plan(c, o)
                o.checked = key
                o.message = f"{len(doc['对象'])} 件 · {n} 张 · {len(doc['观察点'])} 个点"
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
            reset(o, c)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_burst"
    bl_label = "连拍表"
    bl_category = "摄影"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, c):
        return c.scene is not None and photo_scene.ATTR in c.scene

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_burst
        s = c.scene
        box = self.layout
        if s.use_preview_range:
            box.label(text=f"预览段 {s.frame_preview_start} – {s.frame_preview_end}")
        else:
            box.label(text=f"全段 {s.frame_start} – {s.frame_end}")
        box.prop(o, "factor", expand=True)
        box.prop(o, "track")
        box.prop(o, "path")
        row = box.row(align=True)
        row.operator(Action.bl_idname, text="核对所选")
        next = row.row(align=True)
        next.enabled = bool(o.checked)
        next.operator(Action.bl_idname, text="另写连拍表").save = True
        if o.message:
            box.label(text=o.message)
        box.label(text="当前机灯 · 拍摄用已存工程")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_burst = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_burst
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
