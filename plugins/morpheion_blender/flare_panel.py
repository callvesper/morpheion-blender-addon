# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Trial, inspect and roll back one dynamic garment flare in the current scene."""

from . import json_io as json

import bpy
import numpy as np
from bpy.props import (
    EnumProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)

from . import cloth_mesh
from . import flare_scene as scene
from .contact_panel import read
from .garment_actions import execute, reset, buttons, inputs as inputs
from .core import check
from .interpose_motion import seek


class Options(bpy.types.PropertyGroup):
    path: StringProperty(name="扩口表", subtype="FILE_PATH", update=reset)
    amount: FloatProperty(name="扩径倍数", default=1.0, min=0.1, max=3.0, update=reset)
    radius: FloatProperty(name="扩径 mm", min=0.01, max=1.0e4, default=21.0, update=reset)
    length: FloatProperty(name="扩长 mm", min=0, max=1.0e4, default=19.0, update=reset)
    keep: FloatProperty(name="保留轴长比例", min=0.01, max=0.95, default=0.21, update=reset)
    limit: FloatProperty(name="限移 mm", min=0.01, max=2.0e4, default=55.0, update=reset)
    token: StringProperty(options={"SKIP_SAVE"})
    stats: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})


def auto(c, o, target):
    from .cloth import Cloth
    from .flare import direction
    from .lock_guard import evaluated

    check(target and target.type == "MESH" and cloth_mesh.SOURCE in target, "请选择一张管状裁片")
    cloth = Cloth(json.loads(target[cloth_mesh.SOURCE]))
    grid = next(iter(cloth.idx.values()))
    check(
        len(cloth.idx) == 1 and np.array_equal(grid[:, 0], grid[:, -1]),
        "自动定轴需要两侧已缝合的单管。开片请给扩口表",
    )
    sc = c.scene
    clock = sc.frame_current, sc.frame_subframe
    try:
        p, _ = evaluated(target, seek(c, float(sc.frame_start)), sc.unit_settings.scale_length * 1000.0)
        root = p[grid[0, :-1]].mean(0)
        span = p[grid[-1, :-1]].mean(0) - root
        depth = float(np.linalg.norm(span))
        z = direction(span.tolist())
        x = p[grid[0, 0]] - root
        x = direction((x - z * (z @ x)).tolist())
        return dict(
            名称="管口放量",
            组=[
                dict(
                    目标=target.name,
                    轴向=z.tolist(),
                    正向=x.tolist(),
                    轴原点mm=root.tolist(),
                    扩口段mm=[depth * o.keep, depth],
                    扩径mm=o.radius,
                    扩长mm=o.length,
                )
            ],
            限移mm=o.limit,
            主伸缩范围=[0.4, 3.0],
            时段=[
                [
                    sc.frame_start,
                    sc.frame_end if target.data.shape_keys or target.modifiers else sc.frame_start,
                    1,
                ]
            ],
        )
    finally:
        sc.frame_set(clock[0], subframe=clock[1])


def current(c, o):
    if o.path:
        target, doc = inputs(c, read(o.path))
    else:
        target = c.active_object
        doc = auto(c, o, target)
    scene.Plan(doc)
    if o.amount != 1.0:
        doc = dict(doc, 组=[dict(g, 扩径mm=g["扩径mm"] * o.amount) for g in doc["组"]])
    return target, doc


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.flare"
    bl_label = "扩口"
    bl_options = {"REGISTER", "UNDO"}
    action: EnumProperty(
        items=[
            ("TRIAL", "试算", "检查全部采样并恢复原衣与时钟"),
            ("APPLY", "装入", "保留裁片和已有同移，叠加可撤的扩口层"),
            ("CHECK", "复测", "从当前衣片重新检查所有已记时刻"),
            ("PEAK", "峰帧", "定位当前衣片扩口后的最大位移时刻"),
            ("DROP", "撤扩口", "同时撤去同批各件的扩口层"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_flare
        return execute(self, c, o, scene, current, "扩口", omit="逐件轨迹")


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_flare"
    bl_label = "裁片扩口"
    bl_category = "扩口"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        o = c.window_manager.morpheion_agentkit_flare
        ui = self.layout
        buttons(ui, o, Action.bl_idname, "扩口")
        if o.path:
            ui.label(text="依表试算 · 复测与撤回用活动件")
        else:
            for k in ("radius", "length", "keep", "limit"):
                ui.prop(o, k)
            ui.label(text="已缝合单管 · 首末行自动定轴")
        if o.message:
            ui.label(text=o.message)
        if o.stats:
            d = json.loads(o.stats)
            box = ui.box()
            box.label(text=f"{d['名称']} · {len(d['成员'])} 件")
            box.label(text=f"{d['时刻数']} 时刻 · {d['留键数']} 键")
            box.label(text=f"峰移 {d['峰移mm']:.2f} mm · 第 {d['峰帧']:g} 帧")
            for k, v in d["分件"].items():
                a, b = v["口沿倍数"]
                box.label(text=k)
                box.label(text=f"口沿 {a:.2f} ～ {b:.2f} 倍 · 保护 {v['保护点数']} 点")
            box.label(text=f"{len(d['邻件'])} 个邻件 · 限采样时刻")


def register():
    for cls in (Options, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_flare = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_flare
    for cls in (Panel, Action, Options):
        bpy.utils.unregister_class(cls)
