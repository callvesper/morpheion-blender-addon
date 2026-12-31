# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Sidebar workflow. The current object and explicit fields are the only inputs."""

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
from .bend_replay import evaluate
from .bend_scene import rollback, source
from .core import check
from .routes import canonical


class Options(bpy.types.PropertyGroup):
    distal: StringProperty(name="远端骨")
    influence: StringProperty(name="影响组", description="留空使用近端和远端的总骨权。指定组按 0 至 1 衰减")
    protect: StringProperty(name="保护组", description="组中所有正权点严格不动")
    extent: FloatVectorProperty(
        name="范围 mm",
        size=3,
        min=0.01,
        max=10000.0,
        default=(100.0, 100.0, 70.0),
        description="依次为近端长度、远端长度、最大半径，均为毫米",
    )
    outer: FloatProperty(name="外弧", min=0.0, max=1.5, default=0.8)
    inner: FloatProperty(name="内弧", min=0.0, max=1.5, default=0.55)
    spread: FloatProperty(name="侧展", min=0.0, max=1.0, default=0.22)
    crease: FloatProperty(name="褶口", min=0.0, max=2.0, default=0.48)
    axial: FloatProperty(name="外弧纵向", min=-1.0, max=1.0, default=0.12)
    anchor: FloatProperty(name="近端保留", min=0.0, max=1.0, default=0.0)
    anchor_angle: FloatProperty(name="保留角度", min=1.0, max=150.0, default=42.0)
    arc: FloatProperty(name="弧移", min=0.0, max=1.0, default=0.0)
    power: FloatProperty(name="力度", min=0.0, max=12.0, default=1.0)
    rounds: IntProperty(
        name="应变回传", min=0, max=96, default=12, description="切向分配过量应变。零为关闭"
    )
    low: FloatProperty(name="伸缩下限", min=0.05, max=1.0, default=0.55)
    high: FloatProperty(name="伸缩上限", min=1.0, max=4.0, default=1.45)
    start: FloatProperty(name="启用角度", min=0.0, max=140.0, default=0.0)
    limit: FloatProperty(name="限移 mm", min=0.01, max=10000.0, default=50.0)
    direction: BoolProperty(name="限制弯向", description="指定静止世界向量。反向不修正，偏离时逐渐减弱")
    inside: FloatVectorProperty(name="内侧", size=3, default=(1.0, 0.0, 0.0))
    queue: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    note: StringProperty(options={"HIDDEN", "SKIP_SAVE"})


def active(c):
    cfg = c.window_manager.morpheion_agentkit_bend
    obj, rig = source(c)
    tag = canonical([obj.name, obj.as_pointer(), obj.data.as_pointer(), rig.name])
    if cfg.target != tag:
        cfg.queue = ""
        cfg.note = ""
        cfg.target = tag
    return cfg


def raw(cfg):
    check(cfg.distal, "请选择远端骨")
    spec = dict(
        范围mm=list(cfg.extent),
        外弧=cfg.outer,
        内弧=cfg.inner,
        侧展=cfg.spread,
        褶口=cfg.crease,
        外弧纵向=cfg.axial,
        近端保留=cfg.anchor,
        近端角度=cfg.anchor_angle,
        弧移=cfg.arc,
        力度=cfg.power,
        启用角度=cfg.start,
        限移mm=cfg.limit,
    )
    if cfg.direction:
        spec["弯向"] = list(cfg.inside)
    return dict(远端骨=cfg.distal, 参数=spec, 影响组=cfg.influence, 保护组=cfg.protect)


def batch(cfg):
    queue = json.loads(cfg.queue or "{}")
    if cfg.distal:
        queue[cfg.distal] = raw(cfg)
    check(1 <= len(queue) <= 32, "请设置 1 至 32 个关节")
    return queue


def settings(c, recipe):
    cfg = active(c)
    cfg.distal = recipe["远端骨"]
    cfg.influence = recipe.get("影响组", "")
    cfg.protect = recipe.get("保护组", "")
    values = recipe["参数"]
    for name, field in (
        ("extent", "范围mm"),
        ("outer", "外弧"),
        ("inner", "内弧"),
        ("spread", "侧展"),
        ("crease", "褶口"),
        ("axial", "外弧纵向"),
        ("anchor", "近端保留"),
        ("start", "启用角度"),
        ("limit", "限移mm"),
        ("inside", "弯向"),
        ("anchor_angle", "近端角度"),
        ("power", "力度"),
        ("arc", "弧移"),
    ):
        if field in values:
            setattr(cfg, name, values[field])
        else:
            cfg.property_unset(name)
    cfg.direction = "弯向" in values
    return cfg


class Edit(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_bend"
    bl_label = "关节 · 受压补形"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            ("SCAN", "诊断", "读完整数帧，试算主伸缩、截面和保护范围，不更改形态"),
            ("APPLY", "应用", "重新读取并解算整段。实际回装后逐帧核对保护、偏差和相穿"),
            ("BACK", "撤回", "仅移除未手改的一组补形，保留原驱动及已登记姿势"),
            ("ADD", "加入清单", "再选其他骨可一并处理，同名项更新"),
            ("CLEAR", "清空清单", "仅处理当前的远端骨"),
            ("JUMP", "最重帧", "重新诊断后跳到当前受压最重的整数帧"),
        ]
    )

    def execute(self, c):
        try:
            cfg = active(c)
            if self.action == "BACK":
                previous = rollback(c)
                fields = previous["参数"]["参数"]
                if "关节" in fields:
                    patches = fields["关节"]
                    cfg.queue = canonical({v["远端骨"]: v for v in patches[:-1]})
                    settings(c, patches[-1])
                    strain = fields.get("应变") or {}
                    cfg.rounds = strain.get("迭代", 0)
                    cfg.low = strain.get("下限", 0.55)
                    cfg.high = strain.get("上限", 1.45)
                cfg.note = ""
                self.report({"INFO"}, "已移除新增形态和曲线")
            elif self.action == "CLEAR":
                cfg.queue = ""
                cfg.note = ""
            elif self.action == "ADD":
                raw(cfg)
                cfg.queue = canonical(batch(cfg))
                cfg.note = ""
            else:
                cfg.note = ""
                info = evaluate(
                    c,
                    list(batch(cfg).values()),
                    install=self.action == "APPLY",
                    strain=dict(迭代=cfg.rounds, 下限=cfg.low, 上限=cfg.high),
                )
                row = info["受压最重"]
                if self.action == "JUMP":
                    c.scene.frame_set(row["帧"])
                old = row["原姿"]["最短主伸缩"][0]
                new = row["修正"]["最短主伸缩"][0]
                text = [
                    f"第 {row['帧']} 帧 · 最短主伸缩",
                    f"{old:.3f}  →  {new:.3f}",
                    f"{info['关节数']} 处 · {info['帧数']} 帧 · {info['材料']['形态数']} 键",
                ]
                for site in row["截面"]:
                    if "缺测" in site:
                        text.append(site["远端骨"] + " · 截面缺测")
                    else:
                        x, y = site["原姿"]["厚度比"], site["修正"]["厚度比"]
                        text.append(f"{site['远端骨']} 厚 {x:.2f} → {y:.2f}")
                lo, hi = info["全段最长主伸缩"]
                text.append(f"全段最长 {lo:.2f} → {hi:.2f}")
                if info["相对翻面总数"]:
                    text.append("有相对翻面，请调整")
                if "回装峰差mm" in info:
                    text.append(f"实际峰差 {info['回装峰差mm']:.5f} mm")
                cfg.note = canonical(text)
                self.report({"INFO"}, " · ".join(text[:3]))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_bend"
    bl_label = "关节 · 受压补形"
    bl_category = "关节"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        try:
            obj, rig = source(c)
        except (ValueError, AttributeError, TypeError):
            ui.label(text="物体模式选线性蒙皮网格")
            return
        cfg = c.window_manager.morpheion_agentkit_bend
        same = cfg.target == canonical([obj.name, obj.as_pointer(), obj.data.as_pointer(), rig.name])
        live = bend_keys.ATTR in obj
        row = ui.row(align=True)
        for value, label in (("SCAN", "诊断"), ("APPLY", "应用"), ("BACK", "撤回")):
            sub = row.row(align=True)
            sub.enabled = live == (value == "BACK")
            sub.operator(Edit.bl_idname, text=label).action = value
        if not live:
            ui.prop_search(cfg, "distal", rig.data, "bones")
            row = ui.row(align=True)
            row.operator(Edit.bl_idname, text="加入清单").action = "ADD"
            row.operator(Edit.bl_idname, text="清空清单").action = "CLEAR"
            if same and cfg.queue:
                for key in json.loads(cfg.queue):
                    ui.label(text=key, icon="BONE_DATA")
            ui.prop_search(cfg, "influence", obj, "vertex_groups")
            ui.prop_search(cfg, "protect", obj, "vertex_groups")
            box = ui.box()
            box.label(text="近端 / 远端 / 半径 · mm")
            row = box.row(align=True)
            for i in range(3):
                row.prop(cfg, "extent", index=i, text="")
            for left, right in (
                ("outer", "inner"),
                ("spread", "crease"),
                ("axial", "arc"),
                ("anchor", "anchor_angle"),
                ("start", "power"),
                ("limit", "rounds"),
                ("low", "high"),
            ):
                row = ui.row(align=True)
                row.prop(cfg, left)
                row.prop(cfg, right)
            ui.prop(cfg, "direction")
            if cfg.direction:
                ui.prop(cfg, "inside")
            ui.operator(Edit.bl_idname, text="定位最重帧").action = "JUMP"
        else:
            ui.label(text="已安装 · 整数帧补形")
            ui.label(text="改动作前请先撤回")
        if same and cfg.note:
            box = ui.box()
            box.label(text="上次读数")
            for line in json.loads(cfg.note):
                box.label(text=line)


def register():
    for cls in (Options, Edit, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_bend = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_bend
    for cls in (Panel, Edit, Options):
        bpy.utils.unregister_class(cls)
