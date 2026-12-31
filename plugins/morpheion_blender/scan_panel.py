# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read the active evaluated mesh only on explicit request. Results are snapshots."""

from . import json_io as json
from math import isfinite
from pathlib import Path
import bpy
from bpy.props import (
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
    PointerProperty,
)
from .body_scan import analyze, mesh_reader, compare
from .live import Frame, array
from .core import check


def reference(data):
    def valid(x):
        return type(x) in (int, float) and isfinite(x)

    ratios = data.get("比例")
    check(
        isinstance(ratios, dict) and ratios and all(valid(x) for x in ratios.values()),
        "缺少有限的参照比例",
    )
    distribution = data.get("分布", {})
    check(isinstance(distribution, dict), "分布须为逐项记录")
    for k, t in distribution.items():
        check(k in ratios and isinstance(t, dict), "参照分布和比例项不符")
        a, b, c = [t.get(x) for x in ("下四分位", "中位", "上四分位")]
        check(
            all(map(valid, (a, b, c))) and a <= b <= c and b == ratios[k],
            "分布次序或中位数有误",
        )
        check(type(t.get("组数")) is int and t["组数"] > 0, "分布需要有效分组")
    return ratios, distribution


class MORPHEION_AGENTKIT_PG_scan(bpy.types.PropertyGroup):
    anchors: FloatVectorProperty(name="锚高 mm", size=3, default=(800, 500, 200))
    axis: FloatProperty(name="中线 X mm", default=0)
    samples: IntProperty(name="站数", default=121, min=3, max=4096)
    slot: IntProperty(name="材质槽（0 全部）", min=0)
    reference: StringProperty(name="参照 JSON", subtype="FILE_PATH")
    snapshot: StringProperty(options={"SKIP_SAVE"})


class MORPHEION_AGENTKIT_OT_scan(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.scan_body"
    bl_label = "测量当前求值网格"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o and o.type == "MESH" and context.mode == "OBJECT"

    def execute(self, context):
        s = context.scene.morpheion_agentkit_scan
        s.snapshot = ""
        try:
            name = context.active_object.name
            frame = Frame(context)
            mesh = frame.surface(name)
            f = mesh["f"]
            if s.slot:
                m = frame.evaluated(name).data
                f = f[array(m.loop_triangles, "material_index", 1, "i").ravel() == s.slot - 1]
            r = analyze(
                mesh_reader(mesh["v"], f, s.axis),
                dict(锚高=list(s.anchors), 站数=s.samples),
            )
            r.update(
                名称=name,
                帧=context.scene.frame_current,
                中线=s.axis,
                锚高=list(s.anchors),
                材质槽=s.slot,
            )
            if s.reference:
                ref = json.loads(Path(bpy.path.abspath(s.reference)).read_text("utf-8"))
                r["参照"], r["参照分布"] = reference(ref)
                r["参照来源"] = ref.get("配方摘要", "")
                if "逐站" in ref and r["比例"]:
                    r["对标"] = compare(r, ref)
            raw = json.dumps(r, ensure_ascii=False, allow_nan=False, indent=2)
            summary = {k: r[k] for k in ("名称", "帧", "比例", "状态统计", "提示", "分区缺测")}
            summary["侧线分解"] = r["侧线分解"]
            summary["参照"] = r.get("参照", {})
            summary["参照分布"] = r.get("参照分布", {})
            summary["标高"] = {k: v["高"] for k, v in r["标点"].items()}
            text = bpy.data.texts.new("measurements.json")
            text.write(raw)
            summary["文本"] = text.name
            s.snapshot = json.dumps(summary, ensure_ascii=False)
            self.report({"INFO"} if r["比例"] else {"WARNING"}, "明细已写入文本 " + text.name)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MORPHEION_AGENTKIT_PT_scan(bpy.types.Panel):
    bl_label = "连续量体 · 比例与侧线"
    bl_idname = "MORPHEION_AGENTKIT_PT_scan"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        ui = self.layout
        s = context.scene.morpheion_agentkit_scan
        ui.label(text="世界 Z 向上，−Y 向前 · 毫米")
        for i, k in enumerate("胸腰臀"):
            ui.prop(s, "anchors", index=i, text=k + "区锚高")
        for k in ("axis", "slot", "samples", "reference"):
            ui.prop(s, k)
        ui.operator("morpheion_agentkit.scan_body")
        if not s.snapshot:
            return
        r = json.loads(s.snapshot)
        box = ui.box()
        box.label(text=f"快照 · {r['名称']} · 帧 {r['帧']}")
        box.label(text="文本 · " + r["文本"])
        for k, v in r["状态统计"].items():
            box.label(text=f"{k}  {v}")
        for k, v in r["分区缺测"].items():
            if v:
                box.label(text=f"{k}区缺测 {v} 站", icon="ERROR")
        for k, v in r["提示"].items():
            box.label(text=k + " · " + v, icon="ERROR")
        for k, v in r["标高"].items():
            box.label(text=f"{k}  {v:.2f} mm")
        for k, v in r["侧线分解"].items():
            box.label(text=f"{k} · 前 {v['向前']:+.1f} / 后 {v['向后']:+.1f} mm")
        box.label(text="臀宽取臀最厚站 · 当前 / 参照")
        for k, v in r["比例"].items():
            other = r["参照"].get(k)
            suffix = f" / {other:.1%}" if type(other) in (int, float) else ""
            box.label(text=f"{k}  {v:.1%}{suffix}")
            t = r.get("参照分布", {}).get(k)
            if t:
                box.label(
                    text=f"四分位 {t['下四分位']:.1%} – {t['上四分位']:.1%} · {t['组数']} 组"
                )


classes = (MORPHEION_AGENTKIT_PG_scan, MORPHEION_AGENTKIT_OT_scan, MORPHEION_AGENTKIT_PT_scan)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.morpheion_agentkit_scan = PointerProperty(type=MORPHEION_AGENTKIT_PG_scan)


def unregister():
    del bpy.types.Scene.morpheion_agentkit_scan
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
