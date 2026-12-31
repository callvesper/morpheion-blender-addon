# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
from . import json_io as json

bl_info = {
    "name": "造型台 · 人体结构建议",
    "author": "造型台",
    "version": (0, 0, 1),
    "blender": (4, 5, 0),
    "location": "3D 视图 > 造型台",
    "category": "3D View",
}
from . import guide, hip, torso
from functools import lru_cache

try:
    import bpy
except ModuleNotFoundError:
    bpy = None


@lru_cache(maxsize=3)
def catalog(raw):
    return guide.validate(json.loads(raw)) if raw else guide.load()


if bpy:
    from bpy.props import StringProperty, EnumProperty, FloatProperty, PointerProperty
    from bpy_extras.io_utils import ImportHelper, ExportHelper

    # Blender retains references to dynamic item strings.
    _strings = {}

    def items(values):
        return [(_strings.setdefault(v, v), _strings[v], "") for v in values]

    def options(p):
        d = catalog(p.raw)
        return guide.allowed(guide.select(d, p.style, p.sex, p.kind, p.part))

    def query(p):
        return guide.calculate(
            catalog(p.raw),
            p.style,
            p.sex,
            p.kind,
            p.part,
            {p.measure: p.amount} if p.measure else {},
            p.unit,
        )

    def reset_measure(p, c):
        opts = options(p)
        if opts:
            initial = {"下半脸": "眼颏高", "足部": "前掌宽"}.get(p.part)
            p.measure = initial if initial in opts else opts[0]

    def reset_kind(p, c):
        p.kind = catalog(p.raw)["类型"][p.sex][0]

    class FIGURE_PG_params(bpy.types.PropertyGroup):
        arm_data: StringProperty(options={"HIDDEN"})
        forearm_gain: FloatProperty(name="前臂", default=1, min=0, max=1)
        elbow_gain: FloatProperty(name="肘部", default=1, min=0, max=1)
        upper_arm_gain: FloatProperty(name="上臂", default=1, min=0, max=1)
        leg_data: StringProperty(options={"HIDDEN"})
        calf_gain: FloatProperty(name="小腿", default=1, min=0, max=1)
        knee_gain: FloatProperty(name="膝部", default=1, min=0, max=1)
        thigh_gain: FloatProperty(name="大腿", default=1, min=0, max=1)
        torso_data: StringProperty(options={"HIDDEN"})
        pelvic_gain: FloatProperty(name="骨盆", default=1, min=0, max=1)
        waist_gain: FloatProperty(name="腰腹", default=1, min=0, max=1)
        chest_gain: FloatProperty(name="胸廓", default=1, min=0, max=1)
        span_mm: FloatProperty(name="肩髋垂高 mm", min=0, max=1e6)
        measured_pct: FloatProperty(name="实测中心 %", min=0, max=99.999, precision=3)
        target_pct: FloatProperty(name="目标中心 %", min=0, max=99.999, precision=3)
        pelvis: StringProperty(options={"HIDDEN"})
        femur: FloatProperty(name="股骨长 mm", default=400, min=0.01, max=1e6)
        left: FloatProperty(name="左屈髋 °", min=-180, max=180)
        right: FloatProperty(name="右屈髋 °", min=-180, max=180)
        raw: StringProperty(options={"HIDDEN"})
        style: EnumProperty(
            name="风格", items=lambda p, c: items(catalog(p.raw)["风格"])
        )
        sex: EnumProperty(
            name="性别",
            items=lambda p, c: items(catalog(p.raw)["类型"]),
            update=reset_kind,
        )
        kind: EnumProperty(
            name="类型", items=lambda p, c: items(catalog(p.raw)["类型"][p.sex])
        )
        part: EnumProperty(
            name="部位",
            items=lambda p, c: items(catalog(p.raw)["部位"]),
            update=reset_measure,
        )
        measure: EnumProperty(name="已知", items=lambda p, c: items(options(p)))
        amount: FloatProperty(
            name="尺寸", default=160, min=0.000001, max=1e8, precision=4
        )
        unit: EnumProperty(name="单位", items=items(["mm", "cm", "m"]))

    def replace(p, raw):
        d = catalog(raw)
        p.raw = raw
        p.style = d["风格"][0]
        p.sex = next(iter(d["类型"]))
        p.part = "躯干" if "躯干" in d["部位"] else d["部位"][0]
        if "腰宽" in options(p):
            p.measure = "腰宽"

    class FIGURE_OT_load(bpy.types.Operator, ImportHelper):
        bl_idname = "figure_guide.load"
        bl_label = "导入建议库"
        bl_options = {"UNDO"}
        filename_ext = ".json"
        filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

        def execute(self, c):
            try:
                d = guide.load(bpy.path.abspath(self.filepath))
                replace(
                    c.scene.figure_guide,
                    json.dumps(d, ensure_ascii=False, separators=(",", ":")),
                )
            except (OSError, ValueError, RecursionError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            return {"FINISHED"}

    class FIGURE_OT_reset(bpy.types.Operator):
        bl_idname = "figure_guide.reset"
        bl_label = "恢复内置库"
        bl_options = {"UNDO"}

        def execute(self, c):
            replace(c.scene.figure_guide, "")
            return {"FINISHED"}

    class FIGURE_OT_export(bpy.types.Operator, ExportHelper):
        bl_idname = "figure_guide.export"
        bl_label = "导出建议库"
        filename_ext = ".json"
        filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

        def execute(self, c):
            try:
                with open(bpy.path.abspath(self.filepath), "w", encoding="utf8") as f:
                    json.dump(
                        catalog(c.scene.figure_guide.raw),
                        f,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            except OSError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            return {"FINISHED"}

    presets = {
        "躯干": ("torso_data", ("pelvic_gain", "waist_gain", "chest_gain"), torso.stroke),
        "上肢": ("arm_data", ("forearm_gain", "elbow_gain", "upper_arm_gain"), torso.arm),
        "下肢": ("leg_data", ("calf_gain", "knee_gain", "thigh_gain"), torso.leg),
    }

    class FIGURE_OT_torso_load(bpy.types.Operator, ImportHelper):
        bl_idname = "figure_guide.torso_load"
        bl_label = "导入截面预制"
        bl_options = {"UNDO"}
        filename_ext = ".json"
        filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

        def execute(self, c):
            try:
                data = guide.read(bpy.path.abspath(self.filepath))
                p = c.scene.figure_guide
                field, gains, convert = presets.get(p.part, presets["躯干"])
                convert(data)
                setattr(p, field, json.dumps(data, ensure_ascii=False, allow_nan=False))
                for key in gains:
                    setattr(p, key, 1)
            except (OSError, ValueError, RecursionError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            return {"FINISHED"}

    class FIGURE_OT_torso_export(bpy.types.Operator, ExportHelper):
        bl_idname = "figure_guide.torso_export"
        bl_label = "另存截面变形笔"
        filename_ext = ".json"

        def execute(self, c):
            p = c.scene.figure_guide
            try:
                field, gains, convert = presets.get(p.part, presets["躯干"])
                pen = convert(json.loads(getattr(p, field)), [getattr(p, key) for key in gains])
                with open(bpy.path.abspath(self.filepath), "x", encoding="utf-8") as out:
                    json.dump(pen, out, ensure_ascii=False, allow_nan=False)
            except (OSError, ValueError, RecursionError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            return {"FINISHED"}

    class FIGURE_OT_hip_load(bpy.types.Operator, ImportHelper):
        bl_idname = "figure_guide.hip_load"
        bl_label = "导入胯部预制"
        bl_options = {"UNDO"}
        filename_ext = ".json"
        filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

        def execute(self, c):
            try:
                data = hip.read(bpy.path.abspath(self.filepath))
                hip.validate(data)
                p = c.scene.figure_guide
                p.pelvis = json.dumps(data, ensure_ascii=False)
                p.femur = data["股骨长"]
                p.left = p.right = 0
            except (OSError, ValueError, RecursionError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            return {"FINISHED"}

    class FIGURE_OT_hip_export(bpy.types.Operator, ExportHelper):
        bl_idname = "figure_guide.hip_export"
        bl_label = "另存曲面与随动读数"
        filename_ext = ".json"

        def execute(self, c):
            p = c.scene.figure_guide
            try:
                data = json.loads(p.pelvis)
                grid = hip.surface(data, p.femur)
                grid["屈髋"] = [p.left, p.right]
                grid["随动系数"] = hip.weights(data, p.left, p.right)
                with open(
                    bpy.path.abspath(self.filepath), "x", encoding="utf-8"
                ) as out:
                    json.dump(grid, out, ensure_ascii=False, allow_nan=False)
            except (OSError, ValueError, RecursionError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            return {"FINISHED"}

    class FIGURE_PT_hip(bpy.types.Panel):
        bl_label = "胯部曲面与随动"
        bl_idname = "FIGURE_PT_hip"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "造型台"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, c):
            p = c.scene.figure_guide
            l = self.layout
            l.operator("figure_guide.hip_load")
            if not p.pelvis:
                return
            data = json.loads(p.pelvis)
            l.label(text=data["名称"])
            l.prop(p, "femur")
            ratio = p.femur / data["股骨长"]
            for key, value in [
                ("平底全宽", 2 * data["桥面"]["平底半宽"]),
                ("中央凸高", data["凸高"]),
                ("浅线深度", data["浅线"][0]),
            ]:
                l.label(text=f"{key}   {ratio * value:.3f} mm")
            l.prop(p, "left")
            l.prop(p, "right")
            w = hip.weights(data, p.left, p.right)
            l.label(text=f"随动 {w[1]:.0%}    边缘 {w[4]:.0%}")
            l.label(text=f"展褶    左 {w[5]:.0%}    右 {w[6]:.0%}")
            l.operator("figure_guide.hip_export")
            l.label(text="仅输出控制数据，不修改网格")

    class FIGURE_PT_panel(bpy.types.Panel):
        bl_label = "人体结构建议"
        bl_idname = "FIGURE_PT_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "造型台"

        def draw(self, c):
            p = c.scene.figure_guide
            l = self.layout
            r = l.row(align=True)
            for k, label in [("load", "导入"), ("export", "导出"), ("reset", "内置")]:
                r.operator("figure_guide." + k, text=label)
            l.label(text=catalog(p.raw)["名称"])
            for k in ["style", "sex", "kind", "part"]:
                l.prop(p, k)
            if p.part == "躯干":
                b = l.box()
                b.label(text="胸部中心 · 从肩向下量至髋")
                b.label(text="填 figure upper 的中心百分比")
                for prop in ("span_mm", "measured_pct", "target_pct"):
                    b.prop(p, prop)
                if p.span_mm and p.measured_pct and p.target_pct:
                    dz = torso.center_shift(p.span_mm, p.measured_pct, p.target_pct)
                    b.label(text=f"中心高度差 {dz:+.3f} mm（向上为正）")
                b.label(text="仅换算，不改网格或截面预制")
            if p.part in ("肩髋", "上肢"):
                l.label(text="肩线请在相同外展角下比较")
                l.label(text="肩峰与腋口在上肢预制范围外")
            if p.part in presets:
                field, gains, _ = presets[p.part]
                data = getattr(p, field)
                box = l.box()
                if p.part == "上肢":
                    box.label(text="腕肩轴定位，掌面宽厚需换向")
                elif p.part == "下肢":
                    box.label(text="按站姿高度填，膝踝轴站位需换算")
                box.operator("figure_guide.torso_load", text="导入" + p.part + "预制")
                if data:
                    box.label(text=json.loads(data)["名称"] + " · mm")
                    for key in gains:
                        box.prop(p, key, slider=True)
                    box.operator("figure_guide.torso_export")
                    box.label(text="手动预制，独立于比例查询")
            if p.part == "足部":
                l.label(text="裸足提踵先看 plan foot")
                l.label(text="同角度比足弓、跟宽及后伸")
                if "后伸26.2°" in options(p):
                    l.label(text="宽度和足弓取足底倾角 26.2°")
                    l.label(text="后伸按角度分列，区别于离地高")
            if not options(p):
                l.label(text="该部位待补")
                return
            if p.part == "下半脸" and "眼颏高" in options(p):
                l.label(text="眼线至颏底 100 格，颏底为零")
                l.label(text="M 是正中唇缝高度，向后为正")
                l.label(text="上、下唇取 M+3 和 M−3")
                l.label(text="唇下取 M−12，颏部取 0.28M")
                l.label(text="各段分位数不可直接相加")
            l.prop(p, "measure")
            r = l.row(align=True)
            r.prop(p, "amount")
            r.prop(p, "unit", text="")
            result = query(p)
            if not result["结果"]:
                l.label(text="当前分类缺测")
            for row in result["结果"]:
                b = l.box()
                b.label(
                    text=row["换算项"] + " · " + row["依据"] + " × " + str(row["组数"])
                )
                b.label(text=row["指标"])
                for name, mid, bounds in [
                    ("比例", row["比例中位"], row["比例区间"]),
                    (p.unit, row["参考值"], row["建议区间"]),
                ]:
                    txt = (
                        f"{mid:.5g}"
                        if not bounds
                        else f"{bounds[0]:.5g} – {bounds[1]:.5g}  (中位 {mid:.5g})"
                    )
                    b.label(text=name + " " + txt)
            if result["缺测"]:
                l.label(text=f"缺测 {len(result['缺测'])} 项，未回填")
            l.label(text="仅供参考，不改动模型")

    classes = (
        FIGURE_PG_params,
        FIGURE_OT_load,
        FIGURE_OT_reset,
        FIGURE_OT_export,
        FIGURE_OT_torso_load,
        FIGURE_OT_torso_export,
        FIGURE_OT_hip_load,
        FIGURE_OT_hip_export,
        FIGURE_PT_hip,
        FIGURE_PT_panel,
    )

    def register():
        for cls in classes:
            bpy.utils.register_class(cls)
        bpy.types.Scene.figure_guide = PointerProperty(type=FIGURE_PG_params)

    def unregister():
        del bpy.types.Scene.figure_guide
        for cls in reversed(classes):
            bpy.utils.unregister_class(cls)
        catalog.cache_clear()
