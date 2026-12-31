# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transient inspection of the active evaluated object. Does not write mesh attributes."""

from . import json_io as json
import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty, PointerProperty
from .core import check
from . import brush_panel
from .live import Frame
from . import jaw_check, inspect_surface as kernel

_last = None
_handler = None


def read(c):
    ob = c.active_object
    check(c.mode == "OBJECT" and ob and ob.type == "MESH", "请在物体模式选一个网格")
    frame = Frame(c)
    mesh = frame.surface(ob.name)
    return mesh["v"], mesh["f"], frame.units


def key(c):
    return (
        c.scene.as_pointer(),
        c.active_object.as_pointer() if c.active_object else 0,
        c.scene.frame_current_final,
        c.scene.unit_settings.scale_length,
    )


def inspect(c, mode, balls, view):
    p, f, unit = read(c)
    if mode == "JAW":
        check(not balls and view is None, "侧颌使用专用头坯世界坐标窗，不接受额外遮挡或保护球")
        return dict(rows=jaw_check.inspect(p, f), p=p, f=f, unit=unit, key=key(c))
    locked, hidden = kernel.restrictions(p, f, balls, view)
    report, fields = kernel.scan(
        p, f, protected=locked, occluded=hidden, fields=True, conditions=kernel.condition_key(balls, view)
    )
    return dict(report=report, fields=fields, p=p, f=f, unit=unit, key=key(c))


def cross_section(p, f, center, across, normal, limit):
    axis = kernel.unit(np.cross(across, normal))
    xyz = p[f] - center
    # Intersect the actual triangles, not an ordered list of nearby points.
    d = xyz @ axis
    mask = (d.min(1) < 0) & (d.max(1) >= 0)
    d, xyz = d[mask], xyz[mask]
    i, j = np.nonzero((d < 0) != (np.roll(d, -1, axis=1) < 0))
    k = (j + 1) % 3
    t = d[i, j] / (d[i, j] - d[i, k])
    lines = (xyz[i, j] + t[:, None] * (xyz[i, k] - xyz[i, j])).reshape(-1, 2, 3)
    use = np.linalg.norm(lines, axis=2).min(1) < limit
    return lines[use].reshape(-1, 3) + center


def colors(fields, mode, view=None):
    angle = np.max(abs(fields["angles"]), axis=1)
    if mode == "STRIPE":
        n = fields["normal"]
        ray = view[2, :3]
        reflection = 2 * (n @ ray)[:, None] * n - ray
        band = np.cos(31 * (reflection @ view[0, :3] + 0.3 * (reflection @ view[1, :3])))
        rgb = np.repeat((0.48 + 0.44 * np.tanh(3 * band))[:, None], 3, axis=1)
    elif mode == "CURVE":
        a = np.tanh(12 * fields["curvature"])
        rgb = np.column_stack((0.45 + 0.44 * a, 0.47 - 0.25 * abs(a), 0.46 - 0.43 * a))
    else:
        a = np.clip(angle / kernel.LIMIT, 0.0, 2.0)
        rgb = np.column_stack((np.minimum(a**2, 1.0), 0.6 - 0.25 * a, 0.85 - 0.4 * a))
    rgb[~fields["valid"]] = [0.22, 0.22, 0.22]
    rgb[fields["occluded"]] = [0.05, 0.05, 0.07]
    rgb[fields["protected"]] = [0.52, 0.13, 0.73]
    return np.column_stack((rgb, np.ones(len(rgb)))).astype("f")


def draw():
    c = bpy.context
    if not _last or _last["key"] != key(c) or c.mode != "OBJECT" or "fields" not in _last:
        return
    mode = c.window_manager.morpheion_agentkit_scan.overlay
    if mode == "NONE":
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    previous = gpu.state.depth_test_get()
    depth = gpu.state.depth_mask_get()
    try:
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        p = _last["p"] / _last["unit"]
        if mode == "PREVIEW":
            trial = _last.get("preview")
            if not trial or trial["选项"] != brush_panel.signature(c):
                return
            gpu.state.depth_test_set("NONE")
            sh=gpu.shader.from_builtin("UNIFORM_COLOR")
            sh.bind()
            for line,color in zip(trial["前后线"],[(1,.34,.06,1),(.05,.87,.97,1)]):
                sh.uniform_float("color",color)
                batch_for_shader(sh,"LINES",{"pos":(line/_last["unit"]).astype("f")}).draw(sh)
        elif mode == "CUT":
            if "section" not in _last:
                return
            gpu.state.depth_test_set("NONE")
            sh = gpu.shader.from_builtin("UNIFORM_COLOR")
            sh.bind()
            sh.uniform_float("color", (1, 0.37, 0.025, 1))
            batch_for_shader(sh, "LINES", {"pos": (_last["section"] / _last["unit"]).astype("f")}).draw(sh)
        else:
            view = np.array(c.region_data.view_matrix)
            sh = gpu.shader.from_builtin("SMOOTH_COLOR")
            sh.bind()
            tint = colors(_last["fields"], mode, view)
            batch_for_shader(
                sh,
                "TRIS",
                {"pos": (p + view[2, :3] * 0.015 / _last["unit"]).astype("f"), "color": tint},
                indices=_last["f"].astype("i"),
            ).draw(sh)
    finally:
        gpu.state.depth_mask_set(depth)
        gpu.state.depth_test_set(previous)


@bpy.app.handlers.persistent
def clear(*args):
    global _last
    _last = None


@bpy.app.handlers.persistent
def changed(scene, dg):
    if _last and scene.as_pointer() == _last["key"][0]:
        for u in dg.updates:
            if isinstance(u.id, (bpy.types.Object, bpy.types.Mesh)) and (
                u.is_updated_geometry or u.is_updated_transform
            ):
                clear()
                break


class Settings(bpy.types.PropertyGroup):
    overlay: EnumProperty(
        name="显示",
        items=[
            ("NONE", "关闭", ""),
            ("PREVIEW", "试修前后", ""),
            ("HEAT", "折角热力图", "灰为缺测，紫为保护，黑为遮挡"),
            ("CURVE", "平均曲率", "红蓝表示符号"),
            ("STRIPE", "反射条纹", "随视角变化"),
            ("CUT", "局部截面", "按编号定位后显示"),
        ],
    )
    token: StringProperty(name="版本/J号", description="粘贴座舱求值版编号，或直接用当前报告的 J1")
    balls: StringProperty(name="保护球 mm", default="[]", description="世界坐标 [[X,Y,Z,半径],…]")
    view: EnumProperty(
        name="可见范围",
        items=[("ALL", "全表面", "")] + [(k, k, "沿轴自遮挡") for k in ("X", "-X", "Y", "-Y", "Z", "-Z")],
    )


class Inspect(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_surface_inspect"
    bl_label = "求值面诊断"
    action: EnumProperty(items=[(v, v, "") for v in ("SCAN", "JAW", "FOCUS", "COPY", "CLEAR")])

    def execute(self, c):
        global _last
        s = c.window_manager.morpheion_agentkit_scan
        try:
            if self.action == "CLEAR":
                clear()
                s.overlay = "NONE"
            elif self.action in ("SCAN", "JAW"):
                data = inspect(c, self.action, json.loads(s.balls), None if s.view == "ALL" else s.view)
                data["conditions"] = (s.balls, s.view)
                _last = data
                if self.action == "JAW":
                    s.overlay = "NONE"
                elif not s.token or "/" not in s.token:
                    s.token = "J1" if data["report"]["候选"] else ""
            else:
                check(
                    _last and _last["key"] == key(c) and _last["conditions"] == (s.balls, s.view),
                    "对象、帧或条件变化，请重测",
                )
                p, f, unit = read(c)
                check(np.array_equal(p, _last["p"]) and np.array_equal(f, _last["f"]), "网格变化，请重测")
                if self.action == "COPY":
                    c.window_manager.clipboard = json.dumps(
                        _last.get("report", _last.get("rows")), ensure_ascii=False, allow_nan=False
                    )
                else:
                    check("report" in _last, "先做全表面诊断")
                    report = _last["report"]
                    token = s.token.strip()
                    q = kernel.issue(report, token if "/" in token else report["版本"] + "/" + token)
                    idx = q["点"]
                    normal = _last["fields"]["normal"][idx]
                    radius = max(5.0, 2 * max(q["跨度半径mm"]))
                    _last["section"] = cross_section(p, f, p[idx], q["横向"], normal, radius)
                    _last["focus"] = q
                    if c.area and c.area.type == "VIEW_3D":
                        from mathutils import Vector

                        region = c.space_data.region_3d
                        region.view_location = Vector(p[idx] / unit)
                        region.view_distance = 4 * radius / unit
                        region.view_rotation = Vector(normal).to_track_quat("Z", "Y")
                        region.view_perspective = "ORTHO"
            for area in getattr(c.screen, "areas", ()):
                area.tag_redraw()
            return {"FINISHED"}
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class SurfacePanel(bpy.types.Panel):
    bl_label = "求值面诊断 · 毫米"
    bl_idname = "VIEW3D_PT_morpheion_agentkit_surface"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"
    bl_order = 1

    def draw(self, c):
        s = c.window_manager.morpheion_agentkit_scan
        ui = self.layout

        def button(row, label, action):
            row.operator(Inspect.bl_idname, text=label).action = action

        ui.prop(s, "balls")
        ui.prop(s, "view")
        row = ui.row(align=True)
        button(row, "全表面", "SCAN")
        button(row, "头坯侧颌", "JAW")
        if c.active_object and c.active_object.get("上次放样配方"):
            ui.operator("view3d.morpheion_agentkit_loft",text="撤回上次放样").action="REVERT"
        if not _last or _last["key"] != key(c):
            return
        if _last["conditions"] != (s.balls, s.view):
            ui.label(text="条件已改，请重测")
            return
        if "rows" in _last:
            for label, row in _last["rows"].items():
                ui.label(text=label + (" · 窗内通过" if row["通过"] else " · 待查"))
                ui.label(text=f"缺测 {row['缺测点向']}    单线超限 {row['单线超限点向']}")
                if row["峰值"]:
                    ui.label(text=f"切向峰 {row['峰值'][1]:.3f}°")
        else:
            r = _last["report"]
            ui.label(text=r["版本"])
            ui.label(text=f"候选 {len(r['候选'])} 区 · 两档 {r['阈值度']}°")
            for label, v in r["覆盖"].items():
                ui.label(text=f"{label}  {v}")
            for label, v in r["拓扑"].items():
                if v:
                    ui.label(text=f"{label}  {v}", icon="ERROR")
            ui.prop(s, "overlay")
            ui.prop(s, "token")
            if c.active_object.get("放样配方"):
                brush_panel.controls(ui.box(),c,_last)
            button(ui, "按编号聚焦并取截面", "FOCUS")
            if "focus" in _last:
                q = _last["focus"]
                ui.label(text=f"{q['编号']}    {q['两档折角度'][0]:.3f}° / {q['两档折角度'][1]:.3f}°")
                ui.label(text=f"需分档复核 {q['需分档复核点']} 点")
        row = ui.row(align=True)
        button(row, "复制报告", "COPY")
        button(row, "清除", "CLEAR")


def register():
    global _handler
    for cls in (Settings, Inspect, SurfacePanel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_scan = PointerProperty(type=Settings)
    bpy.app.handlers.load_pre.append(clear)
    bpy.app.handlers.depsgraph_update_post.append(changed)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
    _handler = None
    clear()
    bpy.app.handlers.load_pre.remove(clear)
    bpy.app.handlers.depsgraph_update_post.remove(changed)
    del bpy.types.WindowManager.morpheion_agentkit_scan
    for cls in (SurfacePanel, Inspect, Settings):
        bpy.utils.unregister_class(cls)
