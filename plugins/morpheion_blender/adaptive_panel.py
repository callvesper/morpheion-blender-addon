# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Local, transient multi-handle previews. Only an explicit apply edits a standalone part."""

from . import json_io as json
import re

import bpy
import numpy as np
from bpy.props import (
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    PointerProperty,
    IntProperty,
    StringProperty,
)

from . import brush_panel, surface_panel, workbench, picker
from .adaptive import Trial, verify_live
from .atelier import change, component
from .core import check
from .detail import material_normals
from .live import Frame, array, self_hits, tree
from .loft import build
from .relief_field import smooth
from .routes import canonical
from .surface import mesh_key

_last = None
_handler = None


def redraw(c):
    for area in getattr(c.screen, "areas", ()):
        if area.type == "VIEW_3D":
            area.tag_redraw()


@bpy.app.handlers.persistent
def clear(*args):
    global _last
    _last = None


@bpy.app.handlers.persistent
def changed(scene, dg):
    if not picker.writing and (_last or picker.current(bpy.context)):
        for update in dg.updates:
            if (update.is_updated_geometry or update.is_updated_transform) and isinstance(
                update.id, (bpy.types.Mesh, bpy.types.Object, bpy.types.Key)
            ):
                clear()
                picker.clear()
                break


def invalidate(self, c):
    clear()
    redraw(c)


def toggle(self, c):
    redraw(c)


def parse_ids(text):
    ids = re.split(r"[，,、\s]+", text.strip()) if text.strip() else []
    check(all(re.fullmatch("[0-9]+", i) for i in ids), "点号请用逗号或空格分隔")
    return [int(i) for i in ids]


class Settings(bpy.types.PropertyGroup):
    source: EnumProperty(
        name="输入",
        items=[("NORMAL", "法向", ""), ("OFFSET", "位移", ""), ("JSON", "配方", "")],
        update=invalidate,
    )
    controls: StringProperty(name="控点", description="求值点号，以逗号分隔", update=invalidate)
    pins: StringProperty(name="保护", description="保持原位的点号", update=invalidate)
    radius: FloatProperty(name="半径上限 mm", min=0.01, max=80, default=10, update=invalidate)
    amount: FloatProperty(name="法向 mm", min=-3, max=3, default=0.25, precision=3, update=invalidate)
    offset: FloatVectorProperty(
        name="位移 mm", min=-3, max=3, default=(0, 0, 0.25), precision=3, update=invalidate
    )
    pen: StringProperty(name="控点 JSON", description="与座舱自适应的 --笔 共用", update=invalidate)
    layer: EnumProperty(
        name="对照",
        items=[
            ("BASE", "原面", "原网格"),
            ("OLD", "原笔", "原面片距离、五次衰减"),
            ("NEW", "试算", "当前方案"),
        ],
        default="NEW",
        update=toggle,
    )
    display: EnumProperty(
        name="显示",
        items=[("LIT", "光照", ""), ("STRIPE", "条纹", ""), ("RISK", "风险", "红色达到或超过预筛上限")],
        default="RISK",
        update=toggle,
    )
    windows: StringProperty(name="格纹窗", description="格纹窗口 JSON 或数组，按序号选取")
    index: IntProperty(name="序号", min=1, max=4096, default=1)
    band: EnumProperty(name="方向", items=[("AUTO", "最强", ""), ("横带", "横带", ""), ("竖带", "竖带", "")])
    peak: EnumProperty(
        name="定位",
        items=[
            (a, b, "")
            for a, b in (
                ("折角", "折角"),
                ("曲率", "曲率"),
                ("主伸缩", "主伸缩"),
                ("面积", "面积"),
                ("边长", "边长"),
                ("过冲", "过冲"),
                ("反向", "反向"),
            )
        ],
        update=toggle,
    )


def request(s):
    if s.source == "JSON":
        return json.loads(s.pen)
    values = dict(法向=s.amount) if s.source == "NORMAL" else dict(位移=list(s.offset))
    return dict(
        半径=s.radius, 控点=[dict(定位=i, **values) for i in parse_ids(s.controls)], 保护=parse_ids(s.pins)
    )


def eligible(ob, c):
    return bool(
        ob.get("生成器") == workbench.OWNER
        and ob.get("放样配方")
        and ob.get("部件数") == 1
        and not ob.modifiers
        and not ob.parent
        and not ob.children
        and not ob.get("控制样件")
        and ob.data.users == 1
        and not ob.data.animation_data
        and not (ob.data.shape_keys and ob.data.shape_keys.animation_data)
        and workbench.matches_face_groups(ob, component(json.loads(ob["放样配方"]))["面组"])
        and not ob.animation_data
        and ob.get("放样单位") == 1000 * c.scene.unit_settings.scale_length
        and np.allclose(np.asarray(ob.matrix_world), np.eye(4), atol=1e-9, rtol=0)
        and ob.get("放样网格指纹") == workbench.fingerprint(ob.data)
    )


def selected(c):
    ob = c.active_object
    check(c.mode == "OBJECT" and ob and ob.type == "MESH", "请在物体模式选一个网格")
    return ob


def preview(c, s):
    ob = selected(c)
    frame = Frame(c)
    evaluated = frame.surface(ob.name)
    p, f = evaluated["v"], evaluated["f"]
    raw = None
    mesh = evaluated
    if eligible(ob, c):
        candidate = json.loads(ob["放样配方"])
        item = component(candidate)
        if "函数面" in item["形体"]:
            original, _ = build(item["形体"])
            if p.shape == original["v"].shape and np.array_equal(
                p, (original["v"] / frame.units).astype("f").astype(float) * frame.units
            ):
                raw, mesh = candidate, original
    pen = request(s)
    trial = Trial(mesh, pen)
    info, q, heat = trial.search()
    if q is None:
        raise ValueError("没有可显示的解，" + info["试算"][0]["超限"][0])
    old = info["原笔"]
    if "代价" in old:
        _, old_q, old_heat = trial.solve(old["参数"], old=True)
    else:
        old_q = old_heat = None
    # Build the preview from a real temporary assembly before allowing an
    # in-place operation. Arbitrary evaluated objects are inspection-only.
    new = None
    actual = None
    reason = None
    if "重放笔" not in info:
        reason = "超限 · " + "、".join(info["选择"]["超限"])
    elif raw is None:
        reason = "仅预览 · 当前求值网格"
        after = dict(v=trial.expanded(q), f=f)
        if self_hits(after, tree(after)):
            reason = "仅预览 · 试算面存在自交"
    else:
        candidate = change(raw, None, [("加笔", info["重放笔"])])
        try:
            actual = brush_panel.measured(c, candidate)
            audit = verify_live(trial, q, (p, f), actual)
            info["回装"] = audit
            check(not audit["超限"], "回装超限 · " + "、".join(audit["超限"]))
            new = candidate
        except ValueError as exc:
            reason = str(exc)
    if new is None:
        info.pop("重放笔", None)
    ix = trial.ix
    layers = {"BASE": trial.p, "NEW": q}
    if old_q is not None:
        layers["OLD"] = old_q
    active = (heat > 1e-5) | np.any(q != trial.p, axis=1)
    if old_q is not None:
        active |= (old_heat > 1e-5) | np.any(old_q != trial.p, axis=1)
    region = trial.f[active[trial.f].any(1)]
    # Feather the drawing, never the geometry. A warning outside the
    # footprint must stay visible even on the final neighbouring ring.
    alpha = np.where(active, smooth((1 - trial.distance / trial.radius) * 4), 0.0)
    return dict(
        info=info,
        key=surface_panel.key(c),
        stamp=mesh_key(evaluated),
        pen=pen,
        unit=frame.units,
        old=raw,
        measured=actual if new is not None else None,
        new=new,
        reason=reason,
        ix=ix,
        ids=trial.ids,
        pins=trial.pins,
        layers=layers,
        normals={k: material_normals(v, trial.f) for k, v in layers.items()},
        heat=heat,
        alpha=alpha,
        old_heat=old_heat,
        region=region,
        radius=trial.radius,
    )


def valid(c):
    return _last and c.mode == "OBJECT" and _last["key"] == surface_panel.key(c)


def checked(c):
    check(valid(c), "网格或参数已改，请重新试算")
    ob = selected(c)
    state = _last
    mesh = Frame(c).surface(ob.name)
    check(state is _last and state["stamp"] == mesh_key(mesh), "求值面变化，请重新试算")
    check(request(c.window_manager.morpheion_agentkit_adaptive) == state["pen"], "控点变化，请重新试算")
    return state


def showing(state, s):
    kind = s.layer
    return kind if kind in state["layers"] else "BASE"


def peak_ids(state, s):
    row = state["info"]["原笔" if s.layer == "OLD" else "选择"]
    if (
        s.peak not in row.get("峰点", {})
        or (s.peak == "过冲" and not row["过冲比"])
        or (s.peak == "反向" and not row["反向峰移mm"])
    ):
        return []
    return np.searchsorted(state["ix"], row["峰点"][s.peak]).tolist()


def focus(c, s, state):
    from mathutils import Vector

    ids = peak_ids(state, s)
    check(ids, "当前项目没有可定位的峰值")
    check(c.area and c.area.type == "VIEW_3D", "请在三维视口中聚焦")
    key = showing(state, s)
    region = c.space_data.region_3d
    region.view_location = Vector(state["layers"][key][ids].mean(0) / state["unit"])
    region.view_distance = 4 * state["radius"] / state["unit"]
    region.view_perspective = "ORTHO"
    region.view_rotation = Vector(state["normals"][key][ids[0]]).to_track_quat("Z", "Y")


class Operate(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_adaptive"
    bl_label = "批量推拉"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            (k, v, "")
            for k, v in (
                ("PICK", "读取选点"),
                ("PIN", "读取保护"),
                ("TRY", "试算"),
                ("FOCUS", "定位峰点"),
                ("COPY", "复制报告"),
                ("APPLY", "应用"),
                ("CLEAR", "清除"),
                ("BAND", "格纹选区"),
                ("REPORT", "读取剪贴板选区"),
                ("RESTORE", "还原选区"),
            )
        ]
    )

    def execute(self, c):
        global _last
        s = c.window_manager.morpheion_agentkit_adaptive
        try:
            if self.action == "CLEAR":
                clear()
            elif self.action in {"BAND", "REPORT", "RESTORE"}:
                state = checked(c) if self.action == "BAND" else None
                picker.operate(c, s, self.action, state)
                if self.action == "REPORT":
                    clear()
            elif self.action in {"PICK", "PIN"}:
                ob = selected(c)
                check(not ob.modifiers, "修改器可能改变点序，请直接给求值点号")
                ids = np.flatnonzero(array(ob.data.vertices, "select", 1, "?")).tolist()
                limit = 16 if self.action == "PICK" else 32
                check(0 < len(ids) <= limit, f"请先在编辑模式选 1–{limit} 个点，再切回物体模式")
                setattr(s, "controls" if self.action == "PICK" else "pins", ",".join(map(str, ids)))
            elif self.action == "TRY":
                clear()
                result = preview(c, s)
                surface_panel.clear()
                c.window_manager.morpheion_agentkit_scan.overlay = "NONE"
                s.layer = "NEW"
                s.display = "RISK"
                _last = result
            else:
                state = checked(c)
                if self.action == "FOCUS":
                    focus(c, s, state)
                elif self.action == "COPY":
                    c.window_manager.clipboard = canonical(
                        dict(输入=state["pen"], 限制=state["reason"], **state["info"])
                    )
                elif self.action == "APPLY":
                    ob = selected(c)
                    check(
                        state["new"] is not None
                        and s.layer == "NEW"
                        and eligible(ob, c)
                        and state["old"] == json.loads(ob["放样配方"]),
                        "只允许将已检查的结果应用到原独立单件",
                    )
                    workbench.update(c, ob, state["new"])
                    clear()
            redraw(c)
            return {"FINISHED"}
        except (
            ValueError,
            RuntimeError,
            KeyError,
            IndexError,
            TypeError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


def tints(n, view, mode, heat):
    if mode == "RISK" and heat is not None:
        # Piecewise linear blue, cyan, amber, red at the rejection level.
        palette = np.array(
            [[0.026, 0.12, 0.32], [0.025, 0.55, 0.65], [1.0, 0.47, 0.045], [0.94, 0.036, 0.028]]
        )
        rgb = np.column_stack([np.interp(heat, [0, 0.37, 0.72, 1], col) for col in palette.T])
    elif mode == "STRIPE":
        reflected = 2 * (n @ view[2])[:, None] * n - view[2]
        rgb = np.repeat((0.44 + 0.39 * np.tanh(3 * np.cos(32 * (reflected @ view[0]))))[:, None], 3, axis=1)
    else:
        light = 0.22 * view[0] + 0.48 * view[1] + 0.84 * view[2]
        rgb = np.maximum(0.12, 0.25 + 0.65 * (n @ light))[:, None] * np.array([0.72, 0.79, 0.91])
    return np.column_stack((rgb, np.ones(len(n)))).astype("f")


def draw():
    overlay()
    picker.draw()


def overlay():
    c = bpy.context
    if not valid(c) or not c.region_data or c.window_manager.morpheion_agentkit_scan.overlay != "NONE":
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    state = _last
    s = c.window_manager.morpheion_agentkit_adaptive
    key = showing(state, s)
    heat = state["old_heat"] if key == "OLD" else state["heat"] if key == "NEW" else None
    mat = c.region_data.view_matrix
    view = np.asarray(mat)[:3, :3]
    verts = state["layers"][key]
    normal = state["normals"][key]
    positions = verts / state["unit"]
    # Lift only the displayed patch along the viewing ray, so inward edits
    # remain visible without changing the source mesh or its screen position.
    depth_shift = (0.025 + np.linalg.norm(verts - state["layers"]["BASE"], axis=1).max()) / state["unit"]
    ray = view[2]
    if c.region_data.is_perspective:
        from .core import unit

        ray = unit(np.asarray(mat.inverted().translation) - positions)
    pos = positions + ray * depth_shift
    test = gpu.state.depth_test_get()
    write = gpu.state.depth_mask_get()
    blend = gpu.state.blend_get()
    try:
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ALPHA")
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        shader.bind()
        rgba = tints(normal, view, s.display, heat)
        rgba[:, 3] = state["alpha"]
        if heat is not None:
            rgba[:, 3] = np.maximum(rgba[:, 3], smooth(heat / 0.6))
        batch_for_shader(
            shader, "TRIS", {"pos": pos.astype("f"), "color": rgba}, indices=state["region"].astype("i")
        ).draw(shader)
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        shader.bind()
        for group, color, size in (
            (peak_ids(state, s), (1.0, 0.95, 0.62, 1.0), 11),
            (state["ids"], (0.0, 1.0, 0.45, 1.0), 7),
            (state["pins"], (0.84, 0.13, 1.0, 1.0), 8),
        ):
            if group:
                gpu.state.point_size_set(size)
                shader.uniform_float("color", color)
                batch_for_shader(shader, "POINTS", {"pos": pos[group].astype("f")}).draw(shader)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.blend_set(blend)
        gpu.state.depth_mask_set(write)
        gpu.state.depth_test_set(test)


def button(row, label, act):
    row.operator(Operate.bl_idname, text=label).action = act


def selection_rows(ui, c, s, preview):
    box = ui.box()
    chosen = picker.current(c)
    if chosen:
        item = chosen["item"]
        box.label(text=item["类型"] + " · " + item["名称"])
        suffix = f" · 另 {item['省略']} 点" if item["省略"] else ""
        row = box.row(align=True)
        row.label(text=f"橙色 {len(item['点号'])} 点" + suffix)
        button(row, "还原选区", "RESTORE")
        return
    if preview:
        box.prop(s, "windows")
        row = box.row(align=True)
        row.prop(s, "band", text="")
        button(row, "格纹选区", "BAND")
    row = box.row(align=True)
    row.prop(s, "index")
    button(row, "从剪贴板选点", "REPORT")


class BatchPanel(bpy.types.Panel):
    bl_label = "自适应批量推拉 · 毫米"
    bl_idname = "VIEW3D_PT_morpheion_agentkit_adaptive"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"
    bl_order = 1

    @classmethod
    def poll(cls, c):
        return c.mode == "OBJECT" and c.active_object is not None and c.active_object.type == "MESH"

    def draw(self, c):
        ui = self.layout
        s = c.window_manager.morpheion_agentkit_adaptive
        ui.prop(s, "source", expand=True)
        if s.source == "JSON":
            ui.prop(s, "pen")
        else:
            for key, label, action in (("controls", "取选点", "PICK"), ("pins", "锁选点", "PIN")):
                row = ui.split(factor=0.71, align=True)
                row.prop(s, key)
                button(row, label, action)
            if s.source == "NORMAL":
                ui.prop(s, "amount")
            else:
                ui.prop(s, "offset")
            ui.prop(s, "radius")
        row = ui.row(align=True)
        button(row, "联合试算", "TRY")
        if not valid(c):
            ui.label(text="预览保留原件，点号用逗号分隔")
            selection_rows(ui, c, s, False)
            return
        button(row, "清除", "CLEAR")
        state = _last
        info = state["info"]
        chosen = info["选择"]
        param = chosen["参数"]
        ui.separator()
        ui.prop(s, "layer", expand=True)
        ui.prop(s, "display", expand=True)
        if c.window_manager.morpheion_agentkit_scan.overlay != "NONE":
            ui.label(text="关闭求值面显示后可见", icon="INFO")
        if s.layer == "OLD" and "OLD" not in state["layers"]:
            ui.label(text="原笔无有效解，显示原面", icon="ERROR")
        ui.label(text="绿为控点，紫为保护，浅黄为峰点")
        if s.display == "RISK":
            ui.label(text="蓝 → 黄 → 红，红色代表超限")
        ui.label(
            text=f"{info['合格数']} / {len(info['试算'])} 组通过 · {param['半径']:.2f} mm · {param['叠加']}"
        )
        for label, row in (("原笔", info["原笔"]), ("试算", chosen)):
            if "折角差度" in row:
                ui.label(text=f"{label}    折角 {row['折角差度']:.2f}°    过冲 {100 * row['过冲比']:.1f}%")
        if chosen["增角度"] > 3:
            ui.label(text="增角超过 3°，复看邻面", icon="INFO")
        if state["reason"]:
            ui.label(
                text=state["reason"],
                icon="ERROR" if state["reason"] != "仅预览 · 当前求值网格" else "LOCKED",
            )
        row = ui.split(factor=0.61, align=True)
        row.prop(s, "peak", text="")
        button(row, "聚焦峰点", "FOCUS")
        row = ui.row(align=True)
        button(row, "复制报告", "COPY")
        if state["new"] is not None and s.layer == "NEW":
            button(row, "应用到独立件", "APPLY")
        selection_rows(ui, c, s, True)


def register():
    global _handler
    for cls in (Settings, Operate, BatchPanel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_adaptive = PointerProperty(type=Settings)
    bpy.app.handlers.load_pre.append(clear)
    bpy.app.handlers.load_pre.append(picker.clear)
    bpy.app.handlers.undo_pre.append(picker.clear)
    bpy.app.handlers.redo_pre.append(picker.clear)
    bpy.app.handlers.depsgraph_update_post.append(changed)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
    _handler = None
    clear()
    picker.clear()
    bpy.app.handlers.load_pre.remove(clear)
    bpy.app.handlers.load_pre.remove(picker.clear)
    bpy.app.handlers.undo_pre.remove(picker.clear)
    bpy.app.handlers.redo_pre.remove(picker.clear)
    bpy.app.handlers.depsgraph_update_post.remove(changed)
    del bpy.types.WindowManager.morpheion_agentkit_adaptive
    for cls in (BatchPanel, Operate, Settings):
        bpy.utils.unregister_class(cls)
