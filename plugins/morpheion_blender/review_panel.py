# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read-only overlays from an explicitly chosen transfer review. Never edit the source mesh."""

from . import json_io as json

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
import numpy as np

from . import packet, picker, section_review, peak as peak_data
from .adaptive_panel import redraw, selected
from .core import check, unit
from .live import Frame
from .review_data import edge_stamp, back_layer, retention_layer, checked, read_file, MAX_BYTES
from .surface_panel import key

_active = None
_handler = None
_hud = None


@bpy.app.handlers.persistent
def clear(*_):
    global _active
    _active = None


@bpy.app.handlers.persistent
def invalidate(scene, dg):
    if _active is None or picker.writing:
        return
    for change in dg.updates:
        if (change.is_updated_geometry or change.is_updated_transform) and isinstance(
            change.id, (bpy.types.Mesh, bpy.types.Object, bpy.types.Key)
        ):
            clear()
            return


def changed(self, c):
    clear()
    if c:
        redraw(c)


class Settings(bpy.types.PropertyGroup):
    xray: BoolProperty(name="透显被挡点", description="让被本件或邻件遮挡的回传点也可见", default=True)
    path: StringProperty(
        name="复查文件", description="选择座舱给出的定位文件", subtype="FILE_PATH", update=changed
    )
    layer: EnumProperty(
        name="叠层",
        items=[(k, k, "") for k in ("原面", "原线", "新线", "形差", "法向", "映射")],
        default="原面",
    )
    through: BoolProperty(name="透显线和读数", default=False)
    section: EnumProperty(
        name="截面", items=[(v, v, "") for v in ("双侧", "正向", "反向", "隐藏")], default="双侧"
    )
    view: EnumProperty(
        name="标记",
        items=[("ALL", "全部", ""), ("LOSS", "超差", ""), ("PIN", "保护", ""), ("NONE", "原面", "")],
        default="ALL",
    )


def identity(c):
    o = c.active_object
    return (key(c), o.data.as_pointer(), np.asarray(o.matrix_world).tobytes())


def current(c):
    if (
        _active is not None
        and c.active_object
        and c.active_object.type == "MESH"
        and c.mode == "OBJECT"
        and c.active_object.visible_get()
        and c.active_object.select_get()
        and _active["id"] == identity(c)
    ):
        return _active


def valid(c):
    state = current(c)
    check(state, "复查已过期，请选对应的网格与姿势")
    m = Frame(c).surface(c.active_object.name)
    check(packet.surface_id(m["v"], m["f"]) == state["stamp"], "网格或姿势已变，请重新载入")
    check(edge_stamp(m["e"]) == state["edges"], "多边形连边已变")
    return state


def load(c, record):
    global _active
    clear()
    raw = checked(record)
    obj = selected(c)
    check(not obj.modifiers, "请选无修改器的对应网格")
    frame = Frame(c)
    mesh = frame.surface(obj.name)
    check(len(obj.data.vertices) == len(mesh["v"]), "原点序与求值面不符")
    cfg = c.window_manager.morpheion_agentkit_review
    if raw["类型"] == "峰值":
        state = peak_data.layer(raw, mesh)
        if raw.get("动作绑定") and obj.get("控制样件") and raw["档位"] != "静止":
            from .recall_pose import setup, matches, signatures

            args, w, r, _, target = setup(c, raw)
            check(
                matches(args, w, r) and signatures(c, args[0]) == target,
                "当前控制或邻件已过期，请恢复对应姿势",
            )
        state["center"] /= frame.units
        state["radius"] /= frame.units
        cfg.layer = "原面"
    elif raw["类型"] == "截面":
        state = section_review.layer(raw, mesh)
        state["center"] /= frame.units
        state["radius"] /= frame.units
        cfg.section = "双侧"
    else:
        state = (retention_layer if raw["类型"] == "补点" else back_layer)(raw, mesh)
        p = mesh["v"]
        peak = state["peak"]
        # Distant controls in one stroke must not turn the close-up into
        # a view of the entire assembly. Size every jump by its local edges.
        e = mesh["e"]
        lengths = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        sizes = np.full(len(p), 0.01)
        for end in e.T:
            np.maximum.at(sizes, end, lengths)
        state.update(
            xyz=p / frame.units,
            center=p[peak] / frame.units,
            radius=sizes[peak] * 4 / frame.units,
            radii=sizes * 4 / frame.units,
            cursor=None,
        )
        c.window_manager.morpheion_agentkit_review.view = "ALL"
    expected = raw["连边摘要"]
    if raw["类型"] in ("峰值", "补点", "截面"):
        expected = expected[state["side"]]
    check(edge_stamp(mesh["e"]) == expected, "多边形连边已变，请重新复查")
    state.update(
        edges=expected,
        id=identity(c),
        stamp=packet.surface_id(mesh["v"], mesh["f"]),
        raw=raw,
        unit=frame.units,
    )
    _active = state
    return state


def focus(c, state, step=0):
    check(c.area and c.area.type == "VIEW_3D", "请在三维视口中聚焦")
    view = c.space_data.region_3d
    center, radius = state["center"], state["radius"]
    if step:
        choice = picker.current(c)
        check(
            choice
            and choice["item"] == state.get("selection")
            and state["raw"]["类型"] in ("回传", "补点"),
            "请先选择本次复查的一组标记",
        )
        ids = state["ids"][state["selection"]["类型"]]
        pos = state["cursor"]
        pos = ((pos + step) if pos is not None else (0 if step > 0 else -1)) % len(ids)
        k = ids[pos]
        center, radius = state["xyz"][k], state["radii"][k]
        state["cursor"] = pos
    elif "cursor" in state:
        state["cursor"] = None
    view.view_location = center
    view.view_distance = radius * 2.65
    view.view_perspective = "ORTHO"


def select_points(c, state, kind):
    ids = state["ids"][kind]
    check(len(ids), "当前点组为空")
    info = packet.ticket(kind, kind, state["stamp"], ids[:1024].tolist(), max(0, len(ids) - 1024))
    picker.operate(c, None, "REVIEW", info)
    state.update(selection=info, cursor=None)
    return info


def offset(region, xyz, distance):
    ray = np.asarray(region.view_matrix)[2, :3]
    if region.is_perspective:
        ray = unit(np.asarray(region.view_matrix.inverted().translation) - xyz)
    return (xyz + ray * distance).astype("f")


def draw_marks(c, state):
    import gpu
    from gpu_extras.batch import batch_for_shader

    layer = c.window_manager.morpheion_agentkit_review.view
    if layer == "NONE":
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    def dots(kind, size, color):
        ids = state["ids"][kind] if isinstance(kind, str) else kind
        if not len(ids):
            return
        xyz = state["xyz"][ids]
        pos = offset(c.region_data, xyz, max(0.003 / state["unit"], 0.0007 * c.region_data.view_distance))
        gpu.state.point_size_set(size)
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, "POINTS", {"pos": pos}).draw(shader)

    retained = state["raw"]["类型"] == "补点"
    if retained and layer == "ALL":
        coords = offset(
            c.region_data,
            state["xyz"][state["lines"]].reshape(-1, 3),
            max(0.001 / state["unit"], 0.0002 * c.region_data.view_distance),
        )
        shader.bind()
        shader.uniform_float("color", (0.02, 0.05, 0.12, 1.0))
        batch_for_shader(shader, "LINES", {"pos": coords}).draw(shader)
    selected = picker.current(c)
    if selected and selected["item"] == state.get("selection"):
        if state["cursor"] is not None:
            k = state["ids"][selected["item"]["类型"]][state["cursor"]]
            dots([k], 25, (1.0, 1.0, 1.0, 1.0))
        dots(selected["item"]["点号"], 19, (1.0, 0.24, 0.018, 1.0))
    if retained:
        dots([state["peak"]], 18, (1.0, 1.0, 1.0, 1.0))
        dots("必留中点", 11, (1.0, 0.06, 0.16, 1.0))
        dots("过渡中点", 10, (0.0, 0.75, 1.0, 1.0))
        return
    if layer in ("ALL", "LOSS"):
        dots("回传峰点", 16, (1.0, 1.0, 1.0, 1.0))
        dots("回传超差", 7, (1.0, 0.05, 0.03, 1.0))
        dots("回传峰点", 10, (0.95, 0.02, 0.45, 1.0))
    if layer in ("ALL", "PIN"):
        dots("回传保护", 11, (0.06, 1.0, 0.23, 1.0))
        dots("保护失准", 8, (1.0, 0.65, 0.01, 1.0))


def palette(x):
    scale = np.array(
        [
            [0.05, 0.15, 0.94, 1.0],
            [0.01, 0.8, 0.97, 1.0],
            [0.96, 0.84, 0.04, 1.0],
            [1.0, 0.04, 0.015, 1.0],
        ]
    )
    t = np.clip(x, 0, 1) * 3
    index = np.minimum(t.astype(int), 2)
    return (scale[index] + (scale[index + 1] - scale[index]) * (t - index)[:, None]).astype("f")


def draw_peak(c, state):
    import gpu
    from gpu_extras.batch import batch_for_shader

    kind = c.window_manager.morpheion_agentkit_review.layer
    if kind == "原面":
        return

    pixel = 2.0 / (max(c.region.width, 1) * max(abs(c.region_data.window_matrix[0][0]), 1e-9))
    if c.region_data.is_perspective:
        pixel *= c.region_data.view_distance

    def position(x):
        return offset(
            c.region_data,
            x / state["unit"],
            max(0.002 / state["unit"], (0.9 if kind in ("原线", "新线") else 2.2) * pixel),
        )

    data = state["data"][kind]
    if kind in ("原线", "新线"):
        coords, indices = data
        sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        sh.bind()
        sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        sh.uniform_float("lineWidth", 1.55)
        sh.uniform_float("color", (1.0, 0.38, 0.06, 1) if kind == "原线" else (0.01, 0.76, 1, 1))
        batch_for_shader(sh, "LINES", {"pos": position(coords)}, indices=indices).draw(sh)
    elif len(data):
        sh = gpu.shader.from_builtin("SMOOTH_COLOR")
        sh.bind()
        color = palette(data[:, 3] / max(1e-20, state["raw"]["窗内峰值"][kind]))
        gpu.state.point_size_set(6.0 if kind == "形差" else 8.0)
        batch_for_shader(sh, "POINTS", {"pos": position(data[:, :3]), "color": color}).draw(sh)
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    sh.bind()
    mid = position(np.asarray([state["raw"]["峰位mm"]]))
    for size, color in ((13.0, (1.0, 1.0, 1.0, 1.0)), (8.0, (0.91, 0.0, 0.43, 1.0))):
        gpu.state.point_size_set(size)
        sh.uniform_float("color", color)
        batch_for_shader(sh, "POINTS", {"pos": mid}).draw(sh)


def legend():
    c = bpy.context
    state = current(c)
    if state and c.region_data and state["raw"]["类型"] == "峰值":
        from .peak_hud import draw

        draw(c, state, palette)
    elif state and c.region_data and state["raw"]["类型"] == "截面":
        section_review.graph(c, state)


def overlay():
    c = bpy.context
    state = current(c)
    if not state or not c.region_data:
        return
    import gpu

    old = gpu.state.depth_test_get()
    mask = gpu.state.depth_mask_get()
    try:
        cfg = c.window_manager.morpheion_agentkit_review
        is_pose = state["raw"]["类型"] == "峰值"
        through = cfg.through if is_pose else cfg.xray
        gpu.state.depth_test_set("NONE" if through else "LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        if state["raw"]["类型"] == "截面":
            section_review.draw(c, state, offset)
        else:
            (draw_peak if is_pose else draw_marks)(c, state)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.depth_mask_set(mask)
        gpu.state.depth_test_set(old)


class Operate(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_review"
    bl_label = "迁移复查"
    action: EnumProperty(
        items=[
            (k, k, "")
            for k in (
                "LOAD",
                "PASTE",
                "CLEAR",
                "FOCUS",
                "PREVIOUS",
                "NEXT",
                "RESTORE",
                "动作峰点",
                "截面测站",
                "中断止边",
                "折返面点",
                "回传峰点",
                "必留中点",
                "过渡中点",
                "回传超差",
                "回传保护",
                "保护失准",
            )
        ]
    )

    def execute(self, c):
        try:
            s = c.window_manager.morpheion_agentkit_review
            if self.action == "CLEAR":
                clear()
            elif self.action == "RESTORE":
                picker.operate(c, None, "RESTORE")
            elif self.action == "LOAD":
                clear()
                load(c, read_file(bpy.path.abspath(s.path)))
            elif self.action == "PASTE":
                clear()
                text = c.window_manager.clipboard
                check(0 < len(text) <= MAX_BYTES, "请先复制复查 JSON 全文")
                load(c, json.loads(text))
            else:
                state = valid(c)
                if self.action in ("FOCUS", "PREVIOUS", "NEXT"):
                    focus(c, state, {"FOCUS": 0, "PREVIOUS": -1, "NEXT": 1}[self.action])
                else:
                    data = select_points(c, state, self.action)
                    if data["省略"]:
                        self.report({"WARNING"}, f"已选 1024 点，另有 {data['省略']} 点在叠层显示")
            redraw(c)
            return {"FINISHED"}
        except (OSError, ValueError, RuntimeError, ReferenceError, TypeError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Pose(bpy.types.Operator):
    bl_idname = "object.morpheion_agentkit_peak_pose"
    bl_label = "复现或还原记录姿势"
    bl_description = "只在静止试件与记录档之间切换。整组校验失败会回到之前的控制值"
    bl_options = {"UNDO"}
    restore: BoolProperty(default=False)

    def execute(self, c):
        from .recall_pose import switch

        try:
            cfg = c.window_manager.morpheion_agentkit_review
            doc = read_file(bpy.path.abspath(cfg.path))
            record = checked(doc)
            clear()
            switch(c, record, self.restore, clear if self.restore else lambda: load(c, doc))
            redraw(c)
            return {"FINISHED"}
        except (
            OSError,
            ValueError,
            RuntimeError,
            ReferenceError,
            TypeError,
            KeyError,
            IndexError,
        ) as exc:
            clear()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


def pose_buttons(c, ui):
    if c.active_object and c.active_object.get("控制样件") and c.window_manager.morpheion_agentkit_review.path:
        row = ui.row(align=True)
        row.operator(Pose.bl_idname, text="复现姿势").restore = False
        row.operator(Pose.bl_idname, text="回到静止").restore = True


def button(row, label, action):
    row.operator(Operate.bl_idname, text=label).action = action


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_review"
    bl_label = "截面、回传与动作峰值"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "迁移复查"

    def draw(self, c):
        s = c.window_manager.morpheion_agentkit_review
        ui = self.layout
        ui.prop(s, "path", text="")
        row = ui.row(align=True)
        button(row, "载入", "LOAD")
        button(row, "粘贴", "PASTE")
        button(row, "清除", "CLEAR")
        state = current(c)
        if not state:
            ui.label(text="选中对应网格，载入定位文件")
            pose_buttons(c, ui)
            if picker.current(c):
                button(ui, "还原选区", "RESTORE")
            return
        info = ui.box()
        info.label(text=state["side"] + " · " + state["raw"]["部件"])
        if state["raw"]["类型"] == "截面":
            section_review.panel(ui, info, s, state, button)
            return
        record = state["raw"]
        if record["类型"] == "峰值":
            info.label(text=f"{record['档位']} · {record['项目']}峰位")
            vals = record["窗内峰值"]
            info.label(text=f"形差 {vals['形差']:.5g} mm")
            info.label(text=f"法向 {vals['法向']:.5g}°")
            info.label(text=f"映射 {vals['映射']:.5g} mm")
            for items in (("原面", "原线", "新线"), ("形差", "法向", "映射")):
                row = ui.row(align=True)
                for layer in items:
                    row.prop_enum(s, "layer", layer)
            row = ui.row(align=True)
            button(row, "聚焦", "FOCUS")
            button(row, "选定位点", "动作峰点")
            button(ui, "还原选区", "RESTORE")
            ui.prop(s, "through")
            ui.label(text="蓝到红 · 零至各项窗内峰值")
            ui.label(text=f"当前定位点 {state['peak']} · 紫红标峰位")
            if record.get("动作绑定") and record["档位"] != "静止":
                pose_buttons(c, ui)
            if s.layer in peak_data.METRICS and not len(state["data"][s.layer]):
                ui.label(text="窗内没有该项采样", icon="INFO")
            if record.get("法向缺测"):
                ui.label(text="窗内法向存在缺测", icon="ERROR")
            return
        info.label(text=f"峰差 {state['gap']:.6g} mm")
        info.label(text=f"限差 {state['tol']:.6g} mm")
        ids = state["ids"]
        retained = state["raw"]["类型"] == "补点"
        if retained:
            info.label(text=f"区内最小角 {state['angle']:.3f}°")
            if "加密层数" in record:
                info.label(text=f"多级加密 · {record['加密层数']} 层")
            info.label(text=f"必留 {len(ids['必留中点'])} · 过渡 {len(ids['过渡中点'])}")
            row = ui.row(align=True)
            row.prop_enum(s, "view", "ALL", text="布线与点")
            row.prop_enum(s, "view", "LOSS", text="点")
            row.prop_enum(s, "view", "NONE", text="原面")
            button(ui, "聚焦补点" if "加密层数" in record else "聚焦必留峰点", "FOCUS")
            for key, label in (("必留中点", "选必留点 · 红"), ("过渡中点", "选过渡点 · 青")):
                row = ui.row()
                row.enabled = bool(len(ids[key]))
                button(row, label, key)
        else:
            info.label(
                text=f"超差 {len(ids['回传超差'])} · 保护 {len(ids['回传保护'])} · 失准 {len(ids['保护失准'])}"
            )
            ui.prop(s, "view", expand=True)
            row = ui.row(align=True)
            button(row, "聚焦峰点", "FOCUS")
            button(row, "选峰点", "回传峰点")
            for name, label in (
                ("回传超差", "选超差点 · 红"),
                ("回传保护", "选保护点 · 绿"),
                ("保护失准", "选失准保护点 · 黄"),
            ):
                row = ui.row()
                row.enabled = len(ids[name]) > 0
                button(row, label, name)
        button(ui, "还原选区", "RESTORE")
        ui.prop(s, "xray")
        selected = picker.current(c)
        if selected and selected["item"] == state.get("selection"):
            item = selected["item"]
            group = ids[item["类型"]]
            pos = state["cursor"]
            if pos is None:
                ui.label(text=f"已选 {item['类型']} · {len(item['点号'])} / {len(group)}")
            else:
                ui.label(text=f"{item['类型']} {pos + 1}/{len(group)} · 点 {group[pos]}")
            row = ui.row(align=True)
            button(row, "上一点", "PREVIOUS")
            button(row, "下一点", "NEXT")
        ui.label(text="白框为峰点，橙色为选中点" if retained else "紫红为峰点，橙色为选中点")


CLASSES = (Settings, Operate, Pose, Panel)
HOOKS = (
    (bpy.app.handlers.depsgraph_update_post, invalidate),
    (bpy.app.handlers.load_pre, clear),
    (bpy.app.handlers.undo_pre, clear),
    (bpy.app.handlers.redo_pre, clear),
)


def register():
    global _handler, _hud
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_review = PointerProperty(type=Settings)
    for hooks, fn in HOOKS:
        hooks.append(fn)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(overlay, (), "WINDOW", "POST_VIEW")
        _hud = bpy.types.SpaceView3D.draw_handler_add(legend, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handler, _hud
    clear()
    if _hud is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_hud, "WINDOW")
        _hud = None
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    for hooks, fn in HOOKS:
        if fn in hooks:
            hooks.remove(fn)
    del bpy.types.WindowManager.morpheion_agentkit_review
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
