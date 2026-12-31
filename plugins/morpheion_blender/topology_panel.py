# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read-only edge overlays and opt-in independent static output for a selected mesh."""

from collections import defaultdict
import math

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
import numpy as np

from .adaptive_panel import parse_ids, redraw, selected
from .core import check, unit
from .density import compare_facets, FACET_LIMIT_MM
from .live import array, Frame, self_hits, tree
from .retopology import edit
from .routes import canonical
from .topology import Surface
from .workbench import fingerprint

_preview = None
_handler = None


@bpy.app.handlers.persistent
def clear(*_):
    global _preview
    _preview = None


@bpy.app.handlers.persistent
def invalidate(scene, dg):
    if _preview is not None and any(
        (u.is_updated_geometry or u.is_updated_transform)
        and isinstance(u.id, (bpy.types.Mesh, bpy.types.Object, bpy.types.Key))
        for u in dg.updates
    ):
        clear()


def refresh(self, c):
    clear()
    if c:
        redraw(c)


class Settings(bpy.types.PropertyGroup):
    mode: EnumProperty(
        name="操作",
        items=[(k, k, "") for k in ("细分", "环切", "切边", "三角化", "改线", "并面", "优化", "局部环切")],
        update=refresh,
    )
    region: EnumProperty(
        name="范围",
        items=[
            ("BRUSH", "点与半径", "沿网格边累积毫米距离"),
            ("FACES", "已选面", "编辑模式选面后切回物体模式"),
            ("ALL", "整件", ""),
        ],
        update=refresh,
    )
    index: IntProperty(name="点号", min=0, update=refresh)
    radius: FloatProperty(name="半径 mm", min=0.05, max=80, default=5, update=refresh)
    edge: StringProperty(name="端点", description="两个端点号，用逗号分隔。切边可给多对端点", update=refresh)
    forward: IntProperty(name="顺向步数", min=0, max=4096, default=3, update=refresh)
    backward: IntProperty(name="反向步数", min=0, max=4096, default=3, update=refresh)
    fraction: FloatProperty(name="切点比例", min=0.01, max=0.99, default=0.5, precision=3, update=refresh)
    barrier: StringProperty(name="止边", description="逗号分隔的端点对。抵达前停止", update=refresh)
    stop_tags: BoolProperty(name="止于材质或光滑界", default=True, update=refresh)
    stop_uv: BoolProperty(name="止于 UV 缝", default=False, update=refresh)
    keep_ring: BoolProperty(name="保面", default=True, update=refresh)
    protect: StringProperty(name="保护", description="原点号，用逗号分隔", update=refresh)
    kind: EnumProperty(
        name="插值",
        items=[
            ("FACET", "保面", "沿原 0–2 对角线"),
            ("LINEAR", "线性", "取边中点和面中心"),
            ("SMOOTH", "平滑", "平滑所选区域的内部"),
        ],
        update=refresh,
    )
    strength: FloatProperty(name="平滑", min=0.001, max=1.0, default=0.65, update=refresh)
    angle: FloatProperty(name="角下限 °", min=0, max=60, default=0.0, update=refresh)
    reverse: BoolProperty(name="另一方向", update=refresh)
    remap: BoolProperty(name="允许局部重铺 UV", update=refresh)
    layer: EnumProperty(name="对照", items=[("OLD", "原线", ""), ("NEW", "新线", "")], default="NEW")


def request(obj, s):
    d = obj.data
    op = dict(操作=s.mode)
    if s.mode in {"改线", "并面", "切边", "环切", "局部环切"}:
        ids = parse_ids(s.edge)
        check(ids and len(ids) % 2 == 0 and (len(ids) == 2 or s.mode == "切边"), "每条边用两个端点号")
        op["边"] = [ids[i : i + 2] for i in range(0, len(ids), 2)] if s.mode == "切边" else ids
    elif s.region == "BRUSH":
        op.update(定位=s.index, 半径=float(s.radius))
    elif s.region == "FACES":
        op["面"] = np.flatnonzero(array(d.polygons, "select", 1, "?")).tolist()
        check(op["面"], "请先选面再返回物体模式")
    else:
        op["全部"] = True
    if s.mode == "局部环切":
        stops = parse_ids(s.barrier) if s.barrier.strip() else []
        check(len(stops) % 2 == 0, "每个止边需要一对端点")
        op.update(
            两侧步数=[s.forward, s.backward],
            比例=float(s.fraction),
            止边=[stops[i : i + 2] for i in range(0, len(stops), 2)],
            止于组界=s.stop_tags,
            止于UV缝=s.stop_uv,
            保面=s.keep_ring,
            角下限=float(s.angle),
        )
    if s.mode == "细分":
        if s.kind == "SMOOTH":
            op["平滑"] = float(s.strength)
        else:
            op.update(保面=s.kind == "FACET", 角下限=float(s.angle))
    if s.mode in {"改线", "并面", "优化"}:
        op["重铺"] = bool(s.remap or not d.uv_layers.active)
    if s.mode == "改线":
        op["方向"] = -1 if s.reverse else 1
    if s.mode == "三角化":
        op["对角"] = int(s.reverse)
    if s.protect.strip():
        op["保护"] = parse_ids(s.protect)
    return op


def snapshot(c, obj):
    return (
        obj.as_pointer(),
        obj.data.as_pointer(),
        fingerprint(obj.data),
        np.asarray(obj.matrix_world).tobytes(),
        c.scene.as_pointer(),
        c.scene.unit_settings.scale_length,
    )


def cards(net, mask):
    edges = net.edges[np.unique(net.eid[mask[net.owner]])]
    ids, rev = np.unique(edges, return_inverse=True)
    return net.p[ids], rev.reshape(-1, 2).astype("i")


def preview(c, s, obj):
    check(not obj.modifiers, "含修改器的网格请在明确的无修改器副本上试算")
    check(obj.matrix_world.to_3x3().determinant() > 0, "请先在独立副本上应用负缩放")
    op = request(obj, s)
    frame = Frame(c)
    data = frame.evaluated(obj.name).data
    points = frame.surface(obj.name)["v"]
    check(
        len(points) == len(obj.data.vertices)
        and len(data.polygons) == len(obj.data.polygons)
        and np.array_equal(
            array(data.loops, "vertex_index", 1, "i"), array(obj.data.loops, "vertex_index", 1, "i")
        ),
        "求值面或点序已改变",
    )
    faces = [list(face.vertices) for face in data.polygons]
    sizes = np.fromiter(map(len, faces), int)
    check(len(sizes) and np.isin(sizes, (3, 4)).all(), "只接受三角面与四边面")
    if data.uv_layers.active:
        uv = array(data.uv_layers.active.uv, "vector", 2)
    else:
        tiles = math.ceil(math.sqrt(len(faces)))
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.9 + 0.05
        uv = np.vstack([(square[: len(f)] + [i % tiles, i // tiles]) / tiles for i, f in enumerate(faces)])
    material = array(data.polygons, "material_index", 1, "i").ravel()
    smooth = array(data.polygons, "use_smooth", 1, "?").ravel()
    net = Surface(points, faces, uv, material * 2 + smooth)
    edge_map = net.edge_ids(array(data.edges, "vertices", 2, "i").astype(int))
    check(len(edge_map) == len(net.edges), "存在游离边")
    marked = np.zeros(len(edge_map), bool)
    marked[edge_map] = array(data.edges, "use_seam", 1, "?").ravel()
    sharp = np.zeros_like(marked)
    sharp[edge_map] = array(data.edges, "use_edge_sharp", 1, "?").ravel()
    net.seam |= marked
    net.split |= sharp
    after, parent, path, rows = edit(net, [op])
    affected = np.bincount(parent, minlength=len(faces)) != 1
    if len(parent) == len(faces) and not affected.any():
        affected = np.asarray([f != g for f, g in zip(faces, after.faces)])
    return dict(
        obj=obj,
        stamp=snapshot(c, obj),
        op=op,
        before=net,
        triangles=frame.surface(obj.name)["f"],
        new=after,
        path=path,
        parent=parent,
        unit=frame.units,
        row=rows[0],
        marked=marked,
        sharp=sharp,
        OLD=cards(net, affected),
        NEW=cards(after, affected[parent]),
    )


def available(c):
    return (
        _preview is not None
        and c.mode == "OBJECT"
        and c.active_object
        and c.active_object.as_pointer() == _preview["stamp"][0]
        and c.scene.as_pointer() == _preview["stamp"][4]
        and c.scene.unit_settings.scale_length == _preview["unit"] / 1000
        and c.active_object.visible_get()
    )


def overlay():
    c = bpy.context
    if not c.region_data or not available(c):
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    layer = c.window_manager.morpheion_agentkit_topology.layer
    pts, edges = _preview[layer]
    if not len(edges):
        return
    region = c.region_data
    pos = pts / _preview["unit"]
    ray = np.asarray(region.view_matrix)[2, :3]
    if region.is_perspective:
        ray = unit(np.asarray(region.view_matrix.inverted().translation) - pos)
    pos = pos + ray * (
        max(0.003, _preview["row"]["旧点峰移mm"]) / _preview["unit"] + region.view_distance * 0.00015
    )
    test = gpu.state.depth_test_get()
    write = gpu.state.depth_mask_get()
    try:
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        sh.bind()
        sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        sh.uniform_float("lineWidth", 1.55)
        sh.uniform_float("color", (0.03, 0.87, 1.0, 1.0) if layer == "NEW" else (1.0, 0.52, 0.10, 1.0))
        batch_for_shader(sh, "LINES", {"pos": pos.astype("f")}, indices=edges).draw(sh)
    finally:
        gpu.state.depth_test_set(test)
        gpu.state.depth_mask_set(write)


def checked(c):
    check(available(c), "预览已过期，请重新试算")
    state = _preview
    obj = c.active_object
    check(
        state["stamp"] == snapshot(c, obj) and request(obj, c.window_manager.morpheion_agentkit_topology) == state["op"],
        "网格、选区或参数已变，请重新试算",
    )
    check(np.array_equal(Frame(c).surface(obj.name)["v"], state["before"].p), "求值网格已变，请重新试算")
    return state


def edge_marks(state, field):
    old, new = state["before"], state["new"]
    flags = state[field]
    keys = old.keys[flags]
    result = np.zeros(len(new.edges), bool)
    if len(keys):
        edges = new.edges
        before = edges[:, 1] < old.n
        a, b = edges[before].T
        result[before] = np.isin(a * old.n + b, keys)
        for j, e in enumerate(getattr(state["path"].steps[0], "cuts", ())):
            if flags[e]:
                u, v = old.edges[e]
                mid = old.n + j
                result[new.edge_ids([[u, mid], [v, mid]])] = True
    return result


def copy_mesh(c, state):
    old = state["obj"]
    net = state["new"]
    check(
        not old.data.shape_keys and not old.modifiers and not old.animation_data,
        "形态或动画对象只预览。请用座舱的原配方和控制迁移",
    )
    check(
        len(old.data.uv_layers) <= 1 and not old.data.color_attributes and not old.data.has_custom_normals,
        "多套 UV、颜色层或自定义法线对象只预览",
    )
    mesh = bpy.data.meshes.new("布线 · 静态网格")
    obj = None
    try:
        mesh.from_pydata((net.p / state["unit"]).tolist(), [], net.faces)
        mesh.update()
        check(not mesh.validate() and len(mesh.polygons) == len(net.faces), "重建时面连接改变")
        obj = bpy.data.objects.new(old.name + " · 布线", mesh)
        for slot in old.material_slots:
            mesh.materials.append(slot.material)
        mesh.polygons.foreach_set("material_index", (net.tags // 2).astype("i"))
        mesh.polygons.foreach_set("use_smooth", (net.tags % 2).astype("?"))
        if old.data.uv_layers.active:
            layer = mesh.uv_layers.new(name=old.data.uv_layers.active.name).uv
            layer.foreach_set("vector", net.uv.ravel())
            check(np.array_equal(array(layer, "vector", 2), net.uv), "写入 UV 与预览不符")
        order = net.edge_ids(array(mesh.edges, "vertices", 2, "i").astype(int))
        mesh.edges.foreach_set("use_seam", edge_marks(state, "marked")[order])
        mesh.edges.foreach_set("use_edge_sharp", edge_marks(state, "sharp")[order])
        groups = [{} for _ in old.vertex_groups]
        for point in old.data.vertices:
            for w in point.groups:
                groups[w.group][point.index] = w.weight
        for grp, weights in zip(old.vertex_groups, groups):
            group = obj.vertex_groups.new(name=grp.name)
            src = np.zeros(len(old.data.vertices))
            for i, v in weights.items():
                src[i] = v
            moved = state["path"].apply(src)
            grouped = defaultdict(list)
            for i in np.flatnonzero(moved):
                grouped[float(moved[i])].append(int(i))
            for value, ids in grouped.items():
                group.add(ids, value, "REPLACE")
            group.lock_weight = grp.lock_weight
        c.collection.objects.link(obj)
        c.view_layer.update()
        geom = Frame(c).surface(obj.name)
        check(np.max(abs(geom["v"] - net.p)) < 0.001, "新件回装点位超差")
        if state["op"].get("保面"):
            discrepancy = compare_facets(state["before"].p, state["triangles"], geom["v"], geom["f"])
            gap = discrepancy["双向峰差mm"]
            check(gap <= FACET_LIMIT_MM, f"保面副本形差 {gap:.6f} mm 超出 {FACET_LIMIT_MM} mm，未保留")
        check(not self_hits(geom, tree(geom)), "新件自交，未保留")
        obj.location.x = 1.12 * max(np.ptp(net.p[:, 0]), np.ptp(net.p, axis=0).max() * 0.25) / state["unit"]
        c.view_layer.update()
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise


class Operate(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_topology"
    bl_label = "布线预览"
    action: EnumProperty(items=[(k, k, "") for k in ("TRY", "CLEAR", "COPY", "VERT", "EDGE", "PIN")])

    def execute(self, c):
        global _preview
        try:
            s = c.window_manager.morpheion_agentkit_topology
            if self.action == "CLEAR":
                clear()
            elif self.action == "TRY":
                clear()
                _preview = preview(c, s, selected(c))
                s.layer = "NEW"
            elif self.action == "COPY":
                state = checked(c)
                c.window_manager.clipboard = canonical([state["op"]])
                self.report({"INFO"}, "已复制操作数组")
            else:
                obj = selected(c)
                check(not obj.modifiers, "请在无修改器的原网上选点")
                if self.action == "EDGE":
                    pairs = [tuple(e.vertices) for e in obj.data.edges if e.select]
                    check(
                        pairs and (len(pairs) == 1 or s.mode == "切边"),
                        "请在编辑模式选一条边后返回物体模式",
                    )
                    s.edge = ",".join(str(k) for e in pairs for k in e)
                else:
                    ids = np.flatnonzero(array(obj.data.vertices, "select", 1, "?"))
                    check(len(ids) > 0 and (len(ids) == 1 or self.action == "PIN"), "请先选点后返回物体模式")
                    if self.action == "PIN":
                        s.protect = ",".join(map(str, ids))
                    else:
                        s.index = int(ids[0])
            redraw(c)
            return {"FINISHED"}
        except (RuntimeError, ValueError, ReferenceError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Output(bpy.types.Operator):
    bl_idname = "object.morpheion_agentkit_topology_copy"
    bl_label = "生成静态副本"
    bl_description = "在右侧生成独立网格。复查点位与本件自交，保面时另查双向形差"
    bl_options = {"UNDO"}

    def execute(self, c):
        try:
            obj = copy_mesh(c, checked(c))
            clear()
            self.report({"INFO"}, "已生成 " + obj.name + "，Ctrl Z 可撤回")
            return {"FINISHED"}
        except (RuntimeError, ValueError, ReferenceError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_topology"
    bl_label = "拓扑与密度"
    bl_category = "布线"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        s = c.window_manager.morpheion_agentkit_topology
        ui = self.layout
        ui.use_property_split = False

        def button(row, title, action, icon="NONE"):
            row.operator(Operate.bl_idname, text=title, icon=icon).action = action

        ui.prop(s, "mode")
        if s.mode in {"环切", "局部环切", "切边", "改线", "并面"}:
            row = ui.row(align=True)
            row.prop(s, "edge")
            button(row, "读取", "EDGE")
        else:
            ui.prop(s, "region")
            if s.region == "BRUSH":
                row = ui.row(align=True)
                row.prop(s, "index")
                button(row, "读取", "VERT")
                ui.prop(s, "radius")
        if s.mode == "局部环切":
            row = ui.row(align=True)
            row.prop(s, "forward")
            row.prop(s, "backward")
            ui.prop(s, "fraction")
            ui.prop(s, "barrier")
            ui.prop(s, "stop_tags")
            ui.prop(s, "stop_uv")
            row = ui.row(align=True)
            row.prop(s, "keep_ring")
            row.prop(s, "angle")
        if s.mode == "细分":
            ui.prop(s, "kind")
            ui.prop(s, "strength" if s.kind == "SMOOTH" else "angle")
        if s.mode in {"改线", "三角化"}:
            ui.prop(s, "reverse")
        if s.mode in {"改线", "并面", "优化"}:
            ui.prop(s, "remap")
        row = ui.row(align=True)
        row.prop(s, "protect")
        button(row, "读取", "PIN")
        row = ui.row(align=True)
        button(row, "试算", "TRY", "MOD_WIREFRAME")
        button(row, "清除", "CLEAR", "X")
        if not available(c):
            ui.label(text="选点或选面后返回物体模式")
            ui.label(text="只读试算，不改原件")
            return
        ui.prop(s, "layer", expand=True)
        row = _preview["row"]
        box = ui.box()
        box.label(text=f"新增 {row['新增点']} 点 · 改 {row['改动原面数']} 面")
        a, b = row["区内最小角度"]
        box.label(text=f"最小角 {a:.1f}° → {b:.1f}°", icon="ERROR" if b < 15 and b < a else "NONE")
        box.label(text=f"旧点峰移 {row['旧点峰移mm']:.5f} mm")
        if row.get("线路"):
            route = row["线路"][0]
            a, b = route["两侧"]
            box.label(text=f"环点 {len(route['环点'])} · 连边 {route['连边数']}")
            box.label(text=f"顺 {a['追踪步数']} · {a['停止']} / 反 {b['追踪步数']} · {b['停止']}")
        if row.get("放弃切边数"):
            box.label(text=f"按角度舍去 {row['放弃切边数']} 条切边")
        if row.get("重铺对数"):
            box.label(text=f"局部重铺 {row['重铺对数']} 对 UV")
        button(ui, "复制操作", "COPY", "COPYDOWN")
        if c.active_object.data.shape_keys or c.active_object.animation_data:
            ui.label(text="含动作 · 用座舱迁移控制")
        else:
            ui.operator(Output.bl_idname, icon="DUPLICATE")
            ui.label(text="右侧独立静态件，可撤回")
            ui.label(text="仅活动 UV、材质、顶点组")


CLASSES = (Settings, Operate, Output, Panel)
HOOKS = (
    (bpy.app.handlers.depsgraph_update_post, invalidate),
    (bpy.app.handlers.load_pre, clear),
    (bpy.app.handlers.undo_pre, clear),
    (bpy.app.handlers.redo_pre, clear),
)


def register():
    global _handler
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_topology = PointerProperty(type=Settings)
    for hooks, fn in HOOKS:
        hooks.append(fn)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(overlay, (), "WINDOW", "POST_VIEW")


def unregister():
    global _handler
    clear()
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    for hooks, fn in HOOKS:
        if fn in hooks:
            hooks.remove(fn)
    del bpy.types.WindowManager.morpheion_agentkit_topology
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
