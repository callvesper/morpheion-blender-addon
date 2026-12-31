# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Scene-local candidate shelf. Reads only an explicitly chosen file or the selected rest faces."""

from . import json_io as json
from pathlib import Path

import bpy
import numpy as np
from bpy.props import (
    CollectionProperty,
    EnumProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .core import check
from .live import array
from .pose import stamp
from .routes import canonical
from .stock import (
    KINDS,
    SIDES,
    decode,
    fit,
    flip,
    localize,
    preview,
    split_concave,
    unpack_library,
)
from .workbench import create

MAX_BYTES = 24 * 1024 * 1024


class Entry(bpy.types.PropertyGroup):
    title: StringProperty()
    payload: StringProperty(options={"HIDDEN"})
    key: StringProperty()
    kind: StringProperty()


def select_kind(s, _):
    if 0 <= s.index < len(s.parts) and s.parts[s.index].kind in KINDS:
        s.kind = s.parts[s.index].kind


def factors(s):
    # RNA stores limits as float32.
    return np.clip(s.scale, 0.8, 1.2).tolist()


class Shelf(bpy.types.PropertyGroup):
    parts: CollectionProperty(type=Entry)
    index: IntProperty(min=0, update=select_kind)
    label: StringProperty(name="名称", default="自然型", maxlen=42)
    kind: EnumProperty(name="类别", items=[(k, k, "") for k in KINDS])
    side: EnumProperty(name="侧别", items=[(k, k, "") for k in SIDES])
    scale: FloatVectorProperty(name="局部 XYZ", default=(1.0, 1.0, 1.0), min=0.8, max=1.2, precision=3)
    band: IntProperty(name="过渡圈", default=6, min=1, max=64)


def current(s):
    check(0 <= s.index < len(s.parts), "请先选择候选")
    entry = s.parts[s.index]
    part = json.loads(entry.payload)
    check(part["摘要"] == entry.key, "候选记录不符")
    return part


def validate(part):
    from .continuity import self_crossings

    mesh = decode(part)
    issue = self_crossings(mesh, limit=1)
    n = issue["严格相穿对"]
    check(n == 0, f"{part['名称']} 有 {n} 对非邻接三角形相穿，未加入候选。请先检查原件。")
    return mesh


def store(s, part):
    mesh = validate(part)
    payload = canonical(part)
    check(len(payload.encode()) <= MAX_BYTES, "候选超过 24 MiB")
    s.kind = part["类别"]
    for i, item in enumerate(s.parts):
        if item.key == part["摘要"]:
            s.index = i
            return
    item = s.parts.add()
    item.title = f"{part['类别']} · {part['名称']} · {len(mesh['v'])} 点 · 环 {len(part['接口'])}"
    item.kind = part["类别"]
    item.key = part["摘要"]
    item.payload = payload
    s.index = len(s.parts) - 1


def import_data(s, data):
    # If any entry fails, keep the old shelf, selection and kind intact.
    count, index, kind = len(s.parts), s.index, s.kind
    try:
        for part in unpack_library(data):
            store(s, part)
    except BaseException:
        while len(s.parts) > count:
            s.parts.remove(len(s.parts) - 1)
        s.index = index
        s.kind = kind
        raise
    return len(s.parts) - count


def selection(c, kind, side, label, repairs=None):
    ob = c.active_object
    check(
        ob and ob.type == "MESH" and ob.select_get() and c.mode == "OBJECT",
        "请在编辑模式选面，再回到对象模式",
    )
    data = ob.data
    rows = [p for p in data.polygons if p.select and not p.hide]
    check(rows and all(p.loop_total in (3, 4) for p in rows), "请选连续的三角面或四边面")
    ids = np.unique(np.concatenate([np.asarray(row.vertices) for row in rows]))
    check(len(ids) <= 250000, "选区超过 25 万点")
    dest = np.full(len(data.vertices), -1, int)
    dest[ids] = np.arange(len(ids))
    f = [dest[list(p.vertices)].tolist() for p in rows]
    xyz = array(data.vertices, "co", 3).astype(float)
    mat = np.array(ob.matrix_world)
    unit = 1000 * c.scene.unit_settings.scale_length
    det = np.linalg.det(mat[:3, :3])
    check(abs(det) > 1.0e-12 and unit > 0, "物体变换无效")
    p = (xyz[ids] @ mat[:3, :3].T + mat[:3, 3]) * unit
    layer = data.uv_layers.active
    uv = array(layer.uv, "vector", 2) if layer else None
    corner = (
        uv[np.concatenate([np.arange(r.loop_start, r.loop_start + r.loop_total) for r in rows])]
        if layer
        else None
    )
    if repairs is not None:
        # Loop triangles are Blender's current tessellation. Read them only when needed.
        lookup = {}

        def triangles(i):
            if not lookup:
                data.calc_loop_triangles()
                wanted = {r.index: r.loop_start for r in rows if r.loop_total == 4}
                for t in data.loop_triangles:
                    pid = t.polygon_index
                    if pid in wanted:
                        lookup.setdefault(pid, []).append([k - wanted[pid] for k in t.loops])
            return lookup.get(rows[i].index, [])

        f, corner, splits = split_concave(p, f, corner, triangles)
        repairs.extend(rows[i].index for i in splits)
    if det < 0:
        f, corner = flip(f, corner)
    params = dict(类别=kind, 名称=label, 侧别=side)
    source = stamp([p.tolist(), f, params])
    part, mesh, basis, _ = localize(p, f, [[0, len(f), "选面"]], corner, params, source)
    return part, mesh, basis, ids, xyz, mat, unit, uv


def select(c, obj):
    c.view_layer.update()
    check(obj.name in c.view_layer.objects, "目标集合在当前视层不可见")
    for ob in c.selected_objects:
        ob.select_set(False)
    obj.select_set(True)
    c.view_layer.objects.active = obj


def show(c, s, part):
    group = create(c, preview(part, s.side, factors(s)))
    try:
        ob = next(iter(group.parts.values()))
        ob.location = c.scene.cursor.location
        ob.vertex_groups.new(name="接口环").add(part["接口"], 1.0, "REPLACE")
        ob["通用件摘要"] = part["摘要"]
        select(c, ob)
    except BaseException:
        group.clear()
        raise


def trial(c, s, part):
    source = c.active_object
    port, mesh, basis, ids, xyz, mat, unit, uv = selection(c, s.kind, s.side, "接口")
    points, report = fit(part, port, mesh, dict(比例=factors(s), 过渡圈=s.band))
    xyz[ids] += (points - mesh["v"]) @ basis.T @ np.linalg.inv(mat[:3, :3]).T / unit
    name = "试装 · " + part["名称"]
    data = bpy.data.meshes.new(name)
    ob = None
    try:
        # Unposed inspection copy. Never share key data, drivers or materials with a source object.
        data.from_pydata(xyz.tolist(), [], [tuple(p.vertices) for p in source.data.polygons])
        data.update()
        check(
            not data.validate() and np.array_equal(array(data.vertices, "co", 3), xyz.astype("f")),
            "试装回装误差",
        )
        data.polygons.foreach_set("use_smooth", array(source.data.polygons, "use_smooth", 1, bool).ravel())
        if uv is not None:
            layer = data.uv_layers.new(name=source.data.uv_layers.active.name)
            layer.uv.foreach_set("vector", uv.ravel())
            check(np.array_equal(uv, array(layer.uv, "vector", 2)), "试装 UV 变化")
        ob = bpy.data.objects.new(name, data)
        c.collection.objects.link(ob)
        ob.matrix_world = source.matrix_world.copy()
        # Separate the copy from the original by a world-space extent.
        ob.location.x += float(np.ptp(xyz @ mat[0, :3])) + 10.0 / unit
        ob.vertex_groups.new(name="接口环").add(ids[port["接口"]].tolist(), 1.0, "REPLACE")
        ob["试装核对"] = canonical(report)
        select(c, ob)
    except BaseException:
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)
        if not data.users:
            bpy.data.meshes.remove(data)
        raise
    return report


class Candidates(bpy.types.UIList):
    bl_idname = "MORPHEION_AGENTKIT_UL_stock"

    def draw_item(
        self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0
    ):
        layout.label(text=item.title, icon="MESH_DATA")


class Use(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_stock"
    bl_label = "通用件"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            ("CAPTURE", "从选面提取", "在静止网格中提取带一个开口的连续选面"),
            ("SPLIT", "按原剖分提取", "遇到单内凹角时沿实际对角线拆面。仅影响候选，拆面后须按同布线试装"),
            ("VIEW", "游标预览", "按选定侧别与比例在游标处独立放置"),
            ("FIT", "试装副本", "把候选套入所选同拓扑区域，在旁边建立静态副本"),
            ("REMOVE", "移出候选", "只移出当前场景列表"),
        ]
    )

    @classmethod
    def poll(cls, c):
        return c.mode == "OBJECT"

    def execute(self, c):
        s = c.scene.morpheion_agentkit_stock
        try:
            if self.action == "CAPTURE":
                store(s, selection(c, s.kind, s.side, s.label)[0])
            elif self.action == "SPLIT":
                repairs = []
                part = selection(c, s.kind, s.side, s.label, repairs)[0]
                store(s, part)
                detail = "，原面号 " + str(repairs[:8]) if repairs else ""
                self.report({"INFO"}, f"候选拆分 {len(repairs)} 面，原件保持不变" + detail)
            elif self.action == "VIEW":
                show(c, s, current(s))
            elif self.action == "FIT":
                report = trial(c, s, current(s))
                self.report({"INFO"}, f"静态副本，峰移 {report['峰移mm']:.3f} mm，接口固定")
            else:
                check(0 <= s.index < len(s.parts), "未选候选")
                s.parts.remove(s.index)
                s.index = max(0, min(len(s.parts) - 1, s.index))
                select_kind(s, c)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class File(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_stock_file"
    bl_label = "候选 JSON"
    bl_options = {"UNDO"}
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    action: EnumProperty(
        items=[("ADD", "加入候选", "读取单件或整库 JSON"), ("SAVE", "导出候选", "仅新文件")]
    )

    def invoke(self, c, event):
        c.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, c):
        s = c.scene.morpheion_agentkit_stock
        try:
            path = Path(bpy.path.abspath(self.filepath))
            check(path.suffix.lower() == ".json" and not path.is_symlink(), "请选择通用件 JSON 文件")
            if self.action == "ADD":
                check(path.is_file(), "找不到候选文件")
                with path.open("rb") as stream:
                    data = stream.read(MAX_BYTES + 1)
                check(len(data) <= MAX_BYTES, "候选超过 24 MiB")
                added = import_data(s, json.loads(data))
                self.report({"INFO"}, f"已加入 {added} 件，同一候选只保留一份")
            else:
                value = current(s)
                decode(value)
                with path.open("x", encoding="utf-8") as stream:
                    stream.write(canonical(value))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_stock"
    bl_label = "通用件候选"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "通用件"

    def draw(self, c):
        ui = self.layout
        s = c.scene.morpheion_agentkit_stock
        if c.active_object and c.active_object.type == "MESH" and c.active_object.find_armature():
            ui.label(text="选面仅取静态。带绑定用 stock bound",icon="INFO")
        row = ui.row(align=True)
        row.prop(s, "kind", text="")
        row.prop(s, "side", text="")
        ui.prop(s, "label")
        row = ui.row(align=True)
        row.operator(Use.bl_idname, text="选面提取", icon="FACESEL").action = "CAPTURE"
        row.operator(File.bl_idname, text="读入", icon="IMPORT").action = "ADD"
        ui.template_list(Candidates.bl_idname, "", s, "parts", s, "index", rows=3, maxrows=6)
        row = ui.row(align=True)
        row.enabled = bool(s.parts)
        row.operator(File.bl_idname, text="导出", icon="EXPORT").action = "SAVE"
        row.operator(Use.bl_idname, text="移出", icon="X").action = "REMOVE"
        ui.prop(s, "scale")
        ui.prop(s, "band")
        row = ui.row(align=True)
        row.enabled = bool(s.parts)
        row.operator(Use.bl_idname, text="游标预览", icon="HIDE_OFF").action = "VIEW"
        row.operator(Use.bl_idname, text="试装副本", icon="DUPLICATE").action = "FIT"
        ui.label(text="编辑模式选面，切回对象模式")
        ui.label(text="静止网格 · 单接口 · 试装需同拓扑")
        ui.label(text="副本保留活动 UV，不带绑定与形态键")
        ui.separator()
        ui.operator(Use.bl_idname, text="按原剖分提取", icon="MOD_TRIANGULATE").action = "SPLIT"
        ui.label(text="仅拆内凹面 · 接口与坐标不变")


CLASSES = (Entry, Shelf, Candidates, Use, File, Panel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.morpheion_agentkit_stock = PointerProperty(type=Shelf)


def unregister():
    del bpy.types.Scene.morpheion_agentkit_stock
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
