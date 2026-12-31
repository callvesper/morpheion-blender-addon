# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Build, adjust and place explicitly selected mesh ornaments."""

from . import json_io as json
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)

from . import orn_mesh as link
from .core import check
from .lock_guard import evaluated
from .lock_panel import select
from .orn_mount import Mounts, arrange
from .routes import canonical


def load(c, spec):
    if type(spec) is dict and "原组" in spec:
        from .orn_stack import stack

        spec, _ = stack(spec)
    if type(spec) is dict and "线形" in spec:
        from .orn_path import along

        spec = along(spec)
    if type(spec) is dict and "球组" in spec:
        from .orn_route import route

        spec, _ = route(spec)
    if type(spec) is dict and "模板" in spec:
        spec = arrange(spec)
    obj, guide = link.build(c, spec)
    select(c, obj)
    return obj, guide


def place(c, shift, scale, turn):
    item, guide = link.pair(c)
    remain = [o for o in c.selected_objects if o not in (item, guide)]
    check(len(remain) == 1 and remain[0].type == "MESH", "请另选承载网格，末选饰组")
    surface = remain[0]
    check(not surface.modifiers, "请先在承载副本上应用修改器以固定面序")
    m = surface.data
    ids = [p.index for p in m.polygons if p.select]
    check(
        1 <= len(ids) <= 4096 and all(len(m.polygons[j].vertices) == 3 for j in ids),
        "在承载网格选择 1–4096 张三角面",
    )
    unit = c.scene.unit_settings.scale_length * 1000.0
    p, tri = evaluated(surface, c.evaluated_depsgraph_get(), unit)
    faces = {q.polygon_index: q.index for q in m.loop_triangles}
    check(all(list(m.polygons[n].vertices) == tri[faces[n]].tolist() for n in ids), "承载三角面顺序变化")
    anchors = [
        dict(
            编号=str(i + 1),
            面=faces[n],
            重心=[1.0 / 3] * 3,
            局部偏移mm=[0.0, 0.0, shift],
            比例=scale,
            转角度=turn,
        )
        for i, n in enumerate(ids)
    ]
    seats = Mounts(p, tri, anchors)
    return load(c, seats.stamp(link.read(c)))


def animated_copy(c, run, *, replacement=None):
    """Only mutate new local datablocks. Preserve frame, selection and original mesh."""
    import numpy as np

    from .orn_float import separation
    from .orn_motion import animate
    from .orn_rig import from_joints
    from .orn_swing import sample as swing_sample

    source, _ = link.pair(c)
    raw = link.read(c) if replacement is None else replacement
    group = link.Assembly(raw)
    seq, report = animate(group, run)
    scene = c.scene
    check(
        scene.render.fps == report["帧率"] and scene.render.fps_base == 1.0, "请先让当前工程帧率与动作一致"
    )
    check(np.array_equal(np.array(source.matrix_world), np.eye(4)), "联动副本需要原位配方")
    old = (scene.frame_current, scene.frame_subframe)
    selected = list(c.selected_objects)
    active = c.active_object
    pair = rig = None
    try:
        pair = link.build(c, raw, materials=dict(zip(group.slots, source.data.materials, strict=True)))
        item, control = pair
        rig = from_joints(c, pair, group, run)
        unit = scene.unit_settings.scale_length * 1000.0
        edges = link.array(item.data.edges, "vertices", 2, "i")
        from .orn_lace import EdgeAudit

        audit = EdgeAudit(group, edges, report["绑定"])
        for tick in range(len(seq) * 2 - 1):
            i, half = divmod(tick, 2)
            scene.frame_set(i + 1, subframe=half * 0.5)
            p, f = evaluated(item, c.evaluated_depsgraph_get(), unit)
            try:
                if not half:
                    check(np.max(abs(p - seq[i])) < 0.001, "骨架回读不同")
                audit.add(p)
                link.inspect(group, p, f, isolate=report["隔离层对"], single=bool(audit.limits))
                link.contacts(group, p, f, report["连接"])
                separation(group, p, report["留空"])
                swing_sample(rig, run, c.evaluated_depsgraph_get(), unit, tick)
            except ValueError as exc:
                raise ValueError(f"第 {i + 1 + half * 0.5} 帧 {exc}") from exc
        rig["饰组联动"] = canonical(run)
        select(c, item)
        return item, rig, len(seq)
    except Exception:
        if rig:
            data = rig.data
            action = rig.animation_data.action
            bpy.data.objects.remove(rig, do_unlink=True)
            bpy.data.armatures.remove(data)
            bpy.data.actions.remove(action)
        if pair:
            for obj in pair:
                m = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(m)
        for obj in selected:
            obj.select_set(True)
        c.view_layer.objects.active = active
        raise
    finally:
        scene.frame_set(old[0], subframe=old[1])


def touching(c):
    import numpy as np

    from .lock_guard import tree

    obj, guide = link.pair(c)
    other = [o for o in c.selected_objects if o not in (obj, guide)]
    check(len(other) == 1 and other[0].type == "MESH", "另选一张承载网格，以饰组为活动件")
    group = link.Assembly(json.loads(obj[link.SOURCE]))
    check(obj[link.CHECK] == link.status(obj), "饰组网格已改动")
    dg = c.evaluated_depsgraph_get()
    unit = c.scene.unit_settings.scale_length * 1000.0
    p, f = evaluated(obj, dg, unit)
    q, g = evaluated(other[0], dg, unit)
    check(
        len(g) > 0
        and len(p) == group.n
        and len(f) == sum(v.triangles for v in group.parts.values())
        and np.array_equal(
            link.array(obj.data.loops, "vertex_index", 1, "i"),
            link.array(obj.evaluated_get(dg).data.loops, "vertex_index", 1, "i"),
        ),
        "需要有效的承载面与原有饰件点面顺序",
    )
    hits = tree(p, f).overlap(tree(q, g))
    if not hits:
        return dict(候选对=0, 涉及件数=0, 首件=None)
    parts = list(group.parts)
    end = np.cumsum([group.spans[k].stop - group.spans[k].start for k in parts])
    names = np.searchsorted(end, f[[i for i, j in hits], 0], side="right")
    idx = hits[int(np.argmin(names))]
    return dict(
        候选对=len(hits),
        涉及件数=len(set(names)),
        首件=parts[int(names.min())],
        三角形对=list(idx),
        位置mm=p[f[idx[0]]].mean(0).tolist(),
    )


class File(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_file"
    bl_label = "饰组配方"
    bl_options = {"UNDO"}
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    action: EnumProperty(
        items=[
            ("ADD", "读入", "从饰组或曲面排列配方新建"),
            ("SAVE", "另存", "导出当前引导"),
            ("RIG", "联动副本", "读入关节动作，保留当前件并核对新副本"),
        ]
    )

    def invoke(self, c, event):
        c.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, c):
        try:
            path = Path(bpy.path.abspath(self.filepath))
            check(path.suffix.lower() == ".json" and not path.is_symlink(), "请选择 JSON 文件")
            if self.action in ("ADD", "RIG"):
                check(path.is_file(), "找不到饰组配方")
                with path.open("rb") as src:
                    buf = src.read(24 * 1024 * 1024 + 1)
                check(len(buf) <= 24 * 1024 * 1024, "饰组配方超过 24 MiB")
                if self.action == "ADD":
                    obj, _ = load(c, json.loads(buf))
                    self.report({"INFO"}, "已新建 " + obj.name)
                else:
                    obj, rig, n = animated_copy(c, json.loads(buf))
                    self.report({"INFO"}, f"已复查第 1–{n} 帧及半帧，保留原件与时间轴范围")
            else:
                raw = link.read(c)
                link.Assembly(raw)
                with path.open("x", encoding="utf8") as out:
                    out.write(canonical(raw))
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class Trace(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_trace"
    bl_label = "由已选边链生成"
    bl_options = {"REGISTER", "UNDO"}
    mode: EnumProperty(
        name="线形",
        items=(
            ("BLADE", "翼片", "渐变宽厚的闭合羽片"),
            ("WIRE", "圆线", "定径弯管"),
            ("BEADS", "珠链", "沿芯线等弧长布珠"),
        ),
    )
    half: FloatProperty(name="半宽 mm", min=0.001, max=1e4, default=1.25)
    depth: FloatProperty(name="半厚 mm", min=0.025, max=1e4, default=0.31)
    radius: FloatProperty(name="珠半径 mm", min=0.01, max=1e4, default=1.6)
    spacing: FloatProperty(name="珠间距 mm", min=0.05, max=1e5, default=6.0)
    twist: FloatProperty(name="末端扭角度", min=-360.0, max=360.0, default=8.0)
    skew: FloatProperty(name="左右偏宽", min=-0.65, max=0.65, default=0.1)
    reverse: BoolProperty(name="首尾对调", default=False)
    face: EnumProperty(
        name="正面", items=(("FRONT", "向前", "−Y"), ("TOP", "向上", "+Z"), ("SIDE", "向右", "+X"))
    )

    def draw(self, c):
        ui = self.layout
        ui.prop(self, "mode")
        ui.prop(self, "half")
        if self.mode == "BLADE":
            for k in ("depth", "twist", "skew", "face"):
                ui.prop(self, k)
        if self.mode == "BEADS":
            ui.prop(self, "radius")
            ui.prop(self, "spacing")
        ui.prop(self, "reverse")

    def invoke(self, c, event):
        return c.window_manager.invoke_props_dialog(self, width=315)

    def execute(self, c):
        try:
            from mathutils import Vector

            from .orn_path import trace

            obj = c.active_object
            check(
                c.mode == "OBJECT"
                and obj
                and obj.type == "MESH"
                and not obj.modifiers
                and not obj.data.shape_keys,
                "在无修改器和形态键的网格上选边，回物体模式",
            )
            unit = c.scene.unit_settings.scale_length * 1000.0
            m = obj.data
            pts = [list(obj.matrix_world @ Vector(v.co) * unit) for v in m.vertices]
            edges = [list(line.vertices) for line in m.edges if line.select]
            path = trace(pts, edges, reverse=self.reverse)
            mode = {"BLADE": "翼片", "WIRE": "圆线", "BEADS": "珠链"}[self.mode]
            spec = dict(组名="沿线·" + mode, 线形=mode, 引导=path, 半宽mm=self.half)
            if mode == "翼片":
                spec.update(
                    半厚mm=self.depth,
                    扭角度=self.twist,
                    偏宽=self.skew,
                    正向={"FRONT": [0.0, -1.0, 0.0], "TOP": [0.0, 0.0, 1.0], "SIDE": [1.0, 0.0, 0.0]}[
                        self.face
                    ],
                )
            if mode == "珠链":
                spec.update(珠半径mm=self.radius, 珠间距mm=self.spacing)
            item, _ = load(c, spec)
            self.report({"INFO"}, "保留原件，新建 " + item.name)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Repeat(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_repeat"
    bl_label = "新建环排或分层副本"
    bl_options = {"REGISTER", "UNDO"}
    mode: EnumProperty(
        name="方式",
        items=(("REPEAT", "环排", "围绕 3D 游标阵列"), ("STACK", "分层", "沿正轴按配方零件顺序分层")),
    )
    axis: EnumProperty(name="世界轴", items=(("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")), default="Y")
    copies: IntProperty(name="数量", min=1, max=1024, default=8)
    angle: FloatProperty(name="总角度", min=-360.0, max=360.0, default=360.0)
    end: BoolProperty(name="包含末端", default=False)
    gap: FloatProperty(name="间距 mm", min=0.0001, max=1.0e4, default=0.6)
    limit: FloatProperty(name="行程 mm", min=0.0, max=1.0e5, default=24.0)
    pin: BoolProperty(name="锁定首件", default=True)

    def invoke(self, c, event):
        return c.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, c):
        ui = self.layout
        ui.prop(self, "mode")
        ui.prop(self, "axis")
        if self.mode == "REPEAT":
            ui.label(text="原件绕 3D 游标复制，含第一件")
            for k in ("copies", "angle", "end"):
                ui.prop(self, k)
        else:
            ui.label(text="按配方顺序，从前往后排开")
            for k in ("gap", "limit", "pin"):
                ui.prop(self, k)

    def execute(self, c):
        import numpy as np

        try:
            obj, _ = link.pair(c)
            check(np.array_equal(np.array(obj.matrix_world), np.eye(4)), "请使用原位饰组")
            raw = link.read(c)
            axis = np.eye(3)["XYZ".index(self.axis)].tolist()
            if self.mode == "REPEAT":
                point = list(c.scene.cursor.location * (c.scene.unit_settings.scale_length * 1000.0))
                data = dict(
                    模板=raw,
                    环排=dict(
                        中心=point, 转轴=axis, 数量=self.copies, 总角度=self.angle, 包含末端=self.end
                    ),
                )
            else:
                names = [item["名"] for item in raw["零件"]]
                data = dict(
                    原组=raw,
                    层序=names,
                    沿向=axis,
                    锁定=names[: int(self.pin)],
                    余量mm=self.gap,
                    行程mm=self.limit,
                )
            if "原组" in data:
                from .orn_stack import stack

                result, report = stack(data)
                self.report({"INFO"}, f"最大移动 {report['最大行程mm']:.4f} mm")
            else:
                result = arrange(data)
            g = link.Assembly(raw)
            new, _ = link.build(c, result, materials=dict(zip(g.slots, obj.data.materials, strict=True)))
            select(c, new)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Place(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_place"
    bl_label = "沿已选三角面排列"
    bl_options = {"REGISTER", "UNDO"}
    shift: FloatProperty(name="沿法向 mm", min=-10000.0, max=10000.0, default=0.0)
    scale: FloatProperty(name="比例", min=0.001, max=1000.0, default=1.0)
    turn: FloatProperty(name="绕法向旋转度", min=-3600.0, max=3600.0, default=0.0)

    def execute(self, c):
        try:
            place(c, self.shift, self.scale, self.turn)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class Modify(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn"
    bl_label = "编辑饰组"
    bl_options = {"UNDO"}
    action: EnumProperty(
        items=[
            ("GUIDE", "编辑引导", "选中路径与硬件轴向引导，Tab 进入编辑模式"),
            ("MESH", "回到饰组", "收起引导并选中实际网格"),
            ("APPLY", "更新饰组", "在静态件更新曲线、位置或横纵轴"),
            ("BACK", "撤回一笔", "复原上次应用前的网格、引导与配方"),
            ("CONTACT", "查相交", "选中承载网格和饰组，检查当前帧相交的三角面"),
            ("DRAFT", "建静态副本", "另建无绑定静止副本，保留原件"),
        ]
    )

    def execute(self, c):
        try:
            obj, guide = link.pair(c)
            if self.action == "GUIDE":
                select(c, guide)
            elif self.action == "CONTACT":
                report = touching(c)
                self.report(
                    {"INFO"},
                    f"当前帧相交候选 {report['候选对']} 对，涉及 {report['涉及件数']} 件 · {report['首件'] or '无交点'}",
                )
            elif self.action == "DRAFT":
                new, h = load(c, link.read(c))
                new.matrix_world = h.matrix_world = obj.matrix_world.copy()
            else:
                if self.action != "MESH":
                    link.edit(c, self.action == "BACK")
                select(c, obj)
                guide.hide_set(True)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


def selected_pair(c):
    obj, guide = link.pair(c)
    others = [o for o in c.selected_objects if o not in (obj, guide)]
    check(len(others) == 1 and others[0].type == "MESH", "另选一个比较网格，末选饰组")
    check(link.status(obj) == obj[link.CHECK], "饰组已手改")
    return obj, link.Assembly(json.loads(obj[link.SOURCE])), others[0]


def follow_faces(c, shift, scale, turn, end, radius=0.0):
    import numpy as np

    from .live import array
    from .orn_follow import follow

    obj, _, surface = selected_pair(c)
    template = link.read(c)
    scene = c.scene
    check(2 <= end <= 1200 and scene.render.fps_base == 1.0, "挂面从第 1 帧开始，最多 1200 帧，需整数帧率")
    check(
        all(
            m.type
            in {
                "ARMATURE",
                "LATTICE",
                "SMOOTH",
                "CORRECTIVE_SMOOTH",
                "SURFACE_DEFORM",
                "MESH_DEFORM",
                "CAST",
                "DISPLACE",
                "SHRINKWRAP",
                "SIMPLE_DEFORM",
                "HOOK",
                "CLOTH",
            }
            for m in surface.modifiers
        ),
        "挂面需保持原拓扑。请在副本上处理生成拓扑的修改器",
    )
    from .orn_patch import neighborhood, payload, plate

    faces = [p.index for p in surface.data.polygons if p.select]
    ids = [np.asarray(surface.data.polygons[f].vertices[:], int) for f in faces]
    check(
        0 < len(faces) <= 256
        and len(faces) * end <= 60000
        and all(len(x) in ((3, 4) if radius else (3,)) for x in ids),
        "请选三角面，正邻域半径也支持四边面。最多 256 处，帧面数最多 60000",
    )
    check(radius >= 0.0, "邻域半径不可为负")
    old = (scene.frame_current, scene.frame_subframe)
    samples = []
    groups = []
    tracks = [[] for _ in ids]
    expected = array(surface.data.edges, "vertices", 2, "i") if radius else None
    try:
        for i in range(1, end + 1):
            scene.frame_set(i)
            ob = surface.evaluated_get(c.evaluated_depsgraph_get())
            m = ob.data
            check(
                len(m.vertices) == len(surface.data.vertices)
                and len(m.polygons) == len(surface.data.polygons)
                and all(
                    np.array_equal(m.polygons[f].vertices[:], ref)
                    for f, ref in zip(faces, ids, strict=True)
                ),
                f"第 {i} 帧挂面点序不同",
            )
            p = array(m.vertices, "co", 3)
            matrix = np.array(ob.matrix_world)
            unit = 1000.0 * scene.unit_settings.scale_length
            if not radius:
                samples.append((p[np.asarray(ids)] @ matrix[:3, :3].T + matrix[:3, 3]) * unit)
                continue
            check(
                np.array_equal(array(m.edges, "vertices", 2, "i"), expected), f"第 {i} 帧挂面邻域边序变化"
            )
            q = (p @ matrix[:3, :3].T + matrix[:3, 3]) * unit
            if i == 1:
                groups = [neighborhood(q, expected, face, radius) for face in ids]
                check(sum(len(f) for f, w in groups) * end <= 1200000, "挂面邻域总轨迹超预算")
            for track, (nodes, _) in zip(tracks, groups, strict=True):
                track.append(q[nodes])
            samples.append([plate(q[f], len(f)) for f in ids])
    finally:
        scene.frame_set(old[0], subframe=old[1])
    raw, run = follow(template, samples, shift=shift, scale=scale, turn=turn, fps=scene.render.fps)
    if radius:
        for item, track, face, (_, w) in zip(run["关节"], tracks, ids, groups, strict=True):
            item["邻域"] = payload(track, w, len(face))
    return animated_copy(c, run, replacement=raw)


class Follow(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_follow"
    bl_label = "跟随已选面"
    radius: FloatProperty(
        name="邻域半径 mm",
        description="沿材料边取邻域稳定旋转，中心仍随挂面。零值只跟随单个三角面",
        min=0.0,
        max=1.0e5,
        default=0.0,
    )
    bl_options = {"REGISTER", "UNDO"}
    end: IntProperty(name="第 1 帧至", default=49, min=2, max=1200)
    shift: FloatProperty(name="沿法向 mm", min=-1e4, max=1e4, default=0.0)
    scale: FloatProperty(name="比例", min=0.001, max=1e3, default=1.0)
    turn: FloatProperty(name="绕法向旋转度", min=-3600.0, max=3600.0, default=0.0)

    def invoke(self, c, event):
        self.end = min(1200, c.scene.frame_end)
        return c.window_manager.invoke_props_dialog(self, width=310)

    def execute(self, c):
        try:
            item, rig, n = follow_faces(c, self.shift, self.scale, self.turn, self.end, self.radius)
            self.report({"INFO"}, f"新建 {len(rig.data.bones)} 个随面挂点，已核对 {n} 个整数帧和中间刚性")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Sweep(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_sweep"
    bl_label = "扫两件之间的动作"
    action: EnumProperty(
        items=(
            ("SCAN", "扫段", "记录候选并回位"),
            ("FIRST", "首次", "回到首次候选"),
            ("PEAK", "最多", "回到三角面候选最多的一帧"),
        )
    )
    begin: IntProperty(name="起帧", default=1, min=-1048574, max=1048574)
    end: IntProperty(name="末帧", default=49, min=-1048574, max=1048574)
    half: BoolProperty(name="检查半帧", default=True)

    def invoke(self, c, event):
        if self.action != "SCAN":
            return self.execute(c)
        self.begin = c.scene.frame_start
        self.end = min(self.begin + 598, c.scene.frame_end)
        return c.window_manager.invoke_props_dialog(self, width=315)

    def draw(self, c):
        ui = self.layout
        ui.label(text="仅检查这两件，最多 1200 个时刻")
        ui.prop(self, "begin")
        ui.prop(self, "end")
        ui.prop(self, "half")

    def execute(self, c):
        from .orn_probe import compare

        try:
            obj, g, other = selected_pair(c)
            window = c.window_manager
            identity = [c.scene.name, obj.name, obj[link.CHECK], other.name]
            if self.action == "SCAN":
                window.morpheion_agentkit_orn_trace_report = ""
                report = compare(c, obj, g, other, self.begin, self.end, self.half)
                window.morpheion_agentkit_orn_trace_report = canonical(
                    dict(对象=identity, 扫段=[self.begin, self.end, self.half], 结果=report)
                )
                self.report(
                    {"INFO"}, f"已查 {report['采样数']} 个时刻，{report['检出时刻数']} 个有相交候选，已回位"
                )
            else:
                data = json.loads(window.morpheion_agentkit_orn_trace_report or "{}")
                check(data.get("对象") == identity, "请选择原来两件并重新扫段")
                report = data["结果"]
                item = report["首次" if self.action == "FIRST" else "候选最多"]
                check(item is not None, "没有相交候选")
                # Recompute the range to detect edits at other frames as well.
                check(compare(c, obj, g, other, *data["扫段"]) == report, "扫段结果已变化，请重查")
                import math

                target = item["帧"]
                first = math.floor(target)
                c.scene.frame_set(first, subframe=target - first)
                location = item["位置"][0]
                self.report({"INFO"}, f"第 {target:g} 帧 · {location['本件']} · 面 {location['三角形对']}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


def bone_copy(c, rig, name, end):
    from .orn_socket import attach

    source, _ = link.pair(c)
    check(
        tuple(tuple(row) for row in source.matrix_world)
        == ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        "原骨副本需要原位配方",
    )
    raw = link.read(c)
    group = link.Assembly(raw)
    pair = None
    try:
        pair = link.build(c, raw, materials=dict(zip(group.slots, source.data.materials, strict=True)))
        report = attach(c, pair, rig, name, end=end)
        select(c, pair[0])
        return pair[0], report
    except Exception:
        if pair:
            for o in pair:
                m = o.data
                bpy.data.objects.remove(o, do_unlink=True)
                bpy.data.meshes.remove(m)
        raise


class Bone(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_bone"
    bl_label = "随已有骨骼建副本"
    bl_description = "先选骨架，末选饰组。按第一帧到结束帧核对刚性和引导"
    bl_options = {"REGISTER", "UNDO"}
    bone: StringProperty(name="骨名")
    end: IntProperty(name="核对至", min=1, max=1200, default=25)

    def selected(self, c):
        rigs = [o for o in c.selected_objects if o.type == "ARMATURE"]
        check(len(rigs) == 1, "请同时选中一副骨架")
        return rigs[0]

    def invoke(self, c, event):
        try:
            rig = self.selected(c)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        active = rig.data.bones.active
        self.bone = active.name if active else ""
        self.end = max(1, min(1200, c.scene.frame_end))
        return c.window_manager.invoke_props_dialog(self, width=310)

    def draw(self, c):
        rigs = [o for o in c.selected_objects if o.type == "ARMATURE"]
        if len(rigs) == 1:
            self.layout.prop_search(self, "bone", rigs[0].data, "bones")
        self.layout.prop(self, "end")

    def execute(self, c):
        try:
            rig = self.selected(c)
            obj, rec = bone_copy(c, rig, self.bone, self.end)
            self.report({"INFO"}, f"新建 {obj.name}，已核对 {rec['核对时刻数']} 个时刻")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class SwingCopy(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_orn_branch"
    bl_label = "随原骨摆动副本"
    bl_description = "先选骨架，末选饰组。支点由三维游标指定，垂向用静止世界负 Z。引导和网格都保留"
    bl_options = {"REGISTER", "UNDO"}
    bone: StringProperty(name="原骨")
    layer: StringProperty(name="摆动层")
    pivot: FloatVectorProperty(name="支点 mm", size=3, precision=3)
    length: FloatProperty(name="摆长 mm", default=34.0, min=0.01, max=20000.0)
    angle: FloatProperty(name="限摆角", default=26.0, min=0.0, max=86.0)
    damping: FloatProperty(name="每帧保速", default=0.67, min=0.0, max=1.0)
    settle: IntProperty(name="收尾帧数", default=0, min=0, max=1199)
    end: IntProperty(name="核对至", default=25, min=2, max=1200)

    def invoke(self, c, event):
        try:
            rig = Bone.selected(self, c)
            g = link.Assembly(link.read(c))
            check(len(g.layers) > 1, "座与摆件须分层")
            active = rig.data.bones.active
            self.bone = active.name if active else ""
            self.layer = list(g.layers)[-1]
            self.end = c.scene.frame_end
            self.pivot = tuple(
                x * c.scene.unit_settings.scale_length * 1000.0 for x in c.scene.cursor.location
            )
        except (ValueError, KeyError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return c.window_manager.invoke_props_dialog(self, width=370)

    def draw(self, c):
        box = self.layout
        rigs = [o for o in c.selected_objects if o.type == "ARMATURE"]
        if len(rigs) == 1:
            box.prop_search(self, "bone", rigs[0].data, "bones")
        obj = c.active_object
        if obj and link.SOURCE in obj:
            parts = json.loads(obj[link.SOURCE])["零件"]
            names = list(dict.fromkeys(p.get("层", "默认") for p in parts))
            box.label(text="层名  " + "、".join(names[:7]) + ("…" if len(names) > 7 else ""))
        box.prop(self, "layer")
        box.prop(self, "pivot")
        box.label(text="静止时向下悬垂。移动原骨后需重做摆动。")
        for a, b in (("length", "angle"), ("damping", "settle")):
            row = box.row(align=True)
            row.prop(self, a)
            row.prop(self, b)
        box.prop(self, "end")

    def execute(self, c):
        from .orn_branch import copy

        try:
            cfg = dict(
                摆动层=self.layer,
                支点mm=list(self.pivot),
                摆长mm=self.length,
                限摆度=self.angle,
                保速=self.damping,
                收尾帧=self.settle,
            )
            obj, _, result = copy(c, Bone.selected(self, c), self.bone, self.end, cfg)
            self.report(
                {"INFO"}, f"已核对 {result['核对时刻数']} 个时刻 · 支点峰差 {result['支点峰差mm']:.6f} mm"
            )
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_orn"
    bl_label = "翼片与饰组"
    bl_category = "饰组"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        ui = self.layout
        row = ui.row(align=True)
        row.operator(File.bl_idname, text="读入", icon="IMPORT").action = "ADD"
        try:
            obj, guide = link.pair(c)
        except (ValueError, KeyError, AttributeError, TypeError):
            ui.label(text="选中饰组或引导")
            if c.mode == "OBJECT" and c.active_object and c.active_object.type == "MESH":
                ui.operator(Trace.bl_idname, icon="MOD_CURVE")
            return
        row.operator(File.bl_idname, text="另存", icon="EXPORT").action = "SAVE"
        row = ui.row(align=True)
        for title, act in (("编辑引导", "GUIDE"), ("回到饰组", "MESH")):
            row.operator(Modify.bl_idname, text=title).action = act
        ui.operator(Modify.bl_idname, text="建静态副本").action = "DRAFT"
        if link.editable((obj, guide)):
            row = ui.row(align=True)
            row.operator(Modify.bl_idname, text="更新饰组").action = "APPLY"
            col = row.column(align=True)
            col.enabled = link.BACK in obj
            col.operator(Modify.bl_idname, text="撤回一笔").action = "BACK"
        else:
            ui.label(text="绑定或共享件可另建静态副本")
        ui.separator()
        ui.label(text="先选承载网格，末选饰组")
        ui.operator(Place.bl_idname)
        ui.operator(Modify.bl_idname, text="查相交").action = "CONTACT"
        ui.operator(File.bl_idname, text="从动作建联动副本", icon="ARMATURE_DATA").action = "RIG"
        ui.operator(Repeat.bl_idname, icon="MOD_ARRAY")
        ui.operator(Follow.bl_idname, icon="CON_TRANSFORM")
        ui.operator(Sweep.bl_idname, icon="TIME").action = "SCAN"
        ui.operator(Bone.bl_idname, icon="BONE_DATA")
        ui.operator(SwingCopy.bl_idname, icon="BONE_DATA")
        summary = json.loads(c.window_manager.morpheion_agentkit_orn_trace_report or "{}")
        if summary.get("对象", [])[:3] == [c.scene.name, obj.name, obj[link.CHECK]]:
            result = summary["结果"]
            ui.label(text=f"对件 · {summary['对象'][3]}")
            ui.label(text=f"相交候选 {result['检出时刻数']} / {result['采样数']} 时刻")
            if result["首次"]:
                row = ui.row(align=True)
                for title, action, k in [("首次", "FIRST", "首次"), ("最多", "PEAK", "候选最多")]:
                    row.operator(Sweep.bl_idname, text=f"{title} {result[k]['帧']:g}").action = action
                ui.label(text="首次 · " + result["首次"]["位置"][0]["本件"])


CLASSES = (File, Trace, Place, Repeat, Modify, Follow, Sweep, Bone, SwingCopy, Panel)


def register():
    bpy.types.WindowManager.morpheion_agentkit_orn_trace_report = StringProperty(default="", options={"SKIP_SAVE"})
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    if hasattr(bpy.types.WindowManager, "morpheion_agentkit_orn_trace_report"):
        del bpy.types.WindowManager.morpheion_agentkit_orn_trace_report
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
