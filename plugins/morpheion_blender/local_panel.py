# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read-only snapshot of a single active object plus an explicit pair export."""

import hashlib, tempfile
from . import json_io as json
from pathlib import Path
import numpy as np
import bpy
from bpy.app.handlers import persistent
from bpy.props import IntProperty, StringProperty, PointerProperty
from .core import check
from .local_guard import Protection, world_corners
from .live import array

_snapshot = {}


@persistent
def clear(*_):
    _snapshot.clear()


def identity(c, o):
    return (
        c.scene.session_uid,
        o.session_uid,
        o.data.session_uid,
        c.scene.frame_current_final,
        c.scene.unit_settings.scale_length,
    )


def raw(m):
    return (
        array(m.loops, "vertex_index", 1, "i").ravel(),
        array(m.polygons, "loop_total", 1, "i").ravel(),
    )


def sample(c, o):
    c.view_layer.update()
    ev = o.evaluated_get(c.evaluated_depsgraph_get())
    mesh = ev.data
    topo = raw(o.data)
    check(
        len(o.data.vertices) == len(mesh.vertices)
        and all(np.array_equal(a, b) for a, b in zip(topo, raw(mesh))),
        "修改器改变了点数或面序，不能同号检查",
    )
    mat = np.array(ev.matrix_world)
    v = array(mesh.vertices, "co", 3).astype(float)
    v = (v @ mat[:3, :3].T + mat[:3, 3]) * (1000 * c.scene.unit_settings.scale_length)
    check(np.isfinite(v).all(), "顶点不是有限数")
    return v, topo, world_corners(array(mesh.corner_normals, "vector", 3), mat)


def region(o, name):
    if not name:
        return np.flatnonzero(array(o.data.vertices, "select", 1, "?").ravel())
    attr = o.data.attributes.get(name)
    if attr:
        check(
            attr.domain == "POINT" and attr.data_type in ("FLOAT", "INT", "BOOLEAN"),
            "需要点域标量",
        )
        t = {"FLOAT": "f", "INT": "i", "BOOLEAN": "?"}[attr.data_type]
        val = array(attr.data, "value", 1, t).ravel()
        check(np.isfinite(val).all(), "权重无效")
        ids = np.flatnonzero(val > 0)
    else:
        g = o.vertex_groups.get(name)
        check(g is not None, "点属性或顶点组不存在 " + name)
        ids = np.array(
            [
                v.index
                for v in o.data.vertices
                if any(w.group == g.index and w.weight > 0 for w in v.groups)
            ],
            int,
        )
    check(len(ids) > 0, "点集为空 " + name)
    return ids


def capture(c):
    o = c.active_object
    s = c.scene.morpheion_agentkit_protect
    check(not _snapshot, "请先释放原记录")
    before, topo, normals = sample(c, o)
    target = region(o, s.region)
    fixed = region(o, s.locked) if s.locked else ()
    g = Protection(len(before), *topo, target, fixed, s.rings)
    _snapshot.update(key=identity(c, o), name=o.name, before=before, na=normals, g=g)


def verify(c, stale=False):
    o = c.active_object
    check(
        _snapshot and identity(c, o) == _snapshot["key"], "请回到原物体、网格、场景单位和时刻"
    )
    g = _snapshot["g"]
    after, (l, s), normals = sample(c, o)
    check(np.array_equal(l, g.l) and np.array_equal(s, g.s), "点号或拓扑变化")
    if stale:
        check(
            "after" in _snapshot and np.array_equal(after, _snapshot["after"])
            and np.array_equal(normals, _snapshot["nb"]),
            "网格已变化，请先重新核对",
        )
        return
    r = g.evaluate(_snapshot["before"], after, na=_snapshot["na"], nb=normals)
    state = "拦截" if r["拦截"] else ("保护通过" if r["区域"]["目标"]["响应点"] else "无响应")
    _snapshot.update(after=after, nb=normals, report=r, state=state)
    return state


def export(c):
    verify(c, True)
    value = c.scene.morpheion_agentkit_protect.output.strip()
    check(value, "请指定新目录")
    dest = Path(bpy.path.abspath(value))
    check(
        dest.is_absolute()
        and dest.parent.is_dir()
        and not dest.exists()
        and not dest.is_symlink(),
        "请指定父目录存在的新目录",
    )
    g = _snapshot["g"]
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        w = Path(tmp)
        top = w / "topology.npz"
        data = w / "pairs.npz"
        np.savez(top, loops=g.l, sizes=g.s, target=g.target, locked=g.locked)
        np.savez(data, a=_snapshot["before"], b=_snapshot["after"], na=_snapshot["na"], nb=_snapshot["nb"])

        def digest(p):
            with p.open("rb") as fp:
                return hashlib.file_digest(fp, "sha256").hexdigest()

        title = c.active_object.name.strip()
        check(title and len(title) <= 64 and title.isprintable(), "导出需要可打印的短对象名")
        note = dict(
            名称=title,
            拓扑=top.name,
            拓扑摘要=digest(top),
            邻环=g.rings,
            阈值=g.rules,
            来源=dict(网格=title, 场景=c.scene.name, 取样="插件手工前后快照"),
            帧=[
                dict(
                    时刻=float(c.scene.frame_current_final),
                    名称="同帧手工修形",
                    数据=data.name,
                    摘要=digest(data),
                )
            ],
        )
        (w / "recipe.json").write_text(
            json.dumps(note, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
        check(not dest.exists() and not dest.is_symlink(), "输出位置已占用")
        w.rename(dest)


class MORPHEION_AGENTKIT_PG_protect(bpy.types.PropertyGroup):
    region: StringProperty(
        name="目标点属性或组", description="为空时用编辑模式的点选择，返回物体模式后记录"
    )
    locked: StringProperty(name="另保点属性或组", description="可选，不能与目标重叠")
    rings: IntProperty(name="邻环", min=1, max=64, default=2)
    output: StringProperty(name="导出新目录", subtype="DIR_PATH", options={"SKIP_SAVE"})


class MORPHEION_AGENTKIT_OT_protect(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.local_protect"
    bl_label = "同号点保护"
    step: StringProperty(options={"SKIP_SAVE"})

    def execute(self, c):
        try:
            if self.step == "清除":
                clear()
            else:
                check(
                    c.active_object and c.active_object.type == "MESH" and c.mode == "OBJECT",
                    "请在物体模式选择网格",
                )
                if self.step == "记录":
                    capture(c)
                elif self.step == "核对":
                    state = verify(c)
                    self.report({"INFO"} if state == "保护通过" else {"WARNING"}, state)
                elif self.step == "导出":
                    export(c)
                else:
                    raise ValueError("指定记录、核对、导出或清除")
            if c.area:
                c.area.tag_redraw()
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class MORPHEION_AGENTKIT_PT_protect(bpy.types.Panel):
    bl_label = "局部保护 · 同帧前后"
    bl_idname = "MORPHEION_AGENTKIT_PT_protect"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "造型台"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, c):
        ui = self.layout
        s = c.scene.morpheion_agentkit_protect

        def button(layout, key, title):
            layout.operator("morpheion_agentkit.local_protect", text=title).step = key

        if not _snapshot:
            ui.label(text="选点后回物体模式，或指定点集")
            for prop in ("region", "locked", "rings"):
                ui.prop(s, prop)
            button(ui, "记录", "记录修改前")
            return
        h = _snapshot
        ui.label(text=f"{h['name']} · 帧 {h['key'][3]:g}")
        ui.label(text=f"目标 {len(h['g'].target)} 点 · 邻域 {h['g'].rings} 环")
        row = ui.row(align=True)
        button(row, "核对", "核对当前")
        button(row, "清除", "释放记录")
        ui.label(text="只保留一份内存记录，打开文件即清除")
        if "report" not in h:
            return
        r = h["report"]
        box = ui.box()
        box.label(text="上次核对 · " + h["state"])
        shade = r["着色"]
        box.label(text=f"着色法线 · 缺测 {shade['缺测面角']} 角")
        for zone, data in shade["区域"].items():
            peak = data["新增峰"]
            if peak and peak["值"] >= .01:
                box.label(text=f"{zone}面边新增 {peak['值']:.2f}° · 面 #{peak['面号']}")
        for k, z in r["区域"].items():
            p = z["位移峰"]
            if p:
                box.label(text=f"{k}  {p['值']:.5f} mm · #{p['点号'][0]}")
        for k in ["拦截", "提示"]:
            for alarm in r[k]:
                box.label(text=f"{k} · {alarm['区域']}{alarm['检查']} × {alarm['数量']}")
                box.label(text="点号 " + ", ".join(map(str, alarm["峰值"]["点号"][:5])))
        ui.prop(s, "output")
        button(ui, "导出", "导出座舱点对")


classes = (MORPHEION_AGENTKIT_PG_protect, MORPHEION_AGENTKIT_OT_protect, MORPHEION_AGENTKIT_PT_protect)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.morpheion_agentkit_protect = PointerProperty(type=MORPHEION_AGENTKIT_PG_protect)
    bpy.app.handlers.load_pre.append(clear)


def unregister():
    clear()
    if clear in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(clear)
    if hasattr(bpy.types.Scene, "morpheion_agentkit_protect"):
        del bpy.types.Scene.morpheion_agentkit_protect
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
