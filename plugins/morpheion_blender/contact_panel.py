# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read-only surface contacts in the active Blender view. Escape cancels a running sweep."""

from . import json_io as json
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import contact_scene as driver
from .contact_plan import whole_links
from .core import check
from .routes import canonical

ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    RuntimeError,
    TypeError,
    ValueError,
    OSError,
    OverflowError,
    ReferenceError,
)


def reset(o, c):
    o.record = o.note = o.message = o.hit = ""


class Options(bpy.types.PropertyGroup):
    start: IntProperty(name="从", min=-1000000, max=1000000, default=1, update=reset)
    end: IntProperty(name="到", min=-1000000, max=1000000, default=2, update=reset)
    divisions: EnumProperty(
        name="采样",
        items=[(str(i), str(i) + " 次 / 帧", "含末帧") for i in (1, 2, 4, 8, 16)],
        default="2",
        update=reset,
    )
    focus: BoolProperty(name="只查末选件与其他所选件", default=False, update=reset)
    source: StringProperty(name="碰撞表", subtype="FILE_PATH", update=reset)
    path: StringProperty(name="记录", subtype="FILE_PATH")
    member: StringProperty(
        name="定位对象", description="按表内代号筛选，留空查本时刻全部组合", options={"SKIP_SAVE"}
    )
    index: IntProperty(
        name="组序号",
        min=1,
        default=1,
        description="从 1 起，定位时重查全部位置，包括记录省略的组合",
        options={"SKIP_SAVE"},
    )
    record: StringProperty(options={"SKIP_SAVE"})
    note: StringProperty(options={"SKIP_SAVE"})
    message: StringProperty(options={"SKIP_SAVE"})
    hit: StringProperty(options={"SKIP_SAVE"})


def read(path):
    p = Path(bpy.path.abspath(path))
    check(p.is_file() and p.stat().st_size <= 64 * 1024**2, "请选择已保存的本地 JSON 文件，最大 64 MiB")
    d = json.loads(p.read_bytes())
    check(type(d) is dict, "需要 JSON 对象")
    return d


def current(c, opt):
    objs = {o.name: o for o in c.selected_objects if o.type == "MESH"}
    if opt.source:
        spec = read(opt.source)
    else:
        spec = dict(时段=[[opt.start, opt.end, int(opt.divisions)]])
        if opt.focus:
            check(c.active_object and c.active_object.name in objs, "最后选择一个网格")
            spec["关注"] = [c.active_object.name]
    return driver.native(c, objs, spec)


def store(o, report):
    doc = canonical(report)
    check(len(doc.encode()) <= 64 * 1024**2, "记录过长，请分段复查")
    o.member = ""
    o.index = 1
    o.record = doc
    stats = report["统计"]
    note = {k: stats[k] for k in ("时刻数", "检查总数", "异常时刻数", "失联累计", "严格相穿对")}
    gaps = [p["间距mm"] for r in report["逐帧"] for p in r.get("近接", ())]
    if gaps:
        note["间距mm"] = [min(gaps), max(gaps)]
    if whole_links(report["配方"]):
        note["整件必接"] = True
    o.note = canonical(note)
    o.hit = ""
    n = sum(len(row["位置"]) < row["异常组合数"] for row in report["逐帧"])
    o.message = f"已查 · {n} 时刻超过 16 组，可定位详查" if n else "已查 · 离散采样"


def missing(row, member=""):
    for p in row.get("近接", ()):
        if p["名称"] in row["失联"] and (not member or member in p["对象"]):
            lo, hi = p["范围mm"]
            limit = f"≥{lo:g}" if hi is None else f"{lo:g}–{hi:g}"
            return f"{p['名称']} · {p['间距mm']:.4f} mm · 要求 {limit}", p["最近点mm"]
    return "失联 · " + "、".join(row["失联"][:3]), None


def ready(c):
    check(c.mode == "OBJECT" and not c.screen.is_animation_playing, "请停止播放，切换到物体模式")


class Sweep(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.contact_scan"
    bl_label = "复查所选网格"
    bl_description = "按表或面板时段逐个检查真实求值表面，Esc 停止并复原时钟"
    bl_options = {"BLOCKING"}

    def invoke(self, c, event):
        o = c.window_manager.morpheion_agentkit_contact
        try:
            ready(c)
            reset(o, c)
            audit = current(c, o)
            self.total = len(audit.plan.times)
            self.stream = audit.steps()
            self.timer = c.window_manager.event_timer_add(0.01, window=c.window)
            c.window_manager.progress_begin(0, self.total)
            c.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        except ERRORS as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def finish(self, c):
        if self.timer is not None:
            c.window_manager.event_timer_remove(self.timer)
            self.timer = None
            c.window_manager.progress_end()
            self.stream.close()
            if c.area:
                c.area.tag_redraw()

    def cancel(self, c):
        self.finish(c)

    def modal(self, c, event):
        o = c.window_manager.morpheion_agentkit_contact
        if event.type == "ESC":
            self.finish(c)
            o.message = "已停止 · 回到原帧"
            return {"CANCELLED"}
        if event.type != "TIMER" or getattr(event, "timer", self.timer) != self.timer:
            return {"RUNNING_MODAL"}
        try:
            try:
                j, row = next(self.stream)
            except StopIteration as done:
                self.finish(c)
                store(o, done.value)
                return {"FINISHED"}
            c.window_manager.progress_update(j)
            o.message = f"{j} / {self.total} · Esc 停止"
            c.area.tag_redraw()
            return {"RUNNING_MODAL"}
        except ERRORS as exc:
            self.finish(c)
            o.message = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Action(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.contact"
    bl_label = "碰撞复现"
    action: EnumProperty(
        items=[
            ("FIRST", "首发", "第一次异常"),
            ("NEXT", "下个", "下一次异常"),
            ("WORST", "峰帧", "候选三角面对与失联总数最多的时刻"),
            ("READ", "读记录", "只读取所给文件中的明确对象"),
            ("WRITE", "存记录", "另写新 JSON 文件，不覆盖原文件"),
            ("FOCUS", "看交点", "按下方代号和序号复查并定位全部组合中的一组"),
        ]
    )

    def execute(self, c):
        o = c.window_manager.morpheion_agentkit_contact
        try:
            ready(c)
            a = self.action
            if a == "READ":
                report = read(o.path)
                t = report["统计"]["首发"]
                if t is None:
                    t = report["逐帧"][0]["时刻"]
                driver.replay(c, report, t)
                store(o, report)
                o.message = f"已读入 · 核对时刻 {t:g}" + (" · 另有省略位置" if "超过" in o.message else "")
            elif a == "WRITE":
                p = Path(bpy.path.abspath(o.path))
                check(
                    o.record and p.suffix == ".json" and p.parent.is_dir() and not p.is_symlink(),
                    "请先复查并指定新的 .json 文件",
                )
                with p.open("x", encoding="utf8") as f:
                    f.write(o.record)
                o.message = "已写入上次检查记录"
            else:
                report = json.loads(o.record)
                snap = report["统计"]
                times = snap["异常时刻"]
                check(times, "本次取样未见异常")
                t = snap["峰帧"] if a == "WORST" else times[0]
                if a == "NEXT":
                    now = c.scene.frame_current + c.scene.frame_subframe
                    t = next((v for v in times if v > now), times[0])
                if a == "FOCUS":
                    now = c.scene.frame_current + c.scene.frame_subframe
                    check(now in times, "请先跳到问题时刻")
                    t = now
                    row = driver.replay(c, report, t, details=True, member=o.member.strip() or None)
                    group = row["详列"]
                    hits = group["位置"]
                    o.hit = ""
                    o.message = f"第 {t:g} 帧 · 筛得 {len(hits)} / {row['异常组合数']} 组"
                    if hits:
                        check(o.index <= len(hits), "选定序号超出筛选结果")
                        hit = hits[o.index - 1]
                        v = c.space_data.region_3d
                        v.view_location = tuple(x / report["单位"] for x in hit["定位mm"])
                        v.view_distance = min(v.view_distance, 180.0 / report["单位"])
                        o.hit = (
                            f"{o.index}/{len(hits)} · "
                            + " / ".join(hit["对象"])
                            + " · "
                            + str(hit["三角形对"])
                        )
                    elif row["失联"]:
                        o.hit, points = missing(row, o.member.strip())
                        if points:
                            v = c.space_data.region_3d
                            v.view_location = tuple((a + b) / (2 * report["单位"]) for a, b in zip(*points))
                            v.view_distance = min(v.view_distance, 180.0 / report["单位"])
                else:
                    row = driver.replay(c, report, t, stay=True)
                    n = row["异常组合数"]
                    o.message = f"第 {t:g} 帧 · {n} 组 · 相交 {row['异常对数']} 对"
                    if row["位置"]:
                        hit = row["位置"][0]
                        o.hit = " / ".join(hit["对象"]) + " · " + str(hit["三角形对"])
                    else:
                        o.hit = missing(row)[0]
            return {"FINISHED"}
        except ERRORS as exc:
            o.message = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class Panel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_morpheion_agentkit_contact"
    bl_label = "多件碰撞"
    bl_category = "碰撞"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    def draw(self, c):
        opt = c.window_manager.morpheion_agentkit_contact
        box = self.layout

        def action(row, k, text):
            row.operator(Action.bl_idname, text=text).action = k

        box.prop(opt, "source")
        if not opt.source:
            row = box.row(align=True)
            row.prop(opt, "start")
            row.prop(opt, "end")
            box.prop(opt, "divisions")
            box.prop(opt, "focus")
        else:
            box.label(text="使用表内时段和装配规则")
        box.operator(Sweep.bl_idname)
        row = box.row(align=True)
        row.enabled = bool(opt.record)
        for k, label in [("FIRST", "首发"), ("WORST", "峰帧"), ("NEXT", "下个"), ("FOCUS", "定位")]:
            action(row, k, label)
        box.prop(opt, "path")
        row = box.row(align=True)
        action(row, "READ", "读记录")
        save = row.row()
        save.enabled = bool(opt.record)
        action(save, "WRITE", "存记录")
        if opt.record:
            box.prop(opt, "member")
            box.prop(opt, "index")
            box.label(text="定位可查记录省略的全部组合")
        if opt.note:
            note = json.loads(opt.note)
            info = box.box()
            info.label(text=f"{note['时刻数']} 时刻 · {note['检查总数']} 组检查")
            info.label(text=f"异常 {note['异常时刻数']} 时刻 · 失联 {note['失联累计']}")
            info.label(text=f"已确认相穿 {note['严格相穿对']} 对")
            if note.get("整件必接"):
                info.label(text="整件只需一处接触。逐件请分区", icon="INFO")
            if "间距mm" in note:
                low, high = note["间距mm"]
                info.label(text=f"近接实测 {low:.4f}–{high:.4f} mm")
        if opt.message:
            box.label(text=opt.message)
        if opt.hit:
            box.label(text=opt.hit)
        box.label(text="仅所给时刻与物体表面", icon="INFO")


def register():
    for cls in (Options, Sweep, Action, Panel):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_contact = PointerProperty(type=Options)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_contact
    for cls in (Panel, Action, Sweep, Options):
        bpy.utils.unregister_class(cls)
