# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A live fixed seat and one separately animated hanging layer. Only new objects receive modifiers."""

import bpy
import numpy as np

from . import orn_mesh as link
from .core import check
from .flow_grid import apply
from .live import array
from .lock_guard import evaluated
from .lock_panel import select
from .locks import count
from .orn_branch_plan import options
from .orn_lace import EdgeAudit
from .orn_live import confirm, target
from .orn_motion import pendulum
from .orn_rig import PREFIX, mount
from .orn_socket import matrix
from .routes import canonical

BASE = "原骨座"
SWING = "子摆"


def frames(c, carrier, bone, end):
    target(c, carrier, bone)
    unit = c.scene.unit_settings.scale_length * 1000.0
    check(
        2 <= count(end, 2, 1200, "结束帧") <= 1200 and c.scene.frame_start <= 1 <= end <= c.scene.frame_end,
        "检查范围超出当前时间轴",
    )
    old = c.scene.frame_current, c.scene.frame_subframe
    rows = []
    try:
        for i in range(1, end + 1):
            c.scene.frame_set(i)
            rows.append(matrix(carrier, bone, c.evaluated_depsgraph_get(), unit))
    finally:
        c.scene.frame_set(old[0], subframe=old[1])
    return np.asarray(rows)


def plan(c, carrier, bone, end, group, opts):
    cfg = options(opts, group)
    pivot = cfg["支点mm"]
    p = np.array(pivot)
    length = cfg["摆长mm"]
    base = frames(c, carrier, bone, end)
    leaf, rec = pendulum(
        base,
        pivot,
        length,
        angle=cfg["限摆度"],
        damping=cfg["保速"],
        fps=c.scene.render.fps / c.scene.render.fps_base,
        settle=cfg["收尾帧"],
    )
    bones = {
        BASE: (pivot, (p + [0.0, 6.0, 0.0]).tolist(), None),
        SWING: (pivot, (p - [0.0, 0.0, length]).tolist(), BASE),
    }
    mapping = {k: SWING if k == cfg["摆动层"] else BASE for k in group.layers}
    return bones, {BASE: base, SWING: leaf}, mapping, rec


def compare(c, pair, rig, carrier, bone, group, tracks, mapping, pivot, *, steps=2, joints=()):
    item, h = pair
    check(
        steps in (2, 4, 8)
        and rig != carrier
        and len(rig.pose.bones) == 2
        and item.modifiers[0].object == h.modifiers[0].object == rig,
        "挂点和引导需要同一副本骨架",
    )
    root = rig.pose.bones[PREFIX + BASE]
    child = rig.pose.bones[PREFIX + SWING]
    check(
        len(root.constraints) == 1
        and root.constraints[0].type == "ARMATURE"
        and len(root.constraints[0].targets) == 1
        and child.parent == root
        and root.constraints[0].targets[0].target == carrier
        and root.constraints[0].targets[0].subtarget == bone
        and root.constraints[0].targets[0].weight == 1.0
        and not child.constraints
        and all(
            not fc.data_path.startswith(root.path_from_id() + ".")
            for fc in rig.animation_data.action.fcurves
        ),
        "原骨座不应有自己的插值曲线",
    )
    unit = c.scene.unit_settings.scale_length * 1000.0
    table = EdgeAudit(group, array(item.data.edges, "vertices", 2, "i"), mapping)
    owner = np.concatenate([np.full(len(p.points), mapping[p.layer] == BASE) for p in group.parts.values()])
    guide = np.concatenate([np.full(len(p.guide), mapping[p.layer] == BASE) for p in group.parts.values()])
    peak = err = gap = tip = 0.0
    old = c.scene.frame_current, c.scene.frame_subframe
    count_times = (len(tracks[BASE]) - 1) * steps + 1
    try:
        for tick in range(count_times):
            i, sub = divmod(tick, steps)
            c.scene.frame_set(i + 1, subframe=sub / steps)
            dg = c.evaluated_depsgraph_get()
            ref = matrix(carrier, bone, dg, unit)
            now = matrix(rig, PREFIX + SWING, dg, unit)
            peak = max(peak, confirm(rig, BASE, carrier, bone, dg, unit, group.controls[guide]))
            tip = max(tip, float(abs(apply(ref, np.asarray(pivot)) - apply(now, np.asarray(pivot))).max()))
            for obj, raw, mask in [(item, group.points, owner), (h, group.controls, guide)]:
                values, tri = evaluated(obj, dg, unit)
                actual = tracks[SWING][i] if not sub else now
                err = max(
                    err,
                    float(abs(values[mask] - apply(ref, raw[mask])).max()),
                    float(abs(values[~mask] - apply(actual, raw[~mask])).max()),
                )
                if obj == item:
                    gap = max(gap, link.contacts(group, values, tri, joints))
                    table.add(values)
            check(max(err, peak, tip) < 0.0015, f"第 {i + 1 + sub / steps} 帧挂点、刚件或引导偏移")
    finally:
        c.scene.frame_set(old[0], subframe=old[1])
    return dict(
        原骨=bone,
        核对时刻数=count_times,
        整帧数=len(tracks[BASE]),
        每帧分段=steps,
        根跟随峰差mm=peak,
        支点峰差mm=tip,
        求值峰差mm=err,
        刚性边长峰差mm=table.rigid,
        连接检查数=len(joints),
        连接峰差mm=gap,
    )


def copy(c, carrier, bone, end, opts):
    source, guide = link.pair(c)
    active = c.active_object
    selected = list(c.selected_objects)
    start = c.scene.frame_current, c.scene.frame_subframe
    raw = link.read(c)
    group = link.Assembly(raw)
    check(
        source[link.SOURCE] == canonical(raw) and np.array_equal(np.array(source.matrix_world), np.eye(4)),
        "挂点请用原位饰组，先处理未应用的引导",
    )
    bones, tracks, mapping, rec = plan(c, carrier, bone, end, group, opts)
    pair = rig = None
    try:
        pair = link.build(c, raw, materials=dict(zip(group.slots, source.data.materials, strict=True)))
        rig = mount(c, [(*pair, group, mapping)], bones, tracks, live={BASE: (carrier, bone)})
        result = compare(c, pair, rig, carrier, bone, group, tracks, mapping, opts["支点mm"])
        check(start == (c.scene.frame_current, c.scene.frame_subframe), "时间轴未复原")
        rig["随骨摆"] = canonical(
            dict(参数=opts, 结束帧=end, 帧率=c.scene.render.fps / c.scene.render.fps_base)
        )
        rig.hide_set(True)
        select(c, pair[0])
        return pair[0], rig, result
    except BaseException:
        if rig is not None:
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
        c.scene.frame_set(start[0], subframe=start[1])
        for item in selected:
            item.select_set(True)
        c.view_layer.objects.active = active
        raise
