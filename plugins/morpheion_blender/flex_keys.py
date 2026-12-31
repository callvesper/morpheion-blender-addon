# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A post-armature displacement track with its own key data, action and undo receipt.

The owner's shape keys, UV, paint registration and armature action are never
edited. Original pose and time ledgers are restored only after a full dry undo.
"""

from . import json_io as json

import bpy
import numpy as np

from . import bend_keys, flex_drive
from . import interpose_delta as delta
from .bend_scene import LOFT, Surface, source
from .core import check
from .hinge_keys import _groups, _registered, replay_signature
from .live import array
from .pose import stamp
from .routes import canonical
from .workbench import fingerprint

ATTR = "造型台关节弧"
OWNER = "morpheion_agentkit.flex.arc.1"


def layer(o):
    check(len(o.modifiers) == 2 and o.modifiers[0].type == "ARMATURE", "请保留原骨架与随后的独立位移轨")
    info = delta.channel(o, o.modifiers[1])
    _, _, h, keys = info
    check(
        not (
            h.data.library
            or h.asset_data
            or keys.library
            or h.data.use_fake_user
            or keys.use_fake_user
            or h.data.edges
            or h.data.uv_layers
            or h.data.shape_keys.animation_data.use_tweak_mode
        )
        and keys.animation_data.action_extrapolation == "HOLD"
        and keys.animation_data.action_slot,
        "位移轨已改动",
    )
    return info


def track(o):
    info = layer(o)
    keys = info[-1]
    return dict(
        delta.describe(*info),
        锁定=[k.lock_shape for k in keys.key_blocks],
        静音=[k.mute for k in keys.key_blocks],
    )


def install(s, material, ticks):
    """The helper contains displacements in object units, and never enters the scene collection."""
    n = len(s.obj.data.vertices)
    count = len(material.targets)
    check(
        1 <= count <= 128
        and (count + 1) * n <= 40_000_000
        and material.targets.shape == (count, len(material.ids), 3)
        and material.values.shape == (len(ticks), count)
        and np.isfinite(material.targets).all()
        and np.all(np.abs(material.values) <= 1.0),
        "关节弧形态、数据或容量不符",
    )
    work = mesh = mod = graph = act = None
    try:
        mesh = bpy.data.meshes.new("弧量 · " + s.obj.name)
        mesh.vertices.add(n)
        mesh.update()
        work = bpy.data.objects.new("弧量 · " + s.obj.name, mesh)
        work.hide_render = True
        work.shape_key_add(name="原位", from_mix=False)
        keys = mesh.shape_keys
        act = bpy.data.actions.new("关节弧 · " + s.obj.name)
        keys.animation_data_create().action = act
        inv = np.linalg.inv(s.world[:3, :3]) / s.unit
        values = np.zeros((n, 3), dtype="f")
        for i, (offset, coords) in enumerate(zip(material.targets, material.values.T, strict=True), 1):
            key = work.shape_key_add(name=f"弧量 {i:02d}", from_mix=False)
            key.slider_min = -1.0
            key.slider_max = 1.0
            values[material.ids] = offset @ inv.T
            check(np.isfinite(values).all(), "补量数值异常")
            key.points.foreach_set("co", values.ravel())
            check(np.array_equal(array(key.points, "co", 3), values), "增量回读不符")
            curve = act.fcurves.new(key.path_from_id("value"), index=0, action_group="关节弧")
            curve.extrapolation = "CONSTANT"
            curve.keyframe_points.add(len(ticks))
            x = np.column_stack([np.asarray(ticks), coords]).astype("f")
            curve.keyframe_points.foreach_set("co", x.ravel())
            for pt in curve.keyframe_points:
                pt.interpolation = "LINEAR"
            curve.update()
        if not keys.animation_data.action_slot:
            keys.animation_data.action = act
        mesh.update()
        graph = bpy.data.node_groups.new("弧量 · " + s.obj.name, "GeometryNodeTree")
        delta.wire(graph, work)
        mod = s.obj.modifiers.new("造型台 · 关节弧", "NODES")
        mod.node_group = graph
        s.c.view_layer.update()
        return (mod, graph, work, mesh, act), track(s.obj)
    except BaseException:
        delta.clear(s.obj, mod, graph, work, mesh, act)
        raise


def _prior(o, frame):
    if bend_keys.ATTR in o:
        return bend_keys.verify(o, frame=frame)
    check("压缩登记" not in o, "原补形登记缺失")
    return None


def signature(obj, prior, names):
    return dict(
        主体=obj.name,
        数据=obj.data.name,
        网格=fingerprint(obj.data),
        控制=_groups(obj, names),
        下层=prior["核对"] if prior else "",
        压缩登记=obj.get("压缩登记", ""),
    )


def open_source(c, groups):
    obj, _ = source(c)
    check(
        ATTR not in obj
        and obj.is_editable
        and obj.data.is_editable
        and not obj.show_only_shape_key
        and not obj.library
        and not obj.data.library,
        "已有独立关节弧，或网格不可编辑",
    )
    prior = _prior(obj, c.scene.frame_current)
    # Prior certificates include their own set of bound groups. New masks are checked separately.
    extra = prior["参数"]["附加组"] if prior else groups
    s = Surface(c, extra=extra)
    if prior:
        _registered(s, prior)
        from .bend_scene import group_arrays

        more = sorted(set(groups) - set(s.groups))
        if more:
            _groups(obj, more)
            table = group_arrays(obj, more)
            s.groups.update({k: table[:, i] for i, k in enumerate(more)})
    return s, prior, extra


def _restore(s, ledger):
    for k, v in ledger.items():
        s.obj[k] = v


def commit(tape, material, details, bound, audit=None, *, motion=None):
    s = tape.s
    obj = s.obj
    check(
        np.array_equal(material.ids, tape.tape.ids)
        and len(tape.original) == len(s.frames)
        and _groups(obj, tape.extra) == tape.groups_id
        and s.scene.frame_current == s.tick
        and s.signature(s.capture()) == s.initial,
        "姿势、保护或控制组已经变化",
    )
    prior = _prior(obj, s.tick)
    if prior:
        _registered(s, prior)
        check(stamp(tape.original) == prior["参数"]["回放"], "原动作回放不同")
    check(prior == tape.prior and stamp(tape.original) == details["原轨迹"], "原动作已改动")
    before = signature(obj, prior, tape.extra)
    work = bundle = None
    try:
        drive = {}
        if motion:
            bundle = flex_drive.Bundle(s, motion.active, motion.root)
            drive["独立骨层"] = bundle.create(motion)
            deviation = motion.readback(tape, bundle)
        work, state = install(s, material, motion.ticks if motion else s.frames)
        s.scene.frame_set(s.tick)
        if motion and s.log.live:
            try:
                s.scene.frame_set(s.frames[0])
                first = s.capture()
                s.scene.frame_set(s.frames[-1])
                last = s.capture()
                check(
                    s.signature(first) == s.signature(last),
                    "联动首尾不一致，保留原动作。峰差 mm "
                    + str(float(np.max(abs(first[0] - last[0])))),
                )
            finally:
                s.scene.frame_set(s.tick)
        proof = tape._inspect(bound, audit)
        s.scene.frame_set(s.tick)
        check(
            state == track(obj) and before == signature(obj, _prior(obj, s.tick), tape.extra),
            "原网格或补量数据变化",
        )
        if bundle:
            check(bundle.state() == drive["独立骨层"], "复读独立骨层不符")
            proof.update(deviation)
            if motion.half:
                drive["中间帧"] = motion.fractional(tape, bundle, bound)
                proof["中间帧"] = drive["中间帧"]
        s.log.write()
        if LOFT in s.log.old:
            check(obj[LOFT] == s.log.old[LOFT], "原形态指纹变化")
        item = dict(
            格式=OWNER,
            配置=details,
            原始=before,
            轨道=state,
            原登记=s.log.old,
            现登记=stamp({k: obj[k] for k in s.log.old}),
            绑定=s.binding,
            起止=[s.frames.start, s.frames.stop - 1],
            回放=proof["逐帧摘要"],
            形态数=len(material.targets),
            控制组=tape.extra,
            **drive,
        )
        raw = canonical(dict(记录=item, 核对=stamp(item)))
        check(len(raw) < 8 * 1024 * 1024, "回退登记过大")
        obj[ATTR] = raw
        check(receipt(obj) == item, "回退登记不同")
        return proof
    except BaseException:
        if work:
            delta.clear(obj, *work)
        if bundle:
            bundle.clear()
        if ATTR in obj:
            del obj[ATTR]
        _restore(s, s.log.old)
        s.scene.frame_set(s.tick)
        raise


def receipt(obj):
    raw = obj.get(ATTR)
    check(type(raw) is str and len(raw) < 8 * 1024 * 1024, "请先选中已装入关节弧的对象")
    item = json.loads(raw)
    check(
        type(item) is dict
        and set(item) == {"记录", "核对"}
        and type(item["记录"]) is dict
        and item["记录"].get("格式") == OWNER
        and item["核对"] == stamp(item["记录"]),
        "关节弧记录变化",
    )
    return item["记录"]


def inspect(c):
    obj = c.active_object
    check(
        obj
        and obj.type == "MESH"
        and c.mode == "OBJECT"
        and obj.is_editable
        and not obj.show_only_shape_key,
        "物体模式选择可编辑的主体",
    )
    item = receipt(obj)
    check(item["轨道"] == track(obj), "位移轨、节点或控制曲线已手改，保留当前工程")
    prior = _prior(obj, c.scene.frame_current)
    check(item["原始"] == signature(obj, prior, item["控制组"]), "原网格、形态或控制组变化")
    s = Surface(c, extra=item["配置"]["附加组"], carrier=obj.modifiers[1])
    check(
        s.binding == item["绑定"]
        and [s.frames.start, s.frames.stop - 1] == item["起止"]
        and stamp(s.log.old) == item["现登记"]
        and item["原登记"].keys() == s.log.old.keys(),
        "骨架、时间轴或分档变化",
    )
    flex_drive.recover(s, item.get("独立骨层"))
    return s, item


def verify(c, progress=None):
    s, item = inspect(c)
    check(replay_signature(s, progress) == item["回放"], "关节弧姿势变化")
    cfg = item["配置"]
    flex_drive.check_fractional(s, item)
    return dict(
        批次=cfg["批次"],
        逐帧摘要=item["回放"],
        形态数=item["形态数"],
        帧数=len(s.frames),
        原形态数=len(s.obj.data.shape_keys.key_blocks) if s.obj.data.shape_keys else 0,
        输入=cfg["输入"],
        原轨迹=cfg["原轨迹"],
        中间帧数=len(item.get("中间帧", {}).get("时刻", [])),
    )


def revoke(c, progress=None):
    s, item = inspect(c)
    cfg = item["配置"]
    check(replay_signature(s, progress) == item["回放"], "关节弧姿势变化，保留手改")
    flex_drive.check_fractional(s, item)
    obj = s.obj
    mod, graph, helper, keys = layer(obj)
    bundle = flex_drive.recover(s, item.get("独立骨层"))
    try:
        if bundle:
            bundle.detach()
        mod.show_viewport = False
        _restore(s, item["原登记"])
        s.scene.frame_set(s.tick)
        muted = Surface(c, extra=cfg["附加组"], carrier=mod)
        old = _prior(obj, s.tick)
        if old:
            _registered(muted, old)
        check(replay_signature(muted, progress) == cfg["原轨迹"], "停用后原姿不一致，保留当前层")
        flex_drive.check_fractional(muted, item, original=True)
    finally:
        _restore(s, s.log.old)
        mod.show_viewport = True
        if bundle:
            bundle.attach()
        s.scene.frame_set(s.tick)
    check(track(obj) == item["轨道"] and s.signature(s.capture()) == s.initial, "停用验证后回放不同")
    if bundle:
        check(bundle.state() == item["独立骨层"], "停用后骨轨未恢复")
        bundle.clear()
    delta.clear(obj, mod, graph, helper, helper.data, keys.animation_data.action)
    del obj[ATTR]
    _restore(s, item["原登记"])
    s.scene.frame_set(s.tick)
    original = Surface(c, extra=cfg["附加组"])
    old = _prior(obj, s.tick)
    if old:
        _registered(original, old)
    check(replay_signature(original, progress) == cfg["原轨迹"], "单撤后实际求值不同")
    flex_drive.check_fractional(original, item, original=True)
    return dict(批次=cfg["批次"], 撤去形态数=item["形态数"], 原轨迹=cfg["原轨迹"], 原登记复原=True)
