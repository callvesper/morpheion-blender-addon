# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A native, removable additive action. Never replaces a user's existing shape-key action."""

from . import json_io as json

import bpy
import numpy as np

from .bend import selected
from .core import check
from .live import array
from .pose import stamp
from .routes import canonical
from .workbench import fingerprint

ATTR = "压缩补形"
FORMAT = "morpheion_agentkit.bend.1"


def ready(obj):
    check(
        obj.type == "MESH"
        and obj.mode == "OBJECT"
        and obj.is_editable
        and obj.data.is_editable
        and obj.data.users == 1
        and not obj.show_only_shape_key,
        "需要独立、可编辑的网格，取消锁定形态",
    )
    check(ATTR not in obj, "已有压缩补形，请先撤回或保留工程")
    keys = obj.data.shape_keys
    if not keys:
        return
    ad = keys.animation_data
    check(
        keys.use_relative
        and keys.is_editable
        and keys.reference_key == keys.key_blocks[0]
        and (not ad or (not ad.action and not ad.nla_tracks)),
        "请用相对形态，已有形态动画或 NLA 时保留原件",
    )


def action_record(obj):
    keys = obj.data.shape_keys
    ad = keys and keys.animation_data
    action = ad and ad.action
    check(
        action
        and action.users == 1
        and action.is_editable
        and len(action.slots) == 1
        and ad.action_slot == action.slots[0]
        and not ad.nla_tracks
        and len(action.layers) == 1
        and len(action.layers[0].strips) == 1,
        "补形曲线、插槽或用户数变化",
    )
    result = []
    for f in action.fcurves:
        check(
            not f.modifiers
            and not f.sampled_points
            and not f.mute
            and not f.lock
            and not (f.group and (f.group.mute or f.group.lock)),
            "形态曲线已手改",
        )
        result.append(
            [
                f.data_path,
                f.array_index,
                f.extrapolation,
                f.group.name if f.group else "",
                [
                    [
                        *p.co,
                        p.interpolation,
                        p.type,
                        p.handle_left_type,
                        p.handle_right_type,
                        *p.handle_left,
                        *p.handle_right,
                    ]
                    for p in f.keyframe_points
                ],
            ]
        )
    return [action.name, ad.action_influence, ad.action_blend_type, ad.action_extrapolation, result]


def record(obj):
    raw = obj.get(ATTR)
    check(type(raw) is str and len(raw) < 8 * 1024 * 1024, "未找到可撤回的补形")
    item = json.loads(raw)
    check(
        type(item) is dict
        and item.get("格式") == FORMAT
        and set(item) == {"格式", "起止", "键", "原键数", "原活动", "原动画", "参数", "材料", "核对"},
        "补形清单无效",
    )
    return item


def seal(obj, item):
    values = {k: v for k, v in item.items() if k != "核对"}
    return stamp([values, fingerprint(obj.data), action_record(obj)])


def verify(obj, *, frame=None):
    item = record(obj)
    keys = obj.data.shape_keys
    check(
        obj.type == "MESH"
        and obj.mode == "OBJECT"
        and obj.is_editable
        and obj.data.is_editable
        and obj.data.users == 1
        and not obj.show_only_shape_key
        and keys
        and keys.use_relative
        and keys.is_editable
        and list(keys.key_blocks.keys())[item["原键数"] :] == item["键"]
        and item["核对"] == seal(obj, item),
        "网格或补形已手改，保留当前工程",
    )
    ad = keys.animation_data
    paths = {keys.key_blocks[k].path_from_id("value") for k in item["键"] if k != keys.reference_key.name}
    check(not any(f.data_path in paths for f in ad.drivers), "补形上增加了驱动，保留手动修改")
    if frame is not None:
        check(
            item["起止"][0] <= frame <= item["起止"][1]
            and all(
                abs(keys.path_resolve(f.data_path) - f.evaluate(frame)) <= 0.000001
                for f in ad.action.fcurves
            ),
            "当前帧或补形值已手改，保留当前工程",
        )
    return item


def remove(obj, count, old_ani, active, action):
    keys = obj.data.shape_keys
    if keys:
        ad = keys.animation_data
        if ad and action and ad.action == action:
            ad.action = None
        if ad and not old_ani and not ad.drivers and not ad.nla_tracks and not ad.action:
            keys.animation_data_clear()
        if not count:
            obj.shape_key_clear()
        else:
            while len(keys.key_blocks) > count:
                obj.shape_key_remove(keys.key_blocks[-1])
    if action and action.users == 0:
        bpy.data.actions.remove(action)
    if ATTR in obj:
        del obj[ATTR]
    obj.active_shape_key_index = active
    obj.data.update()


def revoke(c, obj, *, owner=""):
    frame = c.scene.frame_current
    check(c.scene.frame_subframe == 0.0, "请回到整数帧")
    item = verify(obj, frame=frame)
    check(item["参数"].get("调用方", "") == owner, "请用登记这组补形的工程入口撤回")
    remove(obj, item["原键数"], item["原动画"], item["原活动"], obj.data.shape_keys.animation_data.action)
    c.scene.frame_set(frame)
    return item


def install(c, obj, layers, meta, *, audit=None):
    """Store world-mm material displacements. On any validation failure discard only additions."""
    ready(obj)
    scene = c.scene
    start, end = scene.frame_start, scene.frame_end
    tick = scene.frame_current
    count = end - start + 1
    check(
        1 <= count <= 1201 and start <= tick <= end and scene.frame_subframe == 0.0,
        "时间轴范围或当前帧无效",
    )
    check(type(meta) is dict and len(canonical(meta)) < 6 * 1024 * 1024, "补形参数过大")
    total = sum(len(x.targets) for x in layers)
    check(1 <= total <= 128 and total * len(obj.data.vertices) <= 40_000_000, "形态为空或超过容量")
    keys = obj.data.shape_keys
    initial = len(keys.key_blocks) if keys else 0
    active = obj.active_shape_key_index
    original = bool(keys and keys.animation_data)
    base = array(obj.data.vertices, "co", 3)
    if keys:
        check(np.array_equal(array(keys.reference_key.data, "co", 3), base), "网格与基础形态不同")
    unit = 1000.0 * scene.unit_settings.scale_length
    inv = np.linalg.inv(np.asarray(obj.matrix_world)[:3, :3]) / unit
    action = None
    try:
        if not keys:
            obj.shape_key_add(name="基础", from_mix=False)
            keys = obj.data.shape_keys
        action = bpy.data.actions.new("关节 · 受压补形")
        for layer in layers:
            ids = selected(layer.ids, len(base))
            check(
                layer.targets.shape == (len(layer.targets), len(ids), 3)
                and layer.values.shape == (count, len(layer.targets))
                and np.isfinite(layer.values).all()
                and np.isfinite(layer.targets).all()
                and np.max(abs(layer.values), initial=0.0) <= 1.0,
                "补形位移或形态值无效",
            )
            for index, (target, coeff) in enumerate(zip(layer.targets, layer.values.T, strict=True), 1):
                name = f"弯曲·{layer.name}·{index:02d}"
                check(len(name.encode()) <= 63 and name not in keys.key_blocks, "形态键重名或名称过长")
                key = obj.shape_key_add(name=name, from_mix=False)
                check(key.name == name, "形态名称自动修改")
                shape = base.copy()
                shape[ids] += target @ inv.T
                check(np.isfinite(shape).all(), "局部形态越界")
                key.data.foreach_set("co", shape.ravel())
                key.slider_min = -1.0
                key.slider_max = 1.0
                path = key.path_from_id("value")
                check(
                    not any(f.data_path == path for f in keys.animation_data.drivers)
                    if keys.animation_data
                    else True,
                    "同一形态有旧驱动",
                )
                curve = action.fcurves.new(path, action_group=layer.name)
                curve.keyframe_points.add(count=count)
                co = np.column_stack([np.arange(start, end + 1), coeff])
                curve.keyframe_points.foreach_set("co", np.asarray(co, dtype="f").ravel())
                for k in curve.keyframe_points:
                    k.interpolation = "LINEAR"
                curve.update()
        ad = keys.animation_data_create()
        ad.action = action
        ad.action_slot = action.slots[0]
        obj.active_shape_key_index = active
        obj.data.update()
        scene.frame_set(tick)
        item = dict(
            格式=FORMAT,
            起止=[start, end],
            键=list(keys.key_blocks.keys())[initial:],
            原键数=initial,
            原活动=active,
            原动画=original,
            参数=meta,
            材料=[x.summary() for x in layers],
        )
        item["核对"] = seal(obj, item)
        obj[ATTR] = canonical(item)
        verify(obj, frame=tick)
        if audit:
            audit()
            scene.frame_set(tick)
            verify(obj, frame=tick)
        return item
    except BaseException:
        remove(obj, initial, original, active, action)
        scene.frame_set(tick)
        raise
