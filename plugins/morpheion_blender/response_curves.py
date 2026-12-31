# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Validate a dense Blender action and plan edits to an explicit set of channels."""

import hashlib

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from .core import check
from .live import array
from .routes import canonical

ATTRS = [
    ("co", 2, "f"),
    ("handle_left", 2, "f"),
    ("handle_right", 2, "f"),
    *(
        (name, 1, "i")
        for name in ("interpolation", "type", "easing", "handle_left_type", "handle_right_type")
    ),
    *((name, 1, "f") for name in ("amplitude", "back", "period")),
]


def signature(action, rig, *, protect=()):
    """Fingerprint motion and tangents. Exclude editor focus, selection and display colours."""
    check(
        action
        and not action.library
        and not action.override_library
        and not action.asset_data
        and not action.use_fake_user
        and action.users == 1
        and bpy.data.user_map(subset={action})[action] == {rig},
        "动作需要本地单用户，不能共享、归为资产或保留假用户",
    )
    check(
        len(action.slots) == len(action.layers) == len(action.layers[0].strips) == 1
        and action.slots[0].target_id_type == rig.id_type
        and action.layers[0].strips[0].type == "KEYFRAME"
        and not action.keys()
        and not action.pose_markers,
        "仅支持单槽单层关键帧，动作不能有附加属性或标记",
    )
    h = hashlib.sha256()
    untouched = hashlib.sha256()
    header = [
        action.name,
        action.slots[0].identifier,
        action.layers[0].name,
        action.use_cyclic,
        action.use_frame_range,
        action.frame_start,
        action.frame_end,
        [[g.name, g.mute, g.lock] for g in action.groups],
    ]
    h.update(canonical(header).encode())
    total = 0
    for fc in action.fcurves:
        pts = fc.keyframe_points
        check(
            not fc.modifiers
            and not fc.sampled_points
            and fc.is_valid
            and not fc.mute
            and not fc.lock
            and (not fc.group or not (fc.group.lock or fc.group.mute)),
            "请先烘焙并检查曲线修饰器、失效、锁定或静音的通道",
        )
        total += len(pts)
        check(total <= 4000000 and len(pts) > 0, "空曲线或关键帧规模超限")
        sub = hashlib.sha256()
        sub.update(
            canonical(
                [
                    fc.data_path,
                    fc.array_index,
                    fc.extrapolation,
                    fc.auto_smoothing,
                    fc.group.name if fc.group else None,
                    len(pts),
                ]
            ).encode()
        )
        for name, n, dtype in ATTRS:
            data = array(pts, name, n, dtype)
            if name == "co":
                check(np.isfinite(data).all(), "曲线出现无效时间或数值")
            sub.update(data)
        h.update(sub.digest())
        if fc.data_path not in protect:
            untouched.update(sub.digest())
    return h.hexdigest(), untouched.hexdigest()


def rest_matrix(pose, unit):
    rest = np.array(pose.bone.matrix_local)
    rest[:3, 3] *= unit
    return rest


def target(rig, name, unit):
    p = rig.pose.bones.get(name)
    check(
        p
        and not p.parent
        and not p.children
        and not p.constraints
        and p.bone.use_local_location
        and p.bone.bbone_segments == 1
        and p.rotation_mode == "QUATERNION"
        and not any((*p.lock_location, *p.lock_rotation, p.lock_rotation_w))
        and max(abs(s - 1) for s in p.scale) < 1e-7,
        "需要独立、无约束、无缩放、未锁定的四元数根骨 " + name,
    )
    return p, rest_matrix(p, unit)


def paths(p):
    return p.path_from_id("rotation_quaternion"), p.path_from_id("location")


def read_curves(action, p, frames):
    q, t = paths(p)
    prefix = p.path_from_id() + "."
    series = {}
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    for f in action.fcurves:
        if not f.data_path.startswith(prefix):
            continue
        channel = (f.data_path, f.array_index)
        check(
            channel not in series
            and f.extrapolation == "CONSTANT"
            and len(f.keyframe_points) == len(frames)
            and (array(f.keyframe_points, "interpolation", 1, "i") == linear).all(),
            "响应骨需要全段等长的线性曲线，恒值外推 " + p.name,
        )
        data = array(f.keyframe_points, "co", 2)
        check(np.array_equal(frames, data[:, 0]), "响应骨时间与信号不一致 " + p.name)
        series[channel] = data[:, 1].astype(float)
    keys = [(q, i) for i in range(4)] + [(t, i) for i in range(3)]
    check(set(series) in (set(keys), set(keys[:4])), "响应骨需要完整旋转，位置须全有或全无 " + p.name)
    a = np.stack([series[k] for k in keys[: len(series)]], axis=1)
    check(
        np.max(abs(np.linalg.norm(a[:, :4], axis=1) - 1.0)) < 1e-5
        and np.sum(a[:-1, :4] * a[1:, :4], axis=1).min() > 1.0e-4,
        "原曲线四元数未归一或有跳向 " + p.name,
    )
    return a, keys[: len(series)]


def plan(rig, action, r, unit):
    updates = {}
    rests = {}
    for name, motion in r.delta.items():
        p, rest = target(rig, name, unit)
        rows, keys = read_curves(action, p, r.frames)
        shift = (
            rows[:, 4:] * unit
            if len(keys) == 7
            else np.repeat([np.array(p.location) * unit], len(rows), axis=0)
        )
        rests[name] = [rest.tolist(), None if len(keys) == 7 else list(p.location)]
        rot = np.array([np.asarray(Quaternion(q).normalized().to_matrix()) for q in rows[:, :4]])
        local = np.linalg.inv(rest) @ motion @ rest
        moved = shift + np.einsum("nij,nj->ni", rot, local[:, :3, 3])
        new = rows.copy()
        indices = np.flatnonzero(r.weights[name])
        for i in indices:
            q = Matrix((rot[i] @ local[i, :3, :3]).tolist()).to_quaternion()
            new[i, :4] = np.asarray(q) * (1.0 if np.dot(q, rows[i, :4]) >= 0 else -1.0)
        if len(keys) == 7:
            new[indices, 4:] = moved[indices] / unit
        else:
            check(np.max(abs(moved - shift)) < 1.0e-4, "支点不在骨头或存在平移，需补齐原位置曲线 " + name)
        check(
            np.sum(new[1:, :4] * new[:-1, :4], axis=1).min() > 1e-4,
            "叠加后出现四元数跳向，请降低旋转量 " + name,
        )
        updates.update(zip(keys, new.astype("f").T, strict=True))
    return updates, rests


def write(action, updates):
    changed = 0
    for fc in action.fcurves:
        key = (fc.data_path, fc.array_index)
        if key not in updates:
            continue
        pts = fc.keyframe_points
        data = array(pts, "co", 2)
        changed += int(np.count_nonzero(data[:, 1] != updates[key]))
        data[:, 1] = updates[key]
        pts.foreach_set("co", data.ravel())
        fc.update()
        check(np.array_equal(data, array(pts, "co", 2)), "写入后关键帧读数不符")
    check(changed > 0, "没有可写入的有效增量")
    return changed
