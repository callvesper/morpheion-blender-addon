# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Reversible secondary motion on one explicit Blender armature. No handlers at playback."""

from . import json_io as json

import bpy

from .core import check
from .pose import stamp
from .response import Response
from .response_curves import plan, signature, write
from .routes import canonical

ATTR = "造型台附骨联动"
BACK = "造型台联动原动作"


def context(c, rig, r):
    check(
        c.mode == "OBJECT"
        and rig
        and rig.type == "ARMATURE"
        and rig.name in c.view_layer.objects
        and not (rig.library or rig.override_library)
        and rig.data.pose_position == "POSE",
        "请在物体模式指定当前视图层的本地姿态骨架",
    )
    d = rig.animation_data
    check(
        d
        and d.action
        and d.action_slot
        and not (d.drivers or d.nla_tracks or d.use_tweak_mode)
        and d.action_blend_type == "REPLACE"
        and d.action_influence == 1.0
        and d.action_extrapolation == "HOLD",
        "需要原生动作，暂不叠加驱动、NLA 或动作混合",
    )
    render = c.scene.render
    check(
        abs(render.fps / render.fps_base - r.fps) < 0.0001 and render.frame_map_new == render.frame_map_old,
        "请统一配方和工程帧率，关闭时间重映射",
    )
    return d.action, c.scene.unit_settings.scale_length * 1000.0


def record(rig):
    check(ATTR in rig and BACK in rig, "未找到联动和原动作")
    box = json.loads(rig[ATTR])
    data = box["数据"]
    check(stamp(data) == box["校验"], "联动记录已改")
    return data


def verify(c, rig):
    data = record(rig)
    r = Response(data["配方"])
    work, unit = context(c, rig, r)
    source = rig[BACK]
    check(source and source != work and unit == data["单位"], "单位或原动作引用已变")
    check(signature(source, rig)[0] == data["原动作"], "联动的原动作已改")
    check(signature(work, rig)[0] == data["联动动作"], "当前联动动作已改")
    updates, rests = plan(rig, source, r, unit)
    check(rests == data["骨架"] and len(updates) == data["曲线数"], "响应骨静止位置或通道已改")
    return dict(
        **r.summary(), 曲线数=len(updates), 改键数=data["改键数"], 原动作=source.name, 动作=work.name
    )


def restore(c, rig, work, source, time):
    rig.animation_data.action = source
    c.scene.frame_set(time[0], subframe=time[1])
    for attr in (ATTR, BACK):
        if attr in rig:
            del rig[attr]
    check(work.users == 0, "临时动作出现其他引用，保留副本")
    bpy.data.actions.remove(work, do_unlink=False)


def revoke(c, rig):
    result = verify(c, rig)
    time = c.scene.frame_current, c.scene.frame_subframe
    restore(c, rig, rig.animation_data.action, rig[BACK], time)
    return result


def evaluate(c, rig, spec, *, install=False, validator=None, expected=None):
    """Before keeping the copy, run a read-only validator(c,rig,response) if supplied.
    A validator can seek the timeline. Returning False or raising rejects the operation.
    """
    r = Response(spec)
    source, unit = context(c, rig, r)
    check(BACK not in rig and ATTR not in rig, "已有联动，请先核对并撤回")
    updates, rests = plan(rig, source, r, unit)
    edits = {k for k, _ in updates}
    original, protected = signature(source, rig, protect=edits)
    time = c.scene.frame_current, c.scene.frame_subframe
    token = stamp([rig.name, r.digest, source.name, original, rests, unit])
    check(expected is None or token == expected, "原动作、响应表或骨架已改，请重新试算")
    work = source.copy()
    keep = False
    try:
        work.name = "联动 · " + r.name
        rig[BACK] = source
        rig.animation_data.action = work
        changed = write(work, updates)
        c.scene.frame_set(time[0], subframe=time[1])
        after, remaining = signature(work, rig, protect=edits)
        check(remaining == protected, "非目标通道有改动")
        data = dict(
            单位=unit,
            配方=spec,
            骨架=rests,
            曲线数=len(updates),
            改键数=changed,
            原动作=original,
            联动动作=after,
        )
        rig[ATTR] = canonical(dict(数据=data, 校验=stamp(data)))
        result = dict(
            **r.summary(),
            曲线数=len(updates),
            改键数=changed,
            试算校验=token,
            保护曲线数=len(work.fcurves) - len(updates),
            原动作=source.name,
            动作=work.name,
            写入=install,
        )
        if validator is not None:
            result["复查"] = validator(c, rig, r)
            check(result["复查"] is not False, "求值复查未通过")
            c.scene.frame_set(time[0], subframe=time[1])
            verify(c, rig)
        keep = install
        return result
    finally:
        if not keep:
            restore(c, rig, work, source, time)
