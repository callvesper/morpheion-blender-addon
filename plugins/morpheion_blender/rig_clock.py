# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Store native curves in a newly built scene. Recall certified frame numbers without writing channels."""

from . import json_io as json

import numpy as np

from .actuator import PREFIX
from .core import check
from .pose import stamp
from .recall_pose import signatures
from .routes import canonical

ATTR = "骨架时间轴"


def channels(master, rig, parts, frame):
    return dict(
        控制={k: float(master[PREFIX + k]) for k in frame["控制"]},
        骨={k: list(rig.pose.bones[k].rotation_quaternion) for k in frame["骨"]},
        转轴={k: list(parts[k].rotation_euler) for k in frame["转轴"]},
    )


def state(master, rig, parts, frame, geo):
    return stamp([channels(master, rig, parts, frame), geo])


def install(c, master, rig, parts, frames, gap):
    check(
        type(gap) is int and 1 <= gap <= 48 and gap * len(frames) <= 1200,
        "帧距需为 1 至 48，整段最多 1200 个间隔",
    )
    scene = c.scene
    check(
        not len(scene.timeline_markers)
        and not any(o.animation_data for o in (master, rig, *parts.values())),
        "只给新建、未带动画的骨架试件录制曲线",
    )
    scene.frame_start = 1
    scene.frame_end = 1 + gap * len(frames)
    scene.render.fps = 24
    previous = {}
    for i, row in enumerate([*frames, frames[0]]):
        tick = 1 + i * gap
        scene.timeline_markers.new(row["名称"] if i < len(frames) else "回位", frame=tick)
        for k, v in row["控制"].items():
            master[PREFIX + k] = float(v)
            check(
                master.keyframe_insert(data_path='["' + PREFIX + k + '"]', frame=tick, group="形态"),
                "形态打帧失败",
            )
        for k, angles in row["转轴"].items():
            ob = parts[k]
            ob.rotation_euler = angles
            check(ob.keyframe_insert(data_path="rotation_euler", frame=tick, group="转轴"), "转轴打帧失败")
        for k, v in row["骨"].items():
            qb = np.asarray(v)
            if k in previous and previous[k] @ qb < 0:
                qb = -qb
            previous[k] = qb
            joint = rig.pose.bones[k]
            joint.rotation_quaternion = qb.tolist()
            check(
                joint.keyframe_insert(data_path="rotation_quaternion", frame=tick, group=k), "骨骼打帧失败"
            )
    # Horizontal endpoint tangents and thirds in time produce 3u²−2u³ on each segment.
    count = 0
    for ob in (rig, *parts.values()):
        if not ob.animation_data:
            continue
        action = ob.animation_data.action
        check(action is not None, "缺动画数据")
        for curve in action.fcurves:
            keys = curve.keyframe_points
            check(len(keys) == len(frames) + 1, "关键帧数不同")
            for key in keys:
                frame, value = key.co[:]
                key.interpolation = "BEZIER"
                key.handle_left_type = "FREE"
                key.handle_right_type = "FREE"
                key.handle_left = (frame - gap / 3.0, value)
                key.handle_right = (frame + gap / 3.0, value)
            curve.update()
            count += 1
    check(
        count == len(frames[0]["控制"]) + 3 * len(frames[0]["转轴"]) + 4 * len(frames[0]["骨"]),
        "曲线数量不同",
    )
    scene.frame_set(1)
    return count


def remember(master, gap, states):
    master[ATTR] = canonical(dict(帧距=gap, 状态=states))


def data(master):
    raw = master.get(ATTR, "")
    check(type(raw) is str and 0 < len(raw) < 250000, "时间轴记录无效")
    row = json.loads(raw)
    check(
        type(row) is dict
        and set(row) == {"帧距", "状态"}
        and type(row["帧距"]) is int
        and 1 <= row["帧距"] <= 48
        and type(row["状态"]) is list
        and 1 <= len(row["状态"]) <= 1201
        and all(type(v) is str and len(v) == 64 for v in row["状态"]),
        "时间轴清单有误",
    )
    return row


def jump(c, index, master, rig, parts, frames):
    meta = data(master)
    gap = meta["帧距"]
    states = meta["状态"]
    scene = c.scene
    current = scene.frame_current
    check(
        len(states) == len(frames) * gap + 1
        and (scene.frame_start, scene.frame_end) == (1, len(states))
        and scene.frame_subframe == 0
        and 1 <= current <= len(states),
        "时间轴范围或当前帧变化，保留手动修改",
    )

    def matches(t):
        geo = signatures(c, parts)
        return states[t - 1] == state(master, rig, parts, frames[0], geo)

    check(matches(current), "当前帧有未登记的控制或形状，保留手动修改")
    target = 1 + index * gap
    try:
        scene.frame_set(target)
        check(matches(target) and signatures(c, parts) == frames[index]["求值"], "目标帧已编辑，已退回")
    except BaseException:
        scene.frame_set(current)
        raise
    return frames[index]["名称"]
