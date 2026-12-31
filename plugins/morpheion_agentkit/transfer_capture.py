# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read two named pose bones in the same world space. No hidden scene search."""

import numpy as np

from .contact_plan import clock
from .core import check
from .interpose_motion import seek
from .transfer import knot, world


def matrix(arm, bone, dg, unit):
    data = arm.evaluated_get(dg)
    a = np.asarray(data.matrix_world) @ np.asarray(data.pose.bones[bone].matrix)
    a[:3, 3] *= unit
    return world(a)


def capture(c, old, new, intervals, anchor, axis, tail=False):
    """Explicit pairs of (object, pose bone name). Use the source bone length for both."""
    scale = c.scene.unit_settings.scale_length * 1000.0
    times = clock(intervals)
    check(2 <= len(times) <= 4096, "骨差读取需要 2 至 4096 个时刻")
    for arm, key in (old, new):
        check(
            arm
            and c.view_layer.objects.get(arm.name) == arm
            and arm.type == "ARMATURE"
            and arm.data.pose_position == "POSE"
            and key
            and key in arm.pose.bones,
            "需要当前视图层内的姿态骨架和骨名",
        )
    check(old != new, "请选择两根独立姿态骨")
    original, ref = old
    target, dst = new
    a = original.data.bones[ref].length * scale
    b = target.data.bones[dst].length * scale
    check(abs(a - b) <= 0.001, "请先匹配两根姿态骨的长度")
    mark = [0.0, float(a) if tail else 0.0, 0.0]
    prev = c.scene.frame_current, c.scene.frame_subframe
    try:
        result = []
        for t in times:
            dg = seek(c, t)
            m = matrix(original, ref, dg, scale)
            n = matrix(target, dst, dg, scale)
            result.append(knot(t, anchor, axis, m, n, mark))
        return result
    finally:
        c.scene.frame_set(prev[0], subframe=prev[1])


def sway(c, spec):
    from .orn_socket import matrix as rest_to_pose
    from .pose import stamp
    from .sway import Motion

    m = Motion(spec)
    rig = c.view_layer.objects.get(m.arm)
    check(
        rig and rig.type == "ARMATURE" and rig.data.pose_position == "POSE" and m.bone in rig.pose.bones,
        "请指定当前层内的柔摆姿态骨",
    )
    sc = c.scene
    before = sc.frame_current, sc.frame_subframe
    unit = sc.unit_settings.scale_length * 1000.0
    try:
        track = [rest_to_pose(rig, m.bone, seek(c, t), unit) for t in m.times]
        out, result = m.expand(track, sc.render.fps / sc.render.fps_base)
        result["驱动摘要"] = stamp([x.tolist() for x in track])
        return out, result
    finally:
        sc.frame_set(before[0], subframe=before[1])
