# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Live armature roots carry a branch. Key the children's relative motion only."""

import numpy as np

from .core import check
from .flow_grid import apply
from .orn_socket import matrix
from .routes import canonical


def target(c, carrier, name):
    check(
        getattr(carrier, "type", None) == "ARMATURE"
        and carrier.name in c.view_layer.objects
        and type(name) is str
        and name in carrier.data.bones
        and carrier.data.pose_position == "POSE"
        and carrier.data.bones[name].bbone_segments == 1
        and carrier.data.bones[name].use_deform,
        "请选择一根未分段、参与变形的原骨",
    )
    return carrier, name


def validate(c, live, bones, frames, unit):
    """Validate integer samples before adding any new object. Nothing on the carrier is written."""
    if live is None:
        return {}
    check(
        type(live) is dict and live and live.keys() < bones.keys(), "原骨跟随需要有名称的根和独立的子运动"
    )
    links = {}
    for key, ref in live.items():
        check(
            type(ref) in (list, tuple) and len(ref) == 2 and bones[key][2] is None,
            "只有无上级的根骨可以跟随原骨",
        )
        links[key] = target(c, *ref)
    old = c.scene.frame_current, c.scene.frame_subframe
    try:
        for i in range(len(next(iter(frames.values())))):
            c.scene.frame_set(i + 1)
            dg = c.evaluated_depsgraph_get()
            for k, (rig, bone) in links.items():
                m = matrix(rig, bone, dg, unit)
                diff = m - frames[k][i]
                check(
                    float(np.abs(diff[:3, :3]).max()) <= 2.0e-6
                    and float(np.abs(diff[:3, 3]).max()) <= 0.001,
                    f"第 {i + 1} 帧根骨轨迹与原骨不同 " + k,
                )
    finally:
        c.scene.frame_set(old[0], subframe=old[1])
    return links


def install(rig, links, prefix):
    if not links:
        return
    for key, (parent, name) in links.items():
        root = rig.pose.bones[prefix + key]
        con = root.constraints.new("ARMATURE")
        con.name = "随原骨 · " + name
        con.use_bone_envelopes = False
        sub = con.targets.new()
        sub.target = parent
        sub.subtarget = name
        sub.weight = 1.0
    rig["原骨联动"] = canonical({k: [p.name, n] for k, (p, n) in links.items()})


def confirm(rig, key, carrier, name, dg, unit, p):
    from .orn_rig import PREFIX

    ref = matrix(carrier, name, dg, unit)
    copy = matrix(rig, PREFIX + key, dg, unit)
    v = np.asarray(p, float).reshape(-1, 3)
    gap = float(abs(apply(ref, v) - apply(copy, v)).max())
    check(gap < 0.001, "跟随根与承载骨分离")
    return gap
