# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Mount explicitly provided layers to a rest bone and existing scalar controls."""

import numpy as np

from .actuator import PREFIX
from .core import check
from .lock_mesh import CHECK, number_array, status
from .locks import describe


def mount(objects, rig, bone):
    from mathutils import Matrix

    check(rig.type == "ARMATURE" and bone in rig.data.bones, "需要有效随动骨")
    joint = rig.data.bones[bone]
    check(not joint.use_relative_parent, "需要普通骨骼父级")
    inverse = (rig.matrix_world @ joint.matrix_local @ Matrix.Translation((0, joint.length, 0))).inverted()
    for obj in objects:
        check(not obj.parent and not obj.library, "只装入未绑定的本地件")
    for obj in objects:
        obj.parent = rig
        obj.parent_type = "BONE"
        obj.parent_bone = bone
        obj.matrix_parent_inverse = inverse


def morph(pairs, layers, parts, master, channel, unit):
    """Build a driven shape against the same named locks. Never bind to an arbitrary property."""
    import bpy

    from .locks import label

    key = PREFIX + label(channel)
    check(unit > 0 and channel != "原位", "控制名或单位错误")
    check(key in master and type(master[key]) in (float, int), "缺少控制 " + channel)
    target = describe(parts)
    check(set(target) <= set(pairs), "目标层不匹配")
    changes = {}
    for name, locks in target.items():
        source = layers[name]
        check(
            [(t.name, t.cols, t.steps, len(t.keys), t.ribbon) for t in locks]
            == [(t.name, t.cols, t.steps, len(t.keys), t.ribbon) for t in source],
            "目标布线或顺序不同",
        )
        data = pairs[name][0].data
        check(not data.shape_keys or channel not in data.shape_keys.key_blocks, "随动目标已存在")
        p = np.vstack([t.points for t in locks])
        base = np.vstack([t.points for t in source])
        if np.abs(p - base).max() > 1.0e-7:
            changes[name] = p
    for name, p in changes.items():
        obj = pairs[name][0]
        if not obj.data.shape_keys:
            obj.shape_key_add(name="原位", from_mix=False)
        block = obj.shape_key_add(name=channel, from_mix=False)
        block.data.foreach_set("co", number_array(p / unit))
        curve = block.driver_add("value")
        driver = curve.driver
        driver.type = "AVERAGE"
        var = driver.variables.new()
        var.name = "strength"
        var.type = "SINGLE_PROP"
        var.targets[0].id = master
        var.targets[0].data_path = '["' + bpy.utils.escape_identifier(key) + '"]'
        obj[CHECK] = status(obj)
    return list(changes)
