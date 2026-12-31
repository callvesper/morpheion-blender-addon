# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Switch between evaluated pose states of an explicitly selected exported assembly."""

from . import json_io as json
import numpy as np
from .actuator import PREFIX
from .core import check
from .recall_pose import signatures
from .routes import canonical, number, vec

ATTR = "骨架验证姿势"


def record(group, rig, binding, control, profile, rows):
    from .armature import set_pose
    import bpy

    frames = []
    centers, shapes, _ = profile
    for (name, ref, rot, train), row in zip(binding.poses, rows, strict=True):
        check(row["名称"] == name, "试姿与记录不符")
        set_pose(bpy.context, rig, binding, rot, group.unit)
        values, turns = binding.cases[ref]
        frames.append(
            dict(
                名称=name,
                控制={k: values.get(k, 0.0) for k in shapes},
                骨={k: list(rig.pose.bones[k].rotation_quaternion) for k in binding.keys},
                转轴={k: np.radians(turns.get(k, [0.0, 0.0, 0.0])).tolist() for k in centers},
                求值=row["求值摘要"],
            )
        )
    set_pose(bpy.context, rig, binding, {}, group.unit)
    group.parts[control["主件"]][ATTR] = canonical(dict(主件=control["主件"], 骨架=rig.name, 分档=frames))


def data(master):
    text = master.get(ATTR, "")
    check(type(text) is str and 0 < len(text) < 4 * 1024 * 1024, "请选择带骨架验证姿势的主体")
    value = json.loads(text)
    check(
        type(value) is dict
        and set(value) == {"主件", "骨架", "分档"}
        and value["主件"] == master.get("部件")
        and type(value["分档"]) is list
        and 2 <= len(value["分档"]) <= 49,
        "姿势记录无效",
    )
    return value


def context(c):
    master = c.active_object
    check(master and master.type == "MESH" and c.mode == "OBJECT", "在物体模式选中主体")
    info = data(master)
    scene = c.scene
    rig = scene.objects.get(info["骨架"])
    objects = [o for o in scene.objects if o.get("部件") and o.get("控制样件")]
    parts = {o["部件"]: o for o in objects}
    check(
        len(objects) == len(parts)
        and parts.get(info["主件"]) == master
        and rig
        and rig.type == "ARMATURE"
        and set(parts) == set(info["分档"][0]["求值"]),
        "骨架或部件不同",
    )
    body = parts.get(rig.get("蒙皮主体"))
    check(
        body
        and len(body.modifiers) > 0
        and body.modifiers[0].type == "ARMATURE"
        and body.modifiers[0].object == rig,
        "骨架绑定不同",
    )
    return info["分档"], master, rig, parts


def switch(c, index):
    frames, master, rig, parts = context(c)
    check(type(index) is int and 0 <= index < len(frames), "姿势编号无效")
    pose = frames[index]
    check(
        set(pose) == {"名称", "控制", "骨", "转轴", "求值"}
        and set(pose["骨"]) == {b.name for b in rig.data.bones if b.use_deform}
        and set(pose["控制"]) == {k[len(PREFIX) :] for k in master.keys() if k.startswith(PREFIX)}
        and set(pose["转轴"]) <= set(parts)
        and set(pose["求值"]) == set(parts),
        "姿势字段与工程不符",
    )
    from . import rig_clock

    if rig_clock.ATTR in master:
        return rig_clock.jump(c, index, master, rig, parts, frames)
    controls = {k: number(v, 0, 1, "形态") for k, v in pose["控制"].items()}
    rotations = {k: vec(v, 4, 1.0001, "四元数") for k, v in pose["骨"].items()}
    turns = {k: vec(v, 3, 3.142, "转轴") for k, v in pose["转轴"].items()}
    check(
        all(
            abs(np.linalg.norm(q) - 1.0) < 1.0e-5 and rig.pose.bones[k].rotation_mode == "QUATERNION"
            for k, q in rotations.items()
        ),
        "骨骼模式或旋转数据改变",
    )
    current = (
        {k: float(master[PREFIX + k]) for k in controls},
        {k: list(rig.pose.bones[k].rotation_quaternion) for k in rotations},
        {k: list(parts[k].rotation_euler) for k in turns},
    )
    signatures_now = signatures(c, parts)

    def matches(frame):
        # Points alone miss edits like -q (the same rotation) and controls which
        # have zero support in the current pose. Euler channels use float32.
        return (
            frame["求值"] == signatures_now
            and frame["控制"] == current[0]
            and frame["骨"] == current[1]
            and set(frame["转轴"]) == set(current[2])
            and all(
                np.asarray(v, dtype=np.float32).tolist() == current[2][k] for k, v in frame["转轴"].items()
            )
        )

    check(any(matches(frame) for frame in frames), "当前有未登记的控制或形状，保留手动修改")

    def apply(values, bones, angles):
        for k, v in values.items():
            master[PREFIX + k] = v
        for k, v in bones.items():
            rig.pose.bones[k].rotation_quaternion = v
        for k, v in angles.items():
            parts[k].rotation_euler = v
        master.update_tag(refresh={"OBJECT"})
        rig.update_tag(refresh={"OBJECT"})
        c.view_layer.update()

    try:
        apply(controls, rotations, turns)
        check(signatures(c, parts) == pose["求值"], "姿势与实测点位不同，已退回")
    except Exception:
        apply(*current)
        raise
    return pose["名称"]
