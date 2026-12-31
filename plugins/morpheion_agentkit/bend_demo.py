# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Construct a new time-sampled two-bone study without loading any other scene."""

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from .core import check


def group(obj, name, data):
    g = obj.vertex_groups.new(name=name)
    check(g.name == name, "试片顶点组重名")
    by_value = {}
    for i, w in enumerate(data):
        if w > 0.0:
            by_value.setdefault(float(w), []).append(i)
    for w, ids in by_value.items():
        g.add(ids, w, "REPLACE")


def make(c, trial):
    check(c.mode == "OBJECT" and not c.scene.objects, "请从空场景建立试片")
    unit = 1000.0 * c.scene.unit_settings.scale_length
    data = bpy.data.meshes.new("关节 · 材料")
    data.from_pydata((trial.p / unit).tolist(), [], trial.f.tolist())
    check(not data.validate(verbose=False), "导入网格被自动修改")
    data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), bool))
    data.update()
    obj = bpy.data.objects.new(trial.spec["名称"], data)
    c.scene.collection.objects.link(obj)
    group(obj, "近端", 1.0 - trial.w)
    group(obj, "远端", trial.w)
    protected = np.zeros(len(trial.p))
    protected[trial.frozen] = 1.0
    group(obj, "保护材料", protected)
    group(obj, "作用材料", trial.influence)
    arm = bpy.data.armatures.new("关节 · 两骨")
    rig = bpy.data.objects.new("关节 · 骨架", arm)
    c.scene.collection.objects.link(rig)
    rig.select_set(True)
    c.view_layer.objects.active = rig
    c.view_layer.update()
    check("FINISHED" in bpy.ops.object.mode_set(mode="EDIT"), "试片骨架编辑未就绪")
    center = trial.center / unit
    length = max(0.002, float(np.ptp(trial.p, axis=0).max() / unit * 0.46))
    shaft = trial.bend.params["骨向"] * length
    first = arm.edit_bones.new("近端")
    first.head, first.tail = tuple(center - shaft), tuple(center)
    end = arm.edit_bones.new("远端")
    end.head, end.tail = tuple(center), tuple(center + shaft)
    end.parent = first
    end.use_connect = True
    check("FINISHED" in bpy.ops.object.mode_set(mode="OBJECT"), "试片骨架编辑未退出")
    rig.select_set(False)
    arm.display_type = "STICK"
    arm.show_axes = False
    target = rig.pose.bones["远端"]
    target.rotation_mode = "QUATERNION"
    axis = target.bone.matrix_local.to_3x3().inverted() @ Vector(trial.axis)
    for t, angle in enumerate(trial.angles, 1):
        target.rotation_quaternion = Quaternion(axis, float(np.radians(angle)))
        check(target.keyframe_insert(data_path="rotation_quaternion", frame=t), "骨架动画打帧失败")
    for f in rig.animation_data.action.fcurves:
        for k in f.keyframe_points:
            k.interpolation = "LINEAR"
        f.update()
    mod = obj.modifiers.new("线性蒙皮", "ARMATURE")
    mod.object = rig
    mod.use_vertex_groups = True
    mod.use_bone_envelopes = False
    mod.use_deform_preserve_volume = False
    obj.select_set(True)
    c.view_layer.objects.active = obj
    c.scene.frame_start = 1
    c.scene.frame_end = len(trial.angles)
    c.scene.render.fps = 24
    c.scene.frame_set(1)
    return obj
