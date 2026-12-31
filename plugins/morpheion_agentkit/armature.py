# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Create explicit deform bones in a disposable scene. Read back Blender weights and matrices."""

from contextlib import contextmanager
from collections import defaultdict
import bpy
from mathutils import Euler
import numpy as np

from .core import check


def guides(binding):
    """Interpose a passive rest frame near the -Y singularity in parent coordinates."""
    result = {}
    for j, (name, (head, tail, parent)) in enumerate(binding.bones.items()):
        forward = np.array([0.0, 1.0, 0.0])
        if parent is not None:
            a, b, _ = binding.bones[parent]
            forward = (b - a) / np.linalg.norm(b - a)
        direction = (tail - head) / np.linalg.norm(tail - head)
        if forward @ direction > -0.9:
            continue
        # The canonical axis least parallel to the pair, orthogonalized
        # against the parent's Y. Both resulting angles stay far from 180.
        axis = np.eye(3)[np.argmin(np.abs(forward))]
        lateral = axis - (axis @ forward) * forward
        lateral /= np.linalg.norm(lateral)
        helper = f"FK_Rest_{j:03d}"
        check(helper not in binding.bones, "骨名与静置辅助骨冲突")
        result[name] = (helper, head + lateral * max(1.0, 0.25 * np.linalg.norm(tail - head)))
    return result


def rest_check(rig, binding, unit):
    names = guides(binding)
    origin = np.array(rig.location) * unit
    check(set(rig.data.bones.keys()) == set(binding.keys) | {a for a, b in names.values()}, "骨架数量变化")
    peak = 0.0
    ortho = 0.0
    for key, (head, tail, parent) in binding.bones.items():
        bone = rig.data.bones[key]
        for v, w in ((bone.head_local, head), (bone.tail_local, tail)):
            peak = max(peak, float(np.linalg.norm(np.array(v) * unit + origin - w)))
        basis = np.array(bone.matrix_local)[:3, :3]
        ortho = max(ortho, float(abs(basis.T @ basis - np.eye(3)).max()))
        ancestor = bone.parent
        if key in names:
            check(
                ancestor is not None and ancestor.name == names[key][0] and not ancestor.use_deform,
                "辅助骨层级错误",
            )
            ancestor = ancestor.parent
        check(bone.use_deform and (ancestor.name if ancestor else None) == parent, "变形骨父级不符")
    check(peak < 0.001 and ortho < 5.0e-6, "骨架静置误差超限")
    return dict(静置辅助骨={k: v[0] for k, v in names.items()}, 骨端峰差mm=peak, 正交峰差=ortho)


def assign(obj, binding):
    for j, key in enumerate(binding.keys):
        check(not obj.vertex_groups.get(key), "骨名与现有顶点组冲突 " + key)
        group = obj.vertex_groups.new(name=key)
        check(group.name == key, "骨组被改名")
        column = binding.w[:, j]
        active = np.flatnonzero(column > 0.0)
        if not len(active):
            continue
        batches = defaultdict(list)
        for k in active:
            batches[float(np.float32(column[k]))].append(int(k))
        for value, ids in batches.items():
            group.add(ids, value, "REPLACE")


def read(obj, binding):
    layers = {obj.vertex_groups[key].index: i for i, key in enumerate(binding.keys)}
    weights = np.zeros_like(binding.w)
    for v in obj.data.vertices:
        for value in v.groups:
            if value.group in layers:
                weights[v.index, layers[value.group]] = value.weight
    shift = float(np.abs(binding.w - weights).max())
    error = float(np.abs(weights.sum(1) - 1.0).max())
    check(shift < 1.0e-7 and error < 2.0e-7 and np.array_equal(weights > 0, binding.w > 0), "骨组回读不符")
    return dict(骨数=len(binding.keys), 权重点数=len(weights), 回读峰差=shift, 归一峰差=error)


def read_joined(parts, rig, binding):
    result = {}
    for name, bone in binding.joined.items():
        ob = parts[name]
        if len(ob.modifiers) != 1:
            raise ValueError("随骨件应只有一个骨架修改器")
        mod = ob.modifiers[0]
        group = ob.vertex_groups.get(bone)
        check(
            mod.type == "ARMATURE"
            and mod.object == rig
            and mod.use_vertex_groups
            and not mod.use_bone_envelopes
            and not mod.use_deform_preserve_volume
            and group
            and mod.show_viewport
            and mod.show_render,
            "随骨件绑定不完整",
        )
        matter = {g.index for g in ob.vertex_groups if g.name in binding.bones}
        check(
            all(
                [(g.group, g.weight) for g in v.groups if g.group in matter] == [(group.index, 1.0)]
                for v in ob.data.vertices
            ),
            "随骨件权重已变",
        )
        result[name] = dict(骨骼=bone, 点数=len(ob.data.vertices))
    return result


@contextmanager
def mount(c, group, binding):
    check(c.mode == "OBJECT" and group.scene == c.scene, "需在空场景安装骨架")
    target = group.parts[binding.name]
    check(not target.modifiers, "蒙皮对象含已有修改器")
    data = bpy.data.armatures.new("试样骨骼")
    rig = bpy.data.objects.new("试样 · 骨架", data)
    mod = None
    original = set(target.vertex_groups.keys())
    followers = []
    for name in binding.joined:
        ob = group.parts[name]
        check(
            not ob.modifiers and not set(ob.vertex_groups.keys()).intersection(binding.keys),
            "随骨件已有修改器或同名骨组",
        )
    try:
        group.scene.collection.objects.link(rig)
        rig["蒙皮主体"] = binding.name
        check(
            np.allclose(np.asarray(target.matrix_world)[:3, :3], np.eye(3), rtol=0, atol=1.0e-7),
            "蒙皮对象有旋转或缩放",
        )
        # Do not round-trip through world space when the mesh uses a local origin.
        origin = np.asarray(target.location, dtype=float)
        rig.location = origin.tolist()
        frames = guides(binding)
        rig.select_set(True)
        c.view_layer.objects.active = rig
        c.view_layer.update()
        check("FINISHED" in bpy.ops.object.mode_set(mode="EDIT"), "骨架编辑未就绪")
        for key, (head, tail, parent) in binding.bones.items():
            if key in frames:
                helper, tip = frames[key]
                guide = data.edit_bones.new(helper)
                guide.head = tuple(head / group.unit - origin)
                guide.tail = tuple(tip / group.unit - origin)
                if parent:
                    guide.parent = data.edit_bones[parent]
                guide.use_deform = False
                parent = helper
            bone = data.edit_bones.new(key)
            check(bone.name == key, "骨骼被改名")
            bone.head = tuple(head / group.unit - origin)
            bone.tail = tuple(tail / group.unit - origin)
            if parent:
                bone.parent = data.edit_bones[parent]
            bone.use_connect = False
            bone.use_deform = True
        check("FINISHED" in bpy.ops.object.mode_set(mode="OBJECT"), "骨架编辑未退出")
        for helper, _ in frames.values():
            data.bones[helper].hide = True
            rig.pose.bones[helper].lock_location = (True, True, True)
            rig.pose.bones[helper].lock_rotation = (True, True, True)
            rig.pose.bones[helper].lock_rotation_w = True
            rig.pose.bones[helper].lock_scale = (True, True, True)
        rest_check(rig, binding, group.unit)
        rig.select_set(False)
        rig.show_in_front = True
        data.display_type = "STICK"
        assign(target, binding)
        mod = target.modifiers.new("骨架变形", "ARMATURE")
        mod.object = rig
        mod.use_vertex_groups = True
        mod.use_bone_envelopes = False
        mod.use_deform_preserve_volume = False
        for name, bone in binding.joined.items():
            ob = group.parts[name]
            layer = ob.vertex_groups.new(name=bone)
            followers.append((ob, layer, None))
            check(layer.name == bone, "随骨顶点组重名")
            layer.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
            arm = ob.modifiers.new("随骨 · " + bone, "ARMATURE")
            followers[-1] = (ob, layer, arm)
            arm.object = rig
            arm.use_vertex_groups = True
            arm.use_bone_envelopes = False
            arm.use_deform_preserve_volume = False
        read_joined(group.parts, rig, binding)
        c.view_layer.objects.active = target
        target.select_set(True)
        c.view_layer.update()
        yield rig
    finally:
        if c.mode == "EDIT_ARMATURE":
            bpy.ops.object.mode_set(mode="OBJECT")
        for ob, layer, arm in reversed(followers):
            if arm is not None:
                ob.modifiers.remove(arm)
            ob.vertex_groups.remove(layer)
        if mod is not None:
            target.modifiers.remove(mod)
        for name in reversed(binding.keys):
            if name not in original and name in target.vertex_groups:
                target.vertex_groups.remove(target.vertex_groups[name])
        bpy.data.objects.remove(rig, do_unlink=True)
        bpy.data.armatures.remove(data)
        c.view_layer.update()


def set_pose(c, rig, binding, rot, unit):
    for key in binding.keys:
        pb = rig.pose.bones[key]
        pb.rotation_mode = "QUATERNION"
        if key in rot and any(rot[key]):
            rest = pb.bone.matrix_local.to_quaternion()
            delta = Euler(np.radians(rot[key]), "XYZ").to_quaternion()
            pb.rotation_quaternion = rest.inverted() @ delta @ rest
        else:
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    rig.update_tag(refresh={"OBJECT"})
    c.view_layer.update()
    evaluated = rig.evaluated_get(c.evaluated_depsgraph_get())
    error, shift = 0.0, 0.0
    for key, ref in zip(binding.keys, binding.transforms(rot)):
        pb = evaluated.pose.bones[key]
        mat = np.array(pb.matrix @ pb.bone.matrix_local.inverted(), dtype=float)
        error = max(error, float(np.abs(mat[:3, :3] - ref[:3, :3]).max()))
        origin = np.array(rig.location) * unit
        offset = mat[:3, 3] * unit + origin - mat[:3, :3] @ origin
        shift = max(shift, float(np.linalg.norm(offset - ref[:3, 3])))
    check(error < 1.0e-5 and shift < 0.003, "骨架求值矩阵不一致")
    return dict(旋转矩阵峰差=error, 平移峰差mm=shift)
