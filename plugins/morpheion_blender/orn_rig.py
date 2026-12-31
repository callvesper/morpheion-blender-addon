# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bake rigid material-frame tracks onto explicitly named Blender pose bones."""

import bpy
import numpy as np
from mathutils import Matrix

from . import orn_lace
from .core import check
from .flow_grid import transform
from .locks import label
from .orn_mesh import CHECK, GUIDE, OWNER, SOURCE, UNIT, editable, status
from .routes import canonical
from .sweep import normalized

PREFIX = "FKO_"


def curve(action, path, index, values, group):
    fc = action.fcurves.new(data_path=path, index=index, action_group=group)
    pts = fc.keyframe_points
    pts.add(len(values))
    co = np.column_stack([np.arange(1, len(values) + 1), values])
    pts.foreach_set("co", np.ascontiguousarray(co, dtype="f").ravel())
    for p in pts:
        p.interpolation = "LINEAR"
    fc.update()


def channels(rig, data, frames, unit, skip=()):
    action = bpy.data.actions.new("饰组 · 联动")
    try:
        for key, (head, tail, parent) in data.items():
            if key in skip:
                continue
            name = PREFIX + key
            pose = rig.pose.bones[name]
            pose.rotation_mode = "QUATERNION"
            rest = np.array(pose.bone.matrix_local)
            rest[:3, 3] *= unit
            delta = frames[key]
            if parent is not None:
                delta = np.linalg.inv(frames[parent]) @ delta
            local = np.linalg.inv(rest) @ delta @ rest
            quats = []
            for m in local:
                q = Matrix(m[:3, :3].tolist()).to_quaternion()
                if quats and quats[-1].dot(q) < 0:
                    q.negate()
                quats.append(q)
            path = pose.path_from_id("rotation_quaternion")
            for j, values in enumerate(np.asarray(quats).T):
                curve(action, path, j, values, name)
            location = local[:, :3, 3]
            if float(abs(location).max()) > 1.0e-6:
                path = pose.path_from_id("location")
                for j, values in enumerate(location.T):
                    curve(action, path, j, values / unit, name)
        rig.animation_data_create().action = action
        check(rig.animation_data.action_slot is not None, "未绑定原生动画槽")
        return action
    except Exception:
        bpy.data.actions.remove(action, do_unlink=True)
        raise


def mount(c, targets, bones, tracks, collection=None, name="饰件骨架", *, live=None):
    """Use world-space rest-to-pose matrices in mm. The caller owns scene length and fps."""
    check(
        c.mode == "OBJECT" and targets and 1 <= len(bones) <= 2048 and set(tracks) == set(bones),
        "需要一组明确的网格、骨架和轨迹",
    )
    unit = c.scene.unit_settings.scale_length * 1000.0
    seen = set()
    frames = {}
    size = len(next(iter(tracks.values())))
    check(2 <= size <= 2000 and size * len(bones) <= 400000, "绑定规模超预算，请分组")
    for k, (head, tail, parent) in bones.items():
        label(k)
        a, b = np.asarray(head, float), np.asarray(tail, float)
        check(
            a.shape == b.shape == (3,)
            and np.isfinite([a, b]).all()
            and np.linalg.norm(b - a) > 0.001
            and (parent is None or parent in seen)
            and len(tracks[k]) == size,
            "骨长、顺序或轨迹不同 " + k,
        )
        seen.add(k)
        frames[k] = transform(tracks[k])
    active = c.view_layer.objects.active
    selected = list(c.selected_objects)
    linked = set()
    for obj, guide, group, mapping in targets:
        orn_lace.validate(group, mapping, seen)
        check(
            obj.get("生成器") == OWNER
            and obj.get(GUIDE) == guide
            and obj[UNIT] == unit
            and obj[SOURCE] == canonical(group.raw)
            and obj[CHECK] == status(obj)
            and editable((obj, guide))
            and mapping
            and set(mapping) <= set(group.layers)
            and len(guide.data.vertices) == len(group.controls)
            and len(obj.data.vertices) == group.n,
            "饰组与绑定不符或已经绑定",
        )
        for o in (obj, guide):
            check(
                o not in linked
                and np.array_equal(np.array(o.matrix_world), np.eye(4))
                and not ({PREFIX + k for k in seen} & set(o.vertex_groups.keys())),
                "需要独立原位物体，避免原有骨组重名",
            )
            linked.add(o)
    from .orn_live import install, validate

    links = validate(c, live, bones, frames, unit)
    data = bpy.data.armatures.new(name)
    rig = bpy.data.objects.new(name, data)
    mods = []
    groups = []
    action = None
    try:
        (collection or c.scene.collection).objects.link(rig)
        for item in selected:
            item.select_set(False)
        rig.select_set(True)
        c.view_layer.objects.active = rig
        c.view_layer.update()
        check("FINISHED" in bpy.ops.object.mode_set(mode="EDIT"), "无法编辑骨架")
        for key, (head, tail, parent) in bones.items():
            bone = data.edit_bones.new(PREFIX + key)
            bone.head = tuple(np.asarray(head) / unit)
            bone.tail = tuple(np.asarray(tail) / unit)
            if parent is not None:
                bone.parent = data.edit_bones[PREFIX + parent]
            bone.use_connect = False
        bpy.ops.object.mode_set(mode="OBJECT")
        for key, (head, tail, parent) in bones.items():
            bone = data.bones[PREFIX + key]
            check(
                np.max(abs(np.array(bone.head_local) * unit - head)) < 0.001
                and np.max(abs(np.array(bone.tail_local) * unit - tail)) < 0.001,
                "骨端复读超差 " + key,
            )
        data.display_type = "STICK"
        rig.hide_render = True
        rig["生成器"] = "morpheion_agentkit.orn_rig.1"
        for obj, guide, group, mapping in targets:
            for o in (obj, guide):
                vertex = {}
                for key in sorted(orn_lace.names(mapping)):
                    g = o.vertex_groups.new(name=PREFIX + key)
                    groups.append((o, g))
                    vertex[key] = g
                offset = 0
                for part in group.parts.values():
                    size0 = len(part.guide) if o == guide else len(part.points)
                    if part.layer in mapping:
                        record = mapping[part.layer]
                        if type(record) is str:
                            vertex[record].add(list(range(offset, offset + size0)), 1.0, "REPLACE")
                        else:
                            orn_lace.install(o, vertex, part, record, offset, o == guide)
                    offset += size0
                mod = o.modifiers.new(name=name, type="ARMATURE")
                mods.append((o, mod))
                mod.object = rig
                mod.use_vertex_groups = True
                mod.use_bone_envelopes = False
        install(rig, links, PREFIX)
        action = channels(rig, bones, frames, unit, links)
        c.scene.frame_set(c.scene.frame_current, subframe=c.scene.frame_subframe)
        rig.select_set(False)
        return rig
    except Exception:
        if c.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o, mod in reversed(mods):
            o.modifiers.remove(mod)
        for o, g in reversed(groups):
            o.vertex_groups.remove(g)
        bpy.data.objects.remove(rig, do_unlink=True)
        bpy.data.armatures.remove(data)
        if action is not None:
            bpy.data.actions.remove(action)
        raise
    finally:
        for item in selected:
            item.select_set(True)
        c.view_layer.objects.active = active
        c.view_layer.update()


def from_joints(c, pair, group, spec, collection=None):
    from .orn_motion import animate

    tracks = {}
    _, report = animate(group, spec, tracks=tracks)
    joints = {}
    for row in spec["关节"]:
        origin = np.asarray(row["支点"], float)
        vector = np.asarray(row.get("转轴", row.get("垂向", [0.0, 0.0, -1.0])), float)
        direction = normalized(vector, "关节方向为零")
        if direction[1] < -0.95:
            direction = -direction
        size = row.get("摆长mm", max(0.5, float(np.ptp(group.points, axis=0).max()) * 0.09))
        joints[row["名称"]] = (origin, origin + direction * size, row.get("上级"))
    return mount(c, [(*pair, group, report["绑定"])], joints, tracks, collection)
