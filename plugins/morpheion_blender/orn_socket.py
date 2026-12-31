# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Mount new ornament meshes on an existing deform bone. Keep the original carrier's clock."""

from . import json_io as json

import numpy as np

from .core import check
from .live import array
from .lock_guard import evaluated
from .orn_mesh import CHECK, GUIDE, SOURCE, UNIT, editable, status
from .ornament import Assembly


def matrix(rig, name, dg, unit):
    source = rig.evaluated_get(dg)
    w = np.asarray(source.matrix_world)
    bone = source.pose.bones[name]
    m = w @ np.array(bone.matrix) @ np.linalg.inv(np.asarray(bone.bone.matrix_local)) @ np.linalg.inv(w)
    m[:3, 3] *= unit
    r = m[:3, :3]
    check(
        np.isfinite(m).all() and np.max(abs(r.T @ r - np.eye(3))) < 1.0e-5 and np.linalg.det(r) > 0.0,
        "原骨存在缩放、切变或反射，不能承载刚件",
    )
    return m


def attach(c, pair, rig, name, *, end=None):
    obj, guide = pair
    unit = c.scene.unit_settings.scale_length * 1000.0
    check(
        c.mode == "OBJECT"
        and rig.type == "ARMATURE"
        and rig.name in c.view_layer.objects
        and name in rig.data.bones
        and rig.data.bones[name].use_deform
        and rig.data.bones[name].bbone_segments == 1
        and rig.data.pose_position == "POSE",
        "需要能变形、无分段的已有姿态骨",
    )
    check(
        editable(pair) and obj.get(GUIDE) == guide and obj[UNIT] == unit and obj[CHECK] == status(obj),
        "需要未绑定、单位一致的饰组和引导",
    )
    check(end is None or type(end) is int and 1 <= end <= 1200, "结束帧越界")
    g = Assembly(json.loads(obj[SOURCE]))
    points = (g.points, g.controls)
    for o, p in zip(pair, points, strict=True):
        check(
            np.array_equal(np.array(o.matrix_world), np.eye(4))
            and np.array_equal(array(o.data.vertices, "co", 3), (p / unit).astype("f"))
            and not set(o.vertex_groups.keys()) & set(rig.data.bones.keys()),
            "饰组需位于原位，不能有引导手改或同名骨组",
        )
    old = (c.scene.frame_current, c.scene.frame_subframe)
    groups = []
    mods = []
    peak = stretch = 0.0
    edges = array(obj.data.edges, "vertices", 2, "i")
    ref = np.linalg.norm(g.points[edges[:, 0]] - g.points[edges[:, 1]], axis=1)
    try:
        for o in pair:
            v = o.vertex_groups.new(name=name)
            groups.append((o, v))
            check(v.name == name, "骨组名称异常")
            v.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
            mod = o.modifiers.new(name="随原骨", type="ARMATURE")
            mods.append((o, mod))
            mod.object = rig
            mod.use_vertex_groups = True
            mod.use_bone_envelopes = False
        c.view_layer.update()
        times = [None] if end is None else range(2 * end - 1)
        for tick in times:
            if tick is not None:
                c.scene.frame_set(1 + tick // 2, subframe=0.5 * (tick % 2))
            dg = c.evaluated_depsgraph_get()
            m = matrix(rig, name, dg, unit)
            for o, p in zip(pair, points, strict=True):
                actual, _ = evaluated(o, dg, unit)
                peak = max(peak, float(abs(actual - (p @ m[:3, :3].T + m[:3, 3])).max()))
                if o == obj:
                    stretch = max(
                        stretch,
                        float(
                            abs(
                                np.linalg.norm(actual[edges[:, 0]] - actual[edges[:, 1]], axis=1) - ref
                            ).max()
                        ),
                    )
            check(max(peak, stretch) < 0.0015, f"第 {c.scene.frame_current_final:g} 帧随骨读回超差")
        return dict(原骨=name, 核对时刻数=len(times), 刚性边长峰差mm=stretch, 求值峰差mm=peak)
    except Exception:
        for o, m in reversed(mods):
            o.modifiers.remove(m)
        for o, v in reversed(groups):
            o.vertex_groups.remove(v)
        raise
    finally:
        if end is not None:
            c.scene.frame_set(old[0], subframe=old[1])
        c.view_layer.update()
