# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A wind-gate bench with two moving vanes, a protected indicator and no external assets."""

import numpy as np

from .core import check
from .orn_mount import hinge
from .response import Response

KEYS = ["左片", "右片", "风标"]
SIGN = [1, -1, 0]


def pivot(s):
    return np.array([108.0 * s, 15.0 * s, -34.0 if s else 94.0])


def example():
    x = np.arange(49)
    pulse = np.interp(x, [0, 6, 13, 17, 24, 32, 41, 48], [0, 0, 68, 74, 21, 48, 0, 0])
    rules = []
    for k, s in zip(KEYS[:2], SIGN[:2], strict=True):
        rules.append(
            dict(
                骨名="FKO_" + k,
                支点mm=pivot(s).tolist(),
                门限=[4.0, 68.0],
                平移mm=[5 * s, 1.0, 14 * s],
                旋转=[[[0, 0, s], 39.0], [[0.5, s, 0.1], -13.0]],
                延迟帧=0.0 if s > 0 else 1.5,
                频率Hz=3.8 if s > 0 else 2.2,
                阻尼比=1.0 if s > 0 else 0.74,
                收尾帧=6,
            )
        )
    return dict(名称="风口挡片", 帧率=24, 起帧=1, 信号=pulse.tolist(), 响应=rules)


def geometry(s):
    center = pivot(s)
    tip = np.array([18.0 * s, 15.0 * s, 0.0]) if s else center + [62.0, 0.0, 26.0]
    lo = np.minimum(tip, center) + [0, -4, -34 if s else -12]
    hi = np.maximum(tip, center) + [0, 4, 42 if s else 12]
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    p = np.array([[x, y, z] for z in (0, 1) for x, y in corners])
    shape = lo + p * (hi - lo)
    shape[4:, 0] -= np.array([13.0, 3.0, 3.0, 13.0]) * s if s else 10.0
    faces = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, 4 + (i + 1) % 4, i + 4] for i in range(4)]
    return shape, faces


def baseline(r):
    moves = {}
    for key, s in zip(KEYS, SIGN, strict=True):
        o = pivot(s)
        tracks = []
        for t, angle in enumerate(r.x):
            phi = (0.14 * s if s else 1.0) * angle
            m = hinge(o, [0.0, 0.0, 1.0] if s else [0.0, 1.0, 0.0], phi)
            m[:3, 3] += [2.0 * np.sin(t * 0.32), 0.8 * np.sin(t * 0.21), 4.0 * np.sin(t * 0.22)]
            tracks.append(m)
        moves[key] = np.asarray(tracks)
    return moves


def build(c, spec):
    import bpy

    from .orn_rig import channels

    r = Response(spec)
    check(
        r.start == 1 and len(r.x) == 49 and r.fps == 24 and set(r.delta) == {"FKO_" + k for k in KEYS[:2]},
        "试架限 1–49 帧、24 fps、FKO_左片和 FKO_右片。已有工程请用联动面板",
    )
    s = c.scene
    s.render.fps = 24
    s.render.fps_base = 1.0
    s.frame_start = 1
    s.frame_end = 49
    s.unit_settings.scale_length = 1.0
    arm = bpy.data.armatures.new("挡片轴")
    rig = bpy.data.objects.new("风口试架", arm)
    s.collection.objects.link(rig)
    c.view_layer.objects.active = rig
    rig.select_set(True)
    arm.display_type = "STICK"
    bones = {}
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for k, sign in zip(KEYS, SIGN, strict=True):
            head = pivot(sign)
            tail = head + [0.0, 15.0, 60.0]
            b = arm.edit_bones.new("FKO_" + k)
            b.head = head / 1000.0
            b.tail = tail / 1000.0
            b.roll = 0.41 * sign
            bones[k] = (head, tail, None)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    for k, sign in zip(KEYS, SIGN, strict=True):
        p, faces = geometry(sign)
        mesh = bpy.data.meshes.new(k)
        mesh.from_pydata((p / 1000.0).tolist(), [], faces)
        mesh.update()
        obj = bpy.data.objects.new(k, mesh)
        s.collection.objects.link(obj)
        obj.color = (0.35 if sign else 0.81, 0.63, 0.85 if sign else 0.27, 1)
        g = obj.vertex_groups.new(name="FKO_" + k)
        g.add(list(range(len(p))), 1.0, "REPLACE")
        d = obj.modifiers.new("挡片随动", "ARMATURE")
        d.object = rig
    a = channels(rig, bones, baseline(r), 1000.0)
    a.name = "风口 · 原始动作"
    c.scene.frame_set(16, subframe=0.25)
    return rig


def measure(c, rig, r, *, active=True):
    """Compare meshes, including half frames, to independent normalized quaternion interpolation."""
    import hashlib

    from mathutils import Matrix

    from .flow_grid import apply
    from .live import array
    from .response_curves import rest_matrix

    clock = (c.scene.frame_current, c.scene.frame_subframe)
    tracks = baseline(r)
    expected = {}
    for key, s in zip(KEYS, SIGN, strict=True):
        name = "FKO_" + key
        rest = rest_matrix(rig.pose.bones[name], 1000.0)
        inv = np.linalg.inv(rest)
        original = tracks[key]
        motion = original @ r.delta[name] if active and name in r.delta else original
        local = inv @ motion @ rest
        frames = []
        for a, b in zip(local[:-1], local[1:], strict=True):
            qa = Matrix(a[:3, :3].tolist()).to_quaternion()
            qb = Matrix(b[:3, :3].tolist()).to_quaternion()
            if qa.dot(qb) < 0:
                qb.negate()
            half = np.eye(4)
            half[:3, :3] = np.asarray((qa + qb).normalized().to_matrix())
            half[:3, 3] = 0.5 * (a[:3, 3] + b[:3, 3])
            frames.extend([a, half])
        frames.append(local[-1])
        expected[key] = [apply(rest @ frame @ inv, geometry(s)[0]) for frame in frames]
    hashes = {k: hashlib.sha256() for k in KEYS}
    errors = []
    try:
        for j in range(len(frames)):
            c.scene.frame_set(r.start + j // 2, subframe=(j % 2) * 0.5)
            dg = c.evaluated_depsgraph_get()
            for key in KEYS:
                ob = c.scene.objects[key].evaluated_get(dg)
                p = array(ob.data.vertices, "co", 3)
                hashes[key].update(p)
                errors.append(
                    float(np.linalg.norm(p.astype(float) * 1000.0 - expected[key][j], axis=1).max())
                )
        check(max(errors) < 0.0004, "试件几何与预期不符 " + str(max(errors)))
        return dict(
            时刻=len(frames), 几何={k: h.hexdigest() for k, h in hashes.items()}, 峰差mm=max(errors)
        )
    finally:
        c.scene.frame_set(clock[0], subframe=clock[1])
