# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Two small, mirrored protective bellows. One welded wall, one open sector."""

import numpy as np

from .core import check


def pattern(s):
    title = "左风罩" if s == 1 else "右风罩"
    theta = np.linspace(0, 2 * np.pi, 49) if s == 1 else np.linspace(-0.81 * np.pi, 0.81 * np.pi, 43)
    rows = []
    for t in np.linspace(0.0, 1.0, 13):
        r = 39 + 6 * t + 1.8 * np.cos(4 * theta) * t
        rows.append(
            np.column_stack(
                (
                    s * (122.0 + r * np.sin(theta)),
                    -r * np.cos(theta),
                    63 - 132 * t + np.sin(3 * theta) * 3 * t,
                )
            ).tolist()
        )
    return dict(
        名称=title,
        厚度mm=0.5 if s == 1 else 0.0,
        缝合=[dict(甲=[title, "左"], 乙=[title, "右"])] if s == 1 else [],
        裁片=[dict(名称=title, 引导=rows, 固定行=2, 反面=s < 0)],
    )


def example(moving=True):
    cuts = []
    for s in (1, -1):
        g = dict(
            目标="衣件 · " + ("左风罩" if s == 1 else "右风罩"),
            轴向=[0, 0, -1],
            正向=[0, -1, 0],
            镜向=s,
            轴原点mm=[122 * s, 0, 63],
            扩口段mm=[23, 138],
            扩长mm=19,
            扩径mm=21,
            侧偏mm=[6, 4],
            留背度=[22, 67],
            内收=[25, 61, 0.22],
            褶形=dict(波数=6, 起相度=15, 偏转度=32, 振幅mm=2.3),
            让位=dict(方向度=-25, 半角度=[11, 42], 少放比例=0.28, 渐放段mm=[60, 103], 末端扩径比例=0.72),
        )
        if moving:
            g.update(
                屈曲=dict(
                    导向件="随动灯珠" + ("甲" if s == 1 else "乙"),
                    转折mm=157,
                    屈角度=[23, 85],
                    半角度=[20, 105],
                )
            )
        cuts.append(g)
    return dict(
        对象=cuts[0]["目标"],
        配方=dict(
            名称="双风罩",
            组=cuts,
            时段=[[1, 17, 2], [6, 10, 4]] if moving else [[1, 1, 1]],
            限移mm=54,
            拟合容差mm=0.22,
            主伸缩范围=[0.5, 2.9],
            留键容差mm=0.05,
            邻件=["中轴"],
        ),
    )


def motion(points, t):
    a = 0.14 * np.sin(2 * np.pi * t)
    b = np.cos(a)
    d = np.sin(a)
    return points @ np.array([[b, d, 0], [-d, b, 0], [0, 0, 1]]) + [0, 8 * np.sin(np.pi * t), 0]


def build(c, moving=True):
    import bpy

    from .cloth import Cloth
    from .cloth_mesh import build as create
    from .lock_mesh import bake

    c.scene.unit_settings.scale_length = 1.0
    c.scene.frame_start = 1
    c.scene.frame_end = 17 if moving else 1
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.016, depth=0.27)
    shaft = c.active_object
    shaft.name = "中轴"
    shaft.color = (0.17, 0.32, 0.44, 1.0)
    objects = []
    for s, g in zip([1, -1], example(moving)["配方"]["组"], strict=True):
        spec = pattern(s)
        o, _ = create(c, spec)
        objects.append(o)
        check(o.name == g["目标"], "风罩试片重名")
        o.color = (0.24, 0.49, 0.65, 1.0) if s == 1 else (0.68, 0.29, 0.17, 1.0)
        if moving:
            body = Cloth(spec)
            ts = np.linspace(0.0, 1.0, 17)
            bake(o, np.array([motion(body.skin, t) for t in ts]), 1000.0)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.009)
            tip = c.active_object
            tip.name = g["屈曲"]["导向件"]
            tip.color = (0.8, 0.67, 0.29, 1.0)
            for i, t in enumerate(ts):
                a = np.deg2rad(12.0 + 78.0 * np.sin(t * np.pi) ** 2)
                tip.location = (
                    motion(np.array([s * 122.0, -125.0 * np.sin(a), -94 - 125.0 * np.cos(a)]), t) / 1000.0
                )
                tip.keyframe_insert(data_path="location", frame=i + 1)
            for fc in tip.animation_data.action.fcurves:
                for pt in fc.keyframe_points:
                    pt.interpolation = "LINEAR"
    bpy.ops.object.select_all(action="DESELECT")
    active = objects[0]
    c.view_layer.objects.active = active
    active.select_set(True)
    c.scene.frame_set(1)
    return active
