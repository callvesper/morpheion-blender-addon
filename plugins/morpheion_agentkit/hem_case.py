# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A narrow hanging panel driven by a rotating support, and an independent pinned cover."""

import numpy as np

from .cloth import Cloth
from .core import check


def pattern(thick=0.52):
    width = np.array([86.0, 82.0, 79.0, 72.0, 67.0, 63.0, 58.0, 54.0, 52.0, 53.0, 57.0, 64.0, 79.0])
    u = np.linspace(-1.0, 1.0, 15)
    t = np.linspace(0.0, 1.0, len(width))
    rows = []
    for size, v in zip(width, t):
        row = np.stack(
            [
                u * size + 8 * np.sin(v * 4),
                np.cos(np.pi * 2 * u + v * 2.0) * (2.0 + 3 * v),
                (0.0 * u + 1.0) * (146.0 - 316.0 * v) + 4.0 * v * u,
            ],
            axis=1,
        )
        rows.append(row.tolist())
    return dict(名称="短帘", 厚度mm=thick, 裁片=[dict(名称="前片", 引导=rows, 加密=[2, 2], 固定行=2)])


def example(moving=True):
    p = dict(
        名称="回摆",
        裁片="前片",
        保护行=8,
        限移mm=65.0,
        主伸缩范围=[0.54, 1.75],
        纵向站=[[0, 1, 0, 0, 0], [0.36, 1.08, -3, 3, 1], [0.71, 1.21, -11, 6, 0], [1, 1.253, -4, 11, -1.0]],
        摆缘=dict(起点=0.45, 站=[[0, 0, 2, 14], [0.38, 0, -1, 2], [0.62, 0, 0, 8], [1, 0, 1, -18]]),
        褶形=[dict(振幅mm=3.2, 波数=2.1, 起相度=13.0, 偏转度=74.0, 起幅=0.0, 止幅=1.0)],
    )
    if moving:
        p.update(
            随动=dict(频率Hz=3.2, 阻尼比=0.81, 响应=[0.48, 0.17], 限幅mm=18.0, 收束帧=5),
            时段=[1, 17, 2],
            留键容差mm=0.047,
        )
    return dict(对象="衣件 · 短帘", 配方=p)


def motion(cloth):
    t = np.linspace(0.0, 1.0, 17)
    values = []
    x, y, z = cloth.rest.T
    v = np.clip((137.0 - z) / 300.0, 0.0, 1.0)
    for r in t:
        period = np.sin(2 * np.pi * r) * np.sin(np.pi * r) ** 2
        ang = period * (0.38 + 0.06 * v)
        p = np.column_stack(
            [
                x + period * (18 + v * 39),
                y * np.cos(ang) - (z - 146) * np.sin(ang),
                146.0 + (z - 146) * np.cos(ang) + y * np.sin(ang),
            ]
        )
        values.append(cloth.shell(p))
    return np.array(values)


def scene(c, moving=True):
    from .cloth_mesh import build
    from .lock_mesh import bake

    c.scene.frame_start = 1
    c.scene.frame_end = 17
    c.scene.unit_settings.scale_length = 1.0
    c.scene.render.fps = 24
    doc = pattern(0.52 if moving else 0.0)
    obj, guide = build(c, doc)
    if moving:
        bake(obj, motion(Cloth(doc)), 1000.0)
    c.view_layer.objects.active = obj
    obj.select_set(True)
    c.scene.frame_set(1)
    c.view_layer.update()
    check(c.view_layer.objects.get(obj.name) == obj, "未创建独立裁片")
    return obj
