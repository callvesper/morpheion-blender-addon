# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Two independent deliberately uneven grids: a folded fabric and a tapered curved vane."""

import numpy as np

from .core import check


def example():
    return dict(
        试片={
            "下缘褶布": dict(
                样式="轻纱",
                基色="#60bea0",
                UV="试片坐标",
                不透明度=0.83,
                纹路=dict(方向="下缘", 结构="弧花", 间距mm=46.0, 宽度mm=30.0),
            ),
            "双线布": dict(
                样式="织物", UV="试片坐标", 纹路=dict(方向="上缘", 结构="双线", 间距mm=38.0, 宽度mm=32.0)
            ),
            "左缘褶布": dict(
                样式="织物",
                基色="#c08056",
                暗色="#4d2532",
                UV="试片坐标",
                纹路=dict(方向="左缘", 结构="晶格", 间距mm=42.0, 宽度mm=49.0),
            ),
            "沿轴弯片": dict(
                样式="晶片",
                UV="试片坐标",
                不透明度=1.0,
                纹路=dict(方向="片轴", 结构="晶格", 间距mm=76.0, 宽度mm=27.0),
            ),
            "右缘褶布": dict(
                样式="轻纱",
                UV="试片坐标",
                不透明度=0.81,
                纹路=dict(方向="右缘", 结构="弧花", 间距mm=44.0, 宽度mm=36.0),
            ),
        }
    )


def geometry(axis):
    rows, cols = (51, 28) if axis else (26, 49)
    ts = np.linspace(0, 1, rows)
    t = (0.075 * ts + 0.925 * ts**1.68)[:, None]
    u = np.linspace(0.0, 1.0, cols, endpoint=not axis)[None, :]
    if axis:
        v = 2 * np.pi * u
        radius = (0.16 + 0.84 * np.sin(np.pi * t) ** 1.23) * 102
        x = np.cos(v) * radius + 39 * np.sin(t * 6.24)
        y = -9 * np.sin(v) * (1.0 + t) + 64 * (t - 0.38) ** 2
        z = -145 + 290 * t + 0.0 * x
    else:
        s = u * 0.18 + 0.82 * u**1.8
        x = (s - 0.5) * (297 - 28 * t)
        y = 18 * np.cos(29 * s + 0.96 * t) * (1 - 0.52 * t) + 8 * np.sin(t * 6.83)
        z = -120 + 245 * t - 21 * np.cos(7 * np.pi * s) * (1.02 - 0.82 * t)
    p = np.stack((x, y, z), axis=2).reshape(-1, 3)
    index = np.arange(rows * cols).reshape(rows, cols)
    if axis:
        index = np.hstack([index, index[:, :1]])
    faces = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1)
    px, py = np.meshgrid(np.linspace(0.0, 1.0, index.shape[1]), ts)
    uv = np.stack([px, py], axis=2)
    loops = np.stack([uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]], axis=2)
    if axis:
        # Reverse the winding to point out along the elliptical cross section.
        faces = faces[:, :, ::-1]
        loops = loops[:, :, ::-1, :]
    return p, faces.reshape(-1, 4), loops.reshape(-1, 2)


def surface(c, name, spec, unit, offset):
    import bpy

    p, f, uv = geometry(spec["纹路"]["方向"] == "片轴")
    mesh = bpy.data.meshes.new("条带试片")
    mesh.from_pydata((p / unit).tolist(), [], f.tolist())
    mesh.update()
    layer = mesh.uv_layers.new(name="试片坐标")
    layer.uv.foreach_set("vector", np.ascontiguousarray(uv, dtype="f").ravel())
    obj = bpy.data.objects.new(name, mesh)
    c.scene.collection.objects.link(obj)
    obj.location = offset
    check(len(obj.data.vertices) == len(p), "试片重排")
    return obj
