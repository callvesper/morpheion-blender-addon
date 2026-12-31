# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Install a secondary UV chart without disturbing active or render maps."""

import numpy as np

from .band_metric import UV, measure
from .core import check
from .live import array, fingerprint
from .workbench import fingerprint as mesh_hash


def active(mesh):
    layers = mesh.uv_layers
    attr = mesh.attributes.active
    return dict(
        当前=layers.active.name if layers.active else "",
        渲染=[x.name for x in layers if x.active_render],
        克隆=[x.name for x in layers if x.active_clone],
        属性=attr.name if attr else "",
    )


def select(mesh, info):
    layers = mesh.uv_layers
    if info["当前"]:
        layers.active = layers[info["当前"]]
    for x in info["渲染"]:
        layers[x].active_render = True
    for x in info["克隆"]:
        layers[x].active_clone = True
    if info["属性"] and info["属性"] in mesh.attributes:
        mesh.attributes.active = mesh.attributes[info["属性"]]
    check(active(mesh) == info, "未能恢复原 UV 或活动属性")


def estimate(o, unit, uv, mode):
    mesh = o.data
    check(
        mesh.users == 1 and len(mesh.uv_layers) < 8 and UV not in mesh.attributes and uv in mesh.uv_layers,
        "毫米纹路需要独占网格和一个空闲的同名 UV 层位",
    )
    mat = np.array(o.matrix_world)[:3, :3]
    check(abs(np.linalg.det(mat)) > 1.0e-10, "纹路所在物体有退化缩放")
    p = array(mesh.vertices, "co", 3).astype(float) @ mat.T * unit
    ids = array(mesh.loops, "vertex_index", 1, "i").ravel()
    sizes = array(mesh.polygons, "loop_total", 1, "i").ravel()
    raw = array(mesh.uv_layers[uv].uv, "vector", 2)
    dest, report = measure(p, ids, sizes, raw, mode)
    return dest, dict(原层=uv, 原状态=active(mesh), 单位=unit, 坐标=fingerprint(dest), 量测=report)


def install(c, rows, jobs, installed):
    unit = c.scene.unit_settings.scale_length * 1000.0
    stash = {}
    for k, state in rows.items():
        methods = {
            (cfg["UV"], cfg["纹路"]["方向"])
            for slot, name in state["覆盖"].items()
            for cfg in [jobs[name][1]]
            if cfg.get("纹路")
        }
        if not methods:
            continue
        check(len(methods) == 1, "同一物体只能指定一个纹路基准")
        obj = c.scene.objects[k]
        stash[k] = estimate(obj, unit, *next(iter(methods)))
    for k, (output, report) in stash.items():
        state = rows[k]
        mesh = c.scene.objects[k].data
        uv = mesh.uv_layers.new(name=UV, do_init=False)
        check(uv, "未能建立纹路坐标")
        installed.append((mesh, uv, report["原状态"], state["网格"]))
        check(uv.name == UV, "纹路坐标重名")
        uv.uv.foreach_set("vector", output.ravel())
        select(mesh, report["原状态"])
        check(fingerprint(array(uv.uv, "vector", 2)) == report["坐标"], "纹路写入不符")
        state.update(纹路=report, 原网格=state["网格"], 网格=mesh_hash(mesh))


def inspect(c, ob, state):
    if "纹路" not in state:
        return
    mesh = ob.data
    t = state["纹路"]
    check(
        mesh.users == 1
        and UV in mesh.uv_layers
        and t["单位"] == c.scene.unit_settings.scale_length * 1000.0
        and fingerprint(array(mesh.uv_layers[UV].uv, "vector", 2)) == t["坐标"],
        "纹路层、共享状态或单位改变",
    )
    check(active(mesh) == t["原状态"], "请先恢复 UV 层与原活动属性")


def items(c, rows):
    return [
        (c.scene.objects[k].data, c.scene.objects[k].data.uv_layers[UV], v["纹路"]["原状态"], v["原网格"])
        for k, v in rows.items()
        if "纹路" in v
    ]


def remove(objects):
    for data, uv, active_state, old in reversed(objects):
        data.uv_layers.remove(uv)
        select(data, active_state)
        check(mesh_hash(data) == old, "撤下纹路后原网格摘要不符")
