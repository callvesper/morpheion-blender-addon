# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read-only sampling of an existing native photo scene. All temporary switches are reversed."""

from hashlib import sha256

import bpy
import numpy as np

from . import burst, photo_frame, photo_scene
from .core import check
from .live import array
from .pose import stamp


def snapshot(c, doc, topology=None):
    graph = c.evaluated_depsgraph_get()
    unit = c.scene.unit_settings.scale_length * 1000.0
    probes = {k: [] for k in doc["对象"]}
    pts = [None] * len(doc["观察点"])
    for j, (_, k, i) in enumerate(doc["观察点"]):
        probes[k].append((j, i))
    parts = []
    for name in doc["对象"]:
        ob = c.view_layer.objects.get(name)
        check(ob and ob.type == "MESH" and not ob.hide_render and ob.visible_get(), "需要可见网格 " + name)
        item = ob.evaluated_get(graph)
        mesh = item.data
        v = array(mesh.vertices, "co", 3)
        m = np.asarray(item.matrix_world, dtype="f")
        check(
            len(v) > 0 and np.isfinite(m).all() and np.isfinite(v).all() and len(mesh.polygons) > 0,
            "顶点为空或非法 " + name,
        )
        for j, i in probes[name]:
            check(i < len(v), "观察点超出顶点数 " + name)
            pts[j] = ((m[:3, :3].astype(float) @ v[i] + m[:3, 3]) * unit).tolist()
        h = sha256()
        loops = array(mesh.loops, "vertex_index", 1, "i")
        counts = array(mesh.polygons, "loop_total", 1, "i")
        if topology is not None and probes[name]:
            key = sha256(loops)
            key.update(counts)
            record = (len(v), len(counts), key.hexdigest())
            check(topology.setdefault(name, record) == record, "跟踪点所在网格的点数或面序变化 " + name)
        for a in (m, v, loops, counts):
            h.update(np.ascontiguousarray(a))
        parts.append([name, len(v), len(mesh.polygons), h.hexdigest()])
    return dict(形体=stamp([unit, parts]), 点位mm=pts)


def describe(c, doc, stage, origin):
    s = c.scene
    rr = s.render
    check(
        rr.frame_map_old == rr.frame_map_new
        and rr.engine == "BLENDER_EEVEE_NEXT"
        and not rr.use_motion_blur,
        "请使用无运动模糊和重映射的 EEVEE 摄影场景",
    )
    settings = dict(范围=[s.frame_start, s.frame_end], 源帧率=rr.fps, 基准=rr.fps_base)
    pending = burst.parameters(doc, stage["配方"], settings["范围"], rr.fps, rr.fps_base)
    inventory = []
    for i, j in pending["机灯序号"]:
        if photo_scene.verify(c)["当前"] != [i, j]:
            photo_scene.switch(c, i, j)
        inventory.append(photo_scene.verify(c)["校验"])
    return dict(
        类型="连拍/1",
        来源=origin,
        连拍=doc,
        摄影=stage["配方"],
        时间=settings,
        条件=pending,
        设备=inventory,
        求值器=bpy.app.version_string,
    )


def run(c, request, origin, start, receive, *, limit=None):
    """Callbacks get the checked header and actual frame. Render only on demand."""
    doc = burst.recipe(request)
    stage = photo_scene.verify(c)
    s = c.scene
    initial = (s.frame_current, s.frame_subframe)
    selection = (c.active_object, list(c.selected_objects))
    topology = {}
    original = snapshot(c, doc, topology)
    samples = []
    try:
        meta = describe(c, doc, stage, origin)
        known = start(meta)
        n = meta["条件"]["取景数"]
        check(type(known) is int and 0 <= known <= n, "已存数量有误")
        stop = n if limit is None else min(n, known + limit)
        prev = None
        for row in burst.schedule(doc):
            if row["序号"] > stop:
                break
            k = row["镜次"]
            i, sub = row["时刻"]
            if k != prev:
                photo_scene.switch(c, *meta["条件"]["机灯序号"][k])
                prev = k
            s.frame_set(i, subframe=sub)
            check(
                [s.frame_current, s.frame_subframe] == row["时刻"]
                and photo_scene.verify(c)["校验"] == meta["设备"][k],
                "时钟或机灯变化",
            )
            taken = snapshot(c, doc, topology)
            sample = dict(**row, **taken)

            def shoot(path):
                info = photo_frame.shoot(c, path, origin)
                check(info["时刻"] == row["时刻"] and taken == snapshot(c, doc), "实拍后选定网格或时间变化")
                return info

            receive(sample, shoot)
            samples.append(sample)
    finally:
        s.frame_set(initial[0], subframe=initial[1])
        if photo_scene.verify(c)["当前"] != stage["当前"]:
            photo_scene.switch(c, *stage["当前"])
        check(
            c.scene == s
            and photo_scene.verify(c) == stage
            and (s.frame_current, s.frame_subframe) == initial
            and (c.active_object, list(c.selected_objects)) == selection
            and snapshot(c, doc) == original,
            "摄影、选择、时间或几何未还原",
        )
    return dict(
        场景复原=True,
        已查=len(samples),
        总数=n,
        工作单=stamp(meta),
        形体时序=stamp(samples),
        观察=burst.motion(doc, [r["点位mm"] for r in samples]) if len(samples) == n else [],
        尺寸=meta["条件"]["尺寸"],
        帧率=meta["条件"]["帧率"],
    )
