# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read the currently evaluated meshes and the verified stage. No edits to mesh, selection or camera."""

from . import json_io as json

from . import lock_mesh, orn_mesh, photo_scene
from .core import check
from .live import array
from .photo_cover import evaluated
from .photo_pick import capture
from .pose import stamp


def named(o, mesh):
    from .pick_parts import describe

    owner = o.get("生成器")
    if owner == lock_mesh.OWNER:
        key = lock_mesh.SOURCE
    elif owner == orn_mesh.OWNER:
        key = orn_mesh.SOURCE
    else:
        return None
    check(key in o, "缺少分段配方 " + o.name)
    doc = json.loads(o[key])
    return describe(
        doc,
        owner == lock_mesh.OWNER,
        len(mesh.vertices),
        array(mesh.loops, "vertex_index", 1, "i").ravel(),
        array(mesh.polygons, "loop_total", 1, "i").ravel(),
    )


def stage(c, objects, pixels, *, limit=4, tolerance=0.001):
    reel = photo_scene.verify(c)
    view = reel["配方"]["机位"][reel["当前"][0]]
    s = c.scene
    check(
        type(objects) is list
        and 1 <= len(objects) <= 256
        and all(o and o.type == "MESH" and o.name != reel["幕布"] for o in objects)
        and len({o.name for o in objects}) == len(objects),
        "请明确选择不重复的网格，排除摄影幕布",
    )
    info = {o.name: [o] for o in objects}
    data = evaluated(c, info)
    dg = c.evaluated_depsgraph_get()
    active = {o.name: o.evaluated_get(dg) for o in objects}
    groups = {}
    for o in objects:
        spec = named(o, active[o.name].data)
        if spec is not None:
            groups[o.name] = spec
    cam = s.camera.data
    unit = s.unit_settings.scale_length * 1000.0
    result = capture(
        {name: g[0] for name, g in data.items()},
        view,
        pixels,
        groups=groups,
        tolerance=tolerance,
        limit=limit,
        clip_mm=(cam.clip_start * unit, cam.clip_end * unit),
    )
    for row in result["逐点"]:
        for hit in row["逐层"]:
            ob = active[hit["对象"]]
            mesh = ob.data
            tri = mesh.loop_triangles[hit["三角序"]]
            check(list(tri.vertices) == hit["点号"], "读回三角面点号变化")
            if hit["分段"]:
                group = ob.vertex_groups.get(hit["分段"])
                check(
                    group is not None
                    and all(
                        any(g.group == group.index and g.weight > 0 for g in mesh.vertices[i].groups)
                        for i in tri.vertices
                    ),
                    "求值顶点组与分段不符 " + ob.name,
                )
            face = mesh.polygons[tri.polygon_index]
            slot = face.material_index
            material = ob.material_slots[slot].material if slot < len(ob.material_slots) else None
            hit.update(求值面号=tri.polygon_index, 槽=slot, 材质=material.name if material else None)
    result.update(
        原生分段={k: len(v) for k, v in groups.items()},
        设备=reel["校验"],
        场景=s.name,
        视图层=c.view_layer.name,
        时刻=[s.frame_current, s.frame_subframe],
        投影峰差px=photo_scene._project(s, view),
        来源=sorted(info),
        口径="面号和点号属于当前依赖图的求值网格，所选范围以外的物体不参与。",
    )
    result["校验"] = stamp(result)
    return result


def lookup(values, index, key, label):
    if key is None:
        return index
    matches = [i for i, item in enumerate(values) if item["名称"] == key]
    check(len(matches) == 1, label + "不符")
    return matches[0]


def read(c, doc, shot=None):
    """Run a temporary view request, then restore the saved frame, camera and lights."""
    import math

    from .routes import number

    required = {"对象", "像素"}
    check(
        type(doc) is dict
        and required <= set(doc) <= required | {"机位", "灯光", "时刻", "返回层数", "并列容差mm"},
        "请列出对象和像素，可选机位、灯光、时刻、层数及并列容差",
    )
    names = doc["对象"]
    check(type(names) is list and all(type(x) is str and x for x in names), "对象应为网格名列表")
    objects = [c.view_layer.objects.get(k) for k in names]
    reel = photo_scene.verify(c)
    a, b = reel["当前"]
    s = c.scene
    saved = s.frame_current, s.frame_subframe
    when = doc.get("时刻", sum(saved))
    view = doc.get("机位")
    light = doc.get("灯光")
    if shot is not None:
        t = sum(shot["时刻"])
        check(
            ("时刻" not in doc or number(when, -1048574, 1048574, "时刻") == t)
            and ("机位" not in doc or view == shot["机位"]["名称"])
            and ("灯光" not in doc or light == shot["灯光"]),
            "请求与实拍的机位、灯光或时刻不一致",
        )
        when = t
        view = shot["机位"]["名称"]
        light = shot["灯光"]
    check(all(type(doc[k]) is str and doc[k] for k in ("机位", "灯光") if k in doc), "请提供明确名称")
    cfg = reel["配方"]
    v = lookup(cfg["机位"], a, view, "机位")
    l = lookup(cfg["灯组"], b, light, "灯光")
    t = number(when, -1048574, 1048574, "时刻")
    if "时刻" in doc or shot is not None:
        check(s.frame_start <= t <= s.frame_end, "时刻超出工程帧段")
    try:
        if (v, l) != (a, b):
            photo_scene.switch(c, v, l)
        if sum(saved) != t:
            s.frame_set(math.floor(t), subframe=t - math.floor(t))
        check(abs(s.frame_current + s.frame_subframe - t) < 1.0e-6, "未定位到指定时刻")
        result = stage(
            c, objects, doc["像素"], limit=doc.get("返回层数", 4), tolerance=doc.get("并列容差mm", 0.001)
        )
        if shot is not None:
            check(
                result["时刻"] == shot["时刻"]
                and result["机位"] == shot["机位"]
                and shot["尺寸"] == result["机位"]["尺寸"]
                and shot["摄影"] == stamp(cfg)
                and result["设备"] == shot["设备"]
                and shot["引擎"] == s.render.engine
                and shot["投影峰差px"] < 0.12,
                "相机、灯光、尺寸或原生投影不同",
            )
        return result
    finally:
        if (s.frame_current, s.frame_subframe) != saved:
            s.frame_set(saved[0], subframe=saved[1])
        if (v, l) != (a, b):
            photo_scene.switch(c, a, b)
        check(
            photo_scene.verify(c) == reel and (s.frame_current, s.frame_subframe) == saved, "摄影状态未恢复"
        )
