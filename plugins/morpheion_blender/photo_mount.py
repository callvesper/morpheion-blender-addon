# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Pair new explicit mesh collections with a verified photo stage and its source scene."""

from copy import deepcopy

import bpy

from . import photo_scene as studio
from .core import check

EXTRA = "配套物件"


def links(group):
    check(
        group
        and not group.library
        and not group.override_library
        and not group.use_fake_user
        and not group.asset_data
        and len(group.children) == 0
        and not getattr(group, "animation_data", None)
        and not group.hide_render
        and not group.hide_viewport
        and len(group.objects) > 0,
        "需独立的本地网格集合，不能带子集合、动画或隐藏设置",
    )
    names = []
    for o in group.objects:
        check(
            o.type == "MESH"
            and not o.library
            and not o.override_library
            and o.instance_type == "NONE"
            and o.users_collection == (group,),
            "只可登记该集合独占的本地网格 " + o.name,
        )
        names.append(o.name)
    return sorted(names)


def validate(st, record):
    source = bpy.data.scenes[record["原场景"]]
    for name, targets in record.get(EXTRA, {}).items():
        g = st.collection.children.get(name)
        check(
            g and g == source.collection.children.get(name) and g.users == 2 and links(g) == targets,
            "摄影中的新增集合有改动 " + name,
        )


def roots(c):
    scene = c.scene
    check(
        c.mode == "OBJECT"
        and c.window
        and c.window.scene == scene
        and not scene.library
        and not scene.override_library,
        "需本地物体模式与当前场景",
    )
    if studio.ATTR in scene:
        rec = studio.verify(c)
        src = bpy.data.scenes[rec["原场景"]]
        return [src, scene], rec
    # A linked photo copy must be entered through its active stage.
    from . import json_io as json

    for s in bpy.data.scenes:
        if studio.ATTR in s:
            data = json.loads(s[studio.ATTR])["记录"]
            check(data["原场景"] != scene.name, "请在已建的摄影分场登记，防止破坏两个场景的共享关系")
    return [scene], None


def attach(c, g):
    scenes, photo = roots(c)
    names = links(g)
    check(
        g.users == 0 and all(n not in s.objects for n in names for s in scenes), "只可接入尚未链接的新集合"
    )
    mounted = []
    try:
        for s in scenes:
            s.collection.children.link(g)
            mounted.append(s)
        c.view_layer.update()
        check(all(k in c.view_layer.objects for k in names), "新增件未进入活动视图层")
        if photo is not None:
            check(studio._guard(c.scene, photo, without=g) == photo["校验"], "登记时摄影设备或原物件变化")
            revised = deepcopy(photo)
            revised.setdefault(EXTRA, {})[g.name] = names
            studio._save(c.scene, revised)
            check(studio.verify(c) == revised, "登记后摄影清单变化")
    except Exception:
        for s in reversed(mounted):
            s.collection.children.unlink(g)
        c.view_layer.update()
        if photo is not None:
            studio._save_original(c.scene, photo)
        raise
    return [s.name for s in scenes]


def audit(c, g, expected):
    scenes, photo = roots(c)
    check(
        [s.name for s in scenes] == expected
        and g
        and g.users == len(scenes)
        and all(s.collection.children.get(g.name) == g for s in scenes),
        "登记场景或共享关系变化",
    )
    names = links(g)
    if photo is not None:
        check(photo.get(EXTRA, {}).get(g.name) == names, "该集合未在摄影场景登记")
    return scenes, photo


def detach(c, g, expected):
    scenes, photo = audit(c, g, expected)
    if photo is not None:
        checksum = studio._guard(c.scene, photo, without=g)
    removed = []
    try:
        for s in reversed(scenes):
            s.collection.children.unlink(g)
            removed.append(s)
        c.view_layer.update()
        if photo is not None:
            check(studio._guard(c.scene, photo) == checksum, "移出时其他物件或摄影设置变化")
            revised = deepcopy(photo)
            del revised[EXTRA][g.name]
            if not revised[EXTRA]:
                del revised[EXTRA]
            studio._save(c.scene, revised)
            check(studio.verify(c) == revised, "移出后摄影清单变化")
    except Exception:
        for s in reversed(removed):
            s.collection.children.link(g)
        c.view_layer.update()
        if photo is not None:
            studio._save_original(c.scene, photo)
        raise
