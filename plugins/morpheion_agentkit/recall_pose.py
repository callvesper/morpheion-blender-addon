# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Switch only between verified rest and one recorded evaluation on a selected assembly."""

import hashlib
import numpy as np

from .actuator import PREFIX, apply
from .core import check
from .live import Frame
from .routes import number, vec


def signatures(c, parts):
    f = Frame(c)
    result = {}
    for key, obj in parts.items():
        mesh = f.surface(obj.name)
        h = hashlib.sha256(np.ascontiguousarray(mesh["v"]))
        h.update(np.ascontiguousarray(mesh["f"]))
        result[key] = h.hexdigest()
    return result


def assembly(c, raw):
    active = c.active_object
    check(
        raw.get("类型") == "峰值" and raw.get("动作绑定") and raw["档位"] != "静止",
        "请用含动作的峰值文件，静止档直接载入",
    )
    check(
        active
        and c.mode == "OBJECT"
        and active.type == "MESH"
        and active.select_get()
        and active.get("控制样件")
        and active.get("部件") == raw.get("部件"),
        "请在对象模式选原网或密网的对应可调部件",
    )
    recipe = active.get("放样配方")
    check(type(recipe) is str and recipe, "缺少样件原配方")
    digest = hashlib.sha256(recipe.encode()).hexdigest()
    side = next((k for k in ("原网", "密网") if raw.get(k + "摘要") == digest), None)
    check(side, "试件配方与峰值记录不符")
    # Only members of the explicit selection's own collections, sharing the
    # same exact recipe, are eligible. Ambiguous duplicates are rejected.
    members = {
        o
        for col in active.users_collection
        for o in col.objects
        if o.type == "MESH" and o.get("控制样件") and o.get("放样配方") == recipe
    }
    parts = {o.get("部件"): o for o in members}
    check(
        0 < len(members) == len(parts) == active.get("部件数") <= 12
        and set(parts) == set(raw["静止指纹"][side]),
        "可调组合缺件、重名或有同源副本",
    )
    check(
        all(
            o.name in c.view_layer.objects
            and not o.modifiers
            and not o.library
            and o.is_editable
            and not o.animation_data
            and not o.constraints
            for o in members
        ),
        "含动画、约束或不可编辑的部件只读",
    )
    return side, parts


def setup(c, raw):
    side, parts = assembly(c, raw)
    binding = raw["动作绑定"]
    master = binding["主件"]
    check(master in parts, "找不到动作主件")
    obj = parts[master]
    controls = binding["控制"]
    axes = binding["转轴"]
    check(
        type(controls) is list
        and type(axes) is list
        and len(set(controls)) == len(controls)
        and all(type(k) is str and k.isidentifier() and type(obj.get(PREFIX + k)) is float for k in controls)
        and sorted(controls) == sorted(k[len(PREFIX) :] for k in obj.keys() if k.startswith(PREFIX)),
        "控制集合变化",
    )
    check(
        len(set(axes)) == len(axes) and all(k in parts and parts[k].rotation_mode == "XYZ" for k in axes),
        "转轴或转角模式变化",
    )
    check(
        type(raw["形态"]) is dict
        and set(raw["形态"]) <= set(controls)
        and type(raw["旋转度"]) is dict
        and set(raw["旋转度"]) <= set(axes),
        "档位控制不符",
    )
    weights = {k: number(raw["形态"].get(k, 0.0), 0, 1, "形态") for k in controls}
    rotation = {k: vec(raw["旋转度"].get(k, [0, 0, 0]), 3, 180, "角度") for k in axes}
    before = raw["静止指纹"][side]
    posed = raw["邻件指纹"].copy()
    posed[raw["部件"]] = raw["全档读数"]["原网指纹" if side == "原网" else "新网指纹"]
    return (parts, master, controls, axes), weights, rotation, before, posed


def matches(args, weights, rotation):
    parts, master, controls, axes = args
    return all(abs(parts[master][PREFIX + k] - weights.get(k, 0.0)) <= 1e-8 for k in controls) and all(
        np.allclose(parts[k].rotation_euler, np.radians(rotation.get(k, [0.0, 0.0, 0.0])), rtol=0, atol=2e-7)
        for k in axes
    )


def switch(c, record, restore, callback):
    """All controls are numeric. A failed post-check restores the exact prior state."""
    args, weights, rotation, before, posed = setup(c, record)
    parts, master, controls, axes = args
    w, r = (weights, rotation) if restore else ({}, {})
    check(
        matches(args, w, r) and signatures(c, parts) == (posed if restore else before),
        "当前姿势不符。复现从静止开始，还原需保持记录档位",
    )
    old = {k: parts[master][PREFIX + k] for k in controls}
    turns = {k: parts[k].rotation_euler.copy() for k in axes}
    target = ({}, {}) if restore else (weights, rotation)
    try:
        apply(c, *args, *target)
        check(
            matches(args, *target) and signatures(c, parts) == (before if restore else posed),
            "动作回读不符，已撤销复现",
        )
        callback()
    except Exception:
        for k in controls:
            parts[master][PREFIX + k] = old[k]
        for k in axes:
            parts[k].rotation_euler = turns[k]
        parts[master].update_tag(refresh={"OBJECT"})
        c.view_layer.update()
        check(signatures(c, parts) == (posed if restore else before), "姿势回退不一致，请检查当前样件")
        raise
