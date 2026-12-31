# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Batch installation, replay and partial-failure rollback for absolute key infill."""

import hashlib

import numpy as np

from . import interpose_delta as delta
from .core import check
from .interpose import Recipe
from .interpose_keys import Target, identity, record, restore, stored
from .interpose_motion import review, seek, solve
from .pose import stamp


def batch(c, ob):
    check(
        c.mode == "OBJECT" and ob and ob.type == "MESH" and c.view_layer.objects.get(ob.name) == ob,
        "请选择已补样网格",
    )
    data = record(ob)
    members = data["成员"]
    check(
        ob.name in members and data["单位"] == c.scene.unit_settings.scale_length * 1000.0,
        "补样参与者或单位已改",
    )
    result = {}
    for name in members:
        o = c.view_layer.objects.get(name)
        check(o and o.type == "MESH", "批次成员缺失 " + name)
        row = record(o) if o != ob else data
        check(
            row["批次"] == data["批次"] and row["成员"] == members and row["单位"] == data["单位"],
            "批次校验失败 " + name,
        )
        result[o] = row
    return result


def verify(c, ob):
    rows = batch(c, ob)
    return dict(批次=rows[ob]["批次"], 成员={o.name: r["测量"] for o, r in rows.items()})


def revoke(c, ob):
    rows = batch(c, ob)
    clock = c.scene.frame_current, c.scene.frame_subframe
    for o, r in rows.items():
        restore(o)
    c.scene.frame_set(clock[0], subframe=clock[1])
    for o, r in rows.items():
        check(identity(o) == r["原件"], "撤回后原件校验不同 " + o.name)
    return dict(
        批次=rows[ob]["批次"], 撤回件数=len(rows), 撤回键数=sum(len(q["新增"]) for q in rows.values())
    )


def token(recipe, targets, trial, rows):
    digests = []
    for k, tab in trial.items():
        sha = hashlib.sha256()
        for t, p in sorted(tab.items()):
            sha.update(np.ascontiguousarray(p))
            sha.update(np.ascontiguousarray(targets[k].raw[t]))
        e = targets[k]
        sha.update(e.mask)
        digests.append([k, e.driver.name, e.original, rows[k], sha.hexdigest()])
    return stamp([recipe.digest, digests])


def evaluate(c, objects, spec, *, install=False, expected=None, validator=None, progress=None):
    recipe = Recipe(spec)
    check(
        c.mode == "OBJECT"
        and type(objects) is dict
        and set(objects) == set(recipe.rules) | recipe.drivers
        and len(set(objects.values())) == len(objects)
        and all(o and c.view_layer.objects.get(o.name) == o for o in objects.values()),
        "请显式指定当前视图层中互不重复的全部目标和承载",
    )
    config = c.scene.render
    check(config.frame_map_new == config.frame_map_old, "请关闭时间重映射")
    total = sum(
        sum(len(ts) + 2 for ts in r.period.values()) * len(objects[k].data.vertices)
        for k, r in recipe.rules.items()
        if objects[k].type == "MESH"
    )
    check(
        total <= 16000000 and all(o.type == "MESH" for k, o in objects.items() if k in recipe.rules),
        "需要有效网格且总取样不超过 1600 万点，请分批",
    )
    clock = c.scene.frame_current, c.scene.frame_subframe
    targets = {}
    keep = False
    try:
        for k, r in recipe.rules.items():
            obj = targets[k] = Target(c, objects[k], r)
            obj.driver = objects[r.driver]
        trial, rows = solve(c, recipe, objects, targets, progress)
        key = token(recipe, targets, trial, rows)
        check(expected is None or expected == key, "承载、原形或时间表已改，请重新试算")
        members = sorted(
            targets[k].o.name for k, entries in rows.items() if any(x["留键"] for x in entries)
        )
        if install:
            check(members, "全部时刻都在容差内，无须装入")
        for k, target in targets.items():
            if target.o.name in members:
                target.live = delta.create(c, target, rows[k], trial[k])
            check(identity(target.o) == target.original, "装入时原网格或原键变化 " + k)
        stats = review(c, targets, trial, rows, progress)
        for k, x in targets.items():
            if x.live:
                data = dict(
                    批次=key,
                    成员=members,
                    单位=x.unit,
                    原件=x.original,
                    补量=delta.read(x.o),
                    新增=x.live,
                    规则=spec,
                    代号=k,
                    测量=stats[k],
                )
                stored(x.o, data)
        proof = dict(
            批次=key,
            名称=recipe.name,
            写入=install,
            对象=stats,
            成员=members,
            新增键数=sum(len(t.live) for t in targets.values()),
            分段=rows,
        )
        if validator is not None:
            proof["联查"] = validator(c, objects, recipe)
            check(proof["联查"] is not False, "联查未通过")
        seek(c, clock[0] + clock[1])
        if members:
            verify(c, c.view_layer.objects[members[0]])
        keep = install
        return proof
    finally:
        if not keep:
            for obj in reversed(list(targets.values())):
                if obj.live:
                    restore(obj.o)
            c.scene.frame_set(clock[0], subframe=clock[1])
            for obj in targets.values():
                check(identity(obj.o) == obj.original, "临时补样后没有完整恢复 " + obj.o.name)
