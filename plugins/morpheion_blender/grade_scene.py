# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Replace only explicitly named recipes in a verified object-linked palette. Named, individually reversible revisions."""

from . import json_io as json
from copy import deepcopy

import bpy

from . import paint_bind as paint
from .core import check
from .grade import Adjustment
from .paint_native import build
from .pose import stamp
from .routes import canonical

ATTR = "造型台调色"
PREFIX = "_fk_grade_base_"
HISTORY = "造型台前序调色"
MAX_LAYERS = 8


def names(root):
    return {k for k in root.keys() if k.startswith(PREFIX)}


def plan(c, ob, doc):
    adj = Adjustment(doc)
    root, base, _ = paint._load(c, ob)
    if adj.prev is None:
        check(
            ATTR not in root and HISTORY not in root and not names(root),
            "已有调色或残留引用，请明确接续批次或单撤",
        )
        check(paint.verify(c, root) == base, "材质层记录不同")
    else:
        check(verify(c, ob)["批次"] == adj.prev, "接续批次和顶层不一致")
        check(len(history(root)) + 1 < MAX_LAYERS, "调色已达层数上限")
    adj.routes.resolve(base)
    changes = {}
    for key in adj.updates:
        source = base["材质"][adj.routes.sources[key]]
        mat = bpy.data.materials[source["名称"]]
        tag = json.loads(mat[paint.TAG])
        check(
            tag["生成器"] == paint.OWNER
            and tag["名称"] == adj.routes.sources[key]
            and tag["边界"] == source["边界"],
            "源材料标识或静止边界不同",
        )
        before = tag["材料"]
        after = adj.apply(key, before)
        changes[key] = before, after
    token = stamp([base, adj.digest])
    return root, base, changes, token


def assign(c, root, pack, materials):
    code = stamp(pack)
    for k, rec in pack["对象"].items():
        ob = c.scene.objects[k]
        for idx, key in rec["覆盖"].items():
            if key in materials:
                ob.material_slots[int(idx)].material = materials[key]
        tag = dict(对象=k, 类型=paint.OWNER, 摘要=code, 首件=root.name)
        if ob == root:
            tag["清单"] = pack
        ob[paint.ATTR] = canonical(tag)


def history(root):
    if HISTORY not in root:
        return []
    prior = json.loads(root[HISTORY])
    check(
        type(prior) is list and 0 < len(prior) < MAX_LAYERS and all(type(s) is dict for s in prior),
        "调色历史异常",
    )
    return prior


def restore_stack(root, chain):
    if chain:
        root[ATTR] = canonical(chain[-1])
    elif ATTR in root:
        del root[ATTR]
    if len(chain) > 1:
        root[HISTORY] = canonical(chain[:-1])
    elif HISTORY in root:
        del root[HISTORY]


def chain(root):
    prior = history(root)
    if ATTR in root:
        prior.append(json.loads(root[ATTR]))
    else:
        check(not prior and not names(root), "材质缺少顶层记录")
    return prior


def existing(c, ob):
    root, active, _ = paint._load(c, ob)
    items = chain(root)
    check(items and paint.verify(c, root) == active, "需要可核对的调色批次")
    used = set()
    previous = None
    for i, box in enumerate(items):
        data = box["记录"]
        origin = data["原批"]
        keys = data["保留"]
        report = data["测量"]
        current = items[i + 1]["记录"]["原批"] if i + 1 < len(items) else active
        plan = Adjustment(data["表"])
        route = plan.routes
        objects, slots = route.resolve(origin)
        check(
            box["校验"] == stamp(data)
            and report["原批次"] == stamp(origin)
            and data["当前"] == report["修订批次"] == stamp(current)
            and stamp([origin, plan.digest]) == report["批次"] == current["配方"]
            and current["对象"] == objects
            and current["材质"].keys() == set(origin["材质"]) | set(route.split)
            and plan.prev == previous
            and set(keys) == route.direct
            and set(plan.updates) == set(report["分项"])
            and report["改动槽数"] == len(slots)
            and report["改动物件数"] == len({n for n, _ in slots})
            and report["保护材质数"] == len(origin["材质"]) - len(route.direct)
            and all(report.get(k) == v for k, v in route.report(origin).items())
            and ("分槽" in report) == bool(route.split)
            and (i == 0 or report.get("层数") == i + 1 and report.get("接续") == previous),
            "调色历史、配方或支持范围已改变",
        )
        check(
            len(set(keys.values())) == len(keys)
            and not used.intersection(keys.values())
            and set(keys.values()) <= names(root),
            "旧材质引用缺失或重复",
        )
        used.update(keys.values())
        old = {}
        new = {}
        for k, state in origin["材质"].items():
            if k not in keys:
                check(state == current["材质"][k], "保护材质有变化 " + k)
        # Unchanged source materials still belong to live slots. A pointer on the root
        # is needed only for materials that lose all their users in this step.
        for src in sorted(set(route.sources.values())):
            state = origin["材质"][src]
            mat = bpy.data.materials.get(state["名称"])
            if src in keys:
                check(
                    mat
                    and root[keys[src]] == mat
                    and mat.users == 1
                    and paint.signature(mat) == state["指纹"],
                    "已保留的原材质另有用户或被修改 " + src,
                )
            else:
                check(mat and paint.signature(mat) == state["指纹"], "共用材料变化 " + src)
            old[src] = mat
        for k, src in route.sources.items():
            state = origin["材质"][src]
            mat = old[src]
            changed = current["材质"][k]
            m = bpy.data.materials.get(changed["名称"])
            check(m and m != mat and changed["边界"] == state["边界"], "修订层材质或边界失效")
            orig = json.loads(mat[paint.TAG])
            updated = json.loads(m[paint.TAG])
            check(
                orig["名称"] == src
                and updated["名称"] == k
                and orig["边界"] == updated["边界"] == state["边界"]
                and plan.apply(k, orig["材料"]) == updated["材料"]
                and summary(orig["材料"], updated["材料"], m) == report["分项"][k],
                "实际调色和表不符 " + k,
            )
            new[k] = m
        previous = report["批次"]
    check(used == names(root), "存在未登记的前层材质")
    return root, data, old, new


def verify(c, ob):
    return existing(c, ob)[1]["测量"]


def layers(c, ob):
    root, _, _, _ = existing(c, ob)
    return [
        dict(
            层=i + 1,
            名称=box["记录"]["表"]["名称"],
            批次=box["记录"]["测量"]["批次"],
            材质=sorted(box["记录"]["测量"]["分项"]),
        )
        for i, box in enumerate(chain(root))
    ]


def restore(c, root, base, old, new, links, prior):
    assign(c, root, base, old)
    restore_stack(root, prior)
    for name in links:
        if name in root:
            del root[name]
    paint._discard(new.values())
    c.view_layer.update()
    check(paint.verify(c, root) == base, "调色撤回后未能还原原材质")
    if prior:
        check(verify(c, root) == prior[-1]["记录"]["测量"], "撤回后原调色批次未还原")


def revoke(c, ob):
    root, data, old, new = existing(c, ob)
    restore(c, root, data["原批"], old, new, data["保留"].values(), chain(root)[:-1])
    out = dict(批次=data["测量"]["批次"], 恢复材质=len(old), 原批次=stamp(data["原批"]))
    if "分槽" in data["测量"]:
        out.update(合回槽数=data["测量"]["分出槽数"], 撤去材质=len(new))
    return out


def summary(before, after, mat):
    return dict(
        样式=before["样式"],
        原基色=before["基色"],
        现基色=after["基色"],
        原明度=before["明度"],
        现明度=after["明度"],
        修改字段=sorted(k for k, v in after.items() if k not in before or v != before[k]),
        节点数=len(mat.node_tree.nodes),
    )


def evaluate(c, ob, doc, *, install=False, expected=None, validator=None):
    root, base, changes, token = plan(c, ob, doc)
    check(expected is None or token == expected, "灯色参数或原材质层变化，请重新试算")
    route = Adjustment(doc).routes
    objects, slots = route.resolve(base)
    old = {k: bpy.data.materials[base["材质"][k]["名称"]] for k in sorted(set(route.sources.values()))}
    prior = chain(root)
    depth = len(prior) + 1
    stem = PREFIX + (str(depth) + "_" if prior else "")
    ids = {k: stem + str(i) for i, k in enumerate(sorted(route.direct))}
    keep = False
    started = False
    fresh = {}
    try:
        revised = deepcopy(base)
        revised["配方"] = token
        if route.split:
            revised["对象"] = objects
        summaries = {}
        for key, (before, after) in changes.items():
            bounds = base["材质"][route.sources[key]]["边界"]
            mat = fresh[key] = build(key, after, bounds)
            revised["材质"][key] = dict(名称=mat.name, 指纹=paint.signature(mat), 边界=bounds)
            summaries[key] = summary(before, after, mat)
        report = dict(
            名称=doc["名称"],
            批次=token,
            原批次=stamp(base),
            修订批次=stamp(revised),
            改动槽数=len(slots),
            改动物件数=len({o for o, _ in slots}),
            保护材质数=len(base["材质"]) - len(route.direct),
            分项=summaries,
            **route.report(base),
        )
        if prior:
            report.update(层数=depth, 接续=doc["接续"])
        rec = dict(表=doc, 原批=base, 保留=ids, 当前=stamp(revised), 测量=report)
        encoded = canonical(dict(记录=rec, 校验=stamp(rec)))
        check(len(encoded.encode()) < 8 * 1024**2, "调色记录超过 8 MiB，请拆分")
        check(
            len(canonical(prior).encode()) + len(encoded.encode()) <= 16 * 1024**2, "调色全历史超过 16 MiB"
        )
        started = True
        for k, name in ids.items():
            root[name] = old[k]
        if prior:
            root[HISTORY] = canonical(prior)
        root[ATTR] = encoded
        assign(c, root, revised, fresh)
        c.view_layer.update()
        out = dict(**report, 写入=install)
        if validator is not None:
            clock = c.scene.frame_current, c.scene.frame_subframe
            try:
                out["联查"] = validator(c, root, deepcopy(report))
            finally:
                if clock != (c.scene.frame_current, c.scene.frame_subframe):
                    c.scene.frame_set(clock[0], subframe=clock[1])
            check(out["联查"] is not False, "调色联查失败")
        check(verify(c, ob) == report, "调色写后记录不符")
        keep = install
        return out
    finally:
        if not keep:
            if started:
                restore(c, root, base, old, fresh, ids.values(), prior)
            else:
                paint._discard(fresh.values())
