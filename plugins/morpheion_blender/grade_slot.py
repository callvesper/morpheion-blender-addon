# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit per-object routing of shared material slots. Input aliases are always read from the original palette."""

from copy import deepcopy

from .core import check
from .locks import count, label


def addresses(items):
    check(type(items) is list and 1 <= len(items) <= 4000, "分槽要给出对象名和零基槽号")
    out = []
    for item in items:
        check(type(item) is list and len(item) == 2, "每个目标需要对象名和槽号")
        name, k = item
        check(
            type(name) is str and name == name.strip() and name.isprintable() and 0 < len(name) <= 128,
            "需要明确的对象名",
        )
        out.append((name, count(k, 0, 32766, "槽号")))
    return out


class Routing:
    def __init__(self, rows, allowed):
        self.updates = {}
        self.split = {}
        self.sources = {}
        seen = set()
        for row in rows:
            check(
                type(row) is dict
                and {"材质", "修改"} <= set(row) <= {"材质", "修改", "分槽"}
                and type(row["材质"]) is list
                and 1 <= len(row["材质"]) <= 128
                and type(row["修改"]) is dict
                and set(row["修改"]) <= allowed,
                "每行需明确材质名列表及修改参数，可选分槽",
            )
            for raw in row["材质"]:
                source = key = label(raw)
                if "分槽" in row:
                    part = row["分槽"]
                    check(
                        len(row["材质"]) == 1 and type(part) is dict and set(part) == {"另名", "槽位"},
                        "分槽的每一行需要单一原材质、另名和槽位",
                    )
                    key = label(part["另名"])
                    check(key != source, "另名与原材质相同")
                    selected = addresses(part["槽位"])
                    for p in selected:
                        check(p not in seen, "同一槽位不能分配两次 " + p[0])
                        seen.add(p)
                    check(len(seen) <= 4000, "分槽总数过多")
                    self.split[key] = dict(原材质=source, 槽位=[list(x) for x in sorted(selected)])
                check(key not in self.updates, "材质重复 " + key)
                self.sources[key] = source
                self.updates[key] = deepcopy(row["修改"])
        check(len(self.updates) <= 128, "请分批调整，最多 128 种材质")
        self.direct = set(self.updates) - set(self.split)
        check(not (set(self.sources.values()) & set(self.split)), "同一层只能从原配方分出新材质")

    def resolve(self, base):
        existing = set(base["材质"])
        for key, src in self.sources.items():
            check(src in existing, "原批次没有材质 " + src)
            check(key not in self.split or key not in existing, "分槽另名已使用 " + key)
        objects = deepcopy(base["对象"]) if self.split else base["对象"]
        if self.split:
            check(len(existing) + len(self.split) <= 160, "分槽后至多 160 种材质")
            for key, part in self.split.items():
                for obj, idx in part["槽位"]:
                    check(
                        obj in objects and objects[obj]["覆盖"].get(str(idx)) == part["原材质"],
                        f"{obj} 第 {idx} 号槽并非指定的原材质",
                    )
                    objects[obj]["覆盖"][str(idx)] = key
            used = {k for entry in objects.values() for k in entry["覆盖"].values()}
            check(used == existing | set(self.split), "原材质至少保留一处，改动全部槽时请直接调色")
        slots = [
            (name, k)
            for name, entry in objects.items()
            for k in entry["覆盖"].values()
            if k in self.updates
        ]
        return objects, slots

    def report(self, base):
        if not self.split:
            return {}
        _, slots = self.resolve(base)
        return dict(
            分槽=self.split,
            分出槽数=sum(len(q["槽位"]) for q in self.split.values()),
            保护槽数=sum(len(i["覆盖"]) for i in base["对象"].values()) - len(slots),
        )


def selection(base, objects, source, target, modify):
    """Resolve all occurrences on each named object, including nonuniform slot numbers."""
    check(
        type(objects) is list
        and 1 <= len(objects) <= 512
        and all(type(obj) is str for obj in objects)
        and len(set(objects)) == len(objects),
        "分槽需要不同的对象名",
    )
    label(source)
    label(target)
    check(
        source != target and target not in base["材质"] and source in base["材质"], "原材质未知或另名已占用"
    )
    slots = []
    for name in sorted(objects):
        check(name in base["对象"], "该对象不属于当前材质层 " + name)
        found = sorted(int(i) for i, v in base["对象"][name]["覆盖"].items() if v == source)
        check(found, "对象未使用该材质 " + name)
        slots.extend([name, i] for i in found)
    return dict(材质=[source], 分槽=dict(另名=target, 槽位=slots), 修改=deepcopy(modify))


def inventory(c, ob):
    from . import grade_scene as scene

    kit = scene.paint.verify(c, ob)
    root = scene.paint._load(c, ob)[0]
    prev = scene.verify(c, ob)["批次"] if scene.chain(root) else None
    entries = {k: [] for k in kit["材质"]}
    for name, row in kit["对象"].items():
        for i, key in row["覆盖"].items():
            entries[key].append([name, int(i)])
    return dict(
        首件=root.name,
        接续=prev,
        指派={k: sorted(v) for k, v in entries.items()},
        材质数=len(entries),
        槽数=sum(map(len, entries.values())),
    )


def expand(base, doc):
    from .grade import Adjustment

    check(type(doc) is dict and type(doc.get("调整")) is list, "需要明确的调色表")
    result = deepcopy(doc)
    for i, row in enumerate(doc["调整"]):
        check(type(row) is dict, "每种调整须用一行")
        part = row.get("分槽")
        if type(part) is dict and "选件" in part:
            check(
                set(row) == {"材质", "修改", "分槽"}
                and set(part) == {"选件", "另名"}
                and type(row["材质"]) is list
                and len(row["材质"]) == 1,
                "列选件时请每行给出一种材质与另名",
            )
            result["调整"][i] = selection(base, part["选件"], row["材质"][0], part["另名"], row["修改"])
    route = Adjustment(result).routes
    check(route.split, "请指定分槽范围")
    route.resolve(base)
    return result
