# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transactions shared by editable material layers on an unchanged explicit carrier."""

from . import json_io as json

from .core import check
from .interpose_motion import seek
from .pose import stamp
from .routes import canonical


class Layer:
    def __init__(self, native, plan, inspect):
        self.native = native
        self.plan = plan
        self.inspect = inspect

    def resolve(self, c, source, doc):
        check(
            c.mode == "OBJECT"
            and source
            and c.view_layer.objects.get(source.name) == source
            and source.type == "MESH"
            and source.mode == "OBJECT"
            and not source.hide_render
            and not source.data.is_editmode
            and not source.library
            and not source.data.library
            and not source.override_library
            and not source.data.override_library,
            "请选择可渲染的本地承载网格",
        )
        plan = self.native.surface(source, self.plan(doc))
        plan.neighbours = []
        for name in plan.others:
            other = c.view_layer.objects.get(name)
            check(
                other
                and other.type == "MESH"
                and other != source
                and other.name != plan.object
                and not other.hide_render,
                "邻件须为独立网格 " + name,
            )
            plan.neighbours.append(other)
        unit = c.scene.unit_settings.scale_length * 1000.0
        check(1.0e-6 <= unit <= 1.0e8, "场景单位不符")
        return plan, unit

    def saved(self, c, o):
        check(o and self.native.ATTR in o, "请选一件已装入的随动层")
        box = json.loads(o[self.native.ATTR])
        e = box["记录"]
        check(stamp(e) == box["校验"], "随动层记录变化")
        state, source = self.native.asset(c, o, e["场景"])
        check(state == e["状态"] and source.name == e["承载"], "保留已编辑的随动层")
        return e, source

    def verify(self, c, o):
        e, source = self.saved(c, o)
        p, u = self.resolve(c, source, e["配方"])
        check(e["实测"]["承载拓扑"] == p.reference and e["单位"] == u, "承载拓扑、坐标或场景单位变化")
        return e["实测"]

    def replay(self, c, o, progress=None):
        e, source = self.saved(c, o)
        clock = c.scene.frame_current, c.scene.frame_subframe
        try:
            p, unit = self.resolve(c, source, e["配方"])
            records = self.inspect(c, o, source, p, unit, progress)
            expected = e["实测"]
            check(
                unit == e["单位"] and dict(records, 批次=expected["批次"]) == expected,
                "随动层、承载、邻件或时间发生变化",
            )
            return expected
        finally:
            c.scene.frame_set(clock[0], subframe=clock[1])

    def revoke(self, c, o):
        e, source = self.saved(c, o)
        count = len(o.data.vertices)
        self.native.remove(c, o, e["场景"])
        return dict(批次=e["实测"]["批次"], 撤去=e["实测"]["目标"], 保留=source.name, 点数=count)

    def evaluate(self, c, source, doc, *, install=False, expected=None, validator=None, progress=None):
        plan, unit = self.resolve(c, source, doc)
        clock = c.scene.frame_current, c.scene.frame_subframe
        active = c.view_layer.objects.active
        o = None
        keep = False
        try:
            xyz = self.native.sample(seek(c, plan.times[0]), source, plan, unit)[0]
            o, homes = self.native.build(c, source, plan, xyz, unit)
            records = self.inspect(c, o, source, plan, unit, progress)
            signature, anchor = self.native.asset(c, o, homes)
            token = stamp([records, plan.digest, unit, signature, homes])
            check(
                anchor == source and (expected is None or expected == token),
                "承载、姿势或参数已变，需重新试算",
            )
            stats = dict(records, 批次=token)
            entry = dict(承载=source.name, 单位=unit, 配方=doc, 状态=signature, 场景=homes, 实测=stats)
            o[self.native.ATTR] = canonical(dict(记录=entry, 校验=stamp(entry)))
            data = dict(stats, 写入=install)
            if validator is not None:
                data["联查"] = validator(c, o, plan)
                check(data["联查"] is not False, "随动层联查未通过")
            check(self.verify(c, o) == stats, "装入后随动层状态不同")
            keep = install
            return data
        finally:
            if o and not keep:
                self.native.remove(c, o, homes)
            c.scene.frame_set(clock[0], subframe=clock[1])
            if active and c.view_layer.objects.get(active.name) == active:
                c.view_layer.objects.active = active
