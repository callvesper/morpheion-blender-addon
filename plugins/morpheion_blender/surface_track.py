# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Owner-checked delta tracks for a set of identity-space meshes.
A verified group correction, if any, stays intact under the new layer.
"""

from . import json_io as json

from . import cohort_drive, cohort_scene, hem_native, interpose_delta
from .core import check
from .pose import stamp
from .routes import canonical


def objects(c, names):
    result = {}
    for key in names:
        o = c.view_layer.objects.get(key)
        check(
            o
            and o.type == "MESH"
            and not (o.library or o.override_library or o.data.is_editmode or o.hide_render),
            "需要本视图层可渲染网格 " + key,
        )
        result[key] = o
    return result


def basis(c, items, attr, installed):
    s = c.scene
    r = s.render
    unit = s.unit_settings.scale_length * 1000.0
    check(
        c.mode == "OBJECT" and r.frame_map_new == r.frame_map_old and 1.0e-6 <= unit <= 1.0e8,
        "请在物体模式检查单位和时间重映射",
    )
    above = set(items.values()) if installed else set()
    checked = {}
    out = {}
    for k, o in items.items():
        check(
            (attr in o) == installed
            and o.data.users == 1
            and not o.show_only_shape_key
            and (not installed or o.modifiers),
            "需要独立的原件或同批已装件 " + k,
        )
        key = cohort_scene.ATTR
        if key in o:
            if o not in checked:
                data, batch, _ = cohort_scene.existing(c, o, above=above)
                token = stamp(data)
                checked.update((member, token) for member in batch)
            out[k] = dict(同移=checked[o])
        else:
            out[k] = dict(底件=cohort_drive.identity(o, installed=installed))
    return dict(成员=out, 单位=unit, 时段=[s.frame_start, s.frame_end], 帧率=r.fps / r.fps_base)


def saved(c, member, attr):
    check(member and member.type == "MESH" and attr in member, "请指定已装入的成员")
    code = member[attr]
    box = json.loads(code)
    d = box["记录"]
    check(stamp(d) == box["校验"], "批次记录已变化")
    targets = d["实测"]["成员"]
    items = objects(c, targets)
    check(
        member in items.values()
        and len(items) == len(targets)
        and all(o.get(attr) == code for o in items.values()),
        "缺失或混用成员",
    )
    check(d["增量"] == {k: hem_native.state(o) for k, o in items.items()}, "位移轨已改，请保留现场")
    check(d["来源"] == basis(c, items, attr, True), "底件、下层、时段或单位变化")
    return d, items


def clear(items, attr):
    for o in reversed(list(items)):
        mod, g, helper, keys = hem_native.channel(o)
        interpose_delta.clear(o, mod, g, helper, helper.data, keys.animation_data.action)
        if attr in o:
            del o[attr]


class Tracks:
    def __init__(self, c, items, base, attr, title):
        self.c, self.items, self.base, self.attr, self.title = c, items, base, attr, title
        self.streams = {}
        self.created = []
        self.keep = False
        self.clock = c.scene.frame_current, c.scene.frame_subframe

    def add(self, key, times, weights):
        o = self.items[key]
        check(key not in self.streams, "重复装入")
        self.streams[key] = hem_native.create(
            self.c, o, times, weights, self.base["单位"], label=self.title, group=self.title + "位移"
        )
        self.created.append(o)

    def register(self, metrics, spec, extras):
        check(self.streams.keys() == self.items.keys(), "缺少位移轨")
        d = dict(实测=metrics, 配方=spec, 来源=self.base, 增量=self.streams, 附加=extras)
        code = canonical(dict(记录=d, 校验=stamp(d)))
        for o in self.created:
            o[self.attr] = code

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if not self.keep or kind is not None:
            clear(self.created, self.attr)
        self.c.scene.frame_set(self.clock[0], subframe=self.clock[1])
        if not self.keep or kind is not None:
            check(basis(self.c, self.items, self.attr, False) == self.base, self.title + "试算未恢复底件")
