# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read the original absolute keys and check the independent overlay at every entry."""

from . import json_io as json

import numpy as np

from . import interpose_delta as delta
from .core import check
from .live import array
from .pose import stamp
from .response_curves import signature
from .routes import canonical
from .workbench import fingerprint

ATTR = "造型台间帧补样"


def track(o):
    m = o.data
    keys = m.shape_keys
    check(
        o.type == "MESH"
        and not (o.library or o.override_library or m.library or m.override_library)
        and m.users == 1
        and keys
        and keys.users == 1
        and not keys.use_relative
        and not o.show_only_shape_key
        and not (o.constraints or o.parent or o.animation_data or m.animation_data),
        "目标须为独立绝对形态网格，保持静止的物体变换，无父级、修改器和约束 " + o.name,
    )
    d = keys.animation_data
    check(
        d
        and d.action
        and d.action_slot
        and not (d.drivers or d.nla_tracks or d.use_tweak_mode)
        and d.action_blend_type == "REPLACE"
        and d.action_influence == 1.0
        and d.action_extrapolation == "HOLD"
        and len(d.action.fcurves) == 1,
        "需要一条独立求值时间曲线 " + o.name,
    )
    fc = d.action.fcurves[0]
    check(
        fc.data_path == "eval_time"
        and fc.extrapolation == "CONSTANT"
        and all(p.interpolation == "LINEAR" for p in fc.keyframe_points)
        and all(
            b.interpolation == "KEY_LINEAR" and not (b.mute or b.vertex_group) for b in keys.key_blocks
        ),
        "只支持线性绝对键、线性时间和恒值外推 " + o.name,
    )
    return keys, fc


def identity(o):
    keys, fc = track(o)
    m = o.data
    act = signature(keys.animation_data.action, keys)[0]
    blocks = [[b.name, b.frame, b.lock_shape] for b in keys.key_blocks]
    return dict(
        对象=o.name,
        数据=m.name,
        形态=keys.name,
        动作=act,
        变换=np.asarray(o.matrix_world).tolist(),
        网格=fingerprint(m),
        键序=stamp(blocks),
    )


def record(o):
    check(ATTR in o, "没有补样记录 " + o.name)
    box = json.loads(o[ATTR])
    data = box["数据"]
    check(
        stamp(data) == box["校验"] and data["原件"] == identity(o) and data["补量"] == delta.read(o),
        "间帧补量或原工程已改动 " + o.name,
    )
    return data


def stored(o, data):
    o[ATTR] = canonical(dict(数据=data, 校验=stamp(data)))


def restore(o):
    delta.remove(o)
    if ATTR in o:
        del o[ATTR]


class Target:
    def __init__(self, c, o, rule):
        check(ATTR not in o and not o.modifiers, "已有间帧补样，请先撤回 " + o.name)
        self.original = identity(o)
        keys, fc = track(o)
        base = list(keys.key_blocks)
        self.times = {}
        self.names = {}
        self.keys = keys
        self.live = []
        self.raw = {}
        check(len(base) <= 9000 and 2 <= len(fc.keyframe_points) <= len(base), "键数或时段异常")
        frames = {b.frame: b.name for b in base}
        for k in fc.keyframe_points:
            x, y = k.co
            check(x.is_integer() and y in frames, "时间键必须落在整数帧并直接对应原形态 " + o.name)
            self.times[int(x)] = y
            self.names[int(x)] = frames[y]
        check(
            len(frames) == len(base)
            and len(self.times) == len(fc.keyframe_points)
            and np.all(np.diff(list(self.times.values())) > 0.0),
            "需要单调不重叠的形态时间",
        )
        for i in rule.period:
            check(
                i in self.times
                and i + 1 in self.times
                and base_index(keys, self.names[i + 1]) == base_index(keys, self.names[i]) + 1,
                f"{o.name} 第 {i} 帧附近缺原键，或段内已有其他形态",
            )
        self.unit = c.scene.unit_settings.scale_length * 1000.0
        self.o = o
        self.world = np.array(o.matrix_world)
        self.world[:3, 3] *= self.unit
        r = self.world[:3, :3]
        check(np.max(abs(r.T @ r - np.eye(3))) < 1e-6 and np.linalg.det(r) > 0.0, "请先应用目标缩放和反射")
        self.tri = array(o.data.loop_triangles, "vertices", 3, "i")
        check(len(self.tri) > 0, "补样目标没有面")
        self.mask = np.ones(len(o.data.vertices))
        if rule.protected is not None:
            g = o.vertex_groups.get(rule.protected)
            check(g is not None, "保护组不存在 " + rule.protected)
            self.mask = np.array(
                [
                    float(not any(w.group == g.index and w.weight > 0 for w in v.groups))
                    for v in o.data.vertices
                ]
            )
            check(self.mask.min() == 0 and self.mask.max() == 1, "保护组需同时保留固定点和活动点")
        check(
            len(self.mask) % rule.layers == 0
            and np.all(self.mask.reshape(rule.layers, -1) == self.mask.reshape(rule.layers, -1)[0]),
            "同移层的点数和保护范围应对应",
        )
        self.rule = rule
        self.cloth = None
        if rule.gap:
            from .cloth_mesh import OWNER, SOURCE, Cloth

            check(
                o.get("生成器") == OWNER and SOURCE in o and np.array_equal(self.world, np.eye(4)),
                "整面避让要求原位造型台裁片",
            )
            self.cloth = Cloth(json.loads(o[SOURCE]))
            check(
                len(self.mask) == len(self.cloth.skin) == rule.layers * self.cloth.n,
                "裁片同移层数、厚度或点数有误",
            )

    def original_at(self, i):
        return self.raw[i]

    def local_delta(self, p):
        return np.ascontiguousarray(p @ self.world[:3, :3] / self.unit, dtype="f")


def base_index(keys, name):
    return keys.key_blocks.find(name)
