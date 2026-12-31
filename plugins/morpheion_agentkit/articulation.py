# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rest-axis rotations and composable per-vertex influence layers in material order."""

import numpy as np

from .cage import unit
from .core import check
from .pose import matrices, stamp
from .skinfield import label, pack, structure


def angles(m):
    """XYZ channel angles for a proper rotation. At gimbal lock choose zero Z."""
    m = np.asarray(m, float)
    check(
        m.shape == (3, 3)
        and np.isfinite(m).all()
        and abs(np.linalg.det(m) - 1.0) < 1.0e-7
        and np.max(abs(m @ m.T - np.eye(3))) < 1.0e-7,
        "不是正交旋转",
    )
    horizontal = np.hypot(m[0, 0], m[1, 0])
    y = np.arctan2(-m[2, 0], horizontal)
    if horizontal < 1.0e-10:
        x = np.arctan2(-m[1, 2], m[1, 1])
        z = 0.0
    else:
        x = np.arctan2(m[2, 1], m[2, 2])
        z = np.arctan2(m[1, 0], m[0, 0])
    out = np.degrees([x, y, z]).tolist()
    check(np.max(abs(matrices(out) - m)) < 1.0e-8, "转角分解失败")
    return out


def axis(direction, degrees):
    x, y, z = unit(direction)
    a = np.deg2rad(degrees)
    n = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * n + (1.0 - np.cos(a)) * (n @ n)


def mirrored(matrix):
    signs = np.diag([-1.0, 1.0, 1.0])
    return signs @ matrix @ signs


class Layers:
    """Mix absolute or partial influence layers. The first bone receives remaining mass."""

    def __init__(self, doc, name):
        self.source = stamp(doc)
        self.name = name
        parts = [q for q in doc["部件"] if q["名称"] == name]
        check(len(parts) == 1, "未指定唯一主体")
        self.count = parts[0]["形体"]["函数面"]["点数"]
        self.bones = []
        self.fields = {}

    def bone(self, key, start, end, parent=None):
        label(key)
        check(key not in self.fields and (parent is None or parent in self.fields), "骨名重复或父骨未定义")
        row = dict(名称=key, 头mm=np.asarray(start, float).tolist(), 尾mm=np.asarray(end, float).tolist())
        if parent:
            row["父"] = parent
        structure(self.bones + [row])
        self.bones.append(row)
        self.fields[key] = np.full(self.count, float(len(self.bones) == 1), float)
        return key

    def paint(self, ids, weights):
        indices = np.asarray(ids)
        check(
            indices.ndim == 1
            and indices.dtype.kind in "ui"
            and len(indices)
            and len(np.unique(indices)) == len(indices)
            and indices.min() >= 0
            and indices.max() < self.count,
            "权重层点号重复或越界",
        )
        check(weights and set(weights) <= set(self.fields), "权重层有未知骨骼")
        amount = {}
        for key, v in weights.items():
            w = np.broadcast_to(np.asarray(v, float), indices.shape)
            check(np.isfinite(w).all() and w.min() >= -1.0e-12, "影响量无效")
            amount[key] = w.clip(min=0.0)
        total = sum(amount.values())
        check(total.max() <= 1.0 + 1.0e-12, "一层的权重和超过 1")
        for key, arr in self.fields.items():
            arr[indices] = arr[indices] * np.maximum(0.0, 1.0 - total) + amount.get(key, 0.0)

    def result(self, tests, *, limit=4, bits=16, joined=None, pins=()):
        check(
            self.fields
            and type(limit) is int
            and 1 <= limit <= 8
            and type(bits) is int
            and 8 <= bits <= 24,
            "请给有效骨数、影响上限和量化位数",
        )
        names = list(self.fields)
        weights = np.stack(list(self.fields.values()), axis=0)
        check(np.max(abs(weights.sum(0) - 1.0)) < 1.0e-10, "影响层未归一")
        scale = 2**bits
        # Pay the small quantization remainder to the largest influence.
        raw = np.rint(weights * scale).astype(np.int32)
        raw[np.argmax(weights, axis=0), np.arange(self.count)] += scale - raw.sum(0)
        check(raw.min() >= 0 and np.max((raw > 0).sum(0)) <= limit, "量化后影响骨过多")
        columns = {
            name: pack(raw[i].astype(float) / scale) for i, name in enumerate(names) if i and raw[i].any()
        }
        return dict(
            来源=self.source,
            部件=self.name,
            骨骼=self.bones,
            余量骨=names[0],
            权重=columns,
            随骨=joined or {},
            每点上限=limit,
            保护=list(pins),
            试姿=tests,
        )
