# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Orthogonal material corrections. Corrections are sampled at editable integer frames."""

from dataclasses import dataclass

import numpy as np

from .bend import Frame, matrix, reverse, selected
from .core import check
from .jet import ease
from .routes import number


@dataclass
class Layer:
    name: str
    ids: np.ndarray
    targets: np.ndarray
    values: np.ndarray
    anchors: list
    error: float

    def at(self, i):
        return np.tensordot(self.values[i], self.targets, axes=1)

    def summary(self):
        return dict(
            名称=self.name,
            点数=len(self.ids),
            形态数=len(self.targets),
            材料峰差mm=self.error,
            支点序号=self.anchors,
        )


def lengths(a):
    return np.sqrt(np.einsum("...i,...i->...", a, a))


def pack_indexed(layers):
    """Pack co-indexed correction fields without fitting or a magnitude cutoff.

    Each dictionary is a full set of point fields. Absent columns mean zero.
    Lookup row zero is the shared all-zero row. Nonzero rows are independent
    even when two layers happen to have identical samples. This lets the
    caller edit one layer without changing another. No mesh is modified.
    """
    check(isinstance(layers, (tuple, list)) and layers, "需要至少一层点数据")
    schema = {}
    selection = []
    count = None
    total = 1
    for fields in layers:
        check(isinstance(fields, dict) and fields, "空层或无效点表")
        active = None
        for name, data in fields.items():
            check(isinstance(name, str) and name, "点表列名无效")
            check(
                isinstance(data, np.ndarray)
                and data.ndim in (1, 2)
                and data.size
                and data.dtype.kind in "biuf"
                and np.isfinite(data).all(),
                "点表需要有限的标量或向量",
            )
            if count is None:
                count = len(data)
            check(len(data) == count, "原点数不一致")
            desc = (data.shape[1:], data.dtype)
            check(schema.setdefault(name, desc) == desc, "同名列的维度或类型不一致")
            used = data != 0 if data.ndim == 1 else np.any(data != 0, axis=1)
            if active is None:
                active = used
            else:
                active |= used
        ids = np.flatnonzero(active)
        total += len(ids)
        check(total <= np.iinfo(np.int32).max, "合表行号超界")
        selection.append(ids)
    table = {k: np.zeros((total,) + shape, dtype=dtype) for k, (shape, dtype) in schema.items()}
    lookup = np.zeros((len(layers), count), dtype=np.int32)
    start = 1
    for index, (fields, ids) in enumerate(zip(layers, selection)):
        end = start + len(ids)
        lookup[index, ids] = np.arange(start, end, dtype=np.int32)
        for key, data in fields.items():
            table[key][start:end] = data[ids]
        start = end
    return lookup, table


def compress(name, ids, deltas, tolerance=0.003, budget=64):
    """Select a frame at the worst residual point, then retain its orthogonal component.
    Every pass and the final material certificate use max, never RMS. Index 0 is the first sample.
    """
    u = np.asarray(deltas)
    n = len(ids)
    eps = number(tolerance, 1.0e-6, 1.0, "材料误差mm")
    check(
        type(name) is str and 0 < len(name.encode()) <= 45 and type(budget) is int and 1 <= budget <= 128,
        "形态名称或键数范围无效",
    )
    check(
        u.ndim == 3
        and u.shape[1:] == (n, 3)
        and n > 0
        and 0 < len(u) <= 1201
        and u.size <= 200_000_000
        and np.isfinite(u).all(),
        "材料位移序列为空、无效或过大",
    )
    check(
        np.asarray(ids).dtype.kind in "iu"
        and np.asarray(ids).shape == (n,)
        and min(ids) >= 0
        and np.all(np.diff(np.asarray(ids, dtype=int)) > 0),
        "材料点号须无重复且有序",
    )
    residual = np.asarray(u, dtype=float).reshape(len(u), -1).copy()
    targets = []
    weights = []
    anchors = []

    # Limit temporary storage when finding peaks on dense meshes.
    def peak(q):
        return max(
            (float((v * v).sum(2).max()), k)
            for k, v in ((i, q[i : i + 1].reshape(1, -1, 3)) for i in range(len(q)))
        )

    while True:
        square, idx = peak(residual)
        if square <= eps * eps:
            break
        check(len(targets) < budget, "材料误差未收敛，超出形态预算")
        v = residual[idx].copy()
        c = (residual @ v) / (v @ v)
        scale = max(1.0, float(abs(c).max()))
        weights.append(c / scale)
        targets.append(v * scale)
        anchors.append(int(idx))
        for start in range(0, len(u), 16):
            residual[start : start + 16] -= c[start : start + 16, None] * v
    basis = np.asarray(targets).reshape(len(targets), n, 3)
    values = np.asarray(weights).reshape(len(targets), len(u)).T.copy()
    result = Layer(name, np.asarray(ids, dtype=int), basis, values, anchors, 0.0)
    for k, expected in enumerate(u):
        result.error = max(result.error, float(lengths(result.at(k) - expected).max()))
    check(result.error <= eps + 1.0e-8, "材料回代超过容差")
    return result


class Skin:
    """Inversion and forward validation use the same active, normalized linear skin map."""

    def __init__(self, ids, weights, names):
        u = np.asarray(weights)
        self.ids = selected(ids, len(u))
        check(
            u.ndim == 2 and u.shape[1] == len(names) and len(set(names)) == len(names), "骨名与权重列不合"
        )
        w = u[self.ids].astype(float)
        total = w.sum(1)
        check(np.isfinite(w).all() and w.min() >= 0.0 and np.min(total) > 1.0e-6, "受压区有空权或异常骨权")
        used = np.flatnonzero(w.max(0) > 0.0)
        self.w = w[:, used] / total[:, None]
        self.names = [names[i] for i in used]

    def matrices(self, transforms):
        return np.array([matrix(transforms[key])[:3, :3] for key in self.names])

    def project(self, transforms, target, bound):
        return reverse(self.matrices(transforms), self.w, target, bound)

    def move(self, transforms, delta):
        m = self.matrices(transforms)
        r = (self.w @ m.reshape(len(m), 9)).reshape(-1, 3, 3)
        return np.einsum("nij,nj->ni", r, delta)


class Chain:
    """One or more anatomical fields composed on the original skin before inversion."""

    def __init__(self, parts, names, weights, *, surface=None, strain=None):
        check(
            1 <= len(parts) <= 64
            and len({x.count for x, _, _ in parts}) == 1
            and parts[0][0].count == len(weights),
            "关节数量或点序有误",
        )
        self.ids = np.unique(np.concatenate([x.ids for x, _, _ in parts]))
        self.parts = []
        for x, a, b in parts:
            check(a != b and a in names and b in names, "近端和远端需要两根不同的骨")
            self.parts.append((x, a, b, np.searchsorted(self.ids, x.ids)))
        self.skin = Skin(self.ids, weights, names)
        self.film = None
        if strain is not None:
            from .bend_membrane import Membrane

            check(surface is not None, "请同时提供应变参考面")
            self.film = Membrane(*surface, self.ids, strain)

    def solve(self, current, transforms, *, limit=60.0, material=100.0):
        d = np.zeros((len(self.ids), 3))
        angles = []
        activation = np.zeros(len(self.ids))
        caps = np.zeros(len(self.ids))
        for x, a, b, index in self.parts:
            frame = Frame(x.params, transforms[a], transforms[b])
            angles.append(frame.angle)
            part = x.shift(current[x.ids], transforms[a], transforms[b])
            d[index] += part
            if self.film and part.any():
                enable = frame.gain * float(ease(frame.angle / 15.0)) * min(1.0, x.params["力度"])
                activation[index] = np.maximum(activation[index], x.envelope(frame) * enable)
                caps[index] += x.params["限移mm"]
        if self.film and activation.any():
            q = current.copy()
            q[self.ids] += d
            d += self.film.solve(q, activation=np.clip(activation, 0.0, 1.0))
            check(np.all(lengths(d) <= caps + 1.0e-7), "应变回传后超出局部限移mm")
        check(lengths(d).max() <= number(limit, 1.0e-6, 1.0e4, "合并限移mm") + 1.0e-7, "多关节合计位移过大")
        offsets = self.skin.project(transforms, d, material)
        return d, offsets, angles
