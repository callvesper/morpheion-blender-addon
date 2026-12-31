# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Inverse dynamics for uniformly sampled material trajectories. SI inside."""

import numpy as np

from .core import check
from .routes import number


def values(raw, label):
    a = np.asarray(raw)
    check(a.dtype.kind in "iuf" and np.isfinite(a).all(), label + " 需要有限数值")
    return a.astype(float, copy=False)


class Surface:
    """Fixed areal mass. Retain just the previous material frame for angular momentum."""

    def __init__(self, stride=1):
        from collections import deque

        self.history = deque(maxlen=stride)

    def sample(self, points, faces):
        p = values(points, "表面坐标")
        f = np.asarray(faces)
        check(
            p.ndim == f.ndim == 2
            and p.shape[1] == f.shape[1] == 3
            and len(f)
            and f.dtype.kind in "iu"
            and f.min() >= 0
            and f.max() < len(p),
            "需要有效的表面三角网格",
        )
        tri = p[f]
        if not self.history:
            self.faces = f.copy()
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            check(area.sum() > 0, "表面质量区面积为零")
            self.w = area / (3 * area.sum())
        else:
            check(self.history[0].shape == p.shape and np.array_equal(self.faces, f), "表面点数或三角剖分改变")
        center = self.w @ tri.sum(1)
        now = p - center
        spin = np.zeros(3)
        if len(self.history) == self.history.maxlen:
            # P1 integral: each diagonal pair weighs 2/12, every other pair 1/12.
            old, new = self.history[0][f], now[f]
            spin = (self.w / 4) @ (np.cross(old, new).sum(1) + np.cross(old.sum(1), new.sum(1)))
        self.history.append(now)
        return center, spin


def modal(x, spec, kg, dt):
    """Gravity-preloaded modes with moving axes, integrated by implicit trapezoids."""
    check(type(spec) is dict and set(spec) == {"basis_mm", "hz", "damping", "nominal_kg"}, "检查模态字段")
    nominal = number(spec["nominal_kg"], 1e-9, 1e8, "nominal_kg")
    hz, damping = (values(spec[k], k) for k in ("hz", "damping"))
    check(
        hz.ndim == 1
        and 1 <= hz.size <= 32
        and damping.shape == hz.shape
        and (damping >= 0).all()
        and (hz > 0).all(),
        "每个模态给正频率与非负阻尼比",
    )
    b = values(spec["basis_mm"], "basis_mm") * 0.001
    check(b.shape == x.shape + (len(hz),) and len(x) >= 3, "模态基与材料轨迹、频率数不匹配")
    b = b.reshape(len(x), -1, len(hz))
    bt = b.transpose(0, 2, 1)
    gram = bt @ b
    check(np.max(np.linalg.cond(gram)) < 1e10, "模态基线性相关或退化")
    diag = nominal * np.diagonal(gram, axis1=1, axis2=2).mean(0)
    omega = 2 * np.pi * hz
    db = np.gradient(b, dt, axis=0, edge_order=2)
    ddb = np.gradient(db, dt, axis=0, edge_order=2)
    c = 2 * kg * (bt @ db) + np.diag(2 * damping * omega * diag)
    k = kg * (bt @ ddb) + np.diag(omega**2 * diag)
    acc = np.diff(x, 2, axis=0) / dt**2
    acc = np.concatenate([acc[:1], acc, acc[-1:]]).reshape(len(x), -1, 1)
    system = np.linalg.solve(kg * gram, np.concatenate([-k, -c, -kg * (bt @ acc)], axis=2))
    n = len(hz)
    a = np.zeros((len(x), 2 * n, 2 * n + 1))
    a[:, :n, n : 2 * n] = np.eye(n)
    a[:, n:] = system
    a *= 0.5 * dt
    unit = np.eye(2 * n)
    state = np.zeros((len(x), 2 * n))
    for j in range(1, len(x)):
        rhs = (unit + a[j - 1, :, :-1]) @ state[j - 1] + a[j - 1, :, -1] + a[j, :, -1]
        state[j] = np.linalg.solve(unit - a[j, :, :-1], rhs)
    coords = state[:, :n]
    return x + (b @ coords[:, :, None]).reshape(x.shape), coords


def loads(bodies, n, step_s, floor_mm, gravity, stride=1, *, selected=(), directions=None, trim=False):
    """Origin for moments is (0,0,floor). Units kg, m, s, N and Nm."""
    ids = np.arange(n)
    a, b = np.maximum(0, ids - stride), np.minimum(n - 1, ids + stride)
    com, force, moment = np.zeros((3, n, 3))
    total = 0.0
    normal = np.zeros(n)
    groups, motion = {}, {}
    for label, part in bodies.items():
        check(
            type(part) is dict
            and {"kg", "center_mm"} <= part.keys() <= {"kg", "center_mm", "axes_mm", "cross_mm2", "modes"},
            "检查质量组 " + label,
        )
        kg = number(part["kg"], 1e-9, 1e8, "kg")
        center = values(part["center_mm"], "center_mm") * 0.001
        check(center.shape == (n, 3), label + " 质心需要每时刻一个三维点")
        center[:, 2] -= floor_mm * 0.001
        if "cross_mm2" in part:
            check(not part.keys() & {"axes_mm", "modes"}, "已积分表面不可重复计入模态或轴")
            h = values(part["cross_mm2"], "cross_mm2") * 1e-6
            check(h.shape == (n, 3) and not h[:stride].any(), "需要与差分步距一致的面积叉积，起始项归零")
            spin = np.vstack([h[stride:], np.zeros((stride, 3))]) - h
        else:
            axes = values(part.get("axes_mm", np.empty((n, 0, 3))), "axes_mm") * 0.001
            check(axes.ndim == 3 and axes.shape[::2] == (n, 3), "轴向量需给 T × K × 3")
            if "modes" in part:
                check(stride == 1, "加密轨迹请先按完整时钟求模态，再传入真实运动轨迹")
                x = np.concatenate([center[:, None], axes], axis=1)
                x, motion[label] = modal(x, part["modes"], kg, step_s)
                center, axes = x[:, 0], x[:, 1:]
            spin = np.cross(axes, (axes[b] - axes) + (axes[a] - axes)).sum(1)
        spin *= kg / step_s**2
        f = kg * ((center[b] - center) + (center[a] - center)) / step_s**2
        f[:, 2] += gravity * kg
        total += kg
        com += kg * center
        force += f
        if label in selected:
            normal += f[:, 2]
        m = np.cross(center, f) + spin
        moment += m
        if directions is not None:
            directions[label] = np.column_stack([-1000 * m[:, 1], 1000 * m[:, 0], f[:, 2]])
        groups[label] = dict(
            kg=kg, peak_spin_Nm=float(np.linalg.norm(spin[stride:-stride] if trim else spin, axis=1).max())
        )
    check(np.isfinite([com, force, moment]).all(), "质量或轨迹求值溢出")
    return total, com / total, force, moment, groups, motion, normal
