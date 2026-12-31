# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A material coordinate on a curved guide, with optional registration of separate wisps."""

import numpy as np

from .core import check
from .groom import Profile, names
from .locks import label
from .routes import number, vec
from .sweep import advance, normalized


def derivative(profile, s):
    t = profile.t
    i = np.clip(np.searchsorted(t, s) - 1, 0, len(t) - 2)
    h = t[i + 1] - t[i]
    a = np.clip((s - t[i]) / h, 0.0, 1.0)
    return (
        6.0 * a * (1.0 - a) * (profile.x[i + 1] - profile.x[i]) / h
        + (1.0 - 4.0 * a + 3.0 * a * a) * profile.m[i]
        + (3.0 * a * a - 2.0 * a) * profile.m[i + 1]
    )


def interpolate(samples, f):
    k = np.clip(np.searchsorted(f[0], samples) - 1, 0, len(f[0]) - 2)
    w = np.clip((samples - f[0][k]) / (f[0][k + 1] - f[0][k]), 0.0, 1.0)[:, None]
    return (1.0 - w) * f[1][k] + w * f[1][k + 1]


def closest(p, host):
    a = host.center
    u = np.diff(a, axis=0)
    norm = np.einsum("ij,ij->i", u, u)
    check(np.all(norm > 1.0e-12), "主束弧长站退化")
    nearest = []
    # Split only for memory. The nearest segment may be anywhere along a returning path.
    for i in range(0, len(p), 128):
        delta = p[i : i + 128, None, :] - a[None, :-1]
        w = np.clip(np.einsum("ijk,jk->ij", delta, u) / norm, 0.0, 1.0)
        d = delta - w[:, :, None] * u
        j = np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
        nearest.append(host.distance[j] + np.sqrt(norm[j]) * w[np.arange(len(j)), j])
    v = np.concatenate(nearest) / host.distance[-1]
    check(np.all(np.diff(v) >= -1.0e-6), "随束投影沿主束折返，请明确提供对位表")
    return np.maximum.accumulate(v)


def carry(a, b, x):
    """Apply the minimum rotation between two unit tangents, in batch."""
    k = np.cross(a, b)
    dot = (a * b).sum(1)
    check(dot.min() > 0.05, "弧长位移使走向翻转或接近直角")
    return x + np.cross(k, x) + np.cross(k, np.cross(k, x)) / (1.0 + dot[:, None])


class Along:
    def __init__(self, raw, gain):
        required = {"名称", "主束", "沿束"}
        check(
            type(raw) is dict and required <= set(raw) <= required | {"随束", "对位", "随束半径mm"},
            "沿束组需要名称、单根主束和沿束控制表",
        )
        self.name = label(raw["名称"])
        self.anchors = names(raw["主束"])
        self.follow = names(raw.get("随束", []))
        self.members = self.anchors + self.follow
        check(
            len(self.anchors) == 1 and len(self.members) == len(set(self.members)),
            "沿束组应有一根主束，无重复成员",
        )
        self.gain = gain
        self.limit = number(raw.get("随束半径mm", 50.0), 0.001, 5000.0, "随束半径mm")
        steps = raw["沿束"]
        check(type(steps) is list and 3 <= len(steps) <= 128, "需要 3–128 站弧长控制")
        values = np.asarray([vec(r, 7, 5000.0, "弧长站 [比例,dx,dy,dz,宽比,厚比,捻角度]") for r in steps])
        check(
            np.array_equal(values[0], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]) and values[-1, 0] == 1.0,
            "需要零位移原宽厚起点，末站到梢",
        )
        self.axes = [Profile(values[:, [0, k]].tolist(), (-5000.0, 5000.0)) for k in (1, 2, 3)]
        self.scales = [Profile(values[:, [0, k]].tolist(), (0.04, 8.0)) for k in (4, 5)]
        self.twist = Profile(values[:, [0, 6]].tolist(), (-360.0, 360.0))
        check(all(1.0 + gain * (v.x.min() - 1.0) > 0.025 for v in self.scales), "强度导致截面压扁")
        self.mapping = {}
        maps = raw.get("对位", {})
        check(type(maps) is dict and set(maps) <= set(self.follow), "对位需指定当前组的随束")
        for name, rows in maps.items():
            check(type(rows) is list and 2 <= len(rows) <= 128, "对位需要 2–128 个弧长对")
            a, b = np.array([vec(r, 2, 1.0, "对位弧长对") for r in rows]).T
            check(
                a[0] == 0.0
                and a[-1] == 1.0
                and b[0] >= 0.0
                and np.diff(a).min() > 1.0e-5
                and np.diff(b).min() > 1.0e-5,
                "对位表应从随束根到梢，两侧弧长都递增",
            )
            self.mapping[name] = a, b

    def bind(self, locks):
        main = locks[self.anchors[0]]
        dist = main.distance
        check(dist[-1] > 1.0e-6 and np.all(np.diff(dist) > 1.0e-8), "主束长度异常")
        x = dist / dist[-1]
        end = (main.pin - 1) * main.steps
        # All profile stations influencing the protected interval must be neutral.
        check(
            self.axes[0].t[1] >= 0
            and all(
                np.all(v.x[: np.searchsorted(v.t, x[end]) + 1] == neutral)
                for v, neutral in [(p, 0.0) for p in self.axes]
                + [(p, 1.0) for p in self.scales]
                + [(self.twist, 0.0)]
            ),
            "弧长控制进入主束固定根段",
        )
        table = {}
        for name in self.members:
            lock = locks[name]
            if lock is main:
                s = x
            elif name in self.mapping:
                s = np.interp(lock.distance / lock.distance[-1], *self.mapping[name])
            else:
                s = closest(lock.center, main)
            center = interpolate(s, (x, main.center))
            tangent = normalized(interpolate(s, (x, main.tangent)), "随束对应切线异常")
            if lock is not main:
                check(
                    np.linalg.norm(lock.center - center, axis=1).max() <= self.limit,
                    "随束超出指定半径 " + name,
                )
            u = interpolate(s, (x, main.u))
            v = normalized(np.cross(tangent, u), "对应横轴退化")
            u = np.cross(v, tangent)
            gain = self.gain
            move = np.column_stack([p(s) for p in self.axes]) * gain
            change = np.column_stack([derivative(p, s) for p in self.axes]) * gain / dist[-1]
            new = normalized(tangent + change, "主束切线消失")
            w, h = [1.0 + gain * (p(s) - 1.0) for p in self.scales]
            twist = np.deg2rad(self.twist(s) * gain)
            angle = np.cos(twist)[:, None]
            sin = np.sin(twist)[:, None]
            ru = carry(tangent, new, u * angle + v * sin) * w[:, None] - u
            rv = carry(tangent, new, v * angle - u * sin) * h[:, None] - v
            turn = new - tangent
            linear = sum(y[:, :, None] * z[:, None, :] for y, z in ((ru, u), (rv, v), (turn, tangent)))
            same = (change == 0.0).all(1) & (w == 1.0) & (h == 1.0) & (twist == 0.0)
            linear[same] = 0.0
            check(np.isfinite(linear).all(), "截面变换异常")
            if lock is main:
                rings = (
                    lock.rings
                    + move[:, None]
                    + np.einsum("ijk,imk->imj", linear, lock.rings - center[:, None])
                )
                advance(rings, new)
            table[name] = Binding(lock, center, linear, move)
        return table


class Binding:
    def __init__(self, lock, center, mat, move):
        self.lock = lock
        self.center = center
        self.mat = mat
        self.move = move

    def shift(self, points):
        main = self.lock
        guide = len(points) == len(main.keys)
        step = main.steps if guide else 1
        check(guide or len(points) == len(main.points), "弧长绑定与环数不符")
        expected = main.keys[:, :3] if guide else main.points
        check(np.allclose(points, expected, atol=3.0e-5, rtol=2.0e-7), "弧长绑定与源坐标不符")
        centers = self.center[::step]
        rel = points.reshape(len(centers), -1, 3) - centers[:, None]
        return (self.move[::step, None] + np.einsum("ijk,imk->imj", self.mat[::step], rel)).reshape(-1, 3)


def stroke(lock, center, radius, shift, width, depth, twist, limit):
    """Make a local stroke after the protected fraction. Touching the tip keeps the end value."""
    middle = number(center, 0.01, 1.0, "段位")
    spread = number(radius, 0.01, 1.0, "影响距离")
    pin = (lock.pin - 1) * lock.steps
    s0 = float(lock.distance[pin] / lock.distance[-1])
    check(s0 < 0.999, "没有可用的自由段")
    start = s0 + (1.0 - s0) * max(0.0, middle - spread)
    mid = s0 + (1.0 - s0) * middle
    end = s0 + (1.0 - s0) * min(1.0, middle + spread)
    zero = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    target = [
        *vec(shift, 3, 5000.0, "局部位移"),
        number(width, 0.05, 4.0, "宽比"),
        number(depth, 0.05, 4.0, "厚比"),
        number(twist, -180.0, 180.0, "捻角"),
    ]
    check(target != zero, "请指定宽厚、捻角或局部位移")
    a = [[0.0, *zero]]
    if start > 0.0001:
        a.append([start, *zero])
    check(mid - start > 0.0001, "请增大自由段或移动段位")
    if mid >= 0.9999:
        mid = 1.0
    a.append([mid, *target])
    if mid < 1.0:
        if end < 0.9999:
            a.append([end, *zero])
        a.append([1.0, *(zero if end < 0.9999 else target)])
    if len(a) == 2:
        a.insert(1, [0.5, *[(x + y) * 0.5 for x, y in zip(target, zero, strict=True)]])
    return dict(
        名称="当前发束",
        组=[dict(名称=lock.name, 主束=[lock.name], 沿束=a)],
        限移mm=number(limit, 0.001, 5000.0, "限移mm"),
        主伸缩范围=[0.4, 2.0],
    )
