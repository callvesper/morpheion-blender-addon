# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Time-local inbetweens for dense absolute meshes. Millimetres, explicit support only."""

import numpy as np

from .cloth_fit import Seat, Support
from .contact_plan import clock, name
from .core import check
from .flow_grid import apply, inverse
from .locks import count, label
from .pose import stamp
from .response import ramp
from .routes import number

BASE = {"对象", "承载", "方式", "时段", "容差mm", "限移mm", "保护组"}
SURFACE = {"近距mm", "远距mm", "同移层数", "面距mm", "扩散半径mm", "避让限移mm"}


class Rule:
    def __init__(self, d):
        check(type(d) is dict and d.get("方式") in ("随面", "随骨"), "方式需要随骨或随面")
        self.surface = d["方式"] == "随面"
        check(set(d) <= BASE | (SURFACE if self.surface else {"骨名"}), "补样参数或方式有误")
        self.target = name(d.get("对象"))
        self.driver = name(d.get("承载"))
        check(self.target != self.driver, "不能由自身承载")
        self.protected = name(d["保护组"]) if "保护组" in d else None
        self.error = number(d.get("容差mm", 0.12), 0.001, 20.0, "容差mm")
        self.limit = number(d.get("限移mm", 12.0), 0.001, 500.0, "限移mm")
        windows = d.get("时段")
        times = clock(windows)
        check(all(a < b and n > 1 for a, b, n in windows), "补样需至少一个整帧间隔并细分到半帧或更密")
        self.period = {}
        for i in times:
            if not i.is_integer():
                self.period.setdefault(int(np.floor(i)), []).append(i)
        self.gap = 0.0
        self.layers = 1
        if self.surface:
            self.near = number(d.get("近距mm", 6.0), 0.0, 1.0e4, "近距mm")
            self.far = number(d.get("远距mm", 42.0), self.near + 0.001, 1.0e4, "远距mm")
            self.layers = count(d.get("同移层数", 1), 1, 16, "同移层数")
            self.gap = number(d.get("面距mm", 0.0), 0.0, 50.0, "面距mm")
            check(self.gap == 0 or self.gap >= 0.001, "面距至少为 0.001 mm，关闭时填写零")
            self.radius = number(d.get("扩散半径mm", 40.0), 0.01, 1.0e4, "扩散半径mm")
            self.budget = number(d.get("避让限移mm", 4.0), 0.001, 500.0, "避让限移mm")
        else:
            self.bone = name(d.get("骨名"))


class Recipe:
    def __init__(self, spec):
        check(type(spec) is dict and set(spec) == {"名称", "补样"}, "需要名称和补样清单")
        self.name = label(spec["名称"])
        rows = spec["补样"]
        check(type(rows) is list and 1 <= len(rows) <= 64, "一次补样需要 1–64 件")
        self.rules = {}
        self.schedule = {}
        for row in rows:
            r = Rule(row)
            check(r.target not in self.rules, "同一目标只能给一条规则")
            self.rules[r.target] = r
            for i in r.period:
                self.schedule.setdefault(i, []).append(r.target)
        self.drivers = {r.driver for r in self.rules.values()}
        check(not self.drivers.intersection(self.rules), "同一批目标不能兼作承载")
        self.digest = stamp(spec)


def maximum(delta):
    return float(np.linalg.norm(delta, axis=-1).max())


def rigid(p, q, left, right, current, t):
    return apply(current, (1.0 - t) * inverse(left, p) + t * inverse(right, q))


class Surface:
    """Fit barycentrics once at the chord midpoint. Carry only the nonlinear residual."""

    def __init__(self, rule, p, q, left, right, faces):
        self.rule = rule
        check(
            left.shape == right.shape and p.shape == q.shape and len(p) % rule.layers == 0, "点序或层数不符"
        )
        self.n = len(p) // rule.layers
        self.a, self.b = left, right
        mid = 0.5 * (p[: self.n] + q[: self.n])
        self.seat = Seat(Support(0.5 * (left + right), faces), mid)
        self.w = ramp((rule.far - abs(self.seat.d)) / (rule.far - rule.near))

    def transport(self, v, t):
        check(v.shape == self.a.shape, "承载点数改变")
        diff = self.seat.foot(v - (1.0 - t) * self.a - t * self.b)
        return np.tile(diff * self.w[:, None], (self.rule.layers, 1))


def reduce_samples(times, values, tolerance):
    """Keep the worst actual deviation from each time-linear chord until all samples fit."""
    check(
        len(times) == len(values) and len(times) >= 3 and np.all(np.diff(times) > 0.0), "时刻必须严格递增"
    )
    open_segments = [(0, len(times) - 1)]
    chosen = []
    residue = 0.0
    while open_segments:
        i, j = open_segments.pop()
        peak = 0.0
        at = None
        for k in range(i + 1, j):
            t = (times[k] - times[i]) / (times[j] - times[i])
            error = maximum(values[k] - ((1.0 - t) * values[i] + t * values[j]))
            if error > peak:
                peak, at = error, k
        if peak > tolerance:
            chosen.append(at)
            open_segments.extend(((i, at), (at, j)))
        else:
            residue = max(residue, peak)
    return sorted(chosen), residue


def geometry(before, after, tri):
    def field(p):
        a, b, c = p[tri].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    u, v = field(before), field(after)
    a = np.linalg.norm(u, axis=1)
    b = np.linalg.norm(v, axis=1)
    check(np.isfinite(after).all() and a.min() > 1.0e-10 and b.min() > 1.0e-10, "补样出现退化面")
    ratio = b / a
    check(
        (np.sum(u * v, axis=1) > 0.0).all() and ratio.min() > 0.1 and ratio.max() < 10.0,
        "补样翻面或局部面积变化过大",
    )
    return [float(ratio.min()), float(ratio.max())]
