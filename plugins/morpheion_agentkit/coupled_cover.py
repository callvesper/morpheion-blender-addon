# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Adaptive upper bounds for the largest surface stretch of ordered joint rotations.

The assumptions are stronger than for sample-based fitting. Motion consists
of two weighted rotations, optional slide and explicitly declared additive
smoothstep fields. An input pose must match this law before it can be used.
Bounds concern the analytical law, not native arithmetic or collisions.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .bend_probe import principal_max
from .core import check
from .coupled import activation, turn
from .stretch_relay import _vectors

EPSILON = 1.0e-7
MAX_TRIALS = 200_000_000


def length(x):
    return np.linalg.norm(x, axis=-1)


@dataclass(frozen=True)
class Envelope:
    """Absolute first/second partials of a [0,1] activation. One coordinate at a time."""

    lo: float
    hi: float
    first: float
    second: float

    def opposite(self):
        return Envelope(1.0 - self.hi, 1.0 - self.lo, self.first, self.second)

    def __mul__(self, other):
        return Envelope(
            self.lo * other.lo,
            self.hi * other.hi,
            self.first * other.hi + self.hi * other.first,
            self.second * other.hi + 2.0 * self.first * other.first + self.hi * other.second,
        )


ONE = Envelope(1.0, 1.0, 0.0, 0.0)
ZERO = ONE.opposite()


def ease(box, bounds, derivative):
    # Smoothstep is C1 even at a clamped end. Its one-sided second derivatives
    # are bounded by 6/width**2, and the first derivative by 1.5/width.
    a, b = bounds
    width = abs(b - a)
    assert width > 0
    lo, hi = sorted((a, b))
    if box[1] <= lo:
        return ZERO if a < b else ONE
    if box[0] >= hi:
        return ONE if a < b else ZERO
    return Envelope(0.0, 1.0, 1.5 / width if derivative else 0.0, 6.0 / width**2 if derivative else 0.0)


def gains(channels, box, j):
    remainder = ONE
    values = []
    for band in channels:
        unused = ONE
        for gate in band:
            product = ease(box[0], gate[0], j == 0) * ease(box[1], gate[1], j == 1)
            unused = unused * product.opposite()
        values.append(remainder * unused.opposite())
        remainder = remainder * unused
    return values


class Unresolved(Exception):
    """A declared ceiling or the subdivision budget was reached."""


class Cover:
    """Control the interpolation remainder separately for each material triangle."""

    def __init__(self, model, fields, *, ramps=None, offsets=None):
        self.model = model
        self.d = model.check(fields)
        self.f, self.p, self.w = model.faces, model.rest, model.w
        self.all = np.arange(len(self.f))
        self.inv = model.inverse
        self.absolute = abs(self.d)
        self.r = length(self.p - model.centers[0])
        self.separation = length(model.centers[1] - model.centers[0])
        rows = np.concatenate([-self.inv.sum(axis=1, keepdims=True), self.inv], axis=1)
        self.bary = length(rows)
        check((ramps is None) == (offsets is None), "附加位移和角度区间需同时提供")
        if ramps is None:
            ramps, offsets = np.empty((0, 2, 2)), np.empty((0, 2, len(self.p), 3))
        check(np.ndim(ramps) == 3, "附加响应需要每组两轴的起止角")
        count = len(ramps)
        self.ramps = _vectors(ramps, (count, 2, 2), "附加响应")
        self.existing = _vectors(offsets, (count, 2, len(self.p), 3), "附加位移")
        a, b = self.ramps[:, :, 0], self.ramps[:, :, 1]
        check(
            (abs(self.ramps) <= 180.0).all() and (abs(a - b) >= 1.0e-4).all() and (a * (b - a) >= 0.0).all(),
            "附加响应应从零位或离开零位后启用，角度限于 ±180 度",
        )
        self.norms = length(self.existing)

    def d2(self, bounds, j):
        """One bound in mm/degree**2 at each material point on this angular rectangle."""
        values = gains(self.model.channels, bounds, j)
        flat = self.absolute.reshape(len(values), -1)
        weights, first, second = [
            (np.array([getattr(v, key) for v in values]) @ flat).reshape(self.d.shape[1:])
            for key in ('hi', 'first', 'second')
        ]
        # The more economical convex bound for the zero order term is also valid.
        dmax = self.absolute.max(0)
        weights = abs(self.w) + np.minimum(weights[:, :2], dmax[:, :2])
        selected = np.eye(2)[j]
        maximum = np.max(abs(np.array(bounds)), axis=1)
        speed = np.deg2rad(selected * weights + maximum * first[:, :2])
        accel = np.deg2rad(2.0 * selected * first[:, :2] + maximum * second[:, :2])
        # q0 = R0 (p-c0) + c0, q1 = R1 (q0-c1) + c1.
        # Unit-axis spin has ||R'|| <= |theta'| and ||R''|| <= |theta''|+theta'^2.
        # Differentiating R1 q0 also contributes 2 R1' q0'.
        bound = self.r * (accel[:, 0] + speed[:, 0] ** 2)
        bound += (self.r + self.separation) * (accel[:, 1] + speed[:, 1] ** 2)
        bound += 2.0 * self.r * speed[:, 0] * speed[:, 1]
        if self.model.slide:
            bound += second[:, 2] * length(self.model.axis)
        for i, pair in enumerate(self.ramps):
            bound += self.norms[i, j] * ease(bounds[j], pair[j], True).second
        return bound

    def effect(self, box):
        # Error of linear interpolation in one parameter is <= h^2 max|x''|/8.
        # The two linear interpolation operators have norm one, so the errors add.
        # A corner position error e contributes at most |e| |grad(lambda)| to
        # the spectral norm of the material deformation gradient.
        h = np.diff(np.array(box), axis=1).ravel()
        error = sum(self.d2(box, j) * (h[j] ** 2 / 8.0) for j in range(2))
        return (self.bary * error[self.f]).sum(1) * (1.0 + 1.0e-10)

    def project(self, ab, use=slice(None), *, baseline=False):
        m = self.model
        weights = self.w[use]
        if not baseline:
            a = activation(m.channels, ab)
            delta = (a @ self.d[:, use, :].reshape(len(a), -1)).reshape(len(weights), -1)
            weights = weights + delta[:, :2]
        p = turn(self.p[use], weights, m.axes, m.centers, ab)
        if len(self.ramps):
            a, b = self.ramps[:, :, 0], self.ramps[:, :, 1]
            t = np.clip((np.array(ab) - a) / (b - a), 0.0, 1.0)
            scale = t * t * (3.0 - 2.0 * t)
            shifts = self.existing[:, :, use, :].reshape(scale.size, -1)
            p = p + (scale.ravel() @ shifts).reshape(-1, 3)
        if not baseline and m.slide:
            p = p + delta[:, 2, None] * m.axis
        return p

    def mismatch(self, angles, poses):
        """Compare the declared *unmodified* law with every registered input."""
        check(len(angles) == len(poses) > 0, "需要带姿势的校准记录")
        activation(self.model.channels, angles)
        check(np.shape(angles) == (len(angles), 2), "需要两列角度")
        error = 0.0
        for ab, p in zip(angles, poses):
            q = self.project(ab, baseline=True)
            delta = length(q - _vectors(p, q.shape, "实测坐标"))
            error = max(error, float(delta.max()))
        check(
            np.isfinite(error) and error <= 0.001, "给定运动公式与实测原始姿势相差超过 0.001 mm，无法核查区间"
        )
        return error

    def lengths(self, v, faces, ids):
        corners = v[faces]
        matrix = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ self.inv[ids]
        return principal_max(matrix[:, :, 0], matrix[:, :, 1])

    def peaks(self, ab, ids=None):
        if self.comparisons + (len(self.f) if ids is None else len(ids)) > MAX_TRIALS:
            raise Unresolved("triangle_budget")
        if ids is None:
            ids = self.all
            v = self.project(ab)
            faces = self.f
        else:
            use, f = np.unique(self.f[ids], return_inverse=True)
            faces = f.reshape(-1, 3)
            v = self.project(ab, use)
        out = self.lengths(v, faces, ids)
        self.node_positions += len(v)
        self.comparisons += len(out)
        check(np.isfinite(out).all(), "区间伸长比溢出")
        k = int(np.argmax(out))
        if out[k] > self.highest[0]:
            self.highest = [float(out[k]), *map(float, ab), int(ids[k])]
            if self.highest[0] > self.limit:
                raise Unresolved("sample_above_ceiling")
        return out

    def visit(self, ids, box, corners, error, level):
        # The deformation gradient is affine in each corner position. Its
        # bilinear interpolant is a convex combination of all four gradients.
        maximum = np.maximum.reduce(corners)
        bound = maximum + error + EPSILON
        check(np.isfinite(bound).all(), "区间上界非有限")
        fixed = bound <= self.limit
        self.counter[level] += int(fixed.sum())
        x, y = box
        if fixed.any():
            i = int(np.where(fixed, bound, -1.0).argmax())
            if bound[i] > self.crown[0]:
                self.crown = [float(bound[i]), box, int(ids[i]), float(maximum[i]), float(error[i])]
        if fixed.all():
            return
        if level >= self.depth or (maximum > self.limit - EPSILON).any():
            self.incomplete = [box, int(ids[np.argmax(bound)]), float(bound.max())]
            raise Unresolved("subdivision" if level >= self.depth else "numeric_margin")
        cut = ~fixed
        sub = ids[cut]
        left, right = x
        bottom, top = y
        xc, yc = 0.5 * (left + right), 0.5 * (bottom + top)
        a, b, c, d = (v[cut] for v in corners)
        m, n, u, v, z = (
            self.peaks(ab, sub) for ab in [(xc, bottom), (xc, top), (left, yc), (right, yc), (xc, yc)]
        )
        next_error = error[cut] * 0.25
        for xx, yy, samples in [
            ((left, xc), (bottom, yc), (a, m, u, z)),
            ((xc, right), (bottom, yc), (m, b, z, v)),
            ((left, xc), (yc, top), (u, z, c, n)),
            ((xc, right), (yc, top), (z, v, n, d)),
        ]:
            self.visit(sub, (xx, yy), samples, next_error, level + 1)

    def run(self, domain, *, cells=(8, 8), depth=8, limit=1.5):
        box = _vectors(domain, (2, 2), "两轴区间")
        check(
            (np.diff(box, axis=1) >= 1.0e-4).all() and (abs(box) <= 180.0).all(),
            "两轴区间必须递增且在 ±180 度内",
        )
        check(
            isinstance(cells, (list, tuple))
            and len(cells) == 2
            and all(type(n) is int and 1 <= n <= 256 for n in cells),
            "两轴分段数应各为 1 到 256",
        )
        check(type(depth) is int and 0 <= depth <= 12, "细分深度应为 0 到 12")
        check(type(limit) in (int, float) and 1.0 <= limit <= 4.0, "最大伸长比上界无效")
        check(len(self.f) * (cells[1] + 1) <= 16_000_000, "单行测量表过大，请缩小测区或减少第二轴分段")
        self.highest, self.crown = [-1.0], [-1.0]
        self.counter = Counter()
        self.comparisons = self.node_positions = 0
        self.limit, self.depth = float(limit), depth
        self.incomplete = None
        status, reason = "bounded", None
        x, y = (np.linspace(a, b, n + 1) for (a, b), n in zip(box, cells))
        try:
            previous = None
            for i, a in enumerate(x):
                now = [self.peaks((a, b)) for b in y]
                if previous is not None:
                    for j, b in enumerate(y[1:]):
                        region = ((float(x[i - 1]), float(a)), (float(y[j]), float(b)))
                        corners = (previous[j], now[j], previous[j + 1], now[j + 1])
                        self.visit(self.all, region, corners, self.effect(region), 0)
                previous = now
        except Unresolved as exc:
            reason = str(exc)
            status = "over" if reason == "sample_above_ceiling" else "unresolved"
        if status == "bounded":
            # Integer quadtree weights audit coverage independently of floating-point angles.
            total = sum(v * 4 ** (depth - k) for k, v in self.counter.items())
            expected = len(self.f) * cells[0] * cells[1] * 4**depth
            check(total == expected and self.highest[0] <= self.crown[0] <= self.limit, "角度区间复核不完整")
        return {
            "state": status,
            "reason": reason,
            "domain": box.tolist(),
            "cells": list(cells),
            "depth": depth,
            "limit": self.limit,
            "numeric_pad": EPSILON,
            "material_triangles": len(self.f),
            "evaluated_triangles": self.comparisons,
            "computed_positions": self.node_positions,
            "by_level": {str(k): v for k, v in self.counter.items()},
            "sampled": self.highest,
            "upper": self.crown if status == "bounded" else None,
            "incomplete": self.incomplete,
        }


def screen(model, fields, data, spec, extra, upper):
    """Optional full-range check, separate from the registered pose acceptance."""
    check(
        type(spec) is dict and '区间' in spec and set(spec) <= {'区间', '分段', '细分深度', '上界', '附加位移'},
        "双轴区间核查参数不符",
    )
    ceiling = spec.get('上界', upper)
    check(type(ceiling) in (int, float) and 1.0 <= ceiling <= upper, "区间上界不能超过原求解限制")
    check(
        set(extra) == ({'ramps', 'offsets'} if '附加位移' in spec else set()), "附加位移文件需 ramps 与 offsets"
    )
    cover = Cover(model, fields, **extra)
    mismatch = cover.mismatch(data['angles'], data['poses'])
    result = cover.run(
        spec['区间'], cells=spec.get('分段', (8, 8)), depth=spec.get('细分深度', 8), limit=ceiling
    )
    return dict(result, input_error_mm=mismatch)
