# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Scalar pressure for a shared push with hard anchors, in rest-space mm.

Only the brush changes. The first pass diffuses across the approach to a
pin. The second pass projects onto linearised hinge bounds. Neither pass is
an acceptance test: the full 3-D checks still run on the resulting vertices.
"""

import numpy as np

from .core import check, unit
from .relief_field import smooth
from .strain import dot, hinge_stencil


class Anchors:
    """Derive one correction and one smoothing neighbourhood from the same reachable points."""

    def __init__(self, p, handles, pins, radius, reach):
        self.p = p
        self.radius = radius
        self.contacts = {}
        # Prefer a surface walk over the chord to a different sheet. For
        # equal distances take every nearest handle; never use point order.
        for pin in pins:
            d = reach(pin, radius)
            span = float(d[handles].min())
            check(1e-10 < span < np.inf, "保护点无可达控点")
            tied = np.asarray(handles)[d[handles] <= span + 1e-9]
            self.contacts[pin] = d, span, unit(p[tied] - p[pin])
        check(self.contacts, "缓冲需要作用范围内的保护点")
        self.tight = min(span for _, span, _ in self.contacts.values())

    def room(self, span):
        # Transition from a compact to a broad pin over a 50% increase in clearance.
        return smooth((span / self.tight - 1) / 0.5)

    def influence(self, pin):
        d, span, directions = self.contacts[pin]
        room = self.room(span)
        radial = (1 - np.minimum(1, d / self.radius) ** 2) ** (12 - 6 * room)
        # Move a little of the correction away from the approaching handles.
        # Opposite, equidistant controls cancel this bias. The exponential
        # never creates support off the reachable surface.
        along = (self.p - self.p[pin]) @ directions.mean(0) / span
        return radial * np.exp(np.clip(-(0.15 - 0.08 * room) * along, -4, 4))


def diffusion(p, edges, weights, anchors):
    edges = edges[(weights[edges] > 0).any(1)]
    a, b = edges.T
    line = p[b] - p[a]
    length2 = dot(line, line)
    edge = unit(line)
    affinity = np.zeros(len(a))
    tight = anchors.tight
    slack = np.zeros(len(p))
    for distances, span, directions in anchors.contacts.values():
        # A pin with more clearance has room for a gentler bend. Blend
        # toward isotropic diffusion and reserve some hinge budget there.
        room = anchors.room(span)
        slack = np.maximum(slack, room * (1 - smooth(distances / span)))
        strength = (tight / span) ** 2
        strength -= room * max(0, strength - 0.2)
        reach = strength * (1 - smooth(distances / ((0.91 - 0.1 * room) * tight)))
        transverse = np.zeros(len(a))
        for direction in directions:
            transverse += (1 - (edge @ direction) ** 2) ** 4
        gain = (1 - 0.875 * room) * transverse / len(directions) + 0.875 * room
        affinity = np.maximum(affinity, gain * (reach[a] + reach[b]) * 0.5)
    u, v = np.r_[a, b], np.r_[b, a]
    graph = np.tile(1 / length2, 2)
    graph /= np.bincount(u, weights=graph, minlength=len(p))[u]
    band = graph * np.tile(affinity, 2)

    def lap(x, gain=graph):
        return np.bincount(u, weights=gain * (x[u] - x[v]), minlength=len(p))

    def damp(x, spread=False):
        high = lap(lap(lap(lap(x)))) / 8
        if spread:
            return weights * (0.215 * high + 0.02 * lap(x, band))
        return weights * 0.43 * high

    return damp, slack


def buffered(p, f, shift, freedom, peak, axis, edges, anchors, compact=False):
    weights = smooth(freedom / 0.65)
    ids, stencil = hinge_stencil(p, f, weights)
    check(len(ids), "保护点附近没有可调整的邻面")
    damp, slack = diffusion(p, edges, weights, anchors)
    flat = ids.ravel()
    degree = np.maximum(1, np.bincount(flat, minlength=len(p)))
    # constrain() tapers the correction as (support**2.8)**0.75.
    # Match this order at the rim: smooth(x**0.7) starts at x**2.1.
    # Otherwise a tiny negative tail can exceed a faster-decaying budget.
    budget = 0.35 * peak * smooth((freedom / 0.375) ** 0.7)
    start = np.sum(shift * axis, axis=1)
    lo, hi = np.maximum(0, start - budget), np.minimum(peak, start + budget)
    fixed = freedom == 0
    lo[fixed] = hi[fixed] = start[fixed]
    check((lo <= hi).all(), "邻域缓冲超出修正余量")

    def back(values):
        return np.bincount(flat, weights=values.ravel(), minlength=len(p))

    floor = 0.04 * dot(stencil, stencil)

    def mass(matrix):
        return np.maximum((weights[ids] * matrix**2).sum(1), floor)

    factors = weights[ids] * stencil / mass(stencil)[:, None]
    limit = np.radians(2.62)
    current = prev = np.clip(start, lo, hi)
    for _ in range(96):
        slope = dot(stencil, current[ids])
        excess = slope - np.clip(slope, -limit, limit)
        correction = back(factors * excess[:, None]) / degree + damp(current, True)
        prev, current = current, np.clip(current - correction + 0.875 * (current - prev), lo, hi)

    # A pressure moves each vertex along its own prescribed axis. Project
    # each half of the slope stencil onto that triangle's original normal.
    # For one constant axis this is the first variation of the hinge angle.
    a, b, u, v = ids.T
    line = p[b] - p[a]
    length2 = dot(line, line)
    matrix = np.zeros_like(stencil)
    for col, i, sign in ((2, u, 1), (3, v, -1)):
        offset = p[i] - p[a]
        normal = sign * unit(np.cross(line, offset))
        t = dot(line, offset) / length2
        for index, factor in ((0, t - 1), (1, -t), (col, 1)):
            field = axis if axis.ndim == 1 else axis[ids[:, index]]
            matrix[:, index] += factor * stencil[:, col] * np.sum(normal * field, axis=1)

    # Accelerated dual projection. The multipliers remember neighbouring
    # hinges that would otherwise spring back when the pressure redistributes.
    scale = mass(matrix)
    pre = weights / degree
    target = current
    dual = last = np.zeros(len(ids))
    limit = np.radians(2.74) * (1 - 0.08 * slack[ids].mean(1))
    if compact:
        # Subtract pressure preferentially at weak tails before projection.
        # Keep all previous constraints and allow the hinges to redistribute.
        target = current.copy()
        tail = 1 - target[~fixed] / peak
        target[~fixed] = np.maximum(0, target[~fixed] - 0.003 * peak * tail**3 * smooth(7 * freedom[~fixed]))
        limit = np.radians(2.735) * (1 - 0.07 * slack[ids].mean(1))
    for i in range(92 if compact else 80):
        test = dual + (i / (i + 3)) * (dual - last)
        target = target - (0.7 * damp(current) if compact else damp(current))
        current = np.clip(target - pre * back(matrix * test[:, None]), lo, hi)
        gap = dot(matrix, current[ids]) + test * scale
        last, dual = dual, (gap - np.clip(gap, -limit, limit)) / scale
    result = current[:, None] * axis
    result[fixed] = shift[fixed]
    return result
