# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Conditional weight transfer for a pair of sequential weighted rotations.

The rest positions and all non-rotational offsets are immutable. A channel
stores two scalar changes per point. It is shared by a continuous product
of driver ramps. The same interpolation is available to Geometry Nodes.
"""
import numpy as np

from . import lod_guard
from .bend_probe import Window
from .core import check
from .hinge import points, vectors
from .stretch_relay import _inverse_frame, _vectors


def activation(channels, angles):
    """Each channel is a smooth union of two-axis gates, in degrees.

    Earlier channels reserve their fraction first. At every real-valued
    angle pair the result and the unmodified remainder form a convex blend.
    """
    check(isinstance(channels, (tuple, list)) and 1 <= len(channels) <= 12, "联动通道数需在 1 至 12 之间")
    a = np.asarray(angles)
    check(a.ndim >= 1 and a.shape[-1] == 2 and a.dtype.kind in "fiu" and
          np.isfinite(a).all() and np.max(abs(a.astype(float)), initial=0) <= 180., "两轴角度应在 ±180 度内")
    available = np.ones(a.shape[:-1])
    out = []
    for channel in channels:
        check(isinstance(channel, (tuple, list)) and 1 <= len(channel) <= 8, "每通道需 1 至 8 个双轴区间")
        ramps = _vectors(channel, (len(channel), 2, 2), "角度区间")
        start, stop = ramps[..., 0], ramps[..., 1]
        check((abs(ramps) <= 180.).all() and (abs(start - stop) >= 1e-4).all(), "角度区间越界或重合")
        # An active joint cannot disturb either single-axis track.
        check(((start * (stop - start)) >= 0).all(), "各区间须从零位或离开零位后启用")
        t = np.clip((a[..., None, :] - start) / (stop - start), 0., 1.)
        gates = (t * t * (3. - 2. * t)).prod(-1)
        value = 1. - np.prod(1. - gates, axis=-1)
        fraction = value * available
        out.append(fraction)
        available = available - fraction
    return np.stack(out, axis=-1)


def project_weights(w, bound, proposal):
    """Project each coefficient pair into a local box intersected with the weight simplex."""
    lo, hi = np.maximum(-bound, -w), np.minimum(bound, 1. - w)
    out = np.clip(proposal, lo, hi)
    room = np.maximum(0., 1. - w.sum(axis=-1))
    outside = out.sum(axis=-1) > room
    # On the active diagonal z0+z1=room, solve the 1D bounded projection.
    x = np.clip((proposal[..., 0] - proposal[..., 1] + room) * .5,
                np.maximum(lo[..., 0], room - hi[..., 1]),
                np.minimum(hi[..., 0], room - lo[..., 1]))
    return np.where(outside[..., None], np.stack((x, room - x), -1), out)


def turn(p, w, axes, centers, degrees, *, jacobian=False):
    """Rotate each vertex about the first then second fixed axis. Return dX/dw in mm."""
    v = p
    columns = []
    for k in range(2):
        axis = axes[k]
        r = np.deg2rad(degrees[k])
        if r == 0.:
            if jacobian:
                columns.append(np.zeros_like(p))
            continue
        t = r * w[:, k, None]
        c, s = np.cos(t), np.sin(t)

        def rotate(x):
            return x * c + np.cross(axis, x) * s + np.outer(x @ axis, axis) * (1. - c)

        v = np.where(t == 0., v, rotate(v - centers[k]) + centers[k])
        if jacobian:
            columns = [rotate(col) for col in columns] + [r * np.cross(axis, v - centers[k])]
    if jacobian:
        return v, np.stack(columns, axis=-1)
    return v


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def fold_gradient(v, f, edge, left, right):
    """Four endpoint/opposite vertex derivatives of the signed fold, radians per mm."""
    _, _, normal, area = vectors(v, f)
    a, b = edge.T
    c = f[left].sum(1) - a - b
    d = f[right].sum(1) - a - b
    e = v[b] - v[a]
    length = np.linalg.norm(e, axis=1, keepdims=True)
    l = normal[left] * length / area[left, None]
    r = normal[right] * length / area[right, None]
    j = ((v[c] - v[a]) * e).sum(1, keepdims=True) / length**2
    k = ((v[d] - v[a]) * e).sum(1, keepdims=True) / length**2
    end = j * l + k * r
    return np.column_stack((a, b, c, d)), np.stack((l + r - end, end, -l, -r), axis=1)


def cross_edge(v, f, edge, left, right):
    """Normal derivative jump of a field across two unfolded material triangles.

    Compute the altitude and the foot of each opposite corner on the common
    edge. A constant or affine field on a flat strip has zero jump, independent
    of triangle aspect ratio, diagonal direction or the strip's sampling rate.
    """
    a, b = edge.T
    c = f[left].sum(1) - a - b
    d = f[right].sum(1) - a - b
    e = v[b] - v[a]
    sq = np.sum(e**2, axis=1)
    check((sq > 0.).all(), "材料共边长度为零")

    def opposite(k):
        delta = v[k] - v[a]
        t = np.sum(delta * e, axis=1) / sq
        height = np.linalg.norm(delta - t[:, None] * e, axis=1)
        check((height > 1.e-10).all(), "共边邻面退化")
        return t / height, 1. / height

    lc, wc = opposite(c)
    ld, wd = opposite(d)
    end = lc + ld
    return np.column_stack((a, b, c, d)), np.column_stack((end - wc - wd, -end, wc, wd))


def vertex_normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    raw = np.cross(b - a, c - a)
    n = np.column_stack([np.bincount(f.ravel(), np.repeat(k, 3), minlength=len(v)) for k in raw.T])
    return n / np.maximum(1.e-20, np.linalg.norm(n, axis=1, keepdims=True))


class Pair:
    """Explicit material mesh, two axes and a bounded set of angular weight responses."""

    def __init__(self, rest, faces, axes, centers, weights, channels, *, bound=.04, locked=(), slide=0.):
        self.rest = p = points(rest)
        count = len(p)
        self.window = Window(p, faces)
        self.faces = f = self.window.tri.astype(np.int64)
        self.edges, self.left, self.right, self.border = lod_guard.hinges(f)
        self.neighbours, self.slope = cross_edge(p, f, self.edges, self.left, self.right)
        self.area = self.window.reference[4] * .5
        self.inverse = _inverse_frame(self.window)
        self.theta = self.folds(p)
        self.w = _vectors(weights, (count, 2), "两轴权重")
        check((self.w >= 0.).all() and (self.w <= 1.).all() and
              (self.w.sum(1) <= 1.0000001).all(), "原权重越界或两轴权重和超过一")
        self.centers = _vectors(centers, (2, 3), "旋转中心")
        self.axes = _vectors(axes, (2, 3), "旋转轴")
        norm = np.linalg.norm(self.axes, axis=1)
        check((abs(norm - 1.) < 1.e-6).all(), "须给单位旋转轴")
        self.axes = self.axes / norm[:, None]
        check(type(bound) in (int, float) and 0. < bound <= 1., "权重改变量需在 0 至 1 内")
        self.bound = float(bound)
        check(type(slide) in (int, float) and 0. <= slide <= 500., "两轴间滑移上限应为非负毫米数")
        self.slide = float(slide)
        span = self.centers[0] - self.centers[1]
        gap = np.linalg.norm(span)
        check(not slide or gap > 1.e-6, "滑移需要两个不同的旋转中心")
        self.axis = span / gap if slide else None
        lock = np.asarray(locked)
        check(lock.ndim == 1 and (not len(lock) or
              (lock.dtype.kind in "iu" and lock.min() >= 0 and lock.max() < count and len(np.unique(lock)) == len(lock))),
              "保护点号重复或越界")
        self.locked = lock.astype(np.int64)
        activation(channels, [0., 0.])
        self.channels = channels
        self.shape = (len(channels), count, 3 if slide else 2)

    def folds(self, v):
        return lod_guard.measurements(v, self.faces, self.edges, self.left, self.right)[1]

    def project(self, values):
        x = _vectors(values, self.shape, "通道改变量")
        out = np.empty_like(x)
        out[..., :2] = project_weights(self.w, self.bound, x[..., :2])
        if self.slide:
            out[..., 2] = np.clip(x[..., 2], -self.slide, self.slide)
        out[:, self.locked] = 0.
        return out

    def check(self, values):
        x = _vectors(values, self.shape, "通道改变量")
        check(not x[:, self.locked].any() and np.max(abs(x - self.project(x))) <= 1.e-8,
              "通道改变锁点、超限或破坏权重归一")
        return x

    def replay(self, pose, angles, fields):
        """Recompute from the unchanged input. Reapplying an earlier output as input is invalid."""
        v = points(pose, len(self.rest))
        f = self.check(fields)
        mix = activation(self.channels, angles)
        check(mix.ndim == 1, "回放须给一对角度")
        if not mix.any():
            return v.copy()
        data = (self.axes, self.centers, angles)
        dw = np.einsum('i,ijk->jk', mix, f)
        q = v + (turn(self.rest, self.w + dw[:, :2], *data) - turn(self.rest, self.w, *data))
        return q + dw[:, 2, None] * self.axis if self.slide else q

    def attribution(self, x, y, both, upper=1.5):
        """Compare each layer, its additive counterfactual and the measured pair at identical corners."""
        n = len(self.rest)
        x, y, b = [points(a, n) for a in (x, y, both)]
        check(type(upper) in (int, float) and 1. <= upper <= 10., "最长主伸缩上限无效")
        mixed = (b - x) - (y - self.rest)
        values = [self.window.values(q)[1] for q in (x, y, x + y - self.rest, b)]
        mark = values[-1] > upper
        ids = np.flatnonzero(mark)
        verts = np.unique(self.faces[ids])
        return dict(
            triangles=ids, vertices=verts, interaction=mixed[verts],
            stretch=np.column_stack([v[ids] for v in values]),
            independent_count=int(np.count_nonzero(values[2][ids] > upper)),
            single_count=int(np.count_nonzero(np.maximum(values[0][ids], values[1][ids]) > upper)),
            area=float(self.area[ids].sum()),
        )
