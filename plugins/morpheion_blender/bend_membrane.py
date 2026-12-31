# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Redistribute only excess in-plane strain with local polar projection.
No Laplacian of surface positions is taken. Zero-strain bending has zero force.
"""

import numpy as np

from .bend import selected
from .bend_pack import lengths
from .bend_probe import faces_for
from .core import check
from .routes import number


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def options(raw):
    check(
        type(raw) is dict and raw.keys() <= {"下限", "上限", "迭代", "保持", "限移mm", "法向"},
        "应变选项需要下限、上限、迭代、保持或限移mm",
    )
    n = raw.get("迭代", 12)
    check(type(n) is int and 0 <= n <= 96, "应变迭代须为 0 至 96")
    return dict(
        下限=number(raw.get("下限", 0.55), 0.05, 1.0, "下限"),
        上限=number(raw.get("上限", 1.45), 1.0, 4.0, "上限"),
        法向=number(raw.get("法向", 0.0), 0.0, 1.0, "法向"),
        保持=number(raw.get("保持", 0.03), 0.0, 1.0, "保持"),
        限移mm=number(raw.get("限移mm", 4.0), 0.0001, 100.0, "限移mm"),
        迭代=n,
    )


class Membrane:
    def __init__(self, p, f, ids, spec, *, influence=None):
        self.opt = options(spec)
        self.ids = ix = selected(ids, len(p))
        self.nodes, all_tri = np.unique(faces_for(f, len(p), ix), return_inverse=True)
        self.faces = all_tri.reshape(-1, 3)
        self.chosen = np.searchsorted(self.nodes, ix)
        self.count = len(p)
        self.gain = np.zeros(len(self.nodes))
        if influence is not None:
            w = np.asarray(influence, float)
            check(w.shape == (len(ix),) and np.all((w >= 0.0) & (w <= 1.0)), "应变影响权重错误")
            self.gain[self.chosen] = w
        else:
            self.gain[self.chosen] = 1.0
        a, b, c = p[self.nodes][self.faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        d = lengths(u)
        area = lengths(np.cross(u, v))
        check(area.min() > 1.0e-9 and d.min() > 1.0e-7, "应变参考三角面退化")
        self.d = d
        self.t = dot(u, v) / d
        self.h = area / d
        self.area = area
        self.mass = np.bincount(self.faces.ravel(), np.repeat(area, 3))

    def step(self, q):
        a, b, c = q[self.faces].transpose(1, 0, 2)
        u = (b - a) / self.d[:, None]
        v = (c - a - self.t[:, None] * u) / self.h[:, None]
        # G = FᵀF in the rest triangle's orthonormal coordinates. Use the two
        # spectral projectors to avoid singular vector sign and ordering changes.
        x, y, z = dot(u, u), dot(u, v), dot(v, v)
        gap = np.sqrt((x - z) ** 2 + 4.0 * y * y)
        high = np.sqrt((x + z + gap) * 0.5)
        low = np.sqrt(np.maximum(0.0, x * z - y * y)) / np.maximum(high, 1.0e-30)
        check(np.isfinite(high).all() and np.min(low) > 1.0e-7, "应变区退化，需先核对蒙皮")
        cfg = self.opt
        ids = np.flatnonzero((low < cfg["下限"]) | (high > cfg["上限"]))
        if not len(ids):
            return None

        def adjust(value):
            return np.clip(value, cfg["下限"], cfg["上限"]) / value - 1.0

        h = adjust(high[ids])
        l = adjust(low[ids])
        avg = 0.5 * (h + l)
        sep = 0.5 * (h - l) / np.maximum(gap[ids], 1.0e-25)
        diag = (x[ids] - z[ids]) * sep
        mix = 2.0 * y[ids] * sep
        du = (avg + diag)[:, None] * u[ids] + mix[:, None] * v[ids]
        dv = mix[:, None] * u[ids] + (avg - diag)[:, None] * v[ids]
        da = du * self.d[ids, None]
        db = du * self.t[ids, None] + dv * self.h[ids, None]
        origin = -(da + db) / 3.0
        local = np.stack([origin, da + origin, db + origin], axis=1) * self.area[ids, None, None]
        index = self.faces[ids].ravel()
        moves = np.array([np.bincount(index, x, minlength=len(q)) for x in local.reshape(-1, 3).T]).T
        return moves / self.mass[:, None]

    def solve(self, target, activation=None):
        check(target.shape == (self.count, 3), "应变点数不同")
        gain = self.gain
        if activation is not None:
            use = np.asarray(activation, float)
            check(use.shape == (len(self.ids),) and np.all((use >= 0.0) & (use <= 1.0)), "应变启用权重错误")
            gain = gain.copy()
            gain[self.chosen] *= use
        if not self.opt["迭代"] or not gain.max():
            return np.zeros((len(self.ids), 3))
        initial = target[self.nodes]
        current = initial.copy()
        a, b, c = initial[self.faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        raw = np.array(
            [np.bincount(self.faces.ravel(), np.repeat(x, 3), minlength=len(current)) for x in cross.T]
        ).T
        normal = raw / np.maximum(lengths(raw), 1.0e-16)[:, None]
        limit = self.opt["限移mm"] * gain
        for _ in range(self.opt["迭代"]):
            shift = self.step(current)
            if shift is None:
                break
            shift -= ((1.0 - self.opt["法向"]) * dot(shift, normal))[:, None] * normal
            motion = (1.0 - self.opt["保持"]) * (current - initial) + 1.22 * shift * gain[:, None]
            norms = lengths(motion)
            motion *= np.minimum(1.0, limit / np.maximum(norms, 1.0e-15))[:, None]
            current = initial + motion
        return (current - initial)[self.chosen]
