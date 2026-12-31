# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Finite support corrective fields in moving joint coordinates (mm).
Anatomy, bone names, influences, rest shape and protected points come from the caller.
"""

import numpy as np

from .core import check
from .jet import ease
from .routes import number, vec
from .sections import unit


def matrix(a):
    a = np.asarray(a, float)
    check(
        a.shape == (4, 4)
        and np.isfinite(a).all()
        and np.allclose(a[3], [0, 0, 0, 1], atol=1.0e-7, rtol=0.0)
        and np.max(abs(a[:3, :3].T @ a[:3, :3] - np.eye(3))) < 1.0e-5
        and np.linalg.det(a[:3, :3]) > 0.0,
        "需要无缩放和反射的刚性变换",
    )
    return a


def selected(ids, n):
    a = np.asarray(ids)
    check(
        a.ndim == 1
        and a.dtype.kind in "iu"
        and 0 < len(a) <= n
        and a[0] >= 0
        and a[-1] < n
        and np.all(a[1:] > a[:-1]),
        "点号需要严格递增且不越界",
    )
    return a.astype(int)


def blend(normalized, core=0.0):
    return ease((1.0 - np.abs(normalized)) / (1.0 - core))


def fields(spec):
    required = {"中心mm", "骨向", "范围mm"}
    extra = {
        "外弧",
        "内弧",
        "侧展",
        "褶口",
        "近端保留",
        "横向窗口mm",
        "外弧纵向",
        "启用角度",
        "限移mm",
        "近端窗mm",
        "缓收",
        "弯向",
        "近端角度",
        "力度",
        "弧移",
    }
    check(
        type(spec) is dict and required <= spec.keys() <= required | extra, "关节需要中心mm、骨向和范围mm"
    )
    out = {}
    for key, lo, hi, value in [
        ("外弧", 0, 1.5, 0.8),
        ("内弧", 0, 1.5, 0.55),
        ("侧展", 0, 1.0, 0.22),
        ("外弧纵向", -1.0, 1.0, 0.12),
        ("褶口", 0.0, 2.0, 0.48),
        ("近端保留", 0.0, 1.0, 0.0),
        ("启用角度", 0.0, 140.0, 0.0),
        ("近端角度", 1.0, 150.0, 42.0),
        ("力度", 0.0, 12.0, 1.0),
        ("弧移", 0.0, 1.0, 0.0),
        ("限移mm", 0.0001, 1.0e4, 50.0),
        ("缓收", 0.0, 0.6, 0.0),
    ]:
        out[key] = number(spec.get(key, value), lo, hi, key)
    dim = np.asarray(vec(spec["范围mm"], 3, 1.0e5, "范围mm"))
    check(dim.min() > 0.001, "需要严格正的近端长度、远端长度及半径")
    out.update(
        范围mm=dim,
        中心mm=np.asarray(vec(spec["中心mm"], 3, 1.0e5, "中心mm")),
        骨向=unit(vec(spec["骨向"], 3, 1.0e5, "骨向")),
    )
    near = spec.get("近端窗mm", [-0.45 * float(dim[0]), 0.53 * float(dim[1])])
    low, high = vec(near, 2, 1.0e5, "近端窗mm")
    check(high > low, "近端窗取沿骨向的起止位置")
    out["近端窗mm"] = (low, high)
    if "横向窗口mm" in spec:
        low, high, fade = vec(spec["横向窗口mm"], 3, 1.0e5, "横向窗口mm")
        check(fade > 0.0 and (high - low) >= 2 * fade, "横向窗口给两侧硬界和向内过渡宽度")
        out["横向窗口mm"] = (low, high, fade)
    if "弯向" in spec:
        v = np.array(vec(spec["弯向"], 3, 1.0e5, "弯向"))
        out["弯向"] = unit(v - out["骨向"] * (v @ out["骨向"]))
    return out


class Frame:
    def __init__(self, params, first, second):
        a = matrix(first)
        b = matrix(second)
        u = params["骨向"]
        c = params["中心mm"]
        self.center = a[:3, :3] @ c + a[:3, 3]
        check(
            np.linalg.norm(self.center - b[:3, :3] @ c - b[:3, 3]) < 0.005,
            "两骨不共用该转心，请核对近端、远端和中心",
        )
        self.prox = a[:3, :3]
        far = unit(self.prox.T @ b[:3, :3] @ u)
        co = float(np.clip(u @ far, -1.0, 1.0))
        v = far - u * co
        si = float(np.linalg.norm(v))
        self.angle = float(np.degrees(np.arctan2(si, co)))
        check(self.angle <= 162.0, "弯角过大，接近完全折返")
        if si < 1.0e-7:
            x = np.eye(3)[int(np.argmin(abs(u)))]
            y = params.get("弯向", unit(x - u * (x @ u)))
        else:
            y = v / si
        axis = unit(np.cross(u, y))
        self.still = np.column_stack([axis, u, y])
        self.combo = unit(u + far)
        self.pose = self.prox @ np.column_stack([axis, self.combo, np.cross(axis, self.combo)])
        amplitude = 1.0 - np.sqrt((1.0 + co) * 0.5)
        cut = params["启用角度"]
        self.gain = 1.0 if self.angle > 0.0001 else 0.0
        if cut > 0:
            self.gain *= float(ease((self.angle - cut) / max(1.0, cut * 0.5)))
        if "弯向" in params:
            self.gain *= float(ease(y @ params["弯向"]))
        self.amount = amplitude * self.gain


class Bend:
    """A single pressure patch. For each sample provide skinning matrices of the two sides."""

    def __init__(self, rest, ids, spec, *, influence=None):
        self.params = cfg = fields(spec)
        p = np.asarray(rest, float)
        self.ids = ix = selected(ids, len(p))
        self.count = len(p)
        check(p.shape == (self.count, 3) and np.isfinite(p[ix]).all(), "静止坐标错误")
        offset = p[ix] - cfg["中心mm"]
        h = offset @ cfg["骨向"]
        radius = np.linalg.norm(offset - h[:, None] * cfg["骨向"], axis=1)
        a, b, r = cfg["范围mm"]
        w = blend(h / np.where(h < 0.0, a, b), cfg["缓收"]) * blend(radius / r, 0.67)
        if influence is not None:
            strength = np.asarray(influence, float)
            check(
                strength.shape == w.shape and np.all((strength >= 0.0) & (strength <= 1.0)), "影响权重无效"
            )
            w *= strength
        mask = w > 1.0e-12
        check(mask.any(), "关节范围内没有自由点")
        self.ids = ix[mask]
        self.offset = offset[mask]
        self.weight = w[mask]

    def envelope(self, f):
        if "横向窗口mm" not in self.params:
            return self.weight
        x = self.offset @ f.still[:, 0]
        low, high, d = self.params["横向窗口mm"]
        return self.weight * ease((x - low) / d) * ease((high - x) / d)

    def shift(self, current, first, second):
        q = np.asarray(current, float)
        check(q.shape == (len(self.ids), 3) and np.isfinite(q).all(), "需按有效域点序提供弯曲位置")
        cfg = self.params
        f = Frame(cfg, first, second)
        if not f.amount:
            return np.zeros_like(q)
        x, z, r = (self.offset @ f.still).T
        w = self.envelope(f)
        # Blend around the lateral equator instead of introducing a crease on it.
        radius = cfg["范围mm"][2]
        inner = ease(0.5 + r / (radius * 0.57))
        restore = cfg["外弧"] + (cfg["内弧"] - cfg["外弧"]) * inner
        local = np.column_stack(
            [x * cfg["侧展"], z * (cfg["褶口"] * inner + cfg["外弧纵向"] * (1.0 - inner)), r * restore]
        )
        delta = local @ f.pose.T * f.amount
        # Follow the proximal frame more strongly on the anchored extensor.
        # Weight the difference vector, not the global coordinate of the point.
        if cfg["近端保留"]:
            lo, hi = cfg["近端窗mm"]
            keep = ease((hi - z) / (hi - lo)) * (1.0 - inner) * cfg["近端保留"]
            keep *= float(ease(f.angle / cfg["近端角度"])) * f.gain
            proximal = f.center + self.offset @ f.prox.T
            delta += keep[:, None] * (proximal - q - delta)
        if cfg["弧移"]:
            p = self.offset + cfg["中心mm"]
            a, b = matrix(first), matrix(second)
            u = p @ a[:3, :3].T + a[:3, 3]
            chord = p @ b[:3, :3].T + b[:3, 3] - u
            at = np.einsum("ij,ij->i", q - u, chord)
            progress = np.clip(at / np.maximum(1.0e-16, np.einsum("ij,ij->i", chord, chord)), 0.0, 1.0)
            delta += arc(p, cfg["中心mm"], a, b, progress) * cfg["弧移"] * f.gain
        delta *= w[:, None] * cfg["力度"]
        check(np.linalg.norm(delta, axis=1).max() <= cfg["限移mm"] + 1.0e-7, "关节局部修正超过限移mm")
        return delta


def reverse(rotations, weights, delta, bound):
    """Project the deformed target back to an independent additive rest-space layer."""
    a = np.asarray(rotations, float)
    w = np.asarray(weights, float)
    d = np.asarray(delta, float)
    check(
        a.ndim == 3
        and a.shape[1:] == (3, 3)
        and d.ndim == 2
        and d.shape[1] == 3
        and w.shape == (len(d), len(a))
        and len(w) > 0
        and np.isfinite(a).all()
        and np.isfinite(d).all()
        and np.isfinite(w).all()
        and w.min() >= 0
        and np.max(abs(w.sum(1) - 1.0)) < 1.0e-6,
        "蒙皮旋转、权重或目标格式无效",
    )
    m = (w @ a.reshape(len(a), 9)).reshape(-1, 3, 3)
    check(
        np.min(np.linalg.det(m)) > 0.0 and np.linalg.svd(m, compute_uv=False).min() >= 0.05,
        "受压区的蒙皮接近奇异或反向，需先调权重",
    )
    move = np.linalg.solve(m, d[:, :, None])[:, :, 0]
    check(
        np.linalg.norm(move, axis=1).max() <= number(bound, 1.0e-6, 1.0e4, "材料限移mm"),
        "反解位移超过材料限移mm",
    )
    return move


def arc(rest, center, first, second, progress):
    """Difference between a rigid shortest arc and its chord at a material hand-off weight."""
    a, b = matrix(first), matrix(second)
    c = np.asarray(center, float)
    w = np.asarray(progress, float)
    p = np.asarray(rest, float)
    check(
        c.shape == (3,)
        and np.isfinite(c).all()
        and w.ndim == 1
        and p.shape == (len(w), 3)
        and np.isfinite(p).all()
        and np.all((w >= 0.0) & (w <= 1.0)),
        "弧移需要静止点、转心和逐点交接权",
    )
    check(np.linalg.norm(a[:3, :3] @ c + a[:3, 3] - b[:3, :3] @ c - b[:3, 3]) < 0.005, "弧移要求共用转心")
    r = a[:3, :3].T @ b[:3, :3]
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    si = np.linalg.norm(v) * 0.5
    co = (r.trace() - 1.0) * 0.5
    theta = np.arctan2(si, co)
    check(theta < np.deg2rad(175.0), "弧移接近反向，旋转轴不稳定")
    if theta < 1.0e-6:
        return np.zeros_like(p)
    axis = v / (si * 2.0)
    radius = p - c
    tangent = np.cross(axis, radius)
    toward = np.cross(axis, tangent)
    t = theta * w
    local = (np.sin(t) - np.sin(theta) * w)[:, None] * tangent
    local += (1.0 - np.cos(t) - (1.0 - np.cos(theta)) * w)[:, None] * toward
    return local @ a[:3, :3].T


def exchange(rest, center, first, second, prior, desired):
    """Return effect of virtual weight redistribution and the optional full geometric arc.
    Source rig weights are never edited.
    """
    a, b = matrix(first), matrix(second)
    old = np.asarray(prior, float)
    new = np.asarray(desired, float)
    check(old.shape == new.shape and np.all((old >= 0.0) & (old <= 1.0)), "原交接权需要 0 至 1")
    lifted = arc(rest, center, a, b, new)
    vec = np.asarray(rest) @ (b[:3, :3] - a[:3, :3]).T + (b[:3, 3] - a[:3, 3])
    return (new - old)[:, None] * vec, lifted
