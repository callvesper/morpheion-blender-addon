# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Cross-sectional soft tissue corrections in a bone-local moving frame.

Distances are millimetres. Positive axial stations are distal. Positive depth is
the inside of a flexion. A profile controls the *change of radius*, not diameter.
There is no rig lookup in this module.
"""

from .activity import measured
import numpy as np

from .bend import matrix, selected
from .bend_membrane import Membrane
from .bend_membrane import options as strain_options
from .core import check
from .locks import label
from .routes import number, vec


def ramp(t):
    u = np.clip(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def twist_band(points, start, end, angle_deg, span=(0.0, 1.0)):
    """Distribute axial roll on an explicit rest patch, before any bend or rigid placement."""
    p = np.asarray(points)
    check(p.ndim == 2 and p.shape[1] == 3 and 0 < len(p) <= 1_000_000
          and p.dtype.kind in "iuf" and np.isfinite(p).all(), "扭转需有限三维点")
    origin = np.asarray(vec(start, 3, 1e6, "起点"), float)
    d = np.asarray(vec(end, 3, 1e6, "终点"), float) - origin
    check(d @ d > 1e-12, "扭转轴两端重合")
    lo, hi = vec(span, 2, 1.0, "轴段")
    check(0 <= lo < hi <= 1, "扭转轴段需在 0 至 1 之间递增")
    degrees = number(angle_deg, -360, 360, "扭转角")
    axis = d / np.linalg.norm(d)
    q = p - origin
    u = (q @ d / (d @ d) - lo) / (hi - lo)
    theta = np.radians(degrees) * ramp(u)
    radial = q - np.outer(q @ axis, axis)
    # Increment form leaves the zero-angle end bitwise stationary.
    return p + (np.cos(theta) - 1)[:, None] * radial + np.sin(theta)[:, None] * np.cross(axis, radial)


def bell(t):
    return np.exp(-np.square(t))


def normalize(x):
    d = np.linalg.norm(x)
    check(np.isfinite(d) and d > 1.0e-8, "骨向和弯向需要两个独立方向")
    return x / d


def basis(shaft, inside):
    distal = normalize(np.asarray(shaft, float))
    side = normalize(np.cross(distal, np.asarray(inside, float)))
    return np.column_stack([side, np.cross(side, distal), -distal])


def cubic(knots, fields, at):
    """Shape-preserving C1 interpolation. Flat endpoints meet the protected surface."""
    x = np.asarray(knots, float)
    y = np.asarray(fields, float)
    u = np.asarray(at, float)
    h = np.diff(x)
    check(
        x.ndim == 1
        and len(x) >= 2
        and y.ndim == 2
        and len(y) == len(x)
        and u.ndim == 1
        and np.all(h > 1.0e-6)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.isfinite(u).all(),
        "轮廓测站不递增或存在非有限数",
    )
    v = np.diff(y, axis=0) / h[:, None]
    tangent = np.zeros_like(y)
    a, b = v[:-1], v[1:]
    w1 = (2 * h[1:] + h[:-1])[:, None]
    w2 = (h[1:] + 2 * h[:-1])[:, None]
    np.divide((w1 + w2) * a * b, w1 * b + w2 * a, out=tangent[1:-1], where=(a * b) > 0)
    i = np.searchsorted(x[1:-1], u)
    t = np.clip((u - x[i]) / h[i], 0.0, 1.0)[:, None]
    return (
        y[i]
        + (y[i + 1] - y[i]) * ramp(t)
        + (h[i, None] * t * (1 - t)) * ((1.0 - t) * tangent[i] - t * tangent[i + 1])
    )


def calibration(axial, lateral, depth, spacing):
    """Smooth the measured station centres and radii, leaving the original surface intact."""
    lo, hi = axial.min(), axial.max()
    check(hi - lo > spacing, "选区短于测站间距")
    count = int(np.ceil((hi - lo) / spacing)) + 1
    check(3 <= count <= 256 and len(axial) * count <= 50_000_000, "截面采样过密或过疏，请调整间距")
    levels = np.linspace(lo, hi, count)
    stats = []
    for u in levels:
        ring = np.abs(axial - u) <= 0.70 * spacing
        check(ring.sum() >= 5, "截面缺测，请增大层距或扩大选区")
        p = lateral[ring]
        q = depth[ring]
        center = (p.min() + p.max()) * 0.5, (q.min() + q.max()) * 0.5
        stats.append([*center, np.ptp(p) * 0.5, np.ptp(q) * 0.5])
    stats = np.asarray(stats)
    k = bell((levels[:, None] - levels[None, :]) / (1.36 * spacing))
    stats = (k @ stats) / k.sum(1, keepdims=True)
    check(stats[:, 2:].min() > 1.0e-5, "选区截面退化")
    cx, cy, rx, ry = cubic(levels, stats, axial).T
    x = (lateral - cx) / rx
    y = (depth - cy) / ry
    norm = np.maximum(0.74, np.hypot(x, y))
    return x / norm, y / norm


def _raw(rows, columns, limit, caption):
    check(type(rows) is list and len(rows) <= limit, caption + "记录数不符")
    return np.asarray([vec(r, columns, 1.0e5, caption) for r in rows], float).reshape(-1, columns)


def axis_offsets(table, stations):
    """Per-station transverse and depth translation in the transported section frame, in mm."""
    a = _raw(table, 3, 128, "轴线偏移")
    check(len(a) >= 3 and not a[[0, -1], 1:].any(), "轴线偏移至少三站，首尾偏移须归零")
    return cubic(a[:, 0], a[:, 1:], stations)


def settings(raw):
    needed = {"名称", "近端骨", "远端骨", "中心mm", "骨向", "弯向", "轮廓mm", "核心mm"}
    optional = {
        "倍率",
        "弯曲倍率",
        "弯角",
        "层距mm",
        "角度上限",
        "离面上限",
        "外弧导向",
        "外托轨",
        "弧面mm",
        "内收mm",
        "滑移mm",
        "局部垫",
        "横向",
        "限移mm",
        "过渡mm",
        "额外保护",
        "仅本骨组",
        "测站mm",
        "轴线偏移mm",
        "横界mm",
        "深界mm",
        "影响组",
        "保护组",
        "滑移幂",
        "切向mm",
        "余转上限",
        "关节误差mm",
        "缓冲mm",
    }
    check(
        type(raw) is dict and needed <= raw.keys() <= needed | optional,
        "关节需要名称、两骨、基点、方向、核心半径与七列轮廓",
    )
    spec = {k: label(raw[k]) for k in ("名称", "近端骨", "远端骨")}
    check(spec["近端骨"] != spec["远端骨"], "近端骨和远端骨不能同名")
    for k in ("影响组", "保护组"):
        spec[k] = label(raw[k]) if raw.get(k) else ""
        check(k not in raw or type(raw[k]) is str, "顶点组需要名称")
    check(not spec["影响组"] or spec["影响组"] != spec["保护组"], "影响和保护请用不同顶点组")
    for k in ("中心mm", "骨向", "弯向"):
        spec[k] = vec(raw[k], 3, 1.0e6, k)
    basis(spec["骨向"], spec["弯向"])

    def get(k, default, lo, hi):
        return number(raw.get(k, default), lo, hi, k)

    r = get("核心mm", 0, 0.01, 1.0e4)
    tab = _raw(raw["轮廓mm"], 7, 128, "轮廓")
    check(
        len(tab) >= 3
        and tab[0, 0] < 0 < tab[-1, 0]
        and np.all(np.diff(tab[:, 0]) > 1.0e-5)
        and not tab[[0, -1], 1:].any(),
        "轮廓首尾位移应为零，轴位须跨零递增",
    )
    check(abs(tab[:, 1:]).max() <= r, "单档半径增量超出核心半径")
    if "轴线偏移mm" in raw:
        rows = raw["轴线偏移mm"]
        axis_offsets(rows, [0.0])
        path = np.asarray(rows, float)
        check(tab[0, 0] <= path[0, 0] < path[-1, 0] <= tab[-1, 0]
              and np.linalg.norm(path[:, 1:], axis=1).max() <= r, "轴线偏移超出轮廓区间或核心半径")
        spec["轴线偏移mm"] = path.tolist()
    pads = _raw(raw.get("局部垫", []), 7, 32, "局部垫")
    for s, w, x, u, y, v, d in pads:
        check(
            tab[0, 0] < s < tab[-1, 0]
            and w > 1.0e-5
            and 0.025 <= u <= 5.0
            and 0.025 <= v <= 5.0
            and abs(x) <= 1.5
            and abs(y) <= 1.5
            and abs(d) <= r,
            "局部垫中心、宽度或增量无效",
        )
    span = min(-tab[0, 0], tab[-1, 0])
    flex = get("弯角", 105.0, 1.0, 171.0)
    cap = get("角度上限", max(145.0, flex), flex, 171.0)
    dirs = raw.get("横向", 1)
    check(type(dirs) is int and dirs in (-1, 1), "横向取正一或负一")
    spec.update(
        核心mm=r,
        轮廓mm=tab.tolist(),
        局部垫=pads.tolist(),
        横向=dirs,
        倍率=get("倍率", 1.0, 0.0, 3.0),
        弯曲倍率=get("弯曲倍率", 1.0, 0.0, 3.0),
        层距mm=get("层距mm", 0.52 * r, 0.001, tab[-1, 0] - tab[0, 0]),
        过渡mm=get("过渡mm", 3.45 * r, 0.2 * r, 12 * r),
        弯角=flex,
        角度上限=cap,
        离面上限=get("离面上限", 20.0, 0.05, 89.0),
        余转上限=get("余转上限", 70.0, 0.05, 159.0),
        关节误差mm=get("关节误差mm", 0.1, 1.0e-4, r * 2.0),
        外弧导向=get("外弧导向", 0.5, 0.15, 0.85),
        弧面mm=get("弧面mm", 0.0, -r * 0.5, r * 0.5),
        内收mm=get("内收mm", 0.0, -r * 0.5, r * 0.5),
        滑移幂=get("滑移幂", 1.23, 1.0, 4.0),
        滑移mm=vec(raw.get("滑移mm", [0.0, 0.0]), 2, r * 0.6, "滑移mm"),
        切向mm=get("切向mm", min(3.2 * r, span), 0, span),
        限移mm=get("限移mm", r, 0.001, 4.0 * r),
        缓冲mm=get("缓冲mm", min(r * 0.5, 0.4 * span), 0.0001, span),
    )
    for key in ("横界mm", "深界mm"):
        window = vec(raw.get(key, [-4 * r, 4 * r, r * 0.5, r * 0.5]), 4, 1.0e5, key)
        lo, hi, b, e = window
        check(lo < 0.0 < hi and min(b, e) >= 0 and b + e < hi - lo, "截面边界应跨零并留足羽化宽度")
        spec[key] = window
    pts = raw.get("测站mm", [float(t) for t in (-0.6 * span, 0.0, 0.6 * span)])
    check(type(pts) is list and 1 <= len(pts) <= 25, "每个关节可用一至二十五个测站")
    pts = vec(pts, len(pts), 1.0e5, "测站mm")
    check(
        tab[0, 0] < min(pts) and max(pts) < tab[-1, 0] and all(np.diff(pts) > 1.0e-6),
        "测站应递增且位于轮廓内部",
    )
    spec["测站mm"] = pts
    extra = raw.get("额外保护", [])
    check(
        type(extra) is list
        and len(extra) <= 500000
        and all(type(i) is int and i >= 0 for i in extra)
        and all(a < b for a, b in zip(extra, extra[1:])),
        "保护点号应为递增非负整数",
    )
    spec["额外保护"] = list(extra)
    if "外托轨" in raw:
        cap = _raw(raw["外托轨"], 6, 128, "外托轨")
        check(
            len(cap) >= 2
            and np.all(cap[0] == 0.0)
            and np.all(np.diff(cap[:, 0]) > 1.0e-5)
            and cap[-1, 0] <= 175.0
            and np.all((cap[:, 1] >= 0.0) & (cap[:, 1] <= 175.0))
            and abs(cap[:, 2:]).max() <= r * 0.6,
            "外托轨需从零角零位递增，托角或位移超限",
        )
        spec["外托轨"] = cap.tolist()
    if "仅本骨组" in raw:
        check(type(raw["仅本骨组"]) is bool, "仅本骨组需要布尔开关")
        spec["仅本骨组"] = raw["仅本骨组"]
    return spec


def _window(x, window):
    lo, hi, left, right = window
    gain = ((x > lo) & (x < hi)).astype(float)
    if left:
        gain *= ramp((x - lo) / left)
    if right:
        gain *= ramp((hi - x) / right)
    return gain


def _roll(mat):
    v = np.array([mat[2, 1] - mat[1, 2], mat[0, 2] - mat[2, 0], mat[1, 0] - mat[0, 1]])
    sn = np.linalg.norm(v) * 0.5
    cs = np.clip((np.trace(mat) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arctan2(sn, cs)
    if sn < 1.0e-10:
        return np.array([1.0, 0.0, 0.0]), theta
    return v / (2 * sn), theta


def _turn_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class Pose:
    """Project the child direction into the parent flexion plane. Transport residual twist separately."""

    def __init__(self, opt, axes, transforms):
        key = opt["近端骨"], opt["远端骨"]
        check(all(k in transforms for k in key), "缺少关节两骨的刚体变换")
        a, b = [matrix(transforms[k]) for k in key]
        origin = np.asarray(opt["中心mm"])
        self.center = a[:3, :3] @ origin + a[:3, 3]
        self.child_center = b[:3, :3] @ origin + b[:3, 3]
        self.gap = float(np.linalg.norm(self.center - self.child_center))
        check(self.gap <= opt["关节误差mm"], "近远端关节中心偏离，请先检查骨长与关节定位")
        self.parent = a[:3, :3] @ axes
        self.child = b[:3, :3] @ axes
        rel = self.parent.T @ self.child
        v = -rel[:, 2]
        self.extra = float(np.rad2deg(np.arcsin(np.clip(v[0], -1.0, 1.0))))
        self.theta = theta = float(np.arctan2(v[1], -v[2]))
        self.angle = float(np.rad2deg(theta))
        check(abs(self.extra) <= opt["离面上限"], "关节离面转角超过预设，请核对弯向")
        check(-opt["角度上限"] <= self.angle <= opt["角度上限"], "弯曲方向或角度超出范围")
        self.axis, self.residual = _roll(rel @ _turn_x(-theta))
        check(np.rad2deg(self.residual) <= opt["余转上限"], "轴向扭转过大，不能按单弯向校正")
        self.gain = float(np.clip(self.angle / opt["弯角"], 0.0, 1.0) ** opt["滑移幂"])

    def orient(self, points, t):
        u = self.axis
        theta = self.residual * np.asarray(t)
        c = np.cos(theta)[:, None]
        s = np.sin(theta)[:, None]
        rotated = points * c + np.cross(u, points) * s + (points @ u)[:, None] * u * (1.0 - c)
        return rotated @ self.parent.T

    def plane(self, s, margin):
        t = float(ramp(0.5 + 0.5 * float(s) / margin))
        orient = self.orient(_turn_x(t * self.theta).T, np.full(3, t)).T
        origin = (
            self.center
            + t * (self.child_center - self.center)
            - s * (self.parent if s < 0 else self.child)[:, 2]
        )
        return origin, orient


class Arc:
    """A measured radius envelope with optional local support, sliding and fold closure."""

    def __init__(self, rest, tri, raw, *, influence=None, protect=None, strain=None):
        self.opt = o = settings(raw)
        self.count = n = len(rest)
        check(rest.shape == (n, 3) and np.isfinite(rest).all(), "关节需要有限的三维静止点")
        self.axes = basis(o["骨向"], o["弯向"])
        lat, depth, height = ((rest - o["中心mm"]) @ self.axes).T
        sign = o["横向"]
        raw_tab = np.asarray(o["轮廓mm"])
        low, high = raw_tab[[0, -1], 0]
        spacing = o["层距mm"]
        r = o["核心mm"]
        axial = -height
        bound = _window(lat * sign, o["横界mm"]) * _window(depth, o["深界mm"])
        gather = (bound > 0.0) & (axial >= low - spacing * 0.55) & (axial <= high + spacing * 0.55)
        if influence is not None:
            weight = np.asarray(influence, float)
            check(
                weight.shape == (n,)
                and np.isfinite(weight).all()
                and weight.min() >= 0
                and weight.max() <= 1,
                "影响组与静止网格不符",
            )
            gather &= weight > 0.0
            bound *= weight
        self.support = np.flatnonzero(gather)
        check(len(self.support) >= 12, "选区点数不足")
        if protect is not None:
            lock = np.asarray(protect)
            check(lock.shape == (n,) and lock.dtype.kind == "b", "保护掩码与静止网格不符")
            bound[lock] = 0.0
        if o["额外保护"]:
            lock = selected(o["额外保护"], n)
            bound[lock] = 0.0
        self.ids = ix = np.flatnonzero((bound > 0.0) & (axial > low) & (axial < high))
        check(len(ix) >= 6, "没有可变形的关节截面")
        width, inside = calibration(axial[gather], lat[gather], depth[gather], spacing)
        pick = np.searchsorted(self.support, ix)
        x, y = width[pick], inside[pick]
        s = axial[ix]
        dist = np.minimum(high - s, s - low)
        edge = ramp(dist / o["缓冲mm"])
        self.profile = env = cubic(raw_tab[:, 0], raw_tab[:, 1:], s)
        self.offsets = axis_offsets(o["轴线偏移mm"], s) if "轴线偏移mm" in o else None
        # The tabulated envelope already has zero end tangents. Only secondary fields need feathering.
        self.weight = bound[ix]
        self.r = r
        self.low, self.high = low / r, high / r
        self.x = x
        self.y = y
        self.s = s
        self.outer = ramp(-y)
        self.inner = ramp(0.5 + y * 0.8)
        self.turn = ramp(0.5 + 0.5 * s / o["过渡mm"])
        self.slip = ramp(0.5 + 0.5 * s / (2.1 * r))
        inside_t = 0.5 + np.sign(s) * (
            0.08 * ramp(abs(s) / (1.625 * r)) + 0.42 * ramp((abs(s) - 0.55 * r) / (3.25 * r))
        )
        self.roll = (
            self.turn
            + (inside_t - self.turn) * self.inner
            + (o["外弧导向"] - 0.5) * bell(s / (1.25 * r)) * self.outer
        )
        self.folds = (
            -np.sign(s)
            * self.inner**2.35
            * (
                0.71 * ramp((abs(s) - 0.07 * r) / (0.67 * r))
                + 0.29 * ramp((abs(s) - 0.45 * r) / (1.07 * r))
            )
            * ramp((3.68 * r - abs(s)) / (2.18 * r))
            * edge
        )
        a = (s + 0.1 * r) / (0.65 * r)
        b = (s - 0.05 * r) / (0.4 * r)
        self.slide = edge * (
            -o["滑移mm"][0] * a * bell(a * 0.46) * self.outer
            + o["滑移mm"][1] * b * bell(b * 0.56) * self.inner
        )
        self.fillet = (
            (
                bell((s + 0.15 * r) / (0.4 * r))
                - 0.42 * bell((s - 0.425 * r) / (0.4 * r))
                - 0.35 * bell((s + 0.65 * r) / (0.5 * r))
            )
            * self.outer**1.5
            * edge
        )
        pad = np.zeros(len(ix))
        for os, ss, ox, sx, oy, sy, amp in o["局部垫"]:
            pad += amp * bell((s - os) / ss) * bell((x * sign - ox) / sx) * bell((y - oy) / sy)
        self.pad = pad * edge * o["倍率"]
        self.original = env[:, :3] * o["倍率"]
        self.reactive = env[:, 3:] * o["弯曲倍率"]
        self.membrane = None
        self.strain = strain_options({} if strain is None else strain)
        self.film = None
        margin = o["切向mm"]
        if self.strain["迭代"] and margin:
            pick = np.flatnonzero(abs(s) < margin)
            check(len(pick) > 0, "切向校正范围为空")
            self.film = (
                pick,
                self.weight[pick]
                * ramp((margin - abs(s[pick])) / min(r * 0.62, margin * 0.55))
                * edge[pick],
            )

    def pose(self, transforms):
        return Pose(self.opt, self.axes, transforms)

    def neutral(self):
        return self.pose({k: np.eye(4) for k in (self.opt["近端骨"], self.opt["远端骨"])})

    def shift(self, pose):
        o = self.opt
        w, f, b = (self.original + self.reactive * pose.gain).T
        thickness = self.y * (f + (b - f) * self.inner + self.pad)
        angle = pose.theta * self.roll
        glide = pose.gain * o["弯曲倍率"] * self.slide
        fillet = pose.gain * o["弯曲倍率"] * o["弧面mm"] * self.fillet
        fold = pose.gain**2 * o["内收mm"] * self.folds
        slip = pose.theta * self.slip
        mid = pose.theta * 0.5
        q = np.column_stack(
            (
                self.x * (w + self.pad),
                thickness * np.cos(angle)
                + glide * np.sin(slip)
                + fillet * np.cos(mid)
                + fold * np.sin(mid),
                thickness * np.sin(angle)
                - glide * np.cos(slip)
                + fillet * np.sin(mid)
                - fold * np.cos(mid),
            )
        )
        if self.offsets is not None:
            # The whole station follows one frame. The separate inner/outer
            # roll weights used for a radius correction would shear this shift.
            x, y = (self.offsets * (pose.gain * o["弯曲倍率"])).T
            phi = pose.theta * self.turn
            q += np.column_stack((o["横向"] * x, y * np.cos(phi), y * np.sin(phi)))
        return pose.orient(q, self.turn) * self.weight[:, None]

    def cap(self, pose, points):
        """Local named guide for a mobile anterior support. Leave the ends unchanged."""
        if "外托轨" not in self.opt or pose.angle <= 1.0e-7:
            return
        guide = np.asarray(self.opt["外托轨"])
        orient, slide, lift, recess, prox = cubic(guide[:, 0], guide[:, 1:], np.array([pose.angle]))[0]
        s = self.s / self.r
        local = (points[self.ids] - pose.center) @ pose.parent
        angle = np.arctan2(-local[:, 2], -local[:, 1])
        direction = np.column_stack([np.zeros(len(s)), -np.cos(angle), -np.sin(angle)])
        diff = angle - np.deg2rad(orient)
        focus = bell(np.arctan2(np.sin(diff), np.cos(diff)) / 0.74)
        gate = (
            self.weight
            * ramp((-self.y - 0.11) / 0.81)
            * bell((self.x + 0.02) / 0.93)
            * ramp((1.9 - abs(s)) / 0.32)
            * ramp(np.minimum(s - self.low, self.high - s) * self.r / self.opt["缓冲mm"])
        )
        # In the joint plane, advance the distal pad while unloading its proximal edge.
        delta = (
            lift * bell((s - 0.42) / 0.47)
            - recess * bell((s + 0.147) / 0.395)
            + prox * bell((s + 0.79) / 0.365)
        )
        move = direction * delta[:, None]
        move[:, 0] += slide * focus
        points[self.ids] += (move @ pose.parent.T) * gate[:, None]

    def prepare(self, neutral, tri):
        if self.film is not None:
            index, gain = self.film
            self.membrane = Membrane(neutral, tri, self.ids[index], self.strain, influence=gain)

    def relax(self, pose, current):
        if self.film is not None and pose.gain > 1.0e-6:
            check(self.membrane is not None, "未装入静止截面")
            current[self.membrane.ids] += self.membrane.solve(current) * float(ramp(pose.gain / 0.58))


class Series:
    """Compose several disjoint arcs in a single read and preserve all other material."""

    def __init__(self, rest, faces, specs, *, groups=None, strain=None, regions=None):
        check(type(specs) is list and 1 <= len(specs) <= 12, "需要一至十二个关节")
        self.arcs = []
        self.reference = np.asarray(rest, float)
        self.standing = self.reference.copy()
        self.faces = np.asarray(faces)
        check(
            self.faces.ndim == 2
            and self.faces.shape[1:] == (3,)
            and len(self.faces) > 0
            and self.faces.dtype.kind in "iu"
            and self.faces.min() >= 0
            and self.faces.max() < len(rest),
            "需要正确的三角面和点号",
        )
        groups = {} if groups is None else groups
        taken = np.zeros(len(rest), bool)
        seen = set()
        protected = np.zeros(len(rest), bool)
        for raw in specs:
            o = settings(raw)
            check(o["名称"] not in seen, "关节名称重复")
            seen.add(o["名称"])
            for k in ("影响组", "保护组"):
                check(not o[k] or o[k] in groups, "找不到顶点组 " + o[k])
            lock = None
            if o["保护组"]:
                g = np.asarray(groups[o["保护组"]])
                check(
                    g.shape == taken.shape and np.isfinite(g).all() and g.min() >= 0 and g.max() <= 1,
                    "保护组数据无效",
                )
                lock = g > 0.0
            gain = groups[o["影响组"]] if o["影响组"] else None
            if o.get("仅本骨组"):
                a, b = o["近端骨"], o["远端骨"]
                check(a in groups and b in groups, "缺少近远端骨的顶点组")
                combined = np.clip(np.asarray(groups[a]) + np.asarray(groups[b]), 0.0, 1.0)
                gain = combined if gain is None else gain * combined
            arc = Arc(
                self.reference,
                self.faces,
                o,
                influence=gain,
                protect=lock,
                strain=strain,
            )
            check(not taken[arc.ids].any(), "作用区重叠，请明确每个关节的边界")
            taken[arc.ids] = True
            if lock is not None:
                protected |= lock
            if o["额外保护"]:
                protected[o["额外保护"]] = True
            self.arcs.append(arc)
            self.standing[arc.ids] += arc.shift(arc.neutral())
        self.regions = []
        if regions:
            from .flex_region import Region, parse

            extra = np.zeros_like(taken)
            for spec in parse(regions):
                zone = Region(self.standing, self.faces, spec, groups, protected)
                check(not extra[zone.ids].any(), "跨区窗口重复，请收紧边界")
                self.regions.append(zone)
                extra[zone.ids] = True
            taken |= extra
        self.ids = np.flatnonzero(taken)
        self.frozen = ~taken
        for arc in self.arcs:
            arc.prepare(self.standing, self.faces)

    @measured
    def solve(self, p, transforms):
        q = np.array(p, float, copy=True)
        check(q.shape == self.reference.shape and np.isfinite(q).all(), "求值点数变化或坐标无效")
        poses = [arc.pose(transforms) for arc in self.arcs]
        for arc, pose in zip(self.arcs, poses):
            q[arc.ids] += arc.shift(pose)
            arc.cap(pose, q)
        for arc, pose in zip(self.arcs, poses):
            arc.relax(pose, q)
            offset = q[arc.ids] - p[arc.ids]
            maximum = float(np.linalg.norm(offset, axis=1).max())
            check(
                np.isfinite(maximum) and maximum <= arc.opt["限移mm"], "关节位移超限 " + arc.opt["名称"]
            )
        for region in self.regions:
            region.solve(q)
        return q, poses
