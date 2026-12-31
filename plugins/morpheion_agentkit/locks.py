# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Guided closed locks and bowed ribbons. All guide dimensions are full widths in mm."""

import numpy as np

from .core import check
from .pose import stamp
from .routes import number, vec
from .sweep import advance, interpolate, normalized, smooth_path, transport


def label(value):
    check(
        type(value) is str
        and value
        and value == value.strip()
        and value.isprintable()
        and len(value.encode()) <= 48,
        "名称需要 1–48 字节可见字符",
    )
    return value


def count(value, low, high, name):
    check(type(value) is int and low <= value <= high, f"{name}应为 {low}–{high} 的整数")
    return value


def width_range(points, tangent, offset, floor):
    """Constrain axial projection at both endpoints independently, easing into each narrow turn."""
    mid = normalized(tangent[:-1] + tangent[1:], "路径折返")
    gaps = np.einsum("ij,ij->i", np.diff(points, axis=0), mid)
    check(np.all(gaps > 1e-5), "曲线沿切线倒退，请放缓转弯")
    peak_a = np.einsum("ij,ikj->ik", mid, offset[:-1]).max(1)
    peak_b = -np.einsum("ij,ikj->ik", mid, offset[1:]).min(1)
    # Both tips contribute independently. Use a common factor for each interval,
    # then the lower of the two adjacent bounds on each ring.
    contribution = np.maximum(peak_a, 0.0) + np.maximum(peak_b, 0.0)
    safe = np.minimum(1.0, 0.96 * gaps / np.maximum(1e-16, contribution))
    scale = np.minimum(np.r_[1.0, safe], np.r_[safe, 1.0])
    if scale.min() < 1:
        index = scale.argmin()
        check(
            scale[index] >= floor, f"第 {index} 环转弯过急，需收至 {scale[index]:.3f}，请调小宽厚或放缓转弯"
        )
        # Limit the change between stations without widening the tight section.
        i = np.arange(len(scale)) * 0.115
        scale = np.minimum.accumulate(scale - i) + i
        scale = np.minimum.accumulate((scale + i)[::-1])[::-1] - i
    return np.clip(scale, floor, 1.0)


def section(cols, ribbon, depth):
    if ribbon:
        x = np.linspace(-1.0, 1.0, cols)
        return x, 1.0 - x**2
    phase = 2 * np.pi * np.arange(cols) / cols
    x = np.cos(phase)
    y = np.sin(phase)
    # Shallow grooves on the broad faces, preserving exact extrema at the axes.
    return x, y * (1.0 - depth * np.sin(2 * np.pi * x) ** 2)


def frame(tangents, first, turn):
    u, v = transport(tangents, first)
    s, c = np.sin(turn[:, None]), np.cos(turn[:, None])
    return c * u + s * v, c * v - s * u


def index_grid(rows, cols, ribbon, distance):
    """Vertex indices per face, offsets and a seam-separated per-corner UV map."""
    grid = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    table = grid if ribbon else np.column_stack([grid, grid[:, 0]])
    t = np.linspace(0, 1, table.shape[1])
    uv = np.stack(np.meshgrid(t, distance / distance[-1]), axis=2)

    def sides(m):
        return np.stack([m[:-1, :-1], m[:-1, 1:], m[1:, 1:], m[1:, :-1]], axis=2)

    index = sides(table).ravel()
    loops = sides(uv).reshape(-1, 2)
    sizes = np.full(len(index) // 4, 4, dtype=np.int32)
    if not ribbon:
        # Separate cap loops avoid collapsing the perimeter seam into a single edge.
        phi = 2 * np.pi * np.arange(cols) / cols
        cap = np.stack([np.cos(phi), np.sin(phi)], axis=1) * 0.49 + 0.5
        index = np.r_[index, grid[0, ::-1], grid[-1]]
        loops = np.vstack([loops, cap[::-1], cap])
        sizes = np.r_[sizes, np.int32(cols), np.int32(cols)]
    return index, sizes, loops


def ring_frame(rings, ribbon=False):
    """Same material axes for scanned controls and evaluated measurements."""
    center = rings.mean(1)
    edges = np.diff(center, axis=0)
    axis = normalized(edges, "环心重合")
    tangent = normalized(np.vstack((axis[0], axis[:-1] + axis[1:], axis[-1])), "环心折返")
    rel = rings - center[:, None]
    side = rel[:, -1] - rel[:, 0] if ribbon else rel[:, 0]
    v = normalized(np.cross(tangent, side), "截面退化")
    u = np.cross(v, tangent)
    x, y = [np.einsum("ijk,ik->ij", rel, a) for a in (u, v)]
    return center, tangent, u, v, x, y, axis, np.linalg.norm(edges, axis=1)


class Lock:
    def __init__(self, spec):
        if isinstance(spec, dict) and "实测环" in spec:
            self._sampled(spec)
            return
        check(
            type(spec) is dict
            and {"名称", "层", "路径"}
            <= set(spec)
            <= {
                "名称",
                "层",
                "路径",
                "类型",
                "宽向",
                "分段",
                "横点",
                "槽深",
                "收窄下限",
                "固定点",
                "引导",
                "根基",
            },
            "发束需要名称、层和路径，含未知字段或缺项",
        )
        self.name = label(spec["名称"])
        self.layer = label(spec["层"])
        style = spec.get("类型", "束")
        check(style in ("束", "片"), "类型可用束或片")
        self.ribbon = style == "片"
        rows = spec["路径"]
        check(type(rows) is list and 2 <= len(rows) <= 96, "路径应有 2–96 个控制点")
        self.keys = k = np.array([vec(r, 6, 1e5, "路径 [x,y,z,宽,厚或拱高,转角度]") for r in rows])
        check(
            (k[:, 3] >= 0.002).all()
            and (k[:, 3] <= 2000).all()
            and (abs(k[:, 4]) <= 2000).all()
            and (self.ribbon or (k[:, 4] >= 0.002).all()),
            "宽厚为 0.002–2000 mm，发片拱高允许为零或负",
        )
        check((abs(k[:, 5]) <= 3600).all(), "转角请限制在正负 3600° 内")
        self.pin = count(spec.get("固定点", 1), 1, len(k), "固定点")
        self.steps = count(spec.get("分段", 4), 1, 16, "分段")
        self.cols = count(spec.get("横点", 5 if self.ribbon else 12), 3 if self.ribbon else 4, 64, "横点")
        check(self.ribbon or self.cols % 4 == 0, "束的横点取 4 的倍数")
        depth = number(spec.get("槽深", 0.0), 0.0, 0.25, "槽深")
        check(not depth or (not self.ribbon and self.cols >= 16), "槽纹用于横点至少 16 的束")
        floor = number(spec.get("收窄下限", 1.0), 0.01, 1.0, "收窄下限")
        axis = vec(spec["宽向"], 3, 1e5, "宽向") if "宽向" in spec else None
        param = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(k[:, :3], axis=0), axis=1))]
        check((np.diff(param) > 1.0e-4).all(), "控制点重合")
        self.center, vel = smooth_path(param, k[:, :3], self.steps)
        self.velocity = vel
        self.tangent = normalized(vel, "曲线切线退化")
        self.distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.center, axis=0), axis=1))]
        _, width, depths, turn = interpolate(np.column_stack([param, k[:, 3:]]), self.steps).T
        if "引导" in spec:
            check(axis is None, "宽向与逐点引导二选一")
            guides = spec["引导"]
            check(type(guides) is list and len(guides) == len(k), "引导需要每个路径点的宽向")
            hints = np.array([vec(r, 3, 1e5, "引导") for r in guides])
            # Interpolate the angular difference on a transported basis, not raw world vectors.
            a, b = transport(self.tangent, hints[0])
            x, y = [np.einsum("ij,ij->i", hints, t[:: self.steps]) for t in (a, b)]
            check((np.hypot(x, y) > 1.0e-6).all(), "引导与切线平行")
            extra = np.unwrap(np.arctan2(y, x))
            turn += np.degrees(interpolate(np.column_stack([param, extra]), self.steps)[:, 1])
            axis = hints[0]
        self.turn = np.radians(turn)
        self.u, self.v = frame(self.tangent, axis, self.turn)
        x, y = section(self.cols, self.ribbon, depth)
        self.side = width[:, None] * 0.5 * x
        self.rise = depths[:, None] * (1.0 if self.ribbon else 0.5) * y
        offset = self.offset(self.u, self.v)
        self.factor = width_range(self.center, self.tangent, offset, floor)
        self.side *= self.factor[:, None]
        self.rise *= self.factor[:, None]
        # A downstream edit must not turn a fixed root via spline derivatives or transport.
        if "根基" in spec:
            ref = dict(spec)
            ref["路径"] = ref.pop("根基")
            original = Lock(ref)
            n = (self.pin - 1) * self.steps + 1
            check(
                len(original.keys) == len(self.keys)
                and np.array_equal(original.keys[: self.pin], self.keys[: self.pin]),
                "根基与固定点不同",
            )
            for key in ("center", "tangent", "velocity", "u", "v", "side", "rise", "factor"):
                getattr(self, key)[:n] = getattr(original, key)[:n]
            self.distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.center, axis=0), axis=1))]
        self.rings = self.center[:, None] + self.offset(self.u, self.v)
        self.advance = advance(self.rings, self.tangent)
        self.index, self.sizes, self.uv = index_grid(
            len(self.center), self.cols, self.ribbon, self.distance
        )
        self.spec = spec

    def _sampled(self, spec):
        """Exact closed sections, ordered root to tip with the U seam at column zero."""
        check(
            set(spec) == {"层", "名称", "实测环", "横点", "分段", "固定点", "纵向UV", "来源"}
            and type(spec["分段"]) is int
            and spec["分段"] == 1
            and isinstance(spec["来源"], dict)
            and spec["来源"],
            "实测环需记录来源、固定点与纵向UV，分段取 1",
        )
        self.layer, self.name = label(spec["层"]), label(spec["名称"])
        self.ribbon, self.steps, self.spec = False, 1, spec
        self.cols = count(spec["横点"], 4, 64, "横点")
        n = count(len(spec["实测环"]), 2, 1024, "实测环数")
        self.pin = count(spec["固定点"], 1, n, "固定点")
        self.rings = r = np.asarray(spec["实测环"], float)
        v = np.asarray(spec["纵向UV"], float)
        check(
            r.shape == (n, self.cols, 3)
            and np.all(abs(r) <= 1e5)
            and v.shape == (n,)
            and v[0] == 0
            and v[-1] == 1
            and np.all(np.diff(v) > 0),
            "实测环或纵向UV无效",
        )
        self.center, self.tangent, self.u, self.v, self.side, self.rise, _, lengths = ring_frame(r)
        self.distance = np.r_[0.0, lengths.cumsum()]
        self.advance = advance(r, self.tangent)
        area = self.side * np.roll(self.rise, -1, 1) - self.rise * np.roll(self.side, -1, 1)
        check((area.sum(1) > 0).all(), "实测环绕向错误")
        self.factor = np.ones(n)
        self.keys = np.column_stack((self.center, np.ptp(self.side, 1), np.ptp(self.rise, 1), np.zeros(n)))
        check((self.keys[:, 3:5] > 1e-6).all(), "实测环压扁")
        self.index, self.sizes, self.uv = index_grid(n, self.cols, False, v)

    def offset(self, u, v):
        return self.side[:, :, None] * u[:, None] + self.rise[:, :, None] * v[:, None]

    @property
    def points(self):
        return self.rings.reshape(-1, 3)

    def summary(self):
        return dict(
            名称=self.name,
            层=self.layer,
            类型="片" if self.ribbon else "束",
            控制点数=len(self.keys),
            固定点=self.pin,
            长度mm=round(float(self.distance[-1]), 5),
            点数=len(self.points),
            面数=len(self.sizes),
            最小推进mm=round(self.advance, 7),
            最窄比例=round(float(self.factor.min()), 6),
            收窄环数=int((self.factor < 0.999999).sum()),
        )


def describe(spec):
    check(
        type(spec) is dict
        and set(spec) == {"束组"}
        and type(spec["束组"]) is list
        and 1 <= len(spec["束组"]) <= 4096,
        "需要 1–4096 条束或片",
    )
    seen = set()
    layers = {}
    total = 0
    for raw in spec["束组"]:
        try:
            lock = Lock(raw)
        except ValueError as exc:
            name = raw.get("名称", "?") if type(raw) is dict else "?"
            raise ValueError(str(name)[:48] + " · " + str(exc)) from exc
        check(lock.name not in seen, "同组内名称须唯一")
        seen.add(lock.name)
        total += len(lock.points)
        check(total <= 1_500_000, "点数超过 150 万，请分组")
        layers.setdefault(lock.layer, []).append(lock)
    return layers


def summary(spec, layers, detail=False):
    items = [t.summary() for locks in layers.values() for t in locks]
    res = dict(
        来源=stamp(spec),
        层={name: len(layer) for name, layer in layers.items()},
        发束数=sum(r["类型"] == "束" for r in items),
        发片数=sum(r["类型"] == "片" for r in items),
        控制点数=sum(t["控制点数"] for t in items),
        点数=sum(t["点数"] for t in items),
        面数=sum(t["面数"] for t in items),
        最小推进mm=min(t["最小推进mm"] for t in items),
        收窄环数=sum(t["收窄环数"] for t in items),
        最窄比例=min(t["最窄比例"] for t in items),
    )
    if detail:
        res["明细"] = items
    return res
