# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transfer a measured radial change to one or more sheets without rebuilding their topology."""

import numpy as np

from .cloth import Cloth
from .cloth_radial import Rings, tension
from .core import check
from .jet import ease
from .locks import count
from .routes import number, vec


def correction(source, spec, rest):
    p = np.asarray(rest, float)
    check(
        p.shape == source.rest.shape
        and np.isfinite(p).all()
        and np.array_equal(p[source.pin], source.rest[source.pin]),
        "固定点或材料点数不符",
    )
    changed = np.flatnonzero((p != source.plain).any(1))
    rows = [[int(i), *(p[i] - source.plain[i]).tolist()] for i in changed]
    dst = dict(spec, 修正mm=rows)
    cloth = Cloth(dst)
    check(
        np.max(abs(cloth.rest - p)) < 1.0e-7
        and np.array_equal(cloth.faces, source.faces)
        and np.array_equal(cloth.pin, source.pin),
        "修正未精确还原或点面变化",
    )
    return cloth, dst


class EaseField:
    """Shared cross-section measurements. Positive ease widens. Pins are never clipped off."""

    def __init__(self, spec):
        check(
            type(spec) is dict
            and {"原点", "轴", "首向", "高度mm", "原半径mm", "新半径mm", "过渡mm", "限移mm"}
            <= spec.keys()
            <= {
                "原点",
                "轴",
                "首向",
                "高度mm",
                "原半径mm",
                "新半径mm",
                "过渡mm",
                "限移mm",
                "系数",
                "只放宽",
                "轴向落差mm",
                "周向落差mm",
                "圆顺步",
                "余放mm",
            },
            "放量参数不符",
        )
        a, b = spec["原半径mm"], spec["新半径mm"]
        check(
            type(a) is list and type(b) is list and 2 <= len(a) == len(b) <= 2000 and type(a[0]) is list,
            "需要逐站的原半径与新半径",
        )
        n = len(a[0])
        self.ring = Rings(
            *(vec(spec[k], 3, 2e5, k) for k in ("原点", "轴", "首向")),
            vec(spec["高度mm"], len(a), 2.0e5, "高度mm"),
            n,
        )
        values = [np.array([vec(row, n, 2.0e5, "截面半径") for row in table], float) for table in (a, b)]
        check(min(v.min() for v in values) > 0.0, "半径须处处为正，不可用零填补缺测")
        self.transition = np.asarray(vec(spec["过渡mm"], 2, 1.0e5, "上下过渡mm"))
        check(
            self.transition.min() > 0.0 and self.transition.sum() <= np.ptp(self.ring.z) + 1.0e-9,
            "过渡区长度不符",
        )
        self.budget = number(spec["限移mm"], 0.0, 1.0e4, "限移mm")
        gain = number(spec.get("系数", 1.0), 0.0, 4.0, "系数")
        increase = spec.get("只放宽", True)
        check(type(increase) is bool, "只放宽应为布尔值")
        lift = number(spec.get("余放mm", 0.0), 0.0, 500.0, "余放mm")
        dz = number(spec.get("轴向落差mm", 1.0), 1e-5, 1e4, "轴向落差mm")
        da = number(spec.get("周向落差mm", 1.0), 1e-5, 1e4, "周向落差mm")
        passes = count(spec.get("圆顺步", 5), 0, 256, "圆顺步")
        diff = (values[1] - values[0]) * gain
        self.input_range = [float(diff.min()), float(diff.max())]
        if increase:
            diff = np.maximum(diff, 0.0)
        # A small extra allowance only where a change has been requested.
        diff = diff + lift * ease(np.maximum(0.0, diff) / max(0.001, lift + 0.01))
        self.table = tension(diff, dz, da, passes)

    def at(self, points, influence=None):
        p = np.asarray(points, float)
        check(p.ndim == 2 and p.shape[1] == 3 and len(p) > 0 and np.isfinite(p).all(), "放量点列异常")
        ring = self.ring
        base = p - ring.origin
        z = base @ ring.axis
        x, y = base @ ring.u, base @ ring.v
        t = np.arctan2(y, x)
        weight = ease((z - ring.z[0]) / self.transition[0]) * ease((ring.z[-1] - z) / self.transition[1])
        if influence is not None:
            w = np.asarray(influence, float)
            check(w.shape == (len(p),) and np.all((0.0 <= w) & (w <= 1.0)), "放量权重须逐点在 0 到 1 之间")
            weight *= w
        change = ring.sample(self.table, np.clip(z, ring.z[0], ring.z[-1]), t) * weight
        check(np.max(abs(change)) <= self.budget + 1.0e-8, "放量超过限移，保留原件")
        check(
            np.all((change == 0.0) | (np.hypot(x, y) + np.minimum(change, 0.0) > 0.001)), "放量触及截面轴"
        )
        return ring.directions(t) * change[:, None]

    def tailor(self, spec, *, influence=None):
        source = Cloth(spec)
        shift = self.at(source.rest, influence)
        check(not np.any(shift[source.pin]), "放量影响固定行，请缩短区间或另给影响权重")
        cloth, data = correction(source, spec, source.rest + shift)
        ratio = source.distortion(cloth.rest)
        move = np.linalg.norm(shift, axis=1)
        return data, dict(
            改动点数=int(np.sum(move > 1e-7)),
            截面差范围mm=self.input_range,
            最大放量mm=float(move.max()),
            峰移点号=int(move.argmax()),
            保护点数=int(source.pin.sum()),
            原边长比=[float(ratio.min()), float(ratio.max())],
        )
