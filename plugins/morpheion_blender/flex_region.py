# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bounded post-transport strain relief across an explicit material volume."""

import numpy as np

from .bend_membrane import Membrane, options
from .core import check
from .locks import count, label
from .routes import number, vec


def parse(raw):
    check(type(raw) is list and 1 <= len(raw) <= 12, "跨区应变需要一至十二个显式窗口")
    out = []
    for spec in raw:
        fields = {"名称", "中心mm", "半宽mm", "缓冲mm", "应变"}
        check(
            type(spec) is dict
            and fields <= spec.keys() <= fields | {"影响组", "保护组", "回合", "限移mm"},
            "跨区窗口字段不符",
        )
        center, width, fade = (vec(spec[k], 3, 1.0e5, k) for k in ("中心mm", "半宽mm", "缓冲mm"))
        check(all(0.0001 <= f <= d for f, d in zip(fade, width)), "缓冲带必须在正半宽内")
        cfg = options(spec["应变"])
        check(cfg["迭代"] > 0, "跨区应变需要至少一次迭代")
        group = lambda k: label(spec[k]) if spec.get(k, "") != "" else ""
        cycles = count(spec.get("回合", 1), 1, 4, "回合")
        out.append(
            dict(
                名称=label(spec["名称"]),
                中心mm=center,
                半宽mm=width,
                缓冲mm=fade,
                应变=cfg,
                回合=cycles,
                影响组=group("影响组"),
                保护组=group("保护组"),
                限移mm=number(spec.get("限移mm", cfg["限移mm"] * cycles), 0.001, 400.0, "总限移mm"),
            )
        )
    check(len(set(o["名称"] for o in out)) == len(out), "窗口名重复")
    return out


class Region:
    def __init__(self, neutral, faces, spec, groups, locked):
        self.name = spec["名称"]
        self.spec = spec
        self.peak = 0.0
        bound = np.asarray(spec["半宽mm"])
        fade = np.asarray(spec["缓冲mm"])
        factors = np.clip((bound - abs(neutral - spec["中心mm"])) / fade, 0.0, 1.0)
        gain = (factors * factors * (3.0 - 2.0 * factors)).prod(1)
        gain[locked] = 0.0
        for k in ("影响组", "保护组"):
            key = spec[k]
            if key:
                check(key in groups, "跨区窗口缺少顶点组 " + key)
                val = np.asarray(groups[key])
                check(
                    val.shape == gain.shape
                    and np.isfinite(val).all()
                    and val.min() >= 0.0
                    and val.max() <= 1.0,
                    "跨区顶点组数据无效",
                )
                gain *= val if k == "影响组" else (val == 0.0)
        ids = self.ids = np.flatnonzero(gain > 0.0)
        check(len(ids) >= 3, "跨区窗口没有可用材料")
        self.limit = spec["限移mm"] * gain[ids]
        self.film = Membrane(neutral, faces, ids, spec["应变"], influence=gain[ids])

    def solve(self, q):
        ids = self.ids
        ref = q[ids].copy()
        for _ in range(self.spec["回合"]):
            change = self.film.solve(q)
            if np.max(abs(change)) < 1.0e-9:
                break
            d = q[ids] - ref + change
            amps = np.linalg.norm(d, axis=1)
            rate = np.minimum(1.0, self.limit / np.maximum(amps, 1.0e-12))
            q[ids] = ref + d * rate[:, None]
            self.peak = max(self.peak, float(np.max(amps * rate)))

    def result(self):
        return dict(名称=self.name, 点数=int(len(self.ids)), 峰移mm=self.peak, 回合=self.spec["回合"])
