# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Invertible depth shaping for layered surfaces. Preserve two authored projected coordinates."""

import numpy as np

from .core import check
from .routes import number, vec
from .sweep import normalized


def ticks(raw):
    check(type(raw) is list and 2 <= len(raw) <= 32, "弧面需要 2–32 个站")
    v = np.asarray(vec(raw, len(raw), 2.0e5, "弧面站"), float)
    check(np.min(np.diff(v)) > 1.0e-4, "弧面站须严格递增")
    return v


def weights(line, x):
    """Non-uniform cubic Hermite basis, with one-sided tangents at the two limits."""
    check(x.min() >= line[0] - 1.0e-7 and x.max() <= line[-1] + 1.0e-7, "部件超出弧面站范围")
    i = np.clip(np.searchsorted(line, x, side="right") - 1, 0, len(line) - 2)
    a = np.maximum(0, i - 1)
    b = np.minimum(i + 2, len(line) - 1)
    h = line[i + 1] - line[i]
    t = np.clip((x - line[i]) / h, 0.0, 1.0)
    v = t * t * (3.0 - 2.0 * t)
    m = h * t * (1.0 - t) ** 2 / (line[i + 1] - line[a])
    n = h * t * t * (1.0 - t) / (line[b] - line[i])
    return np.stack([a, i, i + 1, b], 1), np.stack([-m, 1.0 - v + n, v + m, -n], 1)


class DepthMap:
    """At a fixed projection, depth is affine. A positive scale preserves the order of layers."""

    def __init__(self, data):
        check(
            type(data) is dict
            and set(data) == {"原点", "横轴", "纵轴", "横站", "纵站", "原深度", "目标深度", "厚比"},
            "弧面需要局部轴、横纵站、前后深度和厚比",
        )
        self.origin = np.asarray(vec(data["原点"], 3, 1.0e5, "弧面原点"))
        x, y = [normalized(np.array(vec(data[k], 3, 1.0e5, k)), k + "不能为零") for k in ("横轴", "纵轴")]
        check(abs(x @ y) < 1.0e-6, "弧面横纵轴需正交")
        n = normalized(np.cross(y, x), "弧面退化")
        self.basis = np.column_stack([x, np.cross(x, n), n])
        self.x, self.y = ticks(data["横站"]), ticks(data["纵站"])
        blocks = []
        for key in ("原深度", "目标深度", "厚比"):
            value = data[key]
            if type(value) in (int, float):
                z = number(value, -2.0e5, 2.0e5, key)
                a = np.full((len(self.y), len(self.x)), z)
            else:
                check(type(value) is list and len(value) == len(self.y), key + "需按纵站逐行输入")
                a = np.asarray([vec(q, len(self.x), 2.0e5, key) for q in value], float)
            if key == "厚比":
                check(a.min() >= 0.01 and a.max() <= 50.0, "厚比应在 0.01–50 范围")
                a = np.log(a)
            blocks.append(a)
        self.layers = np.stack(blocks, axis=2)

    def project(self, points, *, inverse=False):
        p = np.asarray(points, float)
        check(p.ndim == 2 and p.shape[1] == 3 and len(p) and np.isfinite(p).all(), "弧面点列无效")
        local = (p - self.origin) @ self.basis
        out = p.copy()
        for i in range(0, len(p), 16384):
            span = slice(i, i + 16384)
            x, y, z = local[span].T
            j, u = weights(self.x, x)
            k, v = weights(self.y, y)
            data = self.layers[k[:, :, None], j[:, None, :]]
            a, b, h = np.einsum("ni,nijc,nj->nc", v, data, u).T
            check(
                h.min() >= np.log(0.01) - 1e-9 and h.max() <= np.log(50.0) + 1e-9,
                "插值厚比越界，请平缓过渡",
            )
            depth = a + (z - b) * np.exp(-h) if inverse else b + (z - a) * np.exp(h)
            out[span] += (depth - z)[:, None] * self.basis[:, 2]
        return out
