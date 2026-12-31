# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A shared return on paired sheets. Local coordinates are travel, depth and height."""

import numpy as np

from .core import check
from .jet import ease
from .routes import vec


def back_bend(points, rear, front, *, ends, height, depth, vertical, separation, weights=None):
    """Lift a band behind a guide seam. Both sheets use the same spatial field.

    The two guides are specified in their closed pose and ordered by their first
    coordinate. Do not pass the visible skin as part of the active point set.
    Horizontal and depth coordinates stay fixed. This is a trial displacement,
    not a collision test. Check the stored result against both neighbours.
    """
    q = np.asarray(points, float)
    check(q.ndim == 2 and q.shape[1] == 3 and len(q) and np.isfinite(q).all(), "内折需要一组三维点")
    guides = [np.asarray(row, float) for row in (rear, front)]
    for curve in guides:
        check(
            curve.ndim == 2
            and curve.shape[1] == 3
            and len(curve) >= 2
            and np.isfinite(curve).all()
            and (np.diff(curve[:, 0]) > 0).all(),
            "两条导边均需沿局部横轴单调递增",
        )
    a, b, c, d = vec(ends, 4, 1.0e5, "两端缓冲区")
    a = max(a, *(g[0, 0] for g in guides))
    d = min(d, *(g[-1, 0] for g in guides))
    check(a < b <= c < d, "两端缓冲区须在两条导边的公共跨度内有正长")
    floor, peak = vec(height, 2, 100.0, "最小与最大内折量")
    reach, fade = vec(depth, 2, 1.0e4, "峰位和回落深度")
    near, far = vec(vertical, 2, 1.0e4, "高度支撑")
    low, high = vec(separation, 2, 1.0e4, "导边间距区间")
    check(0 < reach < fade and 0 <= near < far and 0 <= low < high, "深度、支撑或导边间距区间无效")
    strength = np.ones(len(q)) if weights is None else np.asarray(weights, float)
    check(
        strength.shape == (len(q),) and ((strength >= 0.0) & (strength <= 1.0)).all(),
        "内折权重需要每点一个 0–1 的有限数",
    )
    u, v, z = q.T
    r, f = guides
    base = np.interp(u, r[:, 0], r[:, 1])
    level = np.interp(u, r[:, 0], r[:, 2])
    spacing = base - np.interp(u, f[:, 0], f[:, 1])
    amount = floor + (peak - floor) * ease((spacing - low) / (high - low))
    dist = v - base
    ramp = ease((u - a) / (b - a)) * ease((d - u) / (d - c))
    ramp *= ease((far - abs(z - level)) / (far - near))
    ramp *= ease(dist / reach) * ease((fade - dist) / (fade - reach))
    # The end ramps reach zero *before* leaving the common span.
    # A hard cutoff at the last sample would create a step in the sheet.
    within = (u >= max(r[0, 0], f[0, 0])) & (u <= min(r[-1, 0], f[-1, 0]))
    check(within.any(), "导边和输入没有共同区间")
    result = q.copy()
    result[:, 2] += np.where(within, amount * ramp * strength, 0.0)
    return result
