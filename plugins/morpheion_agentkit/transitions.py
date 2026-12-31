# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Two motion fields on explicit material samples in local millimetres."""

import numpy as np

from .core import check
from .jet import ease
from .routes import number, vec


def bend(points, center, axis, forward, width, degrees):
    """Transport sections along an integrated tangent, with rigid ends.

    The centre line derivative interpolates the two rigid tangents. A section
    perpendicular to the incoming direction stays perpendicular to this
    derivative. The integral of smoothstep across the transition is 1/2, so
    the downstream rigid transform is exact without a positional correction.
    """
    p = np.asarray(points, float)
    check(p.ndim == 2 and p.shape[1] == 3 and len(p) and np.isfinite(p).all(), "弯曲需要有限三维点")
    center = np.asarray(vec(center, 3, 1e6, "中心"))
    ax = np.array(vec(axis, 3, 1e6, "转轴"), dtype=float)
    tangent = np.array(vec(forward, 3, 1e6, "延伸方向"), dtype=float)
    check(np.linalg.norm(ax) > 1e-9, "转轴过短")
    ax /= np.linalg.norm(ax)
    tangent -= ax * (ax @ tangent)
    check(np.linalg.norm(tangent) > 1e-9, "延伸方向不能平行于转轴")
    tangent /= np.linalg.norm(tangent)
    normal = np.cross(ax, tangent)
    width = number(width, 0.001, 1.0e5, "过渡长度")
    angle = np.deg2rad(number(degrees, -170, 170, "转角"))
    rel = p - center
    s = rel @ tangent
    t = np.clip(s / width + 0.5, 0.0, 1.0)
    w = t * t * (3 - 2 * t)
    arc = width * t**3 * (1 - 0.5 * t) + np.maximum(0.0, s - width * 0.5)
    rotation = np.arctan2(w * np.sin(angle), 1.0 + w * (np.cos(angle) - 1))
    section = (rel - s[:, None] * tangent) @ normal
    delta = arc[:, None] * (tangent * (np.cos(angle) - 1) + normal * np.sin(angle))
    delta += ((np.cos(rotation) - 1) * section)[:, None] * normal - (np.sin(rotation) * section)[
        :, None
    ] * tangent
    return p + delta


def follow_rim(p, proposed, edge, destination, weight, *, center, reach, allowance=0.0):
    """Extend rim travel onto an outer sheet over a rounded support.

    Local coordinates are lateral, depth, height. The supplied rim rises
    above the sheet and is strictly increasing in lateral position. Only the
    explicitly selected outer sheet participates. The rim itself is fixed
    at its proposed position. An independent mask bounds the lateral fade.
    """
    p, q, edge, destination, w = [np.asarray(a, float) for a in (p, proposed, edge, destination, weight)]
    check(
        p.shape == q.shape
        and p.ndim == 2
        and p.shape[1] == 3
        and len(p) > 0
        and w.shape == (len(p),)
        and edge.shape == destination.shape
        and edge.ndim == 2
        and edge.shape[1] == 3
        and len(edge) >= 2
        and all(np.isfinite(a).all() for a in (p, q, edge, destination, w))
        and w.min() >= 0
        and w.max() <= 1,
        "顺边跟随需要等长的原面与试形、边界点对和逐点0–1权重",
    )
    check(
        (np.diff(edge[:, 0]) > 0).all() and np.array_equal(edge[:, 0], destination[:, 0]),
        "引导边要求横坐标严格递增并保持",
    )
    cy, cz = vec(center, 2, 1e6, "支撑圆心")
    reach = number(reach, 0.001, 1.0e5, "跟随距离")
    allowance = number(allowance, 0, 0.5, "弦向补偿")
    x, y, z = p.T
    gap = np.interp(x, edge[:, 0], edge[:, 2]) - z
    use = (w > 0) & (gap > 0)
    check(use.any() and (y[use] < cy).all(), "外侧支撑缺测或跨到背面")
    ids = np.flatnonzero(use)
    dz = np.interp(x[ids], edge[:, 0], destination[:, 2] - edge[:, 2]) * (1 - ease(gap[ids] / reach))
    rho2 = (y[ids] - cy) ** 2 + (z[ids] - cz) ** 2 + 2 * allowance * dz**2
    square = rho2 - (z[ids] + dz - cz) ** 2
    check((square > 0).all(), "试形超出圆弧支撑")
    target = p[ids].copy()
    target[:, 1] = cy - np.sqrt(square)
    target[:, 2] += dz
    out = q.copy()
    out[ids] += w[ids, None] * (target - q[ids])
    return out
