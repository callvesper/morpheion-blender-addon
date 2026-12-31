# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Material support for a world-space depth field on a continuous patch."""

import numpy as np
from .jet import ease
from .core import check
from .routes import number, vec
from .micro import compensate
from .strain import limit_bending
from .relief_field import DepthField, smooth


def clearance(p, edges, selected, span):
    """Distance to the fixed strip, restricted to active mesh edges."""
    a, b = edges.T
    rim = edges[selected[a] != selected[b]]
    distance = np.full(len(p), span)
    if not len(rim):
        return distance
    distance[rim.ravel()] = 0.0
    both = selected[a] & selected[b]
    first, last = a[both], b[both]
    length = np.linalg.norm(p[first] - p[last], axis=1)
    # Bounded relaxation on the active one-ring graph. A disconnected mesh
    # or the opposite side of a narrow slit cannot shorten the path.
    for _ in range(min(len(p), 512)):
        prev = distance.copy()
        np.minimum.at(distance, first, prev[last] + length)
        np.minimum.at(distance, last, prev[first] + length)
        if np.array_equal(distance, prev):
            return distance
    raise ValueError("支撑边界过密，需缩小窗口")


def field_stroke(patch, raw, pins):
    p = patch.p
    field = DepthField(raw.get("深度场"))
    normal = patch.n[patch.k]
    check(field.sign * normal[field.axis] > 0.12, "落点面背向指定的纵深方向")
    # Follow the same side up to the tangent. Fade out within it before
    # crossing its material boundary. Never carry a brush across a hole.
    selected = patch.component(patch.k, (patch.d < 1.5 * patch.radius) & (patch.n @ normal > 0.0))
    selected[patch.bad] = False
    span = 0.32 * patch.radius
    dist = clearance(p, patch.edges, selected, span)
    weight = ease((1.0 - patch.d / patch.radius) / 0.60) * ease(dist / span) * selected
    buffer = number(raw.get("保护缓冲mm", 0.125 * patch.radius), 1.0e-4, patch.radius, "保护缓冲")
    check("保护缓冲mm" not in raw or pins, "保护缓冲需要指定保护点")
    for i in np.flatnonzero(np.isin(patch.ix, pins) & selected):
        weight *= ease(np.linalg.norm(p - p[i], axis=1) / buffer)
    z = (field.sign * p[:, field.axis] - field.a) / (field.b - field.a)
    inside = np.flatnonzero(weight > 0)
    raw_step = np.zeros_like(p)
    raw_step[inside] = (field.apply(p[inside]) - p[inside]) * weight[inside, None]
    weight *= field.weight(p[:, field.axes]) * smooth(z)
    peak = np.linalg.norm(raw_step, axis=1).max()
    check(peak > 1.0e-6, "散点纵深没有触及有效区")
    step = limit_bending(p, patch.f, raw_step, weight, peak, 72, None)
    check(not (step[weight == 0] != 0.0).any(), "影响超出指定区域")
    return (
        weight,
        step,
        field,
        dict(
            保护缓冲mm=buffer if pins else None,
            视向=raw["深度场"]["视向"],
            落点含镜像=len(field.centers),
            拟合峰差mm=round(field.residual, 8),
            边界缓冲mm=round(span, 6),
            限弯修正mm=round(float(np.linalg.norm(step - raw_step, axis=1).max()), 8),
        ),
    )


def compensation(raw, patch, weight, field, delta):
    """Place compensating volume on a specified side, then bound new slope jumps."""
    band = raw.get("补偿带")
    if band is None:
        check("补偿带" not in raw, "补偿带不能为空")
        ring = weight * (patch.d / patch.radius) ** 2
    else:
        check(type(band) is dict and set(band) == {"方向", "起止mm"}, "补偿带需要方向和起止mm")
        axis = np.array(vec(band["方向"], 3, 1.0e4, "补偿带方向"), dtype=float)
        norm = np.linalg.norm(axis)
        check(norm > 1.0e-8, "补偿带方向不能为零")
        a, b = vec(band["起止mm"], 2, 1.0e5, "补偿带范围")
        check(b - a >= 0.01, "补偿带范围过小")
        ring = weight * ease(((patch.p @ (axis / norm)) - a) / (b - a))
    direction = np.zeros_like(patch.p)
    direction[:, field.axis] = field.sign * ring
    check(ring.sum() > 0.01, "补偿带与笔区不相交")
    p = patch.p
    start = compensate(p, patch.f, p + delta, direction, 0.0) - p
    peak = np.linalg.norm(start, axis=1).max()
    check(peak > 1.0e-6, "体量补偿抵消了全部位移")
    # Reproject to the exact volume after limiting the compensated shift.
    fair = limit_bending(p, patch.f, start, weight, peak, 96, None)
    return fair, direction, ring
