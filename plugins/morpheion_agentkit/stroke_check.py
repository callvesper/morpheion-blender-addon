# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Material-space checks at a stroke boundary, before the undo journal is changed."""

import numpy as np

from .core import check
from .profile_stroke import swept
from .strain import Meter


def outline(p, q, moved):
    """Reuse the stationary support. Opposite directions are minima on the same axis."""
    if not moved.any():
        return 0.0
    a = np.arange(32) * np.pi / 32
    axes = np.stack((np.cos(a), np.sin(a), np.zeros_like(a)))
    dirs = np.hstack([np.roll(axes, i, axis=0) for i in range(3)])

    def bounds(points):
        high = np.full(dirs.shape[1], -np.inf)
        low = -high
        for start in range(0, len(points), 8192):
            values = points[start : start + 8192] @ dirs
            high = np.maximum(high, values.max(0))
            low = np.minimum(low, values.min(0))
        return np.r_[high, -low]

    fixed = bounds(p[~moved])
    original = np.maximum(fixed, bounds(p[moved]))
    latest = np.maximum(fixed, bounds(q[moved]))
    return float(np.max(abs(original - latest)))


def fan(p, f, ix):
    rev = np.full(len(p), -1)
    rev[ix] = np.arange(len(ix))
    local = rev[f]
    return local[(local >= 0).all(1)]


def hinge_changes(p, q, f, ix, active, radius):
    meter = Meter(p, f)
    before = meter.base[-1]
    *_, after = meter.geometry(q)
    change = after - before
    delta = np.degrees(abs(np.arctan2(np.sin(change), np.cos(change))))
    left, right = meter.sides
    touched = active[f].any(1)
    near = np.zeros(len(p), bool)
    near[f[touched]] = True
    step = near[f].any(1)
    # Include hinges between moving and fixed triangles as well as the
    # adjacent strip. A hinge can turn even with two stationary endpoints.
    mask = touched[left] | touched[right]
    outside = step[left] | step[right]
    edge = outside & ~active[meter.hinges].all(1)
    original = np.degrees(abs(before))
    latest = np.degrees(abs(after))
    increase = latest - original

    def peak(sel):
        ids = np.flatnonzero(sel)
        if not len(ids):
            return None
        old = ids[original[ids].argmax()]
        new = ids[latest[ids].argmax()]
        raised = ids[increase[ids].argmax()]

        def read(i):
            return dict(
                边=ix[meter.hinges[i]].tolist(),
                原度=round(float(original[i]), 6),
                现度=round(float(latest[i]), 6),
            )

        return dict(
            内边数=len(ids),
            原峰=read(old),
            现峰=read(new),
            增幅峰=read(raised),
            最大增角度=round(max(0.0, float(increase[raised])), 6),
            折角差度=round(float(delta[ids].max()), 6),
        )

    a = peak(mask)
    b = peak(edge)
    transfer = False
    if a:
        at = np.flatnonzero(mask)
        old = at[original[at].argmax()]
        threshold = max(1.0, original[old] * 0.15)
        if -increase[old] > threshold:
            candidates = at[(increase[at] > threshold) & (latest[at] > 0.6 * original[old])]
            mid = p[meter.hinges[old]].mean(0)
            distant = np.linalg.norm(p[meter.hinges[candidates]].mean(1) - mid, axis=1) > 0.12 * radius
            if distant.any():
                candidates = candidates[distant]
                transfer = True
                read_peak = ix[meter.hinges[candidates[latest[candidates].argmax()]]].tolist()
                a["疑似转移边"] = read_peak
    return a, b, bool(transfer)


def geometry(p, q, f, ix, radius, latest=None):
    """Compare fixed material facets and repeat on final Blender diagonals if changed."""
    moved = (p != q).any(1)
    check(not np.setdiff1d(np.flatnonzero(moved), ix).size, "复查范围外出现位移")
    src, dst = p[ix], q[ix]
    old = fan(p, f, ix)
    new = old if latest is None or np.array_equal(f, latest) else fan(q, latest, ix)
    flags = []
    region, band, transfer = hinge_changes(src, dst, old, ix, moved[ix], radius)
    net, total = swept(src, dst, old)
    row = dict(
        轮廓差mm=round(outline(p, q, moved), 8),
        净扫量mm3=round(net, 9),
        绝对扫量mm3=round(total, 9),
        笔区=region,
        邻区=band,
        疑似转移=transfer,
        提示=flags,
    )
    if not np.array_equal(old, new):
        other, outer, switched = hinge_changes(src, dst, new, ix, moved[ix], radius)
        row.update(末态剖分=dict(笔区=other, 邻区=outer), 疑似转移=transfer or switched)
        region, band = other, outer
    if region is None or band is None:
        flags.append("邻接缺测")
    if row["疑似转移"]:
        flags.append("疑似挪折")
    if any(r and r["最大增角度"] > 3 for r in (band, row["邻区"])):
        flags.append("邻区增角超过3度")
    elif any(r and r["最大增角度"] > 3 for r in (region, row["笔区"])):
        flags.append("笔区增角超过3度")
    return row


def review(mesh, entry, history):
    src = mesh["v"]
    ids = entry["ids"]
    check(np.array_equal(src[ids], entry["old"]), "本笔的基面已变化")
    dst = src.copy()
    dst[ids] = entry["new"]
    result = geometry(src, dst, mesh["f"], entry["ix"], entry["radius"])
    holds = entry["pins"]
    errors = [np.linalg.norm(dst[i] - entry["goals"][i]) for i in holds]
    check(not any(errors), "未保持本笔保护点")
    prior = [(i, v) for r in history for i, v in r["goals"].items()]
    result.update(
        保护点数=len(holds),
        保护偏差mm=0.0,
        前笔目标偏差mm=round(float(max((np.linalg.norm(dst[i] - v) for i, v in prior), default=0.0)), 8),
    )
    if result["前笔目标偏差mm"] > 0.001:
        result["提示"].append("前笔目标偏移")
    return result
