# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bilateral jumps on a registered head, measured only from the supplied triangles.

X is lateral and Z up, in mm. The screen annotation is never an input here.
Keep raw line extrema separate from changes sustained across adjacent lines.
"""

import numpy as np

from .continuity import METRICS, compare, jets, project, thresholds
from .core import check

KIND = "侧颌跳变"
LIMITS = thresholds({})
SPANS = (3.0, 4.5)
WIDTH = 3.0


def gauges():
    return [
        dict(名称=prefix + "下颊跳变", 方向=axis, 量=KIND, 机位=[55 * side, -25, 116, 92, -90 * side, 0])
        for prefix, axis, side in (("", "X", 1), ("负X", "-X", -1))
    ]


def average(a, axis, sigma, step):
    """Finite probe footprint. NaNs invalidate a window, never bridge a hole."""
    n = round(2.5 * sigma / step)
    weights = np.exp(-0.5 * (np.arange(-n, n + 1) * step / sigma) ** 2)
    win = np.lib.stride_tricks.sliding_window_view(a, len(weights), axis=axis)
    out = np.full_like(a, np.nan)
    np.swapaxes(out, 0, axis)[n:-n] = np.swapaxes(win @ (weights / weights.sum()), 0, axis)
    return out


def changes(r, i, j, axis, step, span=SPANS[0]):
    valid = np.isfinite(r) & (r > 25)
    half = round(span / step)
    ok, a, b = jets(r, i, j, 1 - axis, axis, half, step, valid)
    both, c, d = jets(r, i, j, 1 - axis, axis, 2 * half, step, valid)
    delta = compare(b - a, d - c) * np.sign(b - a)
    delta[:, ~(ok & both)] = 0
    return delta.T, ~(ok & both)


def sustained(delta, shape, i, j, axis, step):
    """The smallest same-sign change in a strip, anchored at its centre."""
    field = np.zeros((*shape, 3))
    field[i, j] = delta
    lines = np.swapaxes(field, 0, 1 - axis)
    n = round(0.5 * WIDTH / step)
    window = np.lib.stride_tricks.sliding_window_view(lines, 2 * n + 1, axis=0)
    result = np.zeros_like(lines)
    result[n:-n] = np.maximum(0, np.maximum(window.min(-1), -window.max(-1)))
    return np.swapaxes(result, 0, 1 - axis)[i, j]


def measure(p, tri, spec, previous=None, step=0.5):
    check(spec in gauges() and step in (0.5, 0.25), "侧颌跳变使用内置机位与毫米步距")
    side = 1 if spec["方向"] == "X" else -1
    y = np.arange(-68, -8, step)
    z = np.arange(78, 141, step)
    r, _ = project(p[:, [1, 2, 0]] * [1, 1, -side], tri, y, z)
    r = -r
    # The longest probe reaches Y=-14, short of the free helix even for a
    # lowered, tilted pinna. Its first hit must still lie on the same cheek.
    core = (
        (z[:, None] >= 90 + 0.25 * np.maximum(0, y + 48)) & (z[:, None] <= 125) & (y >= -57) & (y <= -23)
    )
    r[r <= 25] = np.nan

    def peak(values, ok, xyz):
        if not ok.any():
            return dict(峰值=None, 峰位mm=None)
        ratio = np.where(ok[:, None], abs(values) / LIMITS, -1)
        k, metric = np.unravel_index(ratio.argmax(), ratio.shape)
        return dict(
            峰值=np.max(abs(values[ok]), axis=0).round(6).tolist(),
            主项=METRICS[metric],
            峰位mm=xyz[k].round(6).tolist(),
            超线点=int((ratio > 1).any(1).sum()),
        )

    lines = []
    for axis, label in enumerate(("Z", "Y")):
        # Close to the root the long probe would run onto the pinna. Use
        # the short pair alone and require a signed run on unfiltered lines.
        near = (z[:, None] >= 99) & (z[:, None] <= 130) & (y > -23) & (y <= -16 - axis * 6)
        i, j = np.nonzero(core | near)
        xyz = np.column_stack((side * r[i, j], y[j], z[i]))
        outer = core[i, j]
        raw, missing = changes(r, i, j, axis, step)
        # Smooth only perpendicular to the line. Requiring agreement at a
        # second scale rejects the regularly spaced facets of a coarse cage.
        band = average(r, 1 - axis, 1.5, step)
        short, lost = changes(band, i[outer], j[outer], axis, step)
        more, absent = changes(band, i[outer], j[outer], axis, step, SPANS[1])
        diff = raw.copy()
        diff[outer] = np.where(short * more > 0, np.sign(short) * np.minimum(abs(short), abs(more)), 0.0)
        bad = missing.copy()
        bad[outer] |= lost | absent
        diff[bad] = 0
        stable = sustained(diff, r.shape, i, j, axis, step)
        line = dict(
            沿=label,
            采样点=len(i),
            缺测点=int(bad.sum()),
            首个缺测YZmm=[float(y[j[bad][0]]), float(z[i[bad][0]])] if bad.any() else None,
            单线=peak(raw, ~missing, xyz),
            耳前邻区单线=peak(raw, ~missing & ~outer, xyz),
            **peak(stable, ~bad, xyz),
        )
        if previous:
            old = previous["分线"][axis]["峰位mm"]
            if old is not None:
                hits = np.flatnonzero((y[j] == old[1]) & (z[i] == old[2]) & ~bad)
                line["原峰同位"] = stable[hits[0]].round(6).tolist() if len(hits) else None
        lines.append(line)
    missing = sum(t["缺测点"] for t in lines)
    valid = [t for t in lines if t["峰值"] is not None]
    maxima = np.max([t["峰值"] for t in valid], axis=0).tolist() if valid else None
    dominant = max(valid, key=lambda t: max(t["峰值"] / LIMITS)) if valid else {}
    return dict(
        通过=not missing and not any(t.get("超线点") for t in lines),
        步距mm=step,
        半跨mm=[[h, 2 * h] for h in SPANS],
        连续宽mm=WIDTH,
        采样点向=sum(t["采样点"] for t in lines),
        缺测点向=missing,
        单线超限点向=sum(t["单线"].get("超线点", 0) for t in lines),
        列=list(METRICS),
        上限=LIMITS.tolist(),
        峰值=maxima,
        主项=dominant.get("主项"),
        峰位mm=dominant.get("峰位mm"),
        沿=dominant.get("沿"),
        分线=lines,
    )


def inspect(p, tri, *, step=0.5):
    return {s["名称"]: measure(p, tri, s, step=step) for s in gauges()}


def advisory(rows):
    """Expose isolated spikes without treating a coarse triangle as a confirmed crease."""
    single = {k: t["单线超限点向"] for k, t in rows.items() if t["通过"] and t.get("单线超限点向", 0)}
    return {"仅单线超限点向": single} if single else {}


def compact(rows, prior=None):
    out = dict(列=list(METRICS), 上限=LIMITS.tolist())
    for name, row in rows.items():
        detail = dict(峰值=row["峰值"])
        if not row["通过"] or prior or len(rows) == 1:
            detail.update(主项=row["主项"], 峰位mm=row["峰位mm"], 沿=row["沿"])
        if row["缺测点向"]:
            detail.update(缺测点向=row["缺测点向"])
        if prior:
            old = prior[name]
            line = next((t for t in row["分线"] if t["沿"] == old["沿"]), {})
            detail.update(原峰值=old["峰值"], 原峰位mm=old["峰位mm"], 原峰同位=line.get("原峰同位"))
        out[name] = detail
    return out
