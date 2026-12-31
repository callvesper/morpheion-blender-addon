# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Signed chord height in an orthographic frame. Positive is inward.

The mesh reader tests every intersected interval. The dense reader operates
on sampled charts and can only reject gaps represented on the grid.
"""

import numpy as np

from .core import bend, check, component_labels, normals
from .depth import EPS, VIEWS, faces_at
from .projection import visible


def frame(view):
    check(isinstance(view, str) and view in VIEWS, "视向应为正、背、正X、负X、俯或仰")
    a, b, c, sign = VIEWS[view]
    axes = np.eye(3)[[a, b, c]]
    axes[2] *= sign
    return axes


def sag(a, center, b):
    return center - (a + b) * 0.5


def _section(tri, center, theta, radii, window):
    """Partition a projected line at every triangle edge, including short open cuts."""
    r = np.array(radii, float)
    values = np.full(len(r), np.nan)
    if not len(tri):
        return values
    angle = np.radians(theta)
    c, s = np.cos(angle), np.sin(angle)
    p = tri.copy()
    p[:, :, :2] = (p[:, :, :2] - center) @ np.array([[c, -s], [s, c]])
    x, y = p[:, :, 0], p[:, :, 1]
    take = (
        (y.max(1) >= -EPS)
        & (y.min(1) <= EPS)
        & (x.max(1) >= -r[-1] - EPS)
        & (x.min(1) <= r[-1] + EPS)
    )
    p = p[take]
    if not len(p):
        return values
    a, b = p.reshape(-1, 3), p[:, [1, 2, 0]].reshape(-1, 3)
    cross = (a[:, 1] < 0) != (b[:, 1] < 0)
    i, j = a[cross], b[cross]
    edges = i[:, 0] - i[:, 1] * (j[:, 0] - i[:, 0]) / (j[:, 1] - i[:, 1])
    verts = a[abs(a[:, 1]) < 1e-10, 0]
    # Also split at depth-window intersections. A sheet hidden behind the far
    # plane may enter the window only between the projected vertex positions.
    cuts = [edges, verts]
    for depth in window:
        side = (a[:, 2] < depth) != (b[:, 2] < depth)
        i, j = a[side], b[side]
        t = (depth - i[:, 2]) / (j[:, 2] - i[:, 2])
        hits = i[:, :2] + t[:, None] * (j[:, :2] - i[:, :2])
        faces = np.where(side)[0] // 3
        if len(faces):
            _, index, count = np.unique(faces, return_index=True, return_counts=True)
            k = index[count == 2]
            h, q = hits[k], hits[k + 1]
            use = (h[:, 1] < 0) != (q[:, 1] < 0)
            h, q = h[use], q[use]
            cuts.append(h[:, 0] - h[:, 1] * (q[:, 0] - h[:, 0]) / (q[:, 1] - h[:, 1]))
    breaks = np.unique(np.clip(np.concatenate([*cuts, -r, [0.0], r]), -r[-1], r[-1]))
    uv = np.r_[breaks, (breaks[:-1] + breaks[1:]) * 0.5]
    check(len(p) * len(uv) <= 40_000_000, "单条截线过密，请缩小区域或按部件拆分")
    lo = np.full(len(uv), np.inf)
    hi = -lo
    for start in range(0, len(p), max(1, 300000 // len(uv))):
        use, z = faces_at(p[start : start + max(1, 300000 // len(uv))], uv, 0.0)
        use &= z <= window[1] + EPS
        lo = np.minimum(lo, np.where(use, z, np.inf).min(0))
        hi = np.maximum(hi, np.where(use, z, -np.inf).max(0))
    # A front occluder must not be silently dropped to select a deeper layer.
    bad = ~np.isfinite(lo) | (lo < window[0] - EPS) | (hi - lo > 1.0e-5)
    intact = r < np.min(abs(uv[bad]), initial=np.inf)

    def at(t):
        return lo[np.searchsorted(breaks, t)]

    ok = r[intact]
    if len(ok):
        values[intact] = sag(at(-ok), at(0.0), at(ok))
    return values


def measure(p, f, centers, angles, radii, window):
    """p in (u,v,depth) grid units. Result indexed by station, direction, half-span."""
    # _section rotates the projected triangle coordinates in place on a copy.
    # Keep sub-grid coordinates even if the source was stored on an integer grid.
    p = np.asarray(p, dtype=float)
    f = np.asarray(f)
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    check(centers.ndim == 2 and centers.shape[1] == 2 and np.isfinite(centers).all(), "测站需要有限的二维坐标")
    check(
        radii.ndim == 1 and radii.size and np.isfinite(radii).all()
        and radii[0] > 0 and (np.diff(radii) > 0).all(),
        "半跨需要递增正数",
    )
    tri = p[f]
    low, high = tri[:, :, :2].min(1), tri[:, :, :2].max(1)
    data = np.empty((len(centers), len(angles), len(radii)))
    for j, uv in enumerate(centers):
        keep = ((low <= uv + radii[-1] + EPS) & (high >= uv - radii[-1] - EPS)).all(1)
        patch = tri[keep]
        for k, angle in enumerate(angles):
            data[j, k] = _section(patch, uv, angle, radii, window)
    return data


def grid(depth, radii, direction):
    """Opposing taps on one or a stack of regular masked charts, at lattice steps."""
    d = np.asarray(depth, dtype=float)
    check(d.ndim >= 2 and min(d.shape[-2:]) > 0, "需要二维深度场")
    check(direction in (0, 45, 90, 135), "网格方向应为 0、45、90、135")
    check(
        len(radii) > 0
        and all(type(i) is int and i > 0 for i in radii)
        and sorted(set(radii)) == list(radii),
        "网格步数须是递增正整数",
    )
    dx, dy = {0: (1, 0), 45: (1, 1), 90: (0, 1), 135: (-1, 1)}[direction]
    h, w = d.shape[-2:]

    def shifted(k):
        a, b = dy * k, dx * k
        out = np.full_like(d, np.nan)
        if abs(a) < h and abs(b) < w:
            out[..., max(0, -a) : h - max(a, 0), max(0, -b) : w - max(b, 0)] = d[
                ..., max(0, a) : h - max(-a, 0), max(0, b) : w - max(-b, 0)
            ]
        return out

    valid = np.isfinite(d)
    d = np.where(valid, d, np.nan)
    last = 0
    for r in radii:
        for k in range(last + 1, min(r, max(h, w)) + 1):
            a, b = shifted(-k), shifted(k)
            valid &= np.isfinite(a) & np.isfinite(b)
        if r >= max(h, w):
            yield np.full_like(d, np.nan)
        else:
            yield np.where(valid, sag(a, d, b), np.nan)
        last = r


def fields(p, f, brushes, locked, window):
    """Compactly supported, C2 falloff in the chart. Reject ambiguous surface patches."""
    used = np.unique(f)
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    basis = []
    for u, v, rx, down, up in brushes:
        x = (p[:, 0] - u) / rx
        y = p[:, 1] - v
        y = y / np.where(y < 0, down, up)
        field = np.maximum(0, 1 - x * x) ** 3 * np.maximum(0, 1 - y * y) ** 3
        field[(p[:, 2] < window[0]) | (p[:, 2] > window[1])] = 0.0
        field[locked] = 0.0
        chosen = used[field[used] > 0]
        check(len(chosen) > 0, "补偿区没有可用顶点")
        islands = component_labels(field > 0, edges)
        check(np.all(islands[chosen] == islands[chosen[0]]), "单个补偿区跨越不连通表面")
        vis = visible(p * [1, 1, -1], f, chosen)
        check(vis.all(), "补偿区含后层或遮挡点，请限定皮面与深度窗")
        w = np.zeros(len(p))
        w[chosen] = field[chosen]
        basis.append(w)
    return np.array(basis)


def fit(p, f, columns, sample, original, targets, cap, locked, limits=None):
    """Solve bounded nonnegative amplitudes on measured chords; check the actual fitted mesh."""
    ids = tuple(np.array([i[:3] for i in targets], int).T)
    base = original[ids]
    goal = np.array([t[3] for t in targets], float)
    check(np.isfinite(base).all(), "试补目标含缺测截线")
    gap = np.maximum(0, base - goal)
    if gap.max() <= 1e-8:
        return (
            p.copy(),
            original.copy(),
            dict(原样=True, 前误差格=0.0, 后误差格=0.0, 采用比例=0.0),
        )

    def moved(offset):
        q = p.copy()
        q[:, 2] -= offset
        return q

    # A translation parallel to the rays preserves barycentric weights on a
    # single sheet. Build each column using the actual sampled response.
    matrix = np.stack(
        [(base - sample(moved(w * cap))[ids]) / cap for w in columns], axis=1
    )
    check(np.isfinite(matrix).all(), "试补会使目标缺测，请缩小限移")
    coef = np.zeros(len(columns))
    for _ in range(128):
        prev = coef.copy()
        for i, col in enumerate(matrix.T):
            coef[i] = np.clip(
                coef[i] + col @ (gap - matrix @ coef) / (col @ col + 1e-12), 0, cap
            )
        if np.max(abs(prev - coef)) < 1e-9:
            break
    offset = coef @ columns
    check(offset.max() > 1.0e-8, "补偿区不能改善目标")
    gain = min(1.0, cap / offset.max())
    slope = sample(moved(offset * gain)) - original
    constrained = None
    if limits is not None:
        lo, hi = limits
        # At an already abnormal station, allow motion back toward the band
        # but never push it out of the opposite side. Use all control lines.
        room = np.where(slope > 0, hi - original, original - lo)
        use = np.isfinite(room) & (abs(slope) > 1e-10)
        ratio = np.full_like(slope, np.inf)
        ratio[use] = np.maximum(0.0, room[use]) / abs(slope[use])
        if ratio.min() < 1:
            constrained = [
                int(j) for j in np.unravel_index(ratio.argmin(), ratio.shape)
            ]
            gain *= 0.995 * ratio.min()
    mask = (offset[f] > 0).any(1)
    outer = offset == 0
    before = normals(p, f[mask])
    check(np.all(np.linalg.norm(before, axis=1) > 1.0e-12), "原面存在退化三角面")
    for step in range(9):
        scale = gain * 2.0 ** (-step)
        q = moved(offset * scale)
        if np.any(np.sum(before * normals(q, f[mask]), 1) <= 0) or np.any(
            q[locked] != p[locked]
        ):
            continue
        changes = bend(p, q, f, outer)
        if any(row["最大增角度"] > 3 for row in changes.values()):
            continue
        after = sample(q)
        if np.any(np.isfinite(original) & ~np.isfinite(after)):
            continue
        if limits is not None and (
            np.any(after < lo - 1e-8) or np.any(after > hi + 1e-8)
        ):
            continue
        change = base - after[ids]
        # Do not reverse the sign of a natural hollow when the target is still concave.
        if np.any((base > 0) & (goal >= 0) & (after[ids] < -1.0e-7)):
            continue
        if (
            np.any(change < -1.0e-7)
            or np.linalg.norm(gap - change) >= np.linalg.norm(gap) - 1.0e-8
        ):
            continue
        return (
            q,
            after,
            dict(
                分量强度格=(coef * scale).tolist(),
                退让次数=step,
                折角=changes,
                邻区限制下标=constrained,
                采用比例=float(scale),
                前误差格=float(np.linalg.norm(gap)),
                后误差格=float(np.linalg.norm(gap - change)),
            ),
        )
    raise ValueError("试补无法同时满足改善、方向、折角和覆盖约束")


def scan(subject, peers, steps, direction, minimum, margin):
    """Screen one chart direction with equal-weight peers and a strict validity mask.

    Scores are the smaller excess over two consecutive bands. NaN means
    no pair is testable. Positive and negative excursions are kept apart.
    """
    check(
        subject.ndim == 2 and peers.ndim == 3 and peers.shape[1:] == subject.shape,
        "深度场尺寸不符",
    )
    check(
        len(steps) > 1 and type(minimum) is int and 1 <= minimum <= len(peers),
        "参照数量或跨度不足",
    )
    check(np.isfinite(margin) and margin >= 0, "容差不能为负")
    size = subject.shape
    result = np.full((2, *size), np.nan)
    where = np.full((2, *size), -1, dtype=int)
    previous = None
    for r, value in zip(
        steps, grid(np.concatenate([subject[None], peers]), steps, direction)
    ):
        a, b = value[0], value[1:]
        count = np.isfinite(b).sum(0)
        mask = np.isfinite(a) & (count >= minimum)
        exceed = np.full_like(result, np.nan)
        if mask.any():
            # Sort once with NaNs last; avoid a Python call per grid cell.
            sorted_heights = np.sort(b[:, mask], axis=0)
            rank = (count[mask] - 1) * np.array([[0.1], [0.9]])
            k = np.arange(sorted_heights.shape[1])
            lower = np.floor(rank).astype(int)
            upper = np.ceil(rank).astype(int)
            w = rank - lower
            lo, hi = sorted_heights[lower, k] * (1 - w) + sorted_heights[upper, k] * w
            exceed[0, mask] = np.maximum(0, a[mask] - np.maximum(hi, 0.0) - margin)
            exceed[1, mask] = np.maximum(0, np.minimum(lo, 0.0) - a[mask] - margin)
        if previous is not None:
            pair = np.minimum(previous, exceed)
            update = pair > np.nan_to_num(result, nan=-1.0)
            result[update] = pair[update]
            where[update] = r
        previous = exceed
    return result, where
