# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bound each replacement on a piecewise linear trajectory in its source chart.

Time is explicit. Key order in the arrays may start with an arbitrary reference
pose. Each clip is ordered independently. Its first stored sample defines its motion reference.
"""

from math import comb

import numpy as np

from .core import check
from .patch_lod import chart, flatten, length, pairs, patches, probes, ring_triangles


def clock(times, count, max_gap):
    check(times.dtype.kind in "fiu" and times.shape == (count,), "times 需逐个样本指定时间")
    t = times.astype(float)
    order = np.argsort(t)
    dt = np.diff(t[order])
    check(np.isfinite(t).all() and np.isfinite(dt).all() and (dt > 0).all(), "时间必须有限且不能重复")
    check(max_gap is None or dt.max() <= max_gap, "相邻时间超过 max_gap，需增加真实采样")
    return t, order


def timelines(times, count, max_gap, clips):
    """Keep the old (times, order) clock API for a single unnamed take."""
    if clips is None:
        return [(None, clock(times, count, max_gap))]
    check(
        clips.shape == (count,) and clips.dtype.kind in "iu" and clips.min() >= 0,
        "clips 必须为逐样本非负整数",
    )
    check(times.shape == (count,) and times.dtype.kind in "fiu", "times 需逐个样本指定时间")
    t = times.astype(float)
    result = []
    for label in np.unique(clips):
        ids = np.flatnonzero(clips == label)
        check(len(ids) >= 2, f"动作 {label} 至少需要两个时间样本")
        _, local = clock(t[ids], len(ids), max_gap)
        result.append((int(label), (t, ids[local])))
    return result


def coefficients(j0, j1):
    """Degree-two Bernstein coefficients of J^T J and oriented area vector."""
    a, b = j0[..., 0], j0[..., 1]
    c, d = j1[..., 0], j1[..., 1]
    n = np.stack((np.cross(a, b), 0.5 * (np.cross(a, d) + np.cross(c, b)), np.cross(c, d)), 1)
    p = j0.swapaxes(1, 2)
    q = j1.swapaxes(1, 2)
    middle = p @ j1
    g = np.stack((p @ j0, 0.5 * (middle + middle.swapaxes(1, 2)), q @ j1), 1)
    return g, n


def positive(m, scale):
    # Smallest eigenvalue of a symmetric 2x2 matrix. Near-zero bounds
    # trigger subdivision instead of widening the allowed deformation.
    a, b = m[..., 0, 0], m[..., 1, 1]
    disc = np.hypot(a - b, 2 * m[..., 0, 1])
    return ((a + b - disc) > 1e-12 * scale).all(1)


def covers(a0, a1, b0, b1, strain, tangent):
    """Sufficient bounds over a complete time interval, one row per triangle pair."""
    g, a = coefficients(a0, a1)
    h, b = coefficients(b0, b1)
    scale = np.maximum(abs(g).max((1, 2, 3)), abs(h).max((1, 2, 3)))[:, None]
    # The cone of positive definite matrices is convex. Both bounds must hold
    # on *every* coefficient for all tangent directions to stay in tolerance.
    ok = positive(h - (1 - strain) ** 2 * g, scale) & positive((1 + strain) ** 2 * g - h, scale)
    # Products of the two quadratic area vectors have degree four. The
    # second-order cone ||a x b|| <= tan(theta) (a . b) is also convex.
    dot = np.zeros((len(g), 5))
    vec = np.zeros((len(g), 5, 3))
    for i in range(3):
        for j in range(3):
            w = comb(2, i) * comb(2, j) / comb(4, i + j)
            dot[:, i + j] += w * np.einsum("ij,ij->i", a[:, i], b[:, j])
            vec[:, i + j] += w * np.cross(a[:, i], b[:, j])
    tol = 1e-12 * scale**2
    ok &= ((dot > tol) & (length(vec) + tol < tangent * dot)).all(1)
    return ok


def certify(a0, a1, b0, b1, strain, angle, depth=8):
    """Bisect inconclusive intervals. A pole, violation or unresolved one fails."""
    tangent = np.tan(np.deg2rad(angle))
    passed = np.ones(len(a0), bool)
    todo = [(np.arange(len(a0)), a0, a1, b0, b1, 0)]
    splits = 0
    while todo:
        ix, p, q, r, s, level = todo.pop()
        bad = passed[ix] & ~covers(p, q, r, s, strain, tangent)
        if not bad.any():
            continue
        if level == depth:
            passed[ix[bad]] = False
            continue
        splits += int(bad.sum())
        p, q, r, s = p[bad], q[bad], r[bad], s[bad]
        a, b = (p + q) * 0.5, (r + s) * 0.5
        todo.extend(((ix[bad], a, q, b, s, level + 1), (ix[bad], p, a, r, b, level + 1)))
    return passed, splits


def _sweep(data, changes, axis):
    """Scan only selected disks. Work in bounded slices of the pose timeline."""
    times, order = axis
    positions = data.fields["positions"]
    worst = 0.0
    peak = None
    blocked = {}
    tests = splits = 0
    for rows, _, replacement in patches(data, changes):
        old, new = ring_triangles(rows.shape[1] - 1)
        if replacement is not None:
            new = replacement
        xy, valid = chart(positions[0, rows].astype(float), old, new)
        check(valid.all(), "局部重划未通过参考姿势验证")
        owner, src, dst = probes(xy, replacement)
        owner_tri, ia, ib = pairs(xy, old, new)
        left, right = [np.linalg.inv(flatten(xy, tri)) for tri in (old, new)]
        # Size is bounded by the number of overlapping pairs, not pose count.
        step = max(1, min(128, 8192 // len(owner_tri)))
        for begin in range(0, len(order) - 1, step):
            sample = order[begin : begin + step + 1]
            stamp = times[sample]
            x = positions[sample[:, None, None], rows].astype(float)
            error = np.einsum("ij,tijk->tik", src - dst, x[:, owner])
            speed = length(np.diff(error, axis=0)) / np.diff(stamp)[:, None]
            check(np.isfinite(speed).all(), "局部速度非有限")
            at, site = np.unravel_index(speed.argmax(), speed.shape)

            def where(t, k):
                return dict(原点=int(rows[k, 0]), 时段=[float(stamp[t]), float(stamp[t + 1])])

            if peak is None or speed[at, site] > worst:
                worst = float(speed[at, site])
                peak = where(at, owner[site])
            for t, m in zip(*np.nonzero(speed > data.velocity)):
                rec = where(t, owner[m])
                blocked.setdefault(rec["原点"], dict(**rec, 原因="velocity", 实测=float(speed[t, m])))

            def jac(tri, inv):
                z = x[:, :, tri]
                return (z[:, :, :, 1:] - z[:, :, :, :1]).swapaxes(-2, -1) @ inv

            a, b = jac(old, left)[:, owner_tri, ia], jac(new, right)[:, owner_tri, ib]
            tests += (len(sample) - 1) * len(owner_tri)
            flat = [v.reshape(-1, 3, 2) for v in (a[:-1], a[1:], b[:-1], b[1:])]
            ok, count = certify(*flat, data.limits["strain"], data.limits["face_angle"])
            splits += count
            for t, i in zip(*np.nonzero(~ok.reshape(len(stamp) - 1, -1))):
                rec = where(t, owner_tri[i])
                blocked.setdefault(rec["原点"], dict(**rec, 原因="区间伸长或面角无法验证"))
    return blocked, dict(
        区间数=len(order) - 1, 局部三角面对区间数=tests, 细分次数=splits, 最大速度差=worst, 速度峰值位置=peak
    )


def sweep(data, changes):
    if data.clips is None:
        return _sweep(data, changes, data.tracks[0][1])
    blocked = {}
    results = []
    for label, axis in data.tracks:
        dropped, stats = _sweep(data, changes, axis)
        for v, event in dropped.items():
            blocked.setdefault(v, dict(event, 动作=label))
        if stats["速度峰值位置"] is not None:
            stats["速度峰值位置"]["动作"] = label
        results.append(dict(stats, 动作=label))
    peak = max(results, key=lambda r: r["最大速度差"])
    total = {key: sum(r[key] for r in results) for key in ("区间数", "局部三角面对区间数", "细分次数")}
    total.update(最大速度差=peak["最大速度差"], 速度峰值位置=peak["速度峰值位置"], 分动作=results)
    return blocked, total
