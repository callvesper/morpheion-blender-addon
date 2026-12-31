# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Closed, oriented triangle volumes and explicitly selected plane loops."""

from .activity import measured
import numpy as np
from .core import check, components
from .clearance import dot


def profile_span(stations, distances, *, segments=False):
    """Read one continuous trace. Do not infer a slope across missing or layered stations."""
    x = np.asarray(stations, dtype=float)
    check(x.ndim == 1 and len(x) == len(distances) and np.isfinite(x).all()
          and (np.diff(x) > 0).all(), "轮廓测站须有限、等数且递增")
    y = np.asarray([0.0 if d is None else d for d in distances], dtype=float)
    check(y.shape == x.shape and np.isfinite(y).all(), "轮廓距离须为有限数或缺测")
    if len(x) < 3 or any(d is None for d in distances):
        return None
    # Directions of successive chords. Unlike a sum of absolute turns, the
    # largest excursion that turns back does not accumulate tiny oscillations.
    angle = np.degrees(np.arctan2(np.diff(y), np.diff(x)))

    def excursion(a):
        low = np.minimum.accumulate
        return a - np.maximum(low(a), low(a[::-1])[::-1])

    reverse = np.maximum(excursion(angle), excursion(-angle))
    j = int(reverse.argmax())
    sag = y - y[0] - (x - x[0]) / (x[-1] - x[0]) * (y[-1] - y[0])
    i = int(np.abs(sag).argmax())
    span = dict(
        起伏mm=float(np.ptp(y)), 首末差mm=float(y[-1] - y[0]),
        整段弦偏mm=float(sag[i]), 弦偏站mm=float(x[i]),
        切线摆幅度=float(np.ptp(angle)), 反弯度=float(reverse[j]) if len(angle) >= 3 else None,
        反弯段mm=x[j:j+2].tolist() if reverse[j] > 1.e-8 else None,
    )
    if segments and len(angle) >= 3:
        span["逐段反弯度"] = reverse
    return span


def paired_spans(stations, upper, lower, *, segments=False):
    """Both radii are outward-positive. Offset and full thickness have different units of change."""
    check(len(upper) == len(lower), "两侧轮廓站数不符")
    middle, thickness = [], []
    for hi, lo in zip(upper, lower):
        valid = hi is not None and lo is not None
        middle.append((hi - lo) * 0.5 if valid else None)
        thickness.append(hi + lo if valid else None)
    return {name: profile_span(stations, series, segments=segments) for name, series in
            (("上", upper), ("下", lower), ("中线", middle), ("厚度", thickness))}


def unit(v):
    a = np.asarray(v, dtype=float)
    length = np.linalg.norm(a)
    check(a.shape == (3,) and np.isfinite(length) and length > 1.0e-10, "方向不能为零")
    return a / length


def fit_section_axes(stations, contours, *, planar=False):
    """Fit an orthonormal frame from aligned XZ envelopes at local Y stations."""
    y = np.asarray(stations, float)
    check(y.ndim == 1 and len(y) >= 3 and np.isfinite(y).all(), "至少需要三个有效截面位置")
    check(np.all(np.diff(y) > 0) or np.all(np.diff(y) < 0), "截面位置需严格单调")
    centers = []
    for line in contours:
        p = np.asarray(line, float)
        check(p.ndim == 2 and p.shape[1] == 2 and len(p) >= 3, "截面须提供 XZ 轮廓点")
        check(np.isfinite(p).all() and (np.ptp(p, axis=0) > 0).all(), "截面包络缺测或退化")
        centers.append((p.max(0) + p.min(0)) * 0.5)
    check(len(centers) == len(y), "截面位置与轮廓数量不符")
    sx, sz = np.polyfit(y, centers, 1)[0]
    along = unit([sx, 1, 0 if planar else sz])
    across = unit([1, -sx, 0])
    return np.column_stack((across, along, np.cross(across, along)))


def solid(points, faces):
    """Refuse to report an open patch as a solid, or cancel opposite components."""
    v = np.asarray(points, float)
    f = np.asarray(faces, np.int64)
    check(
        f.ndim == 2 and f.shape[1] == 3 and len(f) > 0 and f.min() >= 0 and f.max() < len(v), "体量面无效"
    )
    i = f.ravel()
    j = f[:, [1, 2, 0]].ravel()
    code = np.sort(i * len(v) + j)
    back = np.sort(j * len(v) + i)
    check(np.array_equal(code, back) and (np.diff(code) > 0).all(), "部件有开口、重边或面绕序错误")
    labels = components(len(v), i, j)
    check(np.all(labels == labels[0]), "每次体量需要单一连通部件")
    center = v.mean(0)
    a, b, c = (v[f[:, i]] - center for i in range(3))
    normal = np.cross(b - a, c - a)
    twice = np.linalg.norm(normal, axis=1)
    check(twice.min() > 1.0e-12, "体量部件有退化面")
    six = dot(a, normal)
    volume = float(six.sum() / 6)
    check(volume > 0.0, "净体积为零或反向")
    middle = center + six @ (a + b + c) / (24 * volume)
    return dict(体积mm3=volume, 面积mm2=float(twice.sum() * 0.5), 质心mm=middle.tolist())


@measured
def section(p, tri, origin, normal, direction):
    """Resolve edge identities first; never join contours merely because they are close."""
    z = unit(normal)
    x = unit(direction)
    x = unit(x - z * (x @ z))
    y = np.cross(z, x)
    origin = np.asarray(origin, float)
    height = (p - origin) @ z
    height[abs(height) < 1.0e-10] = 0.0
    h = height[tri]
    check(not np.any(np.all(h == 0, axis=1)), "截面与三角面重合，请平移切面")
    f = tri[(h.min(1) < 0.0) & (h.max(1) >= 0.0)]
    check(len(f) > 0, "平面没有穿过选区")
    other = f[:, [1, 2, 0]]
    cut = (height[f] < 0) != (height[other] < 0)
    a, b = f[cut], other[cut]
    # Exactly on a vertex: all incident edge intersections get one key.
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    at = (height[a] == 0) | (height[b] == 0)
    lo[at] = hi[at] = np.where(height[a[at]] == 0, a[at], b[at])
    _, first, inv = np.unique(np.int64(lo) * len(p) + hi, return_index=True, return_inverse=True)
    a, b = a[first], b[first]
    t = height[a] / (height[a] - height[b])
    pts = p[a] + (p[b] - p[a]) * t[:, None]
    links = {}
    for i, j in inv.reshape(-1, 2).tolist():
        if i == j:
            continue
        links.setdefault(i, []).append(j)
        links.setdefault(j, []).append(i)
    check(
        len(links) >= 3 and all(len(set(adj)) == len(adj) == 2 for adj in links.values()),
        "截面缺口、相切或分叉",
    )
    rings = []
    while links:
        root = at_id = next(iter(links))
        path = []
        prev = None
        while True:
            path.append(at_id)
            targets = links.pop(at_id)
            prev, at_id = at_id, (targets[1] if targets[0] == prev else targets[0])
            if at_id == root:
                break
            check(at_id in links, "截面环异常")
        rings.append(path)
    check(len(rings) == 1, "出现多个截面环，请用面组分开测量")
    path = rings[0]
    s = (pts[path] - origin) @ np.column_stack((x, y))
    end = np.roll(s, -1, axis=0)
    twice = s[:, 0] * end[:, 1] - s[:, 1] * end[:, 0]
    area = twice.sum() * 0.5
    check(abs(area) > 1.0e-10, "截面面积为零")
    center = twice @ (s + end) / (6 * area)
    width, depth = np.ptp(s, axis=0)
    return dict(
        面积mm2=float(abs(area)),
        周长mm=float(np.linalg.norm(end - s, axis=1).sum()),
        宽mm=float(width),
        深mm=float(depth),
        质心mm=(origin + center[0] * x + center[1] * y).tolist(),
        交点数=len(path),
        轮廓mm=pts[path].tolist(),
    )
