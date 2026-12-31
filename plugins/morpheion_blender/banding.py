# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Detect coherent, narrow horizontal/vertical bends in the *geometry*.

Orthographic first hits are independent of shading, material and mesh point
order. Compare a narrow and a broad physical scale. Use signed row/column
medians to distinguish a sustained line from a small local detail.
"""

import numpy as np
from .depth import VIEWS, bounds, faces_at, raster
from .routes import number, vec
from .core import check


def window(spec):
    check(
        type(spec) is dict
        and {"名称", "视图", "中心", "半径"}
        <= set(spec)
        <= {"名称", "视图", "中心", "半径", "格数", "尺度", "新增限值", "转角"},
        "格纹窗需名称、视图、中心和半径",
    )
    label = spec["名称"]
    check(type(label) is str and label.isprintable() and 1 <= len(label) <= 64, "窗口名称无效")
    view = spec["视图"]
    check(view in VIEWS, "视图可选正、背、正X、负X、俯、仰")
    center = vec(spec["中心"], 2, 1e5, "平面中心")
    radius = number(spec["半径"], 0.1, 500, "半径")
    n = spec.get("格数", 129)
    check(type(n) is int and 33 <= n <= 257 and n % 2, "格数用33–257之间的奇数")
    dx = 2 * radius / (n - 1)
    sigma = number(spec.get("尺度", radius / 16), dx, radius / 6, "尺度")
    angle = np.radians(number(spec.get("转角", 0), -360, 360, "转角"))
    limit = spec.get("新增限值")
    if limit is not None:
        limit = number(limit, 0, 1e5, "新增限值")
    return center, view, n, dx, sigma, angle, limit


def view_points(p, q):
    center, view, n, dx, sigma, angle, _ = q
    x, y, d, sign = VIEWS[view]
    v = p[:, [x, y, d]].astype(float)
    v[:, :2] -= center
    c, s = np.cos(angle), np.sin(angle)
    v[:, :2] = v[:, :2] @ np.array([[c, -s], [s, c]])
    v[:, 2] *= sign
    v[:, 2] -= v[:, 2].min() - 1
    return v


def grid(p, f, q):
    _, _, n, dx, sigma, _, _ = q
    v = view_points(p, q)
    pad = int(np.ceil(7.5 * sigma / dx)) + 2
    half = n // 2 + pad
    steps = np.arange(-half, half + 1) * dx
    ids = bounds(v, f, steps[-1] + 1.0e-6)
    check(len(ids) * len(steps) < 120_000_000, "格纹窗过大，请缩小窗口或降低格数")
    return raster(v, f[ids], steps, True)[0]


def bends(z, q):
    _, _, n, dx, sigma, _, _ = q

    def blur(width):
        a = int(np.ceil(width * 2.5 / dx))
        w = np.exp(-0.5 * (np.arange(-a, a + 1) * dx / width) ** 2)
        w /= w.sum()

        def filt(v):
            for k in (0, 1):
                v = np.apply_along_axis(lambda t: np.convolve(t, w, "valid"), k, v)
            return v

        weight = filt(np.isfinite(z).astype(float))
        v = filt(np.nan_to_num(z)) / np.maximum(weight, 1.0e-9)
        # Missing depths are never treated as a flat cap. Reject centres
        # whose broad support is incomplete or whose central ray missed.
        v[(weight < 0.975) | ~np.isfinite(z[a:-a, a:-a])] = np.nan
        k = (len(v) - n - 2) // 2
        return v[k : k + n + 2, k : k + n + 2]

    def values(v, axis):
        a = np.arctan(np.diff(v, axis=axis) / dx)
        t = np.degrees(np.diff(a, axis=axis)) / dx
        return t[:, 1:-1] if axis == 0 else t[1:-1, :].T

    small, broad = blur(sigma), blur(3 * sigma)
    return [(values(small, k), values(small, k) - values(broad, k)) for k in (0, 1)]


def supported_points(surface, offset, samples, axis):
    """Trace only the supporting rays on the peak line, using the same view as grid()."""
    points, faces = surface
    x, y = (samples, offset) if axis == 0 else (offset, samples)
    keep = np.ones(len(faces), bool)
    for i, coord in enumerate((x, y)):
        v = points[:, i]
        keep &= ~((v < np.min(coord) - 1e-6)[faces].all(1) | (v > np.max(coord) + 1e-6)[faces].all(1))
    possible = np.flatnonzero(keep)
    depth = np.full(len(samples), np.inf)
    owners = np.full(len(samples), -1)
    for i in range(0, len(possible), 1024):
        ids = possible[i : i + 1024]
        use, z = faces_at(points[faces[ids]], x, y)
        hits = np.where(use, z, np.inf)
        best = hits.argmin(0)
        d = hits[best, np.arange(len(samples))]
        take = d < depth
        owners[take] = ids[best[take]]
        depth[take] = d[take]
    check((owners >= 0).all(), "格纹支持线回投缺测")
    return np.unique(faces[owners]).tolist()


def stripe(a, q, axis, surface=None):
    center, _, n, dx, _, angle, _ = q
    support = np.isfinite(a).sum(1)
    ids = np.flatnonzero(support >= n * 0.8)
    if not len(ids):
        return None
    median = np.nanmedian(a[ids], axis=1)
    i = int(np.argmax(abs(median)))
    row = int(ids[i])
    peak = float(median[i])
    same = int(np.count_nonzero(a[row] * np.sign(peak) >= abs(peak) / 2)) if abs(peak) > 1e-7 else 0
    offset = (row - n // 2) * dx
    normal = (
        np.array([-np.sin(angle), np.cos(angle)]) if axis == 0 else np.array([np.cos(angle), np.sin(angle)])
    )
    result = dict(
        峰值度每mm=round(abs(peak), 6),
        位置mm=np.round(center + normal * offset, 4).tolist(),
        同向支持=same,
        有效横断数=int(support[row]),
        可测行=len(ids),
        缺测行=n - len(ids),
    )

    if surface is not None and same and len(ids) == n:
        support = np.flatnonzero(a[row] * np.sign(peak) >= abs(peak) / 2)
        result["点号"] = supported_points(surface, offset, (support - n // 2) * dx, axis)
    return result


def compare(p, f, specs, previous=None, *, locate=False):
    check(type(specs) is list and 1 <= len(specs) <= 16, "给1到16个格纹窗")
    rows = []
    names = set()
    for spec in specs:
        q = window(spec)
        name = spec["名称"]
        check(name not in names, "格纹窗重名")
        names.add(name)
        check(q[-1] is None or previous is not None, "有新增限值时需要对照配方")
        now = bends(grid(p, f, q), q)
        prev = bends(grid(*previous, q), q) if previous is not None else None
        report = dict(名称=name, 格数=q[2], 间距mm=round(q[3], 6), 尺度mm=q[4], 缺测=False)
        surface = (view_points(p, q), f) if locate else None
        for k, key in enumerate(("横带", "竖带")):
            data = {"原始转角": now[k][0], "窄带": now[k][1]}
            if prev is not None:
                data.update(
                    对照窄带=prev[k][1],
                    变化=now[k][1] - prev[k][1],
                    新增=np.sign(now[k][1]) * np.maximum(0, abs(now[k][1]) - abs(prev[k][1])),
                )
            target = "新增" if prev is not None else "窄带"
            summary = {
                label: stripe(values, q, k, surface if label == target else None)
                for label, values in data.items()
            }
            report[key] = summary
            report["缺测"] |= any(not s or s["缺测行"] > 0 for s in summary.values())
            score = summary.get("新增")
            if score and q[-1] is not None and score["峰值度每mm"] > q[-1]:
                report.setdefault("超限", []).append(key)
        rows.append(report)
    return rows


def selections(rows, reference):
    from .packet import surface_id, ticket

    stamp = surface_id(*reference)
    out = []
    for r in rows:
        if r["缺测"]:
            continue
        for key in ("横带", "竖带"):
            values = r[key]
            peak = values.get("新增", values["窄带"])
            if peak and peak.get("点号"):
                out.append(ticket("格纹", r["名称"] + " · " + key, stamp, peak["点号"]))
    return out
