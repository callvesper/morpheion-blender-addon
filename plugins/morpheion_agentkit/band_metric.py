# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rectangular UV islands with a calibrated boundary coordinate or axial distance."""

import numpy as np

from .core import check, edge_key, components
from .routes import number

UV = "造型台 · 纹路毫米"
MODES = ("下缘", "上缘", "左缘", "右缘", "片轴")


def options(row):
    check(
        type(row) is dict
        and "方向" in row
        and row.keys() <= {"方向", "间距mm", "宽度mm", "相位", "摆幅", "强度", "结构"},
        "纹路须给出方向，可选间距、宽度、相位、摆幅、强度和结构",
    )
    mode = row["方向"]
    check(mode in MODES, "未知的纹路基准")
    kind = row.get("结构", "晶格" if mode == "片轴" else "弧花")
    check(kind in ("晶格", "弧花", "双线"), "未知纹路结构")
    return dict(
        方向=mode,
        结构=kind,
        间距mm=number(row.get("间距mm", 42.0), 0.05, 1.0e4, "间距mm"),
        宽度mm=number(row.get("宽度mm", 22.0), 0.05, 1.0e4, "宽度mm"),
        相位=number(row.get("相位", 0.0), -1.0e3, 1.0e3, "相位"),
        摆幅=number(row.get("摆幅", 0.2), 0.0, 1.0, "摆幅"),
        强度=number(row.get("强度", 1.0), 0.0, 4.0, "强度"),
    )


def distance(p, axis):
    return np.linalg.norm(np.diff(p, axis=axis), axis=-1)


def arc(p, axis):
    lengths = distance(p, axis)
    check(np.isfinite(lengths).all() and np.min(lengths) > 1.0e-7, "纹路路径有零长边")
    shape = list(p.shape[:-1])
    shape[axis] = 1
    return np.concatenate((np.zeros(shape), lengths.cumsum(axis=axis)), axis=axis)


def _connected(keys):
    # Rigid chart identities at an explicit UV seam. Do not join through a
    # single shared corner: two complete unordered edge ends must coincide.
    size = int(keys.max()) + 1
    a, b = keys.ravel(), np.roll(keys, -1, axis=1).ravel()
    code = edge_key(a, b, size)
    order = np.argsort(code)
    ranked = code[order]
    dup = ranked[1:] == ranked[:-1]
    check(not np.any(dup[1:] & dup[:-1]), "规则网格共边超过两面")
    u, v = order[:-1][dup] // 4, order[1:][dup] // 4
    return components(len(keys), u, v)


def rectangles(loop, sizes, uv):
    """Reconstruct split grids from corner UVs. Perimeter walls and caps stay out."""
    ids = np.asarray(loop)
    n = np.asarray(sizes)
    coords = np.asarray(uv)
    check(
        n.ndim == 1
        and n.dtype.kind in "iu"
        and 0 < len(n) <= 500000
        and n.min() >= 3
        and n.max() <= 4096
        and n.sum() == len(ids) <= 2000000
        and ids.ndim == 1
        and ids.dtype.kind in "iu",
        "需给出每个面的角数与点号",
    )
    check(
        coords.shape == (len(ids), 2)
        and coords.dtype.kind in "fiu"
        and np.isfinite(coords).all()
        and np.min(coords) >= -1.0e-6
        and np.max(coords) <= 1.000001,
        "需要单位图幅的逐角色坐标",
    )
    offsets = np.r_[0, np.cumsum(n)]
    q = offsets[:-1][n == 4, None] + np.arange(4)
    p = coords[q]
    diff = np.abs(p - np.roll(p, -1, axis=1))
    low = np.minimum(diff[:, :, 0], diff[:, :, 1])
    high = np.maximum(diff[:, :, 0], diff[:, :, 1])
    turn = diff[:, :, 0] > diff[:, :, 1]
    ok = np.all((low <= 1.0e-7) & (high > 1.0e-6) & (turn != np.roll(turn, -1, axis=1)), axis=1)
    q = q[ok]
    check(len(q) > 0, "未找到横纵对齐的四边网格")
    c = q.ravel()
    _, nodes = np.unique(np.column_stack((ids[c], np.rint(coords[c] * 1.0e6))), axis=0, return_inverse=True)
    component = _connected(nodes.reshape(-1, 4))
    order = np.argsort(component, kind="stable")
    breaks = 1 + np.flatnonzero(np.diff(component[order]))
    check(len(breaks) < 8192, "规则岛过多")
    charts = []
    for part in np.split(order, breaks):
        corners = q[part].ravel()
        u, x = np.unique(coords[corners, 0], return_inverse=True)
        v, y = np.unique(coords[corners, 1], return_inverse=True)
        if min(len(u), len(v)) < 3:
            continue
        check((len(u) - 1) * (len(v) - 1) == len(part), "剪裁或缺格的图幅需要先拆成完整的矩形岛")
        grid = np.full((len(v), len(u)), -1, dtype=np.int64)
        grid[y, x] = ids[corners]
        check(grid.min() >= 0 and np.array_equal(grid[y, x], ids[corners]), "规则岛缺点或重号")
        cells = y.reshape(-1, 4).min(1) * (len(u) - 1) + x.reshape(-1, 4).min(1)
        check(np.array_equal(np.sort(cells), np.arange(len(part))), "网格含重复或跳格的面")
        charts.append((corners, grid, y, x))
    check(charts, "没有完整的三行三列以上图幅")
    return charts


def sheet(p, mode):
    """Return arc-length s and inward rail distance r, both measured on rest vertices."""
    transposed = mode in ("左缘", "右缘")
    flip = mode in ("上缘", "右缘")
    q = p.transpose(1, 0, 2) if transposed else p
    if flip:
        q = q[::-1]
    s = arc(q[0], 0)
    t = arc(q, 0)
    result = np.stack((np.broadcast_to(s, t.shape), t), axis=2)
    if flip:
        result = result[::-1]
    if transposed:
        result = result.transpose(1, 0, 2)
    return result, distance(q[0], 0), np.diff(s.astype("f").astype(float))


def spindle(p):
    """Circumference from the opposite ridge and axial distance through section means."""
    check(
        p.shape[1] >= 5 and p.shape[1] % 2 == 1 and np.array_equal(p[:, 0], p[:, -1]),
        "片轴需包围偶数段的闭合截面",
    )
    line = p[:, :-1].mean(axis=1)
    s = arc(line, 0)
    t = arc(p, 1)
    t -= t[:, p.shape[1] // 2, None]
    coords = np.stack((np.broadcast_to(s[:, None], t.shape), t), axis=2)
    return coords, distance(line, 0), np.diff(s.astype("f").astype(float))


def stats(target, before, after):
    def summary(x):
        e = abs(x - target)
        return dict(
            毫米峰差=float(e.max()),
            相对误差P95=float(np.quantile(e / target, 0.95)),
            相对误差中位=float(np.median(e / target)),
        )

    return dict(
        参考线段=len(target), 总长mm=float(target.sum()), 原图幅=summary(before), 沿线=summary(after)
    )


def measure(points, loop, sizes, uv, mode):
    check(mode in MODES, "纹路基准无效")
    p = np.asarray(points)
    ids = np.asarray(loop)
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and 9 <= len(p) <= 800000
        and p.dtype.kind in "fiu"
        and np.isfinite(p).all()
        and np.max(abs(p.astype(float))) < 1.0e7
        and ids.ndim == 1
        and len(ids) > 0
        and ids.dtype.kind in "iu"
        and ids.min() >= 0
        and ids.max() < len(p),
        "需要有限的静止毫米坐标与有效点号",
    )
    p = p.astype(float, copy=False)
    tex = np.asarray(uv)
    maps = rectangles(ids, sizes, tex)
    dest = np.full((len(ids), 2), -1.0, "f")
    occupied = np.zeros(len(ids), bool)
    lengths = []
    old = []
    new = []
    for corners, grid, y, x in maps:
        geo = p[grid]
        if mode == "片轴":
            check(np.array_equal(grid[:, 0], grid[:, -1]), "片轴曲面开口")
            coords, expected, got = spindle(geo)
        else:
            coords, expected, got = sheet(geo, mode)
        axis = 1 if mode in ("左缘", "右缘", "片轴") else 0
        steps = np.diff(np.unique(tex[corners, axis]).astype(float))
        baseline = steps * (expected.sum() / steps.sum())
        check(
            len(expected) == len(baseline)
            and got.min() > 0.0
            and np.max(abs(got - expected)) < 0.003
            and np.max(abs(coords)) < 24000.0,
            "沿线精度不足或量测超过 24 米",
        )
        lengths.append(expected)
        old.append(baseline)
        new.append(got)
        occupied[corners] = True
        dest[corners] = coords[y, x]
    inc = stats(np.concatenate(lengths), np.concatenate(old), np.concatenate(new))
    inc.update(方向=mode, 规则岛=len(maps), 被覆角数=int(occupied.sum()), 略过角数=int((~occupied).sum()))
    return dest, inc
