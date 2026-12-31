# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Audit native UV corners, chart boundaries and the local surface metric in millimetres."""

import numpy as np

from .core import check, edge_key, edge_runs, components
from .locks import count


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _charts(f, uv, sign, tol=1.0e-6):
    # Pair topological edges first, then compare both UV ends in vertex order.
    n = len(f)
    a = f.ravel().astype("i8")
    b = np.roll(f, -1, axis=1).ravel()
    order, first, size = edge_runs(edge_key(a, b, f.max().item() + 1), stable=True)
    pos = first[size == 2]
    i, j = order[pos], order[pos + 1]

    def ends(k):
        m = k // 3 * 3 + (k + 1) % 3
        flip = (a[k] > b[k])[:, None, None]
        pair = uv.reshape(-1, 2)[np.column_stack((k, m))]
        return np.where(flip, pair[:, ::-1], pair)

    joined = np.max(abs(ends(i) - ends(j)), axis=(1, 2)) <= tol
    u, v = i[joined] // 3, j[joined] // 3
    flips = (sign[u] * sign[v] < 0) == ((a[i[joined]] < b[i[joined]]) != (a[j[joined]] < b[j[joined]]))
    flips &= (sign[u] != 0) & (sign[v] != 0)
    root = components(n, u, v)
    sizes = np.bincount(root)
    return dict(
        岛数=int(np.count_nonzero(sizes)),
        最大岛三角数=int(sizes.max()),
        拓扑边数=len(size),
        拓扑开边数=int(np.count_nonzero(size == 1)),
        非流形多邻边数=int(np.count_nonzero(size > 2)),
        接缝边数=int(np.count_nonzero(~joined)),
        共边折返数=int(np.count_nonzero(flips)),
    )


def coverage(uv, grid):
    """Finite centre samples, not an exact overlap or packing guarantee."""
    res = count(grid, 8, 512, "覆盖采样")
    p = uv * res
    low = np.maximum(0, np.ceil(p.min(1) - 0.5).astype("i8"))
    high = np.minimum(res - 1, np.floor(p.max(1) - 0.5).astype("i8"))
    wh = np.maximum(0, high - low + 1)
    area = np.prod(wh, axis=1)
    scan = np.r_[0, np.cumsum(area)]
    cost = int(scan[-1])
    meta = dict(边长=res, 候选数=cost)
    if cost > 12_000_000:
        return dict(meta, 跳过="候选数超过 1200 万，请降低采样边长")
    hits = np.zeros(res * res, "i8")
    used = np.zeros(len(p), bool)
    pos = cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) > 0
    for first in range(0, cost, 160000):
        query = np.arange(first, min(cost, first + 160000))
        ti = scan.searchsorted(query, side="right") - 1
        offset = query - scan[ti]
        x = low[ti, 0] + offset % wh[ti, 0]
        y = low[ti, 1] + offset // wh[ti, 0]
        xy = np.column_stack((x, y)) + 0.5
        corners = np.where(pos[ti, None, None], p[ti], p[ti, ::-1])
        edge = np.roll(corners, -1, axis=1) - corners
        r = cross(edge, xy[:, None] - corners)
        # Exactly one side owns a shared edge, including diagonal ties.
        top = (edge[:, :, 1] > 0) | ((edge[:, :, 1] == 0) & (edge[:, :, 0] < 0))
        passed = np.all((r > 1.0e-12) | ((abs(r) <= 1.0e-12) & top), axis=1)
        used[ti[passed]] = True
        hits += np.bincount((y * res + x)[passed], minlength=res * res)
    return dict(
        meta,
        命中格数=int(np.count_nonzero(hits)),
        复用格数=int(np.count_nonzero(hits > 1)),
        最高层数=int(hits.max()),
        未命中三角数=int(np.count_nonzero(~used)),
    )


def measure(points, triangles, corners, *, grid=64):
    """points[n,3], triangle vertex IDs[m,3], corner UVs[m,3,2]. Face IDs are zero based."""
    v = np.asarray(points)
    f = np.asarray(triangles)
    tex = np.asarray(corners)
    check(
        v.ndim == 2
        and v.shape[1] == 3
        and 3 <= len(v) <= 4_000_000
        and v.dtype.kind in "iuf"
        and np.isfinite(v).all()
        and np.max(abs(v.astype(float))) <= 1.0e8,
        "需要有限的毫米顶点",
    )
    check(
        f.ndim == 2
        and f.shape[1] == 3
        and 1 <= len(f) <= 1_000_000
        and f.dtype.kind in "iu"
        and f.min() >= 0
        and f.max() < len(v)
        and np.all(f != np.roll(f, 1, axis=1)),
        "三角形点号越界或重复",
    )
    check(
        tex.shape == (len(f), 3, 2)
        and tex.dtype.kind in "iuf"
        and np.isfinite(tex).all()
        and np.max(abs(tex.astype(float))) <= 1.0e4,
        "逐角 UV 缺失或数值无效",
    )
    f = f.astype("i4", copy=False)
    tex = tex.astype(float, copy=False)
    p = v.astype(float, copy=False)[f]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    c, d = tex[:, 1] - tex[:, 0], tex[:, 2] - tex[:, 0]
    det = cross(c, d)
    area = np.linalg.norm(np.cross(a, b), axis=1)
    g = area > 1.0e-12
    t = abs(det) > 1.0e-14
    keep = g & t
    flags = np.where(t, np.sign(det), 0)
    note = dict(
        三角数=len(f),
        几何退化数=int(np.count_nonzero(~g)),
        UV退化数=int(np.count_nonzero(~t)),
        UV退化样例=np.flatnonzero(~t)[:8].tolist(),
        负向三角数=int(np.count_nonzero(flags < 0)),
        越界三角数=int(np.count_nonzero(np.any((tex < 0) | (tex > 1), axis=(1, 2)))),
        体表面积mm2=float(area.sum() / 2),
        图幅面积和=float(abs(det).sum() / 2),
        UV最小=tex.min(axis=(0, 1)).tolist(),
        UV最大=tex.max(axis=(0, 1)).tolist(),
        **_charts(f, tex, flags),
    )
    if np.any(keep):
        # The Jacobian in an orthonormal rest frame. The determinant avoids
        # cancellation of the small singular value on very thin strips.
        e = np.linalg.norm(a[keep], axis=1)[:, None]
        col1 = c[keep] / e
        col2 = (d[keep] - col1 * (a[keep] * b[keep]).sum(1)[:, None] / e) * e / area[keep, None]
        trace = np.sum(col1 * col1 + col2 * col2, axis=1)
        product = abs(det[keep]) / area[keep]
        large2 = 0.5 * (trace + np.sqrt(np.maximum(trace * trace - 4 * product * product, 0)))
        ratio = np.maximum(1.0, large2 / product)
        idx = int(np.argmax(ratio))
        summary = lambda x: np.quantile(x, [0.05, 0.5, 0.95, 1.0]).tolist()
        note.update(
            分位=[0.05, 0.5, 0.95, 1.0],
            轴比=summary(ratio),
            每毫米图幅=summary(np.sqrt(product)),
            最高轴比三角=int(np.flatnonzero(keep)[idx]),
        )
    if grid is not None:
        note["图幅抽样"] = coverage(tex[t], grid)
    return note


def inspect(obj, name, unit, *, grid=64):
    """Read base UVs only, keeping all seams and the active render layer intact."""
    from .live import array, fingerprint

    check(
        obj.type == "MESH"
        and obj.mode == "OBJECT"
        and type(name) is str
        and name
        and np.isfinite(unit)
        and 0 < unit < 1.0e10,
        "选择网格、UV 名和毫米单位",
    )
    mesh = obj.data
    layer = mesh.uv_layers.get(name)
    check(layer and len(mesh.loop_triangles) <= 1_000_000, "没有指定 UV 层或三角数超过 100 万")
    f = array(mesh.loop_triangles, "vertices", 3, "i")
    loops = array(mesh.loop_triangles, "loops", 3, "i")
    uv = array(layer.uv, "vector", 2)
    space = np.asarray(obj.matrix_world)[:3, :3]
    xyz = array(mesh.vertices, "co", 3) @ space.T * unit
    return dict(层=name, 逐角摘要=fingerprint(uv), **measure(xyz, f, uv[loops], grid=grid))
