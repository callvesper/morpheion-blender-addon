# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Local, non-persistent operations on evaluated world-space meshes in millimetres."""

import numpy as np
from .core import check, components, edge_key, groups, risk
from .profile_field import ring_edges, ring_paths
from .surface import strand, handles


def rounded(x):
    return np.round(np.asarray(x, dtype=float), 5).tolist()


def section_ring(p, tri, h, point):
    """Use material edge identities, never Euclidean proximity, to close a ring."""
    edges, links = ring_edges(tri, p[:, 2] >= h)
    check(len(edges) > 0, "平面未切到网格")
    a, b = edges.T
    uv = p[a, :2] + (p[b, :2] - p[a, :2]) * ((h - p[a, 2]) / (p[b, 2] - p[a, 2]))[:, None]
    candidates = []
    for chain in ring_paths(len(edges), links):
        if chain is None:
            continue
        a = uv[chain] - point
        b = np.roll(a, -1, axis=0)
        hit = (a[:, 1] > 0) != (b[:, 1] > 0)
        r = a[hit]
        t = b[hit]
        x = r[:, 0] - r[:, 1] * (t[:, 0] - r[:, 0]) / (t[:, 1] - r[:, 1])
        if np.count_nonzero(x > 0) % 2 == 0:
            continue
        area = abs((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) * 0.5
        candidates.append((area, chain))
    check(len(candidates) == 1, "中心须位于唯一闭合截面内，检查坐标、网格或重叠层")
    area, chain = candidates[0]
    ring = uv[chain]
    check(area > 1e-8, "截面退化")
    return (
        edges[chain],
        ring,
        dict(
            宽深=rounded(np.ptp(ring, axis=0)),
            围长=rounded(np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum()),
            面积mm2=rounded(area),
        ),
    )


def fit_section(m, q):
    p, e, f = m["v"], m["e"], m["f"]
    h, c, r = q["高度"], q["中心"], q["过渡"]
    edges, ring, before = section_ring(p, f, h, c)
    desired = np.array([q["宽差"], q["深差"]])
    out = dict(截面前=before)
    if not desired.any():
        return out, p
    span = np.ptp(ring, axis=0)
    check((abs(desired) < 0.25 * span).all(), "单轮调整须小于该维度的四分之一")
    mid = (ring.min(0) + ring.max(0)) / 2
    band = abs(p[:, 2] - h) < r
    check(band[edges].all(), "切过了长边，请扩大过渡")
    patches = groups(band, e)
    hit = [ids for ids in patches if edges[0, 0] in ids]
    check(len(hit) == 1 and np.isin(edges, hit[0]).all(), "找不到独立且连通的过渡带")
    ids = hit[0]
    support = np.zeros(len(p), bool)
    support[ids] = True
    # If branches rejoin inside the band a cut alone cannot separate limbs.
    crosses = (p[e[:, 0], 2] >= h) != (p[e[:, 1], 2] >= h)
    center_edges = e[crosses & support[e].all(1)]
    code = lambda arr: np.sort(arr, axis=1).astype("int64") @ np.array([len(p), 1])
    check(np.isin(code(center_edges), code(edges)).all(), "过渡带连到其他截面，请缩小过渡")
    support[e[support[e[:, 0]] != support[e[:, 1]]].ravel()] = False
    ids = np.flatnonzero(support)
    check(len(ids) and support[edges].all(), "选区过窄，边界无法锁定")
    weight = (1 - ((p[ids, 2] - h) / r) ** 2) ** 3
    profile = (p[ids, :2] - mid) * weight[:, None]
    result = p.copy()
    change = desired.copy()
    for _ in range(5):
        result[ids, :2] += profile * change / span
        _, new, after = section_ring(result, f, h, c)
        change = desired + span - np.ptp(new, axis=0)
        if abs(change).max() < 0.001:
            break
    check(abs(change).max() < 0.01, "截面离散误差大于 0.01 mm")
    out.update(截面后=after, 实增=rounded(desired - change), 带外位移=0)
    return out, result


def deform_sections(mesh, spec):
    """Redistribute a single closed sheet in a straight local frame, retaining material IDs."""
    from .routes import number, vec
    from .sections import section, unit
    from .sweep import interpolate

    fields = {"选点", "增量", "切线", "原点", "轴向", "宽向", "保护", "限移"}
    check(type(spec) is dict and set(spec) <= fields, "截面变形字段无效")
    p = np.asarray(mesh["v"], float)
    f = np.asarray(mesh["f"])
    check(p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all(), "网格需要有限的毫米坐标")
    check(f.ndim == 2 and f.shape[1] == 3 and f.dtype.kind in "iu"
          and len(f) and f.min() >= 0 and f.max() < len(p), "截面三角面索引无效")
    seed, rows = spec.get("选点"), spec.get("增量")
    check(type(seed) is int and 0 <= seed < len(p), "选点需要原网格点号")
    check(type(rows) is list and 3 <= len(rows) <= 64, "增量需要 3–64 道截面")
    rows = np.array([vec(row, 5, 1e6, "高度、宽差、深差和中心偏移") for row in rows])
    h = rows[:, 0]
    check((np.diff(h) > 1e-4).all() and not rows[[0, -1], 1:].any(), "高度须递增，首尾增量须为零")
    slopes = spec.get("切线")
    if slopes is not None:
        check(type(slopes) is list and len(slopes) == len(h), "每站需要一组增量切线")
        slopes = np.array([vec(row, 4, 1e6, "增量切线") for row in slopes])
        check(not slopes[[0, -1]].any(), "首尾切线须为零")
    limit = number(spec.get("限移", 3), 1e-7, 1e5, "限移")
    pins = spec.get("保护", [])
    check(type(pins) is list and all(type(i) is int and 0 <= i < len(p) for i in pins), "保护点号无效")
    origin = vec(spec.get("原点", [0, 0, 0]), 3, 1e6, "原点")
    z = unit(vec(spec.get("轴向", [0, 0, 1]), 3, 1e6, "轴向"))
    x = unit(vec(spec.get("宽向", [1, 0, 0]), 3, 1e6, "宽向"))
    x = unit(x - z * (x @ z))
    frame = np.column_stack((x, np.cross(z, x), z))
    local = (p - origin) @ frame
    height = local[:, 2]
    check(h[0] < height[seed] < h[-1], "选点须在截面带内")

    # Restrict connectivity to the band. Two legs joined above it remain independent.
    levels = height[f]
    tri = f[(levels.min(1) < h[-1]) & (levels.max(1) > h[0])]
    labels = components(len(p), tri.ravel(), tri[:, [1, 2, 0]].ravel())
    tri = tri[labels[tri[:, 0]] == labels[seed]]
    check(len(tri), "选点没有相连三角面")
    ids, inv = np.unique(tri, return_inverse=True)
    faces = inv.reshape(-1, 3)
    base = local[ids]
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    keys, count = np.unique(edge_key(a, b, len(ids)), return_counts=True)
    ends = base[np.column_stack(divmod(keys[count != 2], len(ids))), 2]
    check(not ((ends.min(1) < h[-1]) & (ends.max(1) > h[0])).any(), "截面带有开口或多邻边")

    # Recut the actual triangles at stations and between them, including irregular grids.
    samples = np.linspace(h[:-1], h[1:], 4, endpoint=False).T.ravel()[1:]

    def measure(v):
        bounds = []
        for level in samples:
            ring = section(v, faces, [0, 0, level], [0, 0, 1], [1, 0, 0])
            xy = np.asarray(ring["轮廓mm"])[:, :2]
            lo, hi = xy.min(0), xy.max(0)
            bounds.append(np.r_[hi - lo, (hi + lo) / 2])
        return np.array(bounds)

    before = measure(base)
    check((before[:, :2] > 1e-7).all(), "截面宽深退化")
    active = (height > h[0]) & (height < h[-1]) & (labels == labels[seed])
    # Guard entire straddling polygons, including corners across a display diagonal.
    outside = (height < h[0]) | (height > h[-1])
    active[tri[outside[tri].any(1)].ravel()] = False
    if "faces" in mesh:
        for poly in mesh["faces"]:
            if any(active[k] for k in poly) and any(outside[k] for k in poly):
                active[list(poly)] = False
    chosen = np.flatnonzero(active)
    check(len(chosen), "截面带过窄，边界面锁定后无可动点")
    at = height[chosen]
    original = interpolate(np.column_stack((samples, before)), 1, at=np.clip(at, samples[0], samples[-1]))
    delta = interpolate(rows, 1, at=at, slopes=slopes, flat_ends=True)[:, 1:]
    goal = interpolate(rows, 1, at=samples, slopes=slopes, flat_ends=True)[:, 1:]
    check((original[:, 1:3] + delta[:, :2] > 0).all() and
          (before[:, :2] + goal[:, :2] > 0).all(), "目标截面坍缩")
    offset = local[chosen, :2] - original[:, 3:]
    shift = offset * (delta[:, :2] / original[:, 1:3]) + delta[:, 2:]
    q = p.copy()
    q[chosen] += shift @ frame[:, :2].T
    check(np.array_equal(q[pins], p[pins]), "截面变形与保护点冲突")
    check(np.linalg.norm(shift, axis=1).max() <= limit + 1e-9, "截面变形超过限移")
    report = edited(mesh, q)
    check(not report.get("翻面或垂直"), "截面变形造成翻面或垂直")
    check(report["影响点"] or not goal.any(), "没有响应，请增加网格密度或扩大过渡")
    after = measure((q[ids] - origin) @ frame)
    error = after - before - goal
    report.update(
        截面复测=[dict(高度=float(s), 原面=rounded(a), 目标=rounded(a + d), 实测=rounded(b))
                  for s, a, d, b in zip(samples, before, goal, after)],
        主站峰差mm=rounded(abs(error[3::4]).max(0)),
        全段峰差mm=rounded(abs(error).max(0)),
        带外峰移mm=float(np.linalg.norm(q[~active] - p[~active], axis=1).max(initial=0)),
    )
    return report, q


def seam(m, path):
    check(max(path) < len(m["v"]), "缝边点号越界")
    ed = m["e"]
    pairs = np.array(list(zip(path, path[1:])))
    index = lambda a: edge_key(*a.T, len(m["v"]))
    check(np.isin(index(pairs), index(ed)).all(), "缝边点未沿网格边连续选择")
    d = np.linalg.norm(np.diff(m["v"][path], axis=0), axis=1)
    check(d.min() > 1e-7, "缝边存在零长边")
    return np.r_[0.0, np.cumsum(d)]


def match(a, b, ia, ib, marks, ease):
    """Compare lengths at registration marks. A positive ease is planned extra on B."""
    left, right = seam(a, ia), seam(b, ib)
    splits = [[0, 0], *marks, [len(ia) - 1, len(ib) - 1]]
    x, y = np.array(splits).T
    lengths = np.diff(left[x])
    paired = np.diff(right[y])
    excess = paired - lengths
    gap = excess - ease * lengths / left[-1]
    return dict(
        缝长mm=rounded([left[-1], right[-1]]),
        乙减甲mm=rounded(right[-1] - left[-1]),
        吃势mm=ease,
        扣除吃势差mm=rounded(gap.sum()),
        分段差mm=rounded(gap),
        分段比例=rounded(paired / lengths),
        最大差段=int(abs(gap).argmax()) + 1,
    )


def guide(coords, uv, fraction, shift):
    check(len(coords) == len(uv) and np.isfinite(uv).all(), "发束 UV 缺失")
    v = uv[:, 1]
    levels, ix, counts = np.unique(np.round(v, 5), return_inverse=True, return_counts=True)
    check(len(levels) >= 5 and counts.min() >= 2 and np.ptp(levels) > 0.5, "需要连续发束横排 UV")

    def centers(p):
        return np.stack([np.bincount(ix, weights=a) / counts for a in p.T], axis=1)

    path = centers(coords)
    check(path[0, 2] > path[-1, 2], "根梢方向不符，请检查 UV")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    weight = np.clip((arc / arc[-1] - fraction) / (1 - fraction), 0, 1)
    weight = weight**3 * (10 - 15 * weight + 6 * weight**2)
    moved = coords + weight[ix, None] * shift
    new = centers(moved)
    tip_len = np.linalg.norm(np.diff(new, axis=0), axis=1).sum()
    shape = strand(coords, path, ix, counts)
    return dict(
        横排=len(levels),
        原束形=shape,
        试调束形=strand(moved, new, ix, counts) if np.any(shift) else shape,
        原弧长mm=rounded(arc[-1]),
        新弧长mm=rounded(tip_len),
        根区最大位移mm=rounded(np.linalg.norm((moved - coords)[weight[ix] == 0], axis=1).max()),
        梢移mm=rounded(new[-1] - path[-1]),
        导向点=rounded(new[np.linspace(0, len(new) - 1, 7).round().astype(int)]),
    ), moved


def edited(m, p):
    d = np.linalg.norm(m["v"] - p, axis=1)
    mask = d > 1e-7
    stats = dict(影响点=int(mask.sum()), 峰值mm=rounded(d.max()))
    if mask.any():
        f = m["f"]
        stats.update(risk(m["v"], p, f[mask[f].any(1)]))
    return stats


def body_trial(m, q):
    """One solver for an evaluated mesh in Blender and its authenticated F1 sample."""
    from .detail import fair

    if q["操作"] == "控点":
        result, p = handles(m, q)
    elif q["操作"] == "修顺":
        delta, result = fair(dict(p1=m["v"], e=m["e"], f=m["f"]), q["点"], q["半径"], q["修顺"])
        p = m["v"] + delta
    else:
        result, p = fit_section(m, q)
    result.update(edited(m, p))
    if "面积倍率" in result and (result["面积倍率"][0] < 0.7 or result["面积倍率"][1] > 1.35):
        result.setdefault("提示", []).append("面积变化超出身体快筛范围")
    if result.get("翻面或垂直"):
        result.setdefault("提示", []).append("局部翻面风险")
    return result, p
