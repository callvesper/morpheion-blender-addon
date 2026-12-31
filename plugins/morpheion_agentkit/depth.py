# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Geometric depth in world millimetres. No camera image, colour or shading normal is sampled."""

import numpy as np

from .core import check, edge_key, edge_runs

# Positive c points into the scene. World-plane coordinates use the same axes as surface.project.
VIEWS = {
    "正": (0, 2, 1, 1),
    "背": (0, 2, 1, -1),
    "正X": (1, 2, 0, -1),
    "负X": (1, 2, 0, 1),
    "俯": (0, 1, 2, -1),
    "仰": (0, 1, 2, 1),
}
EPS = 1e-6


def rounded(value):
    return np.round(np.asarray(value, float), 6).tolist()


def unit(v):
    v = np.asarray(v, float)
    s = np.linalg.norm(v)
    check(np.isfinite(s) and s > 1e-10, "射线方向或测点法线退化")
    return v / s


def basis(inward):
    """Right, up, inward. Positive up follows world Z except at a pole."""
    up = np.eye(3)[2 if abs(inward[2]) < 0.96 else 1]
    right = unit(np.cross(inward, up))
    return np.array([right, np.cross(right, inward), inward])


def bounds(verts, faces, half):
    mask = np.ones(len(faces), bool)
    for k in (0, 1):
        values = verts[:, k]
        mask &= ~((values > half + EPS)[faces].all(1) | (values < -half - EPS)[faces].all(1))
    return np.flatnonzero(mask)


def faces_at(tris, x, y):
    """Barycentric coordinates in a parallel projection. Supports (faces, samples) broadcasting."""
    a, b, c = (tris[:, i] for i in range(3))
    b, c = b - a, c - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = abs(det) > 1e-12
    inv = 1 / np.where(valid, det, 1.0)
    dx, dy = x - a[:, 0, None], y - a[:, 1, None]
    s = (dx * c[:, 1, None] - dy * c[:, 0, None]) * inv[:, None]
    t = (dy * b[:, 0, None] - dx * b[:, 1, None]) * inv[:, None]
    use = valid[:, None] & (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
    z = a[:, 2, None] + s * b[:, 2, None] + t * c[:, 2, None]
    return use, z


def intersections(mesh, origin, axis):
    """Line intersections ordered along axis. Distances within EPS are one depth."""
    coords = (mesh["v"] - origin) @ basis(axis).T
    f = mesh["f"]
    ids = bounds(coords, f, 0.0)
    mask, z = faces_at(coords[f[ids]], 0, 0)
    hits = []
    for j in np.argsort(z[:, 0]):
        if not mask[j, 0]:
            continue
        k = int(ids[j])
        t = float(z[j, 0])
        if hits and abs(t - hits[-1][0]) < EPS:
            hits[-1][1].append(k)
        else:
            hits.append((t, [k]))
    return hits


def nearest(mesh, position):
    """Closest point on the actual triangles, including projections onto edges and corners."""
    p = np.asarray(position, float)
    f = mesh["f"]
    v = mesh["v"]
    # At least one vertex is an upper bound on the true surface distance.
    best = float(np.sum((v - p) ** 2, axis=1)[f].min())
    radius = np.sqrt(best) + EPS
    mask = np.ones(len(f), bool)
    for axis in range(3):
        d = v[:, axis] - p[axis]
        mask &= ~((d > radius)[f].all(1) | (d < -radius)[f].all(1))
    ids = np.flatnonzero(mask)
    check(len(ids), "没有可用的三角面")
    a, b, c = (v[f[ids, j]] - p for j in range(3))

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    n = np.cross(b - a, c - a)
    nn = dot(n, n)
    valid = nn > 1e-20
    check(valid.any(), "最近表面退化")
    proj = n * (dot(a, n) / np.maximum(nn, 1e-20))[:, None]
    inside = valid.copy()
    for u, w in ((a, b), (b, c), (c, a)):
        inside &= dot(np.cross(w - u, proj - u), n) >= -1e-10 * nn
    dist = np.where(inside, dot(proj, proj), np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        e = y - x
        t = np.clip(-dot(x, e) / np.maximum(dot(e, e), 1e-20), 0, 1)
        point = x + t[:, None] * e
        d = dot(point, point)
        use = valid & (d < dist)
        dist[use] = d[use]
        proj[use] = point[use]
    i = int(dist.argmin())
    return p + proj[i], int(ids[i]), float(np.sqrt(dist[i]))


def locate(mesh, q):
    p, f = mesh["v"], mesh["f"]
    ref = q["定位"]
    origin = direction = None
    info = {}
    if type(ref) is int:
        check(0 <= ref < len(p), "求值点号越界")
        ids = np.flatnonzero((f == ref).any(1))
        check(len(ids), "测点没有相邻面")
        a, b, c = (p[f[ids, j]] for j in range(3))
        n = np.cross(b - a, c - a)
        avg = unit(n.sum(0))
        face = int(ids[np.argmax(n @ avg)])
        point = p[ref]
        info["求值点号"] = ref
    elif isinstance(ref, (tuple, list)):
        point, face, gap = nearest(mesh, ref)
        check(gap <= q.get("容差", 2) + EPS, f"光标距最近表面 {gap:.5f} mm，超过容差")
        info.update(吸附距离mm=rounded(gap))
    else:
        if "视图" in ref:
            u, v, w, sign = VIEWS[ref["视图"]]
            direction = np.eye(3)[w] * sign
            origin = np.zeros(3)
            origin[[u, v]] = ref["平面"]
            origin[w] = sign * ((p[:, w] * sign).min() - 1.0)
            info["视图"] = ref["视图"]
        else:
            origin = np.asarray(ref["起点"], float)
            direction = unit(ref["方向"])
        ray = [(t, ids) for t, ids in intersections(mesh, origin, direction) if t >= -EPS]
        check(ray, "射线未命中目标网格")
        t, ids = ray[0]
        point = origin + direction * t
        face = ids[0]
        info["射线"] = dict(
            起点mm=rounded(origin),
            方向=rounded(direction),
            首交距离mm=rounded(t),
            同件层数=len(ray),
            各层距离mm=rounded([d for d, _ in ray[:12]]),
            首两层间距mm=rounded(ray[1][0] - t) if len(ray) > 1 else None,
        )
    return point, face, direction, info


def normal_at(v, f, face, point, view):
    """Interpolate area-weighted geometric normals on the selected side, ignoring split shading."""
    ids = f[face]
    a, b, c = v[ids]
    n = unit(np.cross(b - a, c - a))
    near = np.flatnonzero(np.isin(f, ids).any(1))
    x, y, z = (v[f[near, j]] for j in range(3))
    raw = np.cross(y - x, z - x)
    compatible = (raw @ n) > 0.5 * np.linalg.norm(raw, axis=1)
    ns = np.array([unit(raw[compatible & (f[near] == i).any(1)].sum(0)) for i in ids])
    areas = np.array([np.cross(u - point, w - point) @ n for u, w in ((b, c), (c, a), (a, b))])
    smooth = unit(areas @ ns)
    if view is not None and smooth @ view > 0:
        smooth = -smooth
    return n, smooth


def island(coords, f, face, radius):
    """Only shared-edge neighbours of the picked face, within a padded, same-facing patch."""
    ids = bounds(coords, f, 1.12 * radius)
    tri = f[ids]
    a, b, c = (coords[tri[:, j]] for j in range(3))
    n = np.cross(b - a, c - a)
    anchor = int(np.flatnonzero(ids == face)[0])
    good = n @ unit(n[anchor]) > 0.25 * np.linalg.norm(n, axis=1)
    depth = coords[:, 2][tri]
    good &= (depth.min(1) <= 1.5 * radius) & (depth.max(1) >= -1.5 * radius)
    ids = ids[good]
    tri = f[ids].astype(np.int64)
    source = np.flatnonzero(ids == face)
    check(len(source) == 1, "局部表面没有可测的连续面")
    count = len(coords)
    i, j = tri.ravel(), tri[:, [1, 2, 0]].ravel()
    order, first, num = edge_runs(edge_key(i, j, count))
    start = first[num == 2]
    left, right = order[start], order[start + 1]
    same = i[left] == j[right]
    links = [[] for _ in range(len(tri))]
    for a, b in zip((left[same] // 3).tolist(), (right[same] // 3).tolist()):
        links[a].append(b)
        links[b].append(a)
    pending = [int(source[0])]
    seen = set(pending)
    for j in pending:
        for k in links[j]:
            if k not in seen:
                seen.add(k)
                pending.append(k)
    return ids[pending]


def raster(coords, f, samples, first=False):
    """Evaluate the projected sheet, leaving holes and multiple depths undefined."""
    tri = coords[f]
    low, high = tri[:, :, 1].min(1) - EPS, tri[:, :, 1].max(1) + EPS
    size = len(samples)
    z = np.full((size, size), np.inf)
    top = np.full_like(z, -np.inf)
    for row, y in enumerate(samples):
        ids = np.flatnonzero((low <= y) & (high >= y))
        for start in range(0, len(ids), 1024):
            use, h = faces_at(tri[ids[start : start + 1024]], samples, y)
            if first:
                use &= h >= -EPS
            z[row] = np.minimum(z[row], np.where(use, h, np.inf).min(0))
            top[row] = np.maximum(top[row], np.where(use, h, -np.inf).max(0))
    multi = (top - z) > 1e-5
    if not first:
        z[multi] = np.nan
    z[~np.isfinite(z)] = np.nan
    return z, multi


def radial_sag(coords, faces, radius):
    """Opposed chords on one picked sheet. Coordinates are right, up, inward in mm."""
    angles = np.arange(0, 180, 3)
    axes = np.column_stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))))
    spans = radius * np.array([0.375, 0.5, 0.625])
    ends = spans[:, None, None] * axes
    xy = np.vstack(([0, 0], ends.reshape(-1, 2), -ends.reshape(-1, 2)))
    low = np.full(len(xy), np.inf)
    high = -low
    for start in range(0, len(faces), 256):
        tri = coords[faces[start : start + 256]]
        use, z = faces_at(tri, *xy.T)
        low = np.minimum(low, np.where(use, z, np.inf).min(0))
        high = np.maximum(high, np.where(use, z, -np.inf).max(0))
    low[(high - low > 1e-5) | ~np.isfinite(low)] = np.nan
    heights = low[0] - low[1:].reshape(2, len(spans), len(angles)).mean(0)
    result = []
    for span, values in zip(spans, heights):
        valid = np.isfinite(values)
        row = dict(半跨mm=rounded(span), 有效方向=int(valid.sum()), 总方向=len(angles))
        if valid.any():
            indices = [np.nanargmin(values), np.nanargmax(values)]
            lo, hi = rounded(values[indices])
            row.update(弦高范围mm=[lo, hi], 极值方向度=angles[indices].tolist())
        if not valid.all():
            row.update(形态="缺测", 缺测方向度=angles[~valid].tolist())
        elif lo > 0:
            row["形态"] = "各向凹"
        elif hi < 0:
            row["形态"] = "各向凸"
        elif lo < 0 < hi:
            row["形态"] = "凹凸并存"
        else:
            row["形态"] = "含平向"
        result.append(row)
    return result


def sight_grid(mesh, point, direction, ray, q, axes=None):
    """First hit of a parallel beam measured from the same plane as the central ray."""
    frame = basis(direction)
    if axes is not None:
        frame[:2] = axes
    radius = q["半径"]
    coords = (mesh["v"] - point) @ frame.T
    coords[:, 2] += ray["首交距离mm"]
    faces = mesh["f"][bounds(coords, mesh["f"], radius)]
    z, _ = raster(coords, faces, np.linspace(-radius, radius, q["格数"]), first=True)
    ray.update(
        横轴=rounded(frame[0]),
        纵轴=rounded(frame[1]),
        视线深度mm=matrix(z[::-1]),
        口径="所选件平行射线首交至起点平面，矩阵左上起，列向右、行向下，空值为无交",
    )


def polynomial(xy, order=2):
    x, y = xy.T
    columns = [np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y]
    if order == 4:
        columns.extend(x ** (n - k) * y**k for n in (3, 4) for k in range(n + 1))
    return np.stack(columns, 1)


def robust(a, b):
    weight = np.ones(len(b))
    for _ in range(4):
        coef = np.linalg.lstsq(a * weight[:, None], b * weight, rcond=None)[0]
        diff = b - a @ coef
        mad = max(1e-6, 1.4826 * np.median(abs(diff - np.median(diff))))
        weight = np.sqrt(np.minimum(1, 1.5 * mad / np.maximum(abs(diff), 1e-12)))
    return coef, diff


def reference_fit(xy, b):
    """Only upgrade an annular fit if both unseen radial margins improve and centre estimates agree."""
    a = polynomial(xy)
    coef, diff = robust(a, b)
    evidence = dict(阶数=2)
    if len(b) < 96 or np.max(abs(diff)) < 1e-5:
        return coef, diff, evidence
    radii = np.linalg.norm(xy, axis=1)
    lo, hi = np.quantile(radii, [0.24, 0.76])
    higher = polynomial(xy, 4)
    if np.linalg.cond(higher) > 800:
        return coef, diff, evidence
    predictions = []
    validation = []
    for test in (radii <= lo, radii >= hi):
        train = ~test
        if test.sum() < 12 or train.sum() < 45 or np.linalg.cond(higher[train]) > 1200:
            return coef, diff, evidence
        errors = []
        for matrix in (a, higher):
            c, _ = robust(matrix[train], b[train])
            gap = abs(b[test] - matrix[test] @ c)
            errors.append(float(np.percentile(gap, 90)))
        validation.append(errors)
        predictions.append(c[0])
    evidence["留出内外缘P90mm"] = rounded(validation)
    if not all(y < 0.55 * x for x, y in validation):
        return coef, diff, evidence
    d4, e4 = robust(higher, b)
    disagreement = np.ptp([*predictions, d4[0]])
    evidence["四阶中心分歧mm"] = rounded(disagreement)
    if disagreement <= max(0.002, np.percentile(abs(diff), 95) * 0.30):
        evidence["阶数"] = 4
        return d4, e4, evidence
    return coef, diff, evidence


def fit(X, Y, Z, r, inner, outer):
    annulus = (r >= inner) & (r <= outer + 1e-9)
    good = annulus & np.isfinite(Z)
    sector = ((np.arctan2(Y, X) + np.pi) * 6 / np.pi).astype(int) % 12
    covered = np.bincount(sector[good], minlength=12)
    coverage = float(good.sum() / max(1, annulus.sum()))
    evidence = dict(
        覆盖率=rounded(coverage), 覆盖扇区=int(np.count_nonzero(covered)), 有效点=int(good.sum())
    )
    if good.sum() < 18 or coverage < 0.75 or not covered.all():
        return None, evidence
    xy = np.stack([X[good], Y[good]], 1)
    if np.linalg.cond(polynomial(xy)) > 150:
        return None, evidence
    coef, diff, validation = reference_fit(xy, Z[good])
    evidence.update(validation)
    design = polynomial(np.stack((X.ravel(), Y.ravel()), 1), evidence["阶数"]).reshape(*X.shape, -1)
    evidence.update(
        残差P95mm=rounded(np.percentile(abs(diff), 95)), 残差RMSmm=rounded(np.sqrt(np.mean(diff**2)))
    )
    return design @ coef, evidence


def matrix(z):
    return [[round(float(v), 6) if np.isfinite(v) else None for v in row] for row in z]


def profile(mesh, point, face, normal, q, draw):
    radius = q["半径"]
    count = q.get("格数", 33)
    full = q.get("矩阵", False)
    mid = count // 2
    frame = basis(-normal)
    coords = (mesh["v"] - point) @ frame.T
    component = island(coords, mesh["f"], face, radius)
    samples = np.linspace(-radius, radius, count)
    z, multi = raster(coords, mesh["f"][component], samples)
    X, Y = np.meshgrid(samples / radius, samples / radius)
    r = np.hypot(X, Y)
    z[r > 1 + 1e-9] = np.nan
    good = np.isfinite(z)
    reference, evidence = fit(X, Y, z, r, 0.68, 1.0)
    second, other = fit(X, Y, z, r, 0.48, 0.84)
    core = r <= 0.48
    result = dict(
        半径mm=radius,
        格数=count,
        步距mm=rounded(radius / mid),
        同片三角面数=len(component),
        外圈=evidence,
        内圈=other,
        中区有效率=rounded(good[core].mean()),
        多值点=int((multi & (r <= 1)).sum()),
        横轴=rounded(frame[0]),
        纵轴=rounded(frame[1]),
        内向=rounded(frame[2]),
    )
    if q.get("连续"):
        from .continuity import local, edge_angles, repeated_grooves

        result["连续性"] = local(z, samples, frame, point, q)
        result["连续性"]["径向弦高"] = radial_sag(coords, mesh["f"][component], radius)
        result["连续性"]["实边"] = edge_angles(mesh, component, coords, radius)
        repeat = repeated_grooves(coords, mesh["f"][component], frame, point, result["连续性"]["实边"], q)
        if repeat:
            result["连续性"]["重复沟"] = repeat
    if full:
        result["切平面深度mm"] = matrix(z[::-1])
    issues = []
    if not good[mid, mid] or abs(z[mid, mid]) > 1e-4 or good[core].mean() < 0.95:
        issues.append("中心有折返、多层重叠或缺面")
    if reference is None or second is None:
        issues.append("基准环覆盖不足，移开边界或缩小半径")
    if issues:
        result.update(判读="参考不足", 中心凹深mm=None)
        return result, issues, None
    residual = z - reference
    value = float(residual[mid, mid])
    scale_diff = abs(reference[mid, mid] - second[mid, mid])
    noise = max(scale_diff * 1.5, evidence["残差P95mm"] * 2, other["残差P95mm"] * 2, 1e-5)
    threshold = max(q.get("阈值", 0.02), noise)
    if noise > q.get("阈值", 0.02) and noise >= abs(value):
        label = "基准不稳定"
        issues.append("内外圈预测不稳或残差过大，换半径交叉核对")
    elif abs(value) <= threshold:
        label = "未分辨明显凹凸"
    else:
        label = "相对凹" if value > 0 else "相对凸"
    if len(component) < 6:
        issues.append("网格过疏，采样密度不能补出几何细节")

    def world(depth):
        return point + (np.stack([X * radius, Y * radius, depth], axis=2) @ frame)

    positions = world(z)

    def peak(sign):
        where = np.where(core & good, residual * sign, -np.inf)
        ij = np.unravel_index(where.argmax(), where.shape)
        return dict(凹深mm=rounded(residual[ij]), 坐标mm=rounded(positions[ij]))

    result.update(
        判读=label,
        中心凹深mm=rounded(value),
        内圈预测凹深mm=rounded(-second[mid, mid]),
        基准差mm=rounded(scale_diff),
        判读门槛mm=rounded(threshold),
        中区最深=peak(1),
        中区最浅=peak(-1),
    )
    if full:
        result.update(
            相对凹深mm=matrix(residual[::-1]),
            横剖面mm=matrix(residual[mid : mid + 1])[0],
            纵剖面mm=matrix(residual[:, mid][None, :])[0],
            行列="矩阵左上起，横轴向右，纵轴向上。两条剖面从负到正。空值无有效交点",
        )
    lines = None
    if draw:
        # One cross on the measured surface and one on the local baseline. No mesh edits.
        def cross(p):
            seg = []
            for row in (p[mid], p[:, mid]):
                valid = np.isfinite(row).all(1)
                seg.append(np.stack([row[:-1], row[1:]], axis=1)[valid[:-1] & valid[1:]].reshape(-1, 3))
            return np.vstack(seg)

        lines = (cross(world(reference)), cross(positions))
    return result, issues, lines


def measure(mesh, q, reference=None, draw=False, axes=None):
    """Inputs are evaluated world-space triangles in mm. Return JSON and optional world-space overlay."""
    p, f = mesh["v"], mesh["f"]
    check(len(p) and len(f) and np.isfinite(p).all(), "测深目标需要三角网格")
    point, face, direction, out = locate(mesh, q)
    _, n = normal_at(p, f, face, point, direction)
    rays = intersections(mesh, point, -n)
    beyond = [t for t, ids in rays if t > 1e-5]
    out.update(
        测点mm=rounded(point),
        求值三角面=face,
        外向=rounded(n),
        沿内向同件下一层mm=rounded(beyond[0]) if beyond else None,
    )
    if direction is not None:
        out["射线"]["入射角度"] = rounded(np.degrees(np.arccos(np.clip(-direction @ n, -1, 1))))
        if q.get("矩阵"):
            sight_grid(mesh, point, direction, out["射线"], dict(q, 格数=q.get("格数", 33)), axes)
    if reference is not None:
        check(len(reference["f"]) and np.isfinite(reference["v"]).all(), "参照需要有效网格")
        nearest_point, k, dist = nearest(reference, point)
        targets = intersections(reference, point, -n)
        ref = dict(最近距离mm=rounded(dist), 最近点mm=rounded(nearest_point), 三角面=k)
        if targets:
            t = min((s for s, _ in targets), key=abs)
            ref.update(沿内向最近有向距mm=rounded(t), 沿线交点mm=rounded(point - n * t))
            if beyond and t >= 0:
                ref["扣除下一层后有向距mm"] = rounded(t - beyond[0])
        else:
            ref["沿内向最近有向距mm"] = None
        out["参照"] = ref
    relief, warnings, lines = profile(mesh, point, face, n, q, draw)
    if direction is not None and out["射线"]["入射角度"] > 80:
        warnings.append("射线贴近切面，换正对表面的方向复核")
    if q.get("连续"):
        out["连续性"] = relief.pop("连续性")
        if not out["连续性"]["可测点"]:
            warnings.append("无完整双跨截线，不能判断连续性")
    out.update(
        局部=relief,
        提示=warnings,
        口径="同片邻环拟合，凹正凸负。射线外向朝来向，点号与坐标按面绕序。层距未判定实体。忽略材质",
    )
    return out, lines
