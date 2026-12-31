# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Profile comparisons in world mm, pure NumPy. No fitting or edits."""

import numpy as np
from .core import check


def bends(values, step, half):
    """Rows point inward. Measure the perpendicular offset from each symmetric chord.

    Use only complete windows, including their intervening samples. The slope angles
    on either side of the middle sample are measured in the section plane.
    """
    values = np.asarray(values, dtype=float)
    check(
        step > 0 and type(half) is int and half >= 1 and values.shape[-1] > 2 * half, "截线间距或长度不足"
    )
    windows = np.lib.stride_tricks.sliding_window_view(values, 2 * half + 1, axis=-1)
    ok = np.isfinite(windows).all(axis=-1)
    a, b, c = (windows[..., i] for i in (0, half, -1))
    width = half * step
    depth = (2 * b - a - c) * width / np.hypot(2 * width, c - a)
    angles = np.degrees(np.arctan2(np.stack((b - a, c - b), axis=-1), width))
    return np.where(ok, depth, np.nan), np.where(ok[..., None], angles, np.nan)


def strand(points, path, rows, counts):
    """Measure row spread normal to the guide and axial twist modulo 180 degrees."""
    segment = np.diff(path, axis=0)
    lengths = np.linalg.norm(segment, axis=1)
    check(lengths.min() > 1e-8, "相邻发束截面重合")
    unit = segment / lengths[:, None]
    dot = (unit[:-1] * unit[1:]).sum(1)
    turn = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    tangent = np.vstack([unit[:1], unit[1:] + unit[:-1], unit[-1:]])
    norms = np.linalg.norm(tangent, axis=1)
    check(norms.min() > 1e-8, "发束导向出现完全折返")
    tangent /= norms[:, None]
    radial = points - path[rows]
    radial -= (tangent[rows] * radial).sum(1)[:, None] * tangent[rows]
    radius = np.zeros(len(path))
    np.maximum.at(radius, rows, np.linalg.norm(radial, axis=1))
    covariance = np.zeros((len(path), 3, 3))
    np.add.at(covariance, rows, radial[:, None, :] * radial[:, :, None])
    eigen, vectors = np.linalg.eigh(covariance / counts[:, None, None])
    # A circular row has no stable major axis. Skip rather than claiming zero twist.
    defined = (eigen[:, 2] > 1.05 * eigen[:, 1]) & (eigen[:, 2] > 1e-12)
    major = vectors[:, :, 2]
    # Shortest rotation aligning consecutive tangent planes (parallel transport).
    cross = np.cross(tangent[:-1], tangent[1:])
    denom = 1 + (tangent[:-1] * tangent[1:]).sum(1)
    ok = defined[:-1] & defined[1:] & (denom > 1e-8)
    a = major[:-1][ok]
    b = cross[ok]
    r = np.cross(b, a)
    transported = a + r + np.cross(b, r) / denom[ok, None]
    cosine = abs((transported * major[1:][ok]).sum(1))
    twist = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    arc = np.r_[0, np.cumsum(lengths)]
    ys = np.interp(np.linspace(0, arc[-1], 7), arc, radius)
    return dict(
        等弧七处外半径mm=ys.round(4).tolist(),
        最大转角度=round(float(turn.max()), 4),
        转角峰排=int(turn.argmax()) + 1,
        转角P95度=round(float(np.percentile(turn, 95)), 4),
        最大轴扭角度=round(float(twist.max()), 4) if len(twist) else None,
        扭角峰起排=int(np.flatnonzero(ok)[twist.argmax()]) if len(twist) else None,
        可测扭角段=len(twist),
        总段=len(lengths),
    )


def hinges(p, q, faces, distance, core_radius, outer_radius):
    """Track identical triangle pairs. Recheck both the original and new extrema."""
    from .core import normals, unit

    region = distance < outer_radius
    near = region.copy()
    near[faces[region[faces].any(1)]] = True
    tri = faces[near[faces].any(1)]
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, first, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    # Keep consistently oriented manifold pairs only.
    order = np.lexsort(np.sort(edges, axis=1)[:, ::-1].T)
    a = first[count == 2]
    b = order[(count.cumsum() - 1)[count == 2]]
    use = (edges[a] == edges[b, ::-1]).all(1)
    a, b = a[use], b[use]
    if not len(a):
        return {}
    pair = edges[a]
    left, right = a // 3, b // 3

    def angles(v):
        n = unit(normals(v, tri))
        return np.degrees(np.arccos(np.clip((n[left] * n[right]).sum(1), -1, 1)))

    before, after = angles(p), angles(q)
    inner = (distance[pair] < core_radius).all(1)
    out = {}
    for name, mask in (("内区", inner), ("邻区", ~inner)):
        ids = np.flatnonzero(mask)
        if len(ids):
            orig = ids[before[ids].argmax()]
            final = ids[after[ids].argmax()]
            rise = ids[(after[ids] - before[ids]).argmax()]

            def record(i):
                return dict(
                    边=pair[i].tolist(), 前后角度=[round(float(v[i]), 4) for v in (before, after)]
                )

            out[name] = dict(
                边数=len(ids),
                原峰=record(orig),
                现峰=record(final),
                最大增角边=record(rise),
                最大增角度=round(float(after[rise] - before[rise]), 4),
            )
    return out


def nearest(p, source, tolerance):
    if type(source) is int:
        check(0 <= source < len(p), "求值点号越界")
        return source
    gap = np.linalg.norm(p - source, axis=1)
    i = int(gap.argmin())
    check(
        gap[i] <= tolerance, f"最近点 {i} 相距 {gap[i]:.4f} mm，超过 {tolerance} mm，请核对坐标或给点号"
    )
    check(np.count_nonzero(abs(gap - gap[i]) < 1e-7) == 1, "等距点不唯一，请给点号")
    return i


def mesh_key(mesh):
    from hashlib import sha256

    h = sha256()
    for name in ("v", "e", "f"):
        v = np.ascontiguousarray(mesh[name])
        h.update(str((v.shape, v.dtype.str)).encode())
        h.update(v)
    return h.hexdigest()


def handles(mesh, q):
    """Interpolate point constraints on the edge graph, preserving exact zeros at pins."""
    from .core import distances
    from .detail import material_normals

    key = mesh_key(mesh)
    check(q.get("网格指纹", key) == key, "网格指纹变化，请重新定位")
    p = mesh["v"]
    controls = q["控点"]
    resolved = [resolve_point(mesh, c["定位"], q["容差"]) for c in controls]
    ids = [i for i, _ in resolved]
    pins = [resolve_point(mesh, x, q["容差"])[0] for x in q["保护"]]
    check(len(set(ids + pins)) == len(ids) + len(pins), "控点重复或与保护点冲突")
    data = dict(p1=p, e=mesh["e"])
    n = material_normals(p, mesh["f"])
    check((np.linalg.norm(n[ids], axis=1) > 0.99).all(), "控点法线退化")
    target = np.zeros((len(ids), 4))
    for j, item in enumerate(controls):
        if "法向" in item:
            target[j, 3] = item["法向"]
        elif "目标" in item:
            target[j, :3] = item["目标"] - p[ids[j]]
            check(np.linalg.norm(target[j, :3]) <= 3.000001, "目标点距原位超过 3 mm")
        else:
            target[j, :3] = item["位移"]
    radius = q["半径"]

    def kernel(d):
        t = np.minimum(d / radius, 1)
        if mesh.get("_round_patch"):
            # Smooth through the centre as a polynomial of squared distance.
            # The first four derivatives vanish at the support boundary.
            return (1 - t*t) ** 5
        return (1 - t) ** 4 * (1 + 4 * t)

    # A loft can supply chart or connected-patch distances. Preserve the
    # explicit edge metric when replaying a graph-distance stroke.
    def distance_to(i):
        if "_distance" in mesh:
            return mesh["_distance"](i, radius)
        return distances(data, i, radius)

    distance = np.full(len(p), np.inf)
    fields = np.empty((len(p), len(ids)))
    for j, i in enumerate(ids):
        d = distance_to(i)
        distance = np.minimum(d, distance)
        fields[:, j] = kernel(d)
    if pins and mesh.get("_project_pins"):
        mesh["_project_pins"](fields, lambda i: kernel(distance_to(i)), pins)
    elif pins:
        keep = np.ones(len(p))
        for i in pins:
            # Pins outside every support cannot change its boundary or introduce a new island.
            if np.isfinite(distance[i]):
                keep = np.minimum(keep, 1 - kernel(distance_to(i)))
        fields *= keep[:, None]
    system = fields[ids]
    check(np.linalg.cond(system) < 1e6, "控点约束病态，请分开相邻目标或缩小半径")
    coef = np.linalg.solve(system, target)
    displacement = fields @ coef
    delta = displacement[:, :3] + n * displacement[:, 3:]
    requested = target[:, :3] + n[ids] * target[:, 3:]
    after = p + delta
    error = np.linalg.norm(after[ids] - p[ids] - requested, axis=1)
    check(error.max() < 1e-6, "控点未达到目标")
    check(np.array_equal(after[pins], p[pins]), "保护点发生移动")
    check(
        np.isfinite(after).all() and np.linalg.norm(delta, axis=1).max() <= 3.000001,
        "局部位移超过 3 mm，请分离控点或减小目标",
    )
    ring = hinges(p, after, mesh["f"], distance, 0.7 * radius, radius)
    out = dict(
        网格指纹=key,
        保护点=pins,
        最大目标误差mm=round(float(error.max()), 9),
        控点=[
            dict(
                点=i,
                原坐标mm=p[i].round(6).tolist(),
                实移mm=delta[i].round(6).tolist(),
                现坐标mm=after[i].round(6).tolist(),
                法线=n[i].round(6).tolist(),
                **source,
            )
            for i, source in resolved
        ],
        同边复核=ring,
    )
    if any(v["最大增角度"] > 3 for v in ring.values()):
        out["提示"] = ["过渡增角超过身体预筛线 3°，复看原峰及邻区"]
    return out, after


def project(mesh, view, uv):
    """Frontmost hit in a world-coordinate orthographic plane on one isolated mesh."""
    # Plane coordinates always use the named positive world axes, never screen pixels.
    axes, sign = {
        "正": ((0, 2, 1), 1),
        "背": ((0, 2, 1), -1),
        "正X": ((1, 2, 0), -1),
        "负X": ((1, 2, 0), 1),
        "俯": ((0, 1, 2), -1),
        "仰": ((0, 1, 2), 1),
    }[view]
    p, f = mesh["v"], mesh["f"]
    use = np.ones(len(f), bool)
    for axis, x in zip(axes[:2], uv):
        column = p[:, axis]
        use &= ~((column < x)[f].all(1) | (column > x)[f].all(1))
    faces = f[use]
    check(len(faces), "射线未命中所选网格")
    tri = p[faces][:, :, axes]
    a = tri[:, 0]
    b, c, d = tri[:, 1] - a, tri[:, 2] - a, uv - a[:, :2]

    def cross(l, r):
        return l[:, 0] * r[:, 1] - l[:, 1] * r[:, 0]

    det = cross(b, c)
    ok = abs(det) > 1e-12
    s = cross(d, c) / np.where(ok, det, 1)
    t = cross(b, d) / np.where(ok, det, 1)
    hit = ok & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
    check(hit.any(), "射线未命中所选网格")
    z = a[:, 2] + s * b[:, 2] + t * c[:, 2]
    first = np.argmin(np.where(hit, sign * z, np.inf))
    point = np.array([*uv, z[first]])[np.argsort(axes)]
    # Snap only to the hit face. A nearby second layer must never receive the edit.
    closest = faces[first]
    ids = np.flatnonzero(hit & (abs(z - z[first]) < 1e-8))
    check(all(np.intersect1d(closest, faces[i]).size for i in ids), "首交有重叠层，请明确给点号")
    distance = np.linalg.norm(p[closest] - point, axis=1)
    check(np.count_nonzero(abs(distance - distance.min()) < 1e-7) == 1, "首交面等距点不唯一，请给点号")
    return int(closest[distance.argmin()]), point


def resolve_point(mesh, source, tolerance):
    p = mesh["v"]
    if type(source) is dict:
        i, hit = project(mesh, source["视图"], source["平面"])
    else:
        i = nearest(p, source, tolerance)
        hit = p[i] if type(source) is int else np.asarray(source)
    gap = float(np.linalg.norm(p[i] - hit))
    check(gap <= tolerance, f"吸附求值点 {i} 需要 {gap:.4f} mm，超过 {tolerance} mm")
    return i, dict(定位位置mm=hit.round(6).tolist(), 吸附距离mm=round(gap, 6))
