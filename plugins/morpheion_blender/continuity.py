# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Finite-scale geometric continuity tests. Only clusters of exceptional samples leave Blender."""

import numpy as np

from .core import check, edge_key, edge_runs, components
from .depth import rounded, VIEWS

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
METRICS = ("接续差mm", "切向差度", "曲率差每mm")
DEFAULTS = dict(接续差=0.025, 角差=2.0, 曲率差=0.035, 上限=5)


def view_axes(view):
    u, v, w, sign = VIEWS[view]
    frame = np.eye(3)[[u, v, w]]
    frame[2] *= sign
    if np.linalg.det(frame) > 0:
        frame[0] *= -1
    return frame


def front_views():
    # The camera looks along +Y after the model is rotated by Rx(pitch) @ Rz(yaw).
    for yaw in (-60, -30, 0, 30, 60):
        for pitch in (-20, 0, 20):
            a, b = np.radians([yaw, pitch])
            yield yaw, pitch, np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), -np.sin(b)])


def two_sides(mesh, edge, bvh, occlusion):
    """Require a first hit on each incident triangle's own centre and on the hinge midpoint."""
    ids = edge["峰两侧三角面"]
    tris = mesh["v"][mesh["f"][ids]]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    points = np.vstack((tris.mean(1), mesh["v"][edge["峰边"]].mean(0)))
    counts, best = {}, None
    for yaw, pitch, axis in front_views():
        front = float(np.min(-n @ axis))
        if front <= 0:
            status = "有背面"
        else:
            hits = [bvh.ray_cast(tuple(p - axis * 300), tuple(axis)) for p in points]
            centered = all(hit[0] is not None and abs(hit[3] - 300) <= 0.002 for hit in hits)
            if not centered or any(hit[2] != face for hit, face in zip(hits, ids)):
                status = "首交不符"
            elif occlusion and occlusion(points, axis)["未挡"] != len(points):
                status = "外层挡件"
            else:
                status = "两侧首交"
                if best is None or front > best[0]:
                    best = (front, [yaw, pitch])
        counts[status] = counts.get(status, 0) + 1
        if yaw == pitch == 0:
            direct = status
    result = dict(正视=direct, 两侧15视向=counts)
    if best:
        result.update(推荐视角度=best[1], 两侧最小正对余弦=rounded(best[0]))
    return result


def _pitch(axis):
    """Regular spacing on one axis, including a single cross section."""
    a = np.asarray(axis, dtype=float)
    check(a.ndim == 1 and a.size and np.isfinite(a).all(), "投影采样轴需为非空有限坐标列")
    if len(a) == 1:
        return 1.0
    step = (a[-1] - a[0]) / (len(a) - 1)
    delta = np.diff(a)
    check(step != 0 and np.allclose(delta / step, 1.0, rtol=1e-6, atol=0), "投影采样轴需单调等距")
    return step


def project(v, f, x, y):
    """First-hit depths and face IDs on orthogonal axes with independent regular pitches."""
    step = [_pitch(x), _pitch(y)]
    h, w = len(y), len(x)
    xy = (v[:, :2] - [x[0], y[0]]) / step
    tri = xy[f]
    lo = np.maximum(0, np.ceil(tri.min(1) - 1e-7).astype(np.int64))
    hi = np.minimum([w - 1, h - 1], np.floor(tri.max(1) + 1e-7).astype(np.int64))
    cols, rows = np.maximum(0, hi - lo + 1).T
    areas = cols * rows
    # Bound memory even for long nearly edge-on triangles.
    lengths = np.r_[0, np.cumsum(areas)]
    depth = np.full(h * w, np.inf)
    idx = np.full(h * w, -1, dtype=np.int64)
    start = 0
    while start < len(f):
        end = max(start + 1, np.searchsorted(lengths, lengths[start] + 300000, side="right") - 1)
        k = np.repeat(np.arange(start, end), areas[start:end])
        cell = np.arange(lengths[start], lengths[end]) - lengths[k]
        xx = lo[k, 0] + cell % cols[k]
        yy = lo[k, 1] + cell // cols[k]
        a = tri[k, 0]
        b, c = tri[k, 1] - a, tri[k, 2] - a
        ux, uy = xx - a[:, 0], yy - a[:, 1]
        det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        use = abs(det) > 1e-12
        inv = 1 / np.where(use, det, 1.0)
        s = (ux * c[:, 1] - uy * c[:, 0]) * inv
        t = (uy * b[:, 0] - ux * b[:, 1]) * inv
        use &= (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
        k = k[use]
        ix = yy[use] * w + xx[use]
        az, bz, cz = v[:, 2][f[k]].T
        values = az + s[use] * (bz - az) + t[use] * (cz - az)
        np.minimum.at(depth, ix, values)
        hits = values == depth[ix]
        idx[ix[hits]] = k[hits]
        start = end
    depth[idx < 0] = np.nan
    return depth.reshape(h, w), idx.reshape(h, w)


def thresholds(q):
    return np.array([q.get(k, DEFAULTS[k]) for k in ("接续差", "角差", "曲率差")])


def stencil(n):
    """One-sided least-squares parabolas, derivatives taken at the common centre."""
    x = np.arange(n + 1, dtype=float)
    return np.linalg.pinv(np.stack([np.ones_like(x), x, 0.5 * x * x], 1))


def jets(z, row, col, dy, dx, n, pitch, valid):
    """Never extrapolate across a missing sample, grazing projection or jump to a different layer."""
    coef = stencil(n)
    left = np.zeros((3, len(row)))
    right = np.zeros_like(left)
    ok = np.ones(len(row), bool)
    for side, result in ((-1, left), (1, right)):
        prev = None
        for j in range(n + 1):
            i = row + side * dy * j
            k = col + side * dx * j
            d = z[i, k]
            ok &= valid[i, k]
            if prev is not None:
                ok &= abs(d - prev) < 2.15 * pitch
            prev = d
            result += d[None, :] * coef[:, j, None]
        result[1] /= side * pitch
        result[2] /= pitch * pitch
        result[2] /= (1 + result[1] ** 2) ** 1.5
        result[1] = np.degrees(np.arctan(result[1]))
    return ok, left, right


def compare(a, b):
    # Cancel the leading variation of a smooth profile. Keep only sign-consistent changes.
    factor = np.array([8.0, 4.0, 2.0])[:, None]
    intercept = (factor * a - b) / (factor - 1)
    agree = (a * b > 0) & (a * intercept > 0)
    return np.where(agree, np.minimum(np.minimum(abs(a), abs(b)), abs(intercept)), 0.0)


def scan(z, step, q, valid=None, half=4):
    """Two physical spans per direction. Retain the dominant exceedance at each valid sample."""
    if valid is None:
        valid = np.isfinite(z)
    else:
        valid = valid & np.isfinite(z)
    limits = thresholds(q)
    score = np.zeros_like(z)
    direction = np.full(z.shape, -1, dtype=np.int8)
    delta = np.zeros((*z.shape, 3))
    count = np.zeros_like(direction)
    sums = np.zeros(3, dtype=np.int64)
    peaks = np.zeros(3)
    for key, (dx, dy) in enumerate(DIRECTIONS):
        r, c = np.nonzero(valid)
        x, y = 2 * half * abs(dx), 2 * half * abs(dy)
        inside = (r >= y) & (r < len(z) - y) & (c >= x) & (c < z.shape[1] - x)
        r, c = r[inside], c[inside]
        pitch = step * np.hypot(dx, dy)
        for offset in range(0, len(r), 32768):
            rr, cc = r[offset : offset + 32768], c[offset : offset + 32768]
            ok, ls, rs = jets(z, rr, cc, dy, dx, half, pitch, valid)
            both, ll, rl = jets(z, rr, cc, dy, dx, half * 2, pitch, valid)
            ok &= both
            if not ok.any():
                continue
            diff = compare((rs - ls)[:, ok], (rl - ll)[:, ok]).T
            a, b = rr[ok], cc[ok]
            count[a, b] += 1
            sums += (diff > limits).sum(0)
            peaks = np.maximum(peaks, diff.max(0))
            val = (diff / limits).max(1)
            change = val > score[a, b]
            i, j = a[change], b[change]
            direction[i, j] = key
            score[i, j] = val[change]
            delta[i, j] = diff[change]
    return dict(
        score=score,
        direction=direction,
        delta=delta,
        count=count,
        limits=limits,
        peaks=peaks,
        sums=sums,
        half=half,
        step=step,
    )


def metrics(array):
    return dict(zip(METRICS, rounded(array)))


def grouped(mask):
    """8-neighbour components of the exceedance mask only."""
    h, w = mask.shape
    index = np.flatnonzero(mask)
    if not len(index):
        return []
    r, c = np.unravel_index(index, (h, w))
    ids = np.full(mask.size, -1, dtype=np.int64)
    ids[index] = np.arange(len(index))
    links = []
    for dx, dy in DIRECTIONS:
        i, j = r + dy, c + dx
        a = np.flatnonzero((i >= 0) & (i < h) & (j < w))
        b = ids[i[a] * w + j[a]]
        links.append(np.stack((a[b >= 0], b[b >= 0])))
    a, b = np.hstack(links)
    parent = components(len(index), a, b)
    order = np.argsort(parent)
    return np.split(index[order], np.flatnonzero(np.diff(parent[order])) + 1)


def regions(score, half):
    """Split long connected bands at independent maxima, join weaker echoes of the same event."""
    width = score.shape[1]
    peaks = []
    for ix in grouped(score > 1):
        row, col = np.unravel_index(ix, score.shape)
        while len(ix):
            value = score.ravel()[ix]
            high = np.flatnonzero(value >= value.max() - 1e-9)
            best = high[np.argmin((row[high] - row.mean()) ** 2 + (col[high] - col.mean()) ** 2)]
            # A single isolated ridge remains one region even when it spans the whole view.
            if min(np.ptp(row), np.ptp(col)) <= half or max(np.ptp(row), np.ptp(col)) <= 4 * half:
                take = np.ones(len(ix), bool)
            else:
                take = (row - row[best]) ** 2 + (col - col[best]) ** 2 <= (2.25 * half) ** 2
            peaks.append((float(value[best]), int(ix[best]), ix[take]))
            ix, row, col = ix[~take], row[~take], col[~take]
    bins = {}
    merged = []
    d = 1.5 * half
    for value, at, ix in sorted(peaks, key=lambda a: (-a[0], a[1])):
        r, c = divmod(at, width)
        i, j = int(r / d), int(c / d)
        adjacent = [
            a
            for u in range(i - 1, i + 2)
            for v in range(j - 1, j + 2)
            for a in bins.get((u, v), ())
            if (a[0] - r) ** 2 + (a[1] - c) ** 2 <= d * d
        ]
        if adjacent:
            merged[adjacent[0][2]][2].append(ix)
        else:
            bins.setdefault((i, j), []).append((r, c, len(merged)))
            merged.append((value, at, [ix]))
    return [(v, a, np.concatenate(parts)) for v, a, parts in merged]


def clusters(grid, z, x, y, frame, origin, limit, view=None, detail=False):
    score = grid["score"]
    ranked = regions(score, grid["half"])
    result = []
    for value, idx, ix in ranked[:limit]:
        i, j = np.unravel_index(idx, z.shape)
        r, c = np.unravel_index(ix, z.shape)
        positions = np.stack((x[c], y[r], z[r, c]), 1) @ frame + origin
        point = np.array([x[j], y[i], z[i, j]]) @ frame + origin
        dx, dy = DIRECTIONS[grid["direction"][i, j]]
        unit = np.hypot(dx, dy)
        change = grid["delta"][i, j]
        axis = (frame[0] * dx + frame[1] * dy) / unit
        half = grid["half"]
        a = half * grid["step"] * unit
        r = dict(
            位置mm=rounded(point),
            主项=METRICS[np.argmax(change / grid["limits"])],
            超限倍数=round(value, 3),
            点数=len(ix),
            范围mm=rounded(np.ptp(positions, axis=0)),
            方向=rounded(axis),
            短半跨mm=rounded(a),
            **metrics(change),
        )
        if view is not None:
            r["视图"] = view
        if detail:
            offsets = np.arange(-2 * half, 2 * half + 1)
            r.update(
                剖面相对深度mm=rounded(z[i + dy * offsets, j + dx * offsets] - z[i, j]),
                投影步距mm=rounded(grid["step"] * unit),
            )
            for k, label in [(half, "短跨"), (2 * half, "长跨")]:
                _, left, right = jets(
                    z, np.array([i]), np.array([j]), dy, dx, k, grid["step"] * unit, np.isfinite(z)
                )
                r[label] = dict(
                    两侧倾角度=rounded([left[1, 0], right[1, 0]]),
                    两侧曲率每mm=rounded([left[2, 0], right[2, 0]]),
                )
        result.append(r)
    return result, len(ranked)


def stats(grid, z, valid):
    n = int(np.isfinite(z).sum())
    k = int((grid["count"] > 0).sum())
    return dict(
        命中点=n,
        正向有效点=int(valid.sum()),
        可测点=k,
        四向齐全点=int((grid["count"] == 4).sum()),
        有效方向窗=int(grid["count"].sum()),
        超限点=int((grid["score"] > 1).sum()),
        覆盖率=round(k / n, 4) if n else None,
        各项峰值=metrics(grid["peaks"]),
    )


def signed_shape(z, grid):
    """Principal curvatures of a finite-difference height graph. Require all four valid lines."""
    i, j = np.nonzero(grid["count"] == 4)
    if not len(i):
        return None
    n = grid["half"]
    h = grid["step"] * n
    center = z[i, j]

    def sample(u, v):
        return z[i + v * n, j + u * n]

    dx = (sample(1, 0) - sample(-1, 0)) / (2 * h)
    dy = (sample(0, 1) - sample(0, -1)) / (2 * h)
    xx = (sample(1, 0) + sample(-1, 0) - 2 * center) / h**2
    yy = (sample(0, 1) + sample(0, -1) - 2 * center) / h**2
    xy = (sample(1, 1) + sample(-1, -1) - sample(1, -1) - sample(-1, 1)) / (4 * h * h)
    det = 1 + dx**2 + dy**2
    mean = 0.5 * ((1 + dy**2) * xx - 2 * dx * dy * xy + (1 + dx**2) * yy) / det**1.5
    radius = np.sqrt(np.maximum(0, mean**2 - (xx * yy - xy**2) / det**2))
    return dict(
        小主曲率每mm=rounded(np.percentile(mean - radius, [5, 50, 95])),
        大主曲率每mm=rounded(np.percentile(mean + radius, [5, 50, 95])),
        样本=int(len(i)),
    )


def center_profiles(z, step, half):
    mid = len(z) // 2
    readings = []
    for du, dv in DIRECTIONS:
        length = np.hypot(du, dv) * step
        out = []
        for n in (half, half * 2):
            samples = np.arange(-n, n + 1)
            v = z[mid + samples * dv, mid + samples * du]
            h = length * n
            if not np.isfinite(v).all() or np.any(abs(np.diff(v)) > 2.15 * length):
                out.append(None)
                continue
            a, b, c = v[0], v[n], v[-1]
            sag = (b - (a + c) * 0.5) / np.hypot(1, (c - a) / (2 * h))
            turn = np.degrees(np.arctan((c - b) / h) - np.arctan((b - a) / h))
            out.append(dict(半跨mm=rounded(h), 弦高mm=rounded(sag), 转角度=rounded(turn)))
        readings.append(dict(网格方向=[du, dv], 双跨=out))
    return readings


def local(z, samples, frame, point, q):
    step = samples[1] - samples[0]
    valid = np.isfinite(z)
    half = max(3, round((len(samples) - 1) / 8))
    grid = scan(z, step, q, valid, half)
    issues, total = clusters(
        grid, z, samples, samples, frame, point, q.get("上限", 5), detail=q.get("剖面", False)
    )
    return dict(
        **stats(grid, z, valid),
        中心弦高=center_profiles(z, step, half),
        主曲率分位=signed_shape(z, grid),
        阈值=metrics(grid["limits"]),
        问题区=issues,
        区域数=total,
        省略区域=total - len(issues),
        正轴半跨mm=rounded([step * half, step * half * 2]),
        口径="同片四方向双跨。接续差为拟合位置差。弦高凹正，转角及主曲率凸正。主曲率为四向齐全点的 P5/P50/P95。",
    )


def edge_angles(mesh, faces, local, radius):
    """Actual manifold hinge angles, independent of sampling pitch and of the shading normals."""
    p, f = mesh["v"], mesh["f"][faces]
    i, j = f.reshape(-1).astype(np.int64), f[:, [1, 2, 0]].reshape(-1).astype(np.int64)
    order, first, n = edge_runs(edge_key(i, j, len(p)))
    start = first[n == 2]
    a, b = order[start], order[start + 1]
    use = (i[a] == j[b]) & (np.linalg.norm((local[i[a], :2] + local[j[a], :2]) * 0.5, axis=1) <= radius)
    a, b = a[use], b[use]
    if not len(a):
        return dict(边数=0)
    x, y, z = p[f].transpose(1, 0, 2)
    raw = np.cross(y - x, z - x)
    norm = raw / np.maximum(np.linalg.norm(raw, axis=1)[:, None], 1e-16)
    angles = np.degrees(np.arccos(np.clip((norm[a // 3] * norm[b // 3]).sum(1), -1, 1)))
    peak = int(angles.argmax())
    edge = [int(i[a[peak]]), int(j[a[peak]])]
    lengths = np.linalg.norm(p[i[a]] - p[j[a]], axis=1)
    return dict(
        边数=len(a),
        角度P50P95=rounded(np.percentile(angles, [50, 95])),
        边长P50P95mm=rounded(np.percentile(lengths, [50, 95])),
        最大夹角度=rounded(angles[peak]),
        峰边=edge,
        峰边长mm=rounded(lengths[peak]),
        峰位置mm=rounded(p[edge].mean(0)),
        峰两侧三角面=faces[[a[peak] // 3, b[peak] // 3]].tolist(),
    )


def cut_troughs(tri, offset, radius, angle, floor):
    """Intersect the actual triangles with a plane. Never interpolate through an absent segment."""
    signed = tri[:, :, 1] - offset
    use = (signed.min(1) < 0) & (signed.max(1) >= 0)
    if not use.any():
        return []
    signed, cut = signed[use], tri[use]
    faces, a = np.nonzero((signed < 0) != (signed[:, [1, 2, 0]] < 0))
    b = (a + 1) % 3
    t = signed[faces, a] / (signed[faces, a] - signed[faces, b])
    points = cut[faces, a] + t[:, None] * (cut[faces, b] - cut[faces, a])
    segments = points[:, [0, 2]].reshape(-1, 2, 2)
    reverse = segments[:, 0, 0] > segments[:, 1, 0]
    segments[reverse] = segments[reverse, ::-1]
    span = np.sqrt(radius**2 - offset**2)
    keep = (
        (np.diff(segments[:, :, 0], axis=1).ravel() > 1e-8)
        & (segments[:, 0, 0] < span)
        & (segments[:, 1, 0] > -span)
    )
    pieces = segments[keep]
    if len(pieces) < 6:
        return []
    pieces = pieces[np.argsort(pieces[:, 0, 0])]
    jump = pieces[1:, 0] - pieces[:-1, 1]
    if (jump[:, 0] < -1e-7).any():
        return []  # Folded or double-valued in this direction.
    out = []
    for part in np.split(pieces, np.flatnonzero(np.linalg.norm(jump, axis=1) > 1e-7) + 1):
        if len(part) < 6:
            continue
        p = np.vstack((part[:, 0], part[-1, 1]))
        u = np.diff(p, axis=0)
        change = np.degrees(np.diff(np.arctan2(u[:, 1], u[:, 0])))
        turns = []
        for j in np.flatnonzero(abs(change) >= angle):
            if turns and change[j] * change[turns[-1]] > 0:
                if abs(change[j]) > abs(change[turns[-1]]):
                    turns[-1] = j
            else:
                turns.append(j)
        run = []
        for k in range(1, len(turns) - 1):
            if change[turns[k]] >= 0:
                continue
            left, mid, right = p[np.asarray(turns[k - 1 : k + 2]) + 1]
            x, z = right - left
            d = (x * (mid[1] - left[1]) - z * (mid[0] - left[0])) / np.hypot(x, z)
            if d >= floor and left[0] >= -span and right[0] <= span:
                run.append([*mid, d])
            else:
                if len(run) >= 3:
                    out.append(np.array(run))
                run = []
        if len(run) >= 3:
            out.append(np.array(run))
    return out


def repeated_grooves(coords, faces, frame, point, edge, q):
    """Report only groups with at least three matching depressions on each of three cuts."""
    angle = max(q.get("角差", 2.0), 0.01)
    floor = max(q.get("阈值", 0.02), 1e-5)
    if edge.get("最大夹角度", 0) < angle:
        return None
    radius = q["半径"]
    axes = [(1.0, 0.0), (0.0, 1.0), (2**-0.5, 2**-0.5), (2**-0.5, -(2**-0.5))]
    dx, dy = np.diff(coords[edge["峰边"], :2], axis=0)[0]
    if np.hypot(dx, dy) > 1e-6:
        cross = np.array([dy, -dx]) / np.hypot(dx, dy)
        axes.append(cross if cross[np.argmax(abs(cross))] >= 0 else -cross)
    tri = coords[faces]
    best = None
    for x, y in axes:
        rot = np.array([[x, y, 0], [-y, x, 0], [0, 0, 1.0]])
        aligned = tri @ rot.T
        midlines = cut_troughs(aligned, 0, radius, angle, floor)
        if not midlines:
            continue
        side = radius * 0.1
        flanks = [cut_troughs(aligned, t, radius, angle, floor) for t in (-side, side)]
        if not all(flanks):
            continue
        for group in midlines:
            u = group[:, 0]
            gaps = np.diff(u)
            tol = 0.45 * np.minimum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]])
            support = np.ones(len(group), bool)
            for lines in flanks:
                matches = [(abs(u[:, None] - line[:, 0]) < tol[:, None]).any(1) for line in lines]
                support &= max(matches, key=lambda mask: int(mask.sum()))
            for ids in np.split(np.arange(len(group)), np.flatnonzero(~support) + 1):
                ids = ids[support[ids]]
                if len(ids) < 3:
                    continue
                knots = group[ids]
                spacing = np.diff(knots[:, 0])
                if spacing.max() > 3 * spacing.min():
                    continue
                strength = len(ids) * float(np.median(knots[:, 2]))
                if best and best[0] >= strength:
                    continue
                anchor = knots[knots[:, 2].argmax()]
                xyz = point + np.array([anchor[0], 0, anchor[1]]) @ rot @ frame
                report = dict(
                    三线共同凹点=len(knots),
                    截线距mm=rounded(side),
                    横断方向=rounded(rot[0] @ frame),
                    投影间距中位mm=rounded(np.median(spacing)),
                    凹点直距中位mm=rounded(
                        np.median(np.linalg.norm(np.diff(knots[:, :2], axis=0), axis=1))
                    ),
                    弦高范围mm=rounded([knots[:, 2].min(), knots[:, 2].max()]),
                    最大弦高位置mm=rounded(xyz),
                )
                if q.get("剖面"):
                    report.update(中线横距和弦高mm=rounded(knots[:16, [0, 2]]))
                best = (strength, report)
    return best[1] if best else None


def hinge_clusters(p, f, adjacency, normals, valid_area, limits, query):
    """Whole-object census including the hidden surface. Cluster short, steep runs by vertex identity."""
    u, v = adjacency
    a, b = u // 3, v // 3
    usable = valid_area[a] & valid_area[b]
    a, b, u = a[usable], b[usable], u[usable]
    if not len(a):
        return dict(可测边=0, 候选=[])
    theta = np.degrees(np.arccos(np.clip((normals[a] * normals[b]).sum(1), -1, 1)))
    edges = np.stack([f.ravel()[u], f[a, (u % 3 + 1) % 3]], 1)
    cut = query.get("折边角", 5.0)
    whole = dict(
        可测边=len(a),
        夹角分位P50P95P99度=rounded(np.percentile(theta, [50, 95, 99])),
        峰值度=rounded(theta.max()),
        筛查角度=cut,
        超角边=int((theta > cut).sum()),
    )
    lo, hi = limits
    within = ((p >= lo) & (p <= hi)).all(1)
    keep = np.flatnonzero((theta > cut) & within[edges].all(1))
    if not len(keep):
        return dict(**whole, 范围内超角边=0, 簇数=0, 短簇数=0, 候选=[])
    e = edges[keep]
    labels = components(len(p), e[:, 0], e[:, 1])
    items = labels[e[:, 0]]
    order = np.argsort(items)
    parts = np.split(keep[order], np.flatnonzero(np.diff(items[order])) + 1)
    candidates = []
    span_limit = float(max(np.ptp(p, axis=0))) * 0.075
    whole["范围内超角边"] = len(keep)
    for group in parts:
        nodes = np.unique(edges[group])
        span = np.ptp(p[nodes], axis=0)
        length = np.linalg.norm(span)
        if len(group) < 2 or length > span_limit:
            continue
        k = int(group[theta[group].argmax()])
        area = np.linalg.norm(p[edges[group, 0]] - p[edges[group, 1]], axis=1)
        # The integrated angle ranks sustained folds above tiny sliver peaks.
        weight = float(np.sum((theta[group] - cut) * area))
        candidates.append(
            (
                weight,
                dict(
                    边数=len(group),
                    累计边长mm=rounded(area.sum()),
                    范围mm=rounded(span),
                    峰边=edges[k].tolist(),
                    峰两侧三角面=[int(a[k]), int(b[k])],
                    位置mm=rounded(p[edges[k]].mean(0)),
                    夹角度=rounded(theta[k]),
                ),
            )
        )
    candidates.sort(key=lambda row: -row[0])
    selected = [dict(r, 编号=f"E{j}") for j, (_, r) in enumerate(candidates[: query.get("上限", 5)], 1)]
    return dict(**whole, 簇数=len(parts), 短簇数=len(candidates), 候选=selected)


def topology(p, f, parts=False):
    n = len(p)
    i, j = f.ravel().astype(np.int64), f[:, [1, 2, 0]].ravel().astype(np.int64)
    order, first, k = edge_runs(edge_key(i, j, n))
    a = first[k == 2]
    u, v = order[a], order[a + 1]
    defects = []
    for g in np.flatnonzero(k > 2)[:8]:
        edge_ids = order[first[g] : first[g] + k[g]]
        ends = [int(i[edge_ids[0]]), int(j[edge_ids[0]])]
        face_ids = edge_ids // 3
        tris, counts = np.unique(np.sort(f[face_ids], axis=1), axis=0, return_counts=True)
        duplicate = []
        for tri in tris[counts > 1][:4]:
            matching = face_ids[(np.sort(f[face_ids], axis=1) == tri).all(1)]
            a, b, c = p[f[matching[:2]]].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            duplicate.append(
                dict(
                    面号=matching[:12].tolist(),
                    点号=tri.tolist(),
                    面积平方mm=round(float(np.linalg.norm(normal[0]) * 0.5), 10),
                    中心mm=rounded(p[tri].mean(0)),
                    反向=bool(normal[0] @ normal[1] < 0),
                )
            )
        defects.append(
            dict(
                点号=ends,
                位置mm=rounded(p[ends].mean(0)),
                三角面数=int(k[g]),
                求值三角面=face_ids[:12].tolist(),
                重叠三角面=duplicate,
            )
        )
    ends = order[first[k == 1]]
    opening = []
    if len(ends):
        from .core import groups

        edges = np.stack([i[ends], j[ends]], 1)
        uniques, inverse = np.unique(edges, return_inverse=True)
        if len(uniques) <= 8192:
            for ring in groups(np.ones(len(uniques), bool), inverse.reshape(-1, 2))[:10]:
                points = p[uniques[ring]]
                opening.append(dict(点数=len(ring), 范围mm=rounded([points.min(0), points.max(0)])))
    result = dict(
        开口边=int((k == 1).sum()),
        边界组=opening,
        多面共边=int((k > 2).sum()),
        共边定位=defects,
        同向共边=int((i[u] != j[v]).sum()),
    )

    if not parts:
        return result
    # Sharing a projected pixel or a single vertex is not surface connectivity.
    adjacent = i[u] == j[v]
    a, b = u[adjacent] // 3, v[adjacent] // 3
    labels = components(len(f), a, b)
    result["连通面片数"] = int(np.unique(labels).size)
    return result, labels, (u[adjacent], v[adjacent])


def transitions(index, labels, valid):
    """Mark both sides of a jump between disconnected patches in screen space."""
    mask = np.zeros_like(valid)
    parts = labels[index]
    for dx, dy in DIRECTIONS:
        a = np.s_[max(0, -dy) : len(valid) - max(0, dy), : valid.shape[1] - dx]
        b = np.s_[max(0, dy) : len(valid) - max(0, -dy), dx:]
        crossing = valid[a] & valid[b] & (parts[a] != parts[b])
        mask[a] |= crossing
        mask[b] |= crossing
    return mask


def shape_lines(p, f):
    """Exact intersection extents of horizontal planes. Do not fill disconnected parts."""
    lo, hi = p[:, 2].min(), p[:, 2].max()
    if hi - lo < 1e-7:
        return []
    a, b = p[f[:, [0, 1, 2]].ravel()], p[f[:, [1, 2, 0]].ravel()]
    values = []
    for z in np.linspace(lo, hi, 11)[1:-1][::-1]:
        take = (a[:, 2] < z) != (b[:, 2] < z)
        if not take.any():
            values.append([round(float(z), 3), None, None, None, None])
            continue
        x, y = a[take], b[take]
        q = x + (y - x) * ((z - x[:, 2]) / (y[:, 2] - x[:, 2]))[:, None]
        values.append(
            np.round(
                [z, *np.ptp(q[:, :2], axis=0), *((q[:, :2].min(0) + q[:, :2].max(0)) * 0.5)], 3
            ).tolist()
        )
    return values


def graphic(z, grid, limit, shade):
    """Two co-registered channels. Pack the nearer depth and the strongest local response per tile."""
    height, width = z.shape
    scale = max(1, max(height, width) / limit)
    h, w = int(np.ceil(height / scale)), int(np.ceil(width / scale))
    i, j = np.nonzero(np.isfinite(z))
    where = (i * h // height) * w + j * w // width
    first = np.full(h * w, np.inf)
    score = np.full(h * w, -1.0)
    light = np.full(h * w, -1, dtype=int)
    np.minimum.at(first, where, z[i, j])
    near = first[where] == z[i, j]
    light[where[near]] = np.clip(np.rint(shade[i[near], j[near]] * 63), 0, 63).astype(int)
    np.maximum.at(score, where, np.where(grid["count"][i, j] > 0, grid["score"][i, j], -1))
    palette = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"

    def lines(values):
        return ["".join(palette[a] if a >= 0 else " " for a in row) for row in values.reshape(h, w)[::-1]]

    valid = np.isfinite(first)
    levels = np.full_like(first, -1, dtype=int)
    interval = None
    if valid.any():
        lo, hi = float(np.min(first[valid])), float(np.max(first[valid]))
        interval = rounded([lo, hi])
        levels[valid] = np.rint((first[valid] - lo) * 63 / max(hi - lo, 1e-9)).astype(int)
    codes = np.full_like(levels, -1)
    codes[valid] = 0
    good = score >= 0
    codes[good] = np.clip(
        np.floor(1 + 16 * np.minimum(score[good], 1) + 8 * np.log2(np.maximum(1, score[good]))), 1, 63
    )
    return dict(深度=lines(levels), 法向=lines(light), 异常=lines(codes), 深度范围mm=interval)


def compact_map(z, grid, limit=19):
    height, width = z.shape
    scale = max(1, max(height, width) / limit)
    h, w = int(np.ceil(height / scale)), int(np.ceil(width / scale))
    i, j = np.nonzero(np.isfinite(z))
    where = (i * h // height) * w + j * w // width
    score = np.full(h * w, -2.0)
    np.maximum.at(score, where, np.where(grid["count"][i, j] > 0, grid["score"][i, j], -1))
    glyphs = np.array([" ", ":", ".", "+", "!", "#"])
    return [
        "".join(glyphs[np.searchsorted([-1.5, -0.5, 1.0, 2.0, 5.0], row)])
        for row in score.reshape(h, w)[::-1]
    ]


def overview(mesh, q, occlusion=None):
    """Sample first visible points only. Surface coverage is measured separately from screen coverage."""
    p, f = mesh["v"], mesh["f"]
    check(len(p) and len(f) and np.isfinite(p).all(), "总览需要有效三角网格")
    used = p[np.unique(f)]
    lo, hi = used.min(0), used.max(0)
    boundaries, labels, adjacency = topology(p, f, parts=True)
    if "范围" in q:
        lo = np.maximum(lo, q["范围"][0])
        hi = np.minimum(hi, q["范围"][1])
    check((hi >= lo).all() and max(hi - lo) > 0, "范围与对象无交集")
    # Give dense meshes more samples without forcing small test parts to the maximum grid.
    cells = max(320, min(640, int(np.ceil(np.sqrt(2 * len(f))))))
    step = q.get("步距", float(max(hi - lo)) / cells)
    check(max(hi - lo) / step <= 768, "每轴最多 768 格，请增大步距或指定范围")
    origin = (lo + hi) * 0.5
    faces = p[f]
    area = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    sizes = np.linalg.norm(area, axis=1)
    normals = area / np.maximum(sizes[:, None], 1e-14)
    check(sizes.sum() > 0, "网格全部退化")
    if q.get("自交"):
        boundaries["自交"] = self_crossings(mesh, q.get("上限", 5))
    boundaries["折边"] = hinge_clusters(p, f, adjacency, normals, sizes > 1e-14, (lo, hi), q)
    covered = np.zeros(len(f), bool)
    seen = np.zeros_like(covered)
    views = {}
    ranking = []
    spans = []
    lateral = {}
    cap = q.get("上限", 5)
    for view in q.get("视图", list(VIEWS)):
        frame = view_axes(view)
        dx, dy, dz = abs(frame) @ ((hi - lo) / 2)
        x, y = [
            np.arange(-max(1, np.ceil(d / step)), max(1, np.ceil(d / step)) + 1) * step for d in (dx, dy)
        ]
        check(len(x) > 1 and len(y) > 1, "视图投影退化，请选正对网格的方向")
        z, idx = project((p - origin) @ frame.T, f, x, y)
        z[(abs(z) > dz + 1e-7) | (abs(y[:, None]) > dy + 1e-7) | (abs(x[None, :]) > dx + 1e-7)] = np.nan
        hit = np.isfinite(z)
        seen[idx[hit]] = True
        facing = (-normals @ frame[2])[idx]
        valid = hit & (facing > 0.45)
        cross = transitions(idx, labels, valid)
        valid &= ~cross
        if view in ("正X", "负X"):
            lateral[view] = (frame, float(x[0]), float(y[0]), z, valid)
        grid = scan(z, step, q, valid, half=q.get("半窗", 4))
        measured = grid["count"] > 0
        covered[idx[measured]] = True
        peaks, total = clusters(
            grid, z, x, y, frame, origin, max(24, cap * 4), view, q.get("剖面", False)
        )
        ranking.extend(peaks)
        spans.extend(
            bands(
                z,
                valid,
                step,
                grid["half"],
                frame,
                origin,
                x,
                y,
                view,
                q,
                float(np.ptp(used, axis=0).max()),
            )
        )
        info = stats(grid, z, valid)
        info.update(主曲率分位=signed_shape(z, grid), 区域数=total, 跨面片排除点=int(cross.sum()))
        if q.get("分区"):
            info["分区"] = compact_map(z, grid)
        if q.get("图"):
            light = (normals @ (-0.36 * frame[0] + 0.52 * frame[1] - 0.77 * frame[2]))[idx]
            info.update(
                图=graphic(z, grid, 180, light),
                横轴=rounded(frame[0]),
                纵轴=rounded(frame[1]),
                视线=rounded(frame[2]),
                视野mm=rounded([x[-1] - x[0] + step, y[-1] - y[0] + step]),
            )
        views[view] = info
    chosen = []
    # Prefer independent locations. A long protected lip line should not take up the whole report.
    diameter = max(hi - lo)
    separation = max(diameter * 0.09, 2 * step * q.get("半窗", 4))
    for hit in sorted(ranking, key=lambda a: -a["超限倍数"]):
        dupe = next(
            (
                other
                for other in chosen
                if np.linalg.norm(np.subtract(hit["位置mm"], other["位置mm"]))
                <= max(separation, 1.4 * max(hit["短半跨mm"], other["短半跨mm"]))
            ),
            None,
        )
        if dupe:
            if (
                np.linalg.norm(np.subtract(hit["位置mm"], dupe["位置mm"])) < 1.2 * hit["短半跨mm"]
                and hit["视图"] != dupe["视图"]
                and hit["视图"] not in dupe.get("另见", [])
            ):
                dupe.setdefault("另见", []).append(hit["视图"])
            continue
        if len(chosen) < cap:
            chosen.append(dict(编号=len(chosen) + 1, **hit))
    lines = []
    # Once a view has a representative, let equally useful evidence from other views surface.
    counts = {}
    while spans and len(lines) < cap:
        best = max(
            range(len(spans)), key=lambda i: spans[i][0] / (1 + counts.get(spans[i][1]["视图"], 0))
        )
        _, line, points = spans.pop(best)
        if any(
            np.linalg.norm(np.subtract(line["中点mm"], c["中点mm"])) < separation * 0.5 for c in lines
        ):
            continue
        line["编号"] = f"L{len(lines) + 1}"
        line["轨迹mm"] = rounded(
            points[np.unique(np.linspace(0, len(points) - 1, 24).round().astype(int))]
        )
        if len(lateral) == 2 and line["视图"] in lateral:
            other = lateral["负X" if line["视图"] == "正X" else "正X"]
            line["对侧同窗"] = opposite_band(points, line, other, origin, step, line["半跨格数"], q)
        if occlusion:
            line["遮挡"] = occlusion(points, view_axes(line["视图"])[2])
        lines.append(line)
        counts[line["视图"]] = counts.get(line["视图"], 0) + 1
    if occlusion:
        for hit in chosen:
            hit["遮挡"] = occlusion(np.asarray([hit["位置mm"]]), view_axes(hit["视图"])[2])
    return dict(
        连续带=lines,
        曲率口径="各视图四向齐全点、短半跨差分的 P5/P50/P95，凸正，不作面积加权。",
        带角阈值度=q.get("带角", 7.0),
        范围mm=rounded([lo, hi]),
        物体尺寸mm=rounded(np.ptp(used, axis=0)),
        原点mm=rounded(origin),
        步距mm=rounded(step),
        正轴半跨mm=rounded(np.array([1, 2]) * step * q.get("半窗", 4)),
        三角面数=len(f),
        点数=len(p),
        退化面数=int((sizes <= 1e-14).sum()),
        **boundaries,
        命中面面积占全件=round(float(sizes[seen].sum() / sizes.sum()), 5),
        可测面面积占全件=round(float(sizes[covered].sum() / sizes.sum()), 5),
        分视图=views,
        问题区=chosen,
        阈值=metrics(thresholds(q)),
        全件截面高宽深中心XYmm=shape_lines(p, f),
        口径="可测指正向首交且有完整双跨截线。面积比按至少命中一次的整张三角面计。分区空白为无交，: 为缺覆盖，. 未超，+ ! # 分别超 1、2、5 倍。",
    )


def track_lines(z, valid, step, half, angle, wide=False):
    """Follow steep bands over consecutive perpendicular slices, including their flanks.

    A plane and a quadratic have the same mean slope inside and on the flanks. A local
    step has a distinct central gradient. Require consistent changes at two widths.
    """
    h, w = z.shape
    if w < 4 * half + 1 or h < 6:
        return []
    center = z[:, 2 * half : -2 * half]

    def at(offset):
        return z[:, 2 * half + offset : w - 2 * half + offset]

    left = (at(-half) - at(-2 * half)) / (half * step)
    right = (at(2 * half) - at(half)) / (half * step)
    baseline = (left + right) * 0.5
    ok = np.ones(center.shape, bool)
    for j in range(-2 * half, 2 * half + 1):
        ok &= valid[:, 2 * half + j : w - 2 * half + j]
        if j < 2 * half:
            ok &= abs(at(j) - at(j + 1)) < 2.15 * step
    m = (at(half) - at(-half)) / (2 * half * step)
    b = max(1, half // 2)
    narrow = (at(b) - at(-b)) / (2 * b * step)
    delta = np.degrees(np.arctan(m) - np.arctan(baseline))
    small = np.degrees(np.arctan(narrow) - np.arctan(baseline))
    score = np.minimum(abs(delta), abs(small))
    # On a monotone shoulder, one flank can include a nearby strong step. Keep a change
    # only when the central gradient is more extreme than *both* flanks.
    candidate = ok & (delta * small > 0) & (score > angle) & ((m - left) * (m - right) > 0)
    # One peak per row and sign in a short window. Match only to an adjacent row.
    for k in range(1, half + 1):
        same = delta[:, k:] * delta[:, :-k] > 0
        candidate[:, k:] &= ~(same & (score[:, k:] < score[:, :-k]))
        candidate[:, :-k] &= ~(same & (score[:, :-k] <= score[:, k:]))
    # Adjacent rows only. In a broad window a maximum can move several cells as pitch decreases.
    jump = max(2, round(0.4 * half)) if wide else 2
    chains = []
    active = []
    for row in range(h):
        found = []
        for col in np.flatnonzero(candidate[row]):
            matches = [
                r for r in active if abs(r[-1][1] - col) <= jump and delta[r[-1]] * delta[row, col] > 0
            ]
            if matches:
                path = min(matches, key=lambda r: abs(r[-1][1] - col))
                active.remove(path)
            else:
                path = []
                chains.append(path)
            path.append((row, int(col)))
            found.append(path)
        active = found
    out = []
    offset = (m - baseline) * 2 * half * step / np.hypot(1, baseline)
    for path in chains:
        if len(path) < max(6, half * 3):
            continue
        rows, cols = np.asarray(path).T
        values = score[rows, cols]
        d = offset[rows, cols]
        out.append((rows, cols + 2 * half, values, d))
    return out


def ripples(z, valid, rows, cols, step, half, floor, detail):
    """Five straight profiles along a detected band. Fixed columns prevent path jitter becoming depth."""
    if len(rows) < 4 * half or np.any(np.diff(rows) != 1):
        return None
    middle = int(round(float(np.median(cols))))
    dc = max(1, round(half / 4))
    columns = middle + np.arange(-2, 3) * dc
    if columns[0] < 0 or columns[-1] >= z.shape[1]:
        return None
    offsets = np.arange(-2 * half, 2 * half + 1)
    idx = np.asarray(rows)[:, None, None] + offsets
    full = ((idx >= 0) & (idx < z.shape[0])).all(2)
    idx = np.clip(idx, 0, z.shape[0] - 1)
    cross = columns[:, None]
    depth = z[idx, cross]
    ok = (full & valid[idx, cross].all(2) & (np.abs(np.diff(depth, axis=2)) < step * 2.15).all(2)).all(1)
    # Interpolate the central depth from ±h and ±2h. This removes any cubic trend exactly.
    v = depth[:, :, ::half]
    delta = v[:, :, 2] - (2 / 3) * (v[:, :, 1] + v[:, :, 3]) + (v[:, :, 0] + v[:, :, 4]) / 6
    value = np.median(delta, axis=1)
    same = (np.sign(delta) == np.sign(value[:, None])).sum(1)
    indexes = np.flatnonzero(ok)
    spans = np.split(indexes, np.flatnonzero(np.diff(indexes) != 1) + 1)
    candidates = []
    for span in spans:
        peaks = []
        for i in span:
            if same[i] < 4 or abs(value[i]) < floor:
                continue
            if peaks and value[i] * value[peaks[-1]] > 0:
                if abs(value[i]) > abs(value[peaks[-1]]):
                    peaks[-1] = i
            else:
                peaks.append(i)
        if len(peaks) >= 4:
            # Adjacent extrema should have a repeatable spacing, not a single sharp edge.
            for group in np.split(
                peaks, np.flatnonzero((np.diff(peaks) < 0.45 * half) | (np.diff(peaks) > 2 * half)) + 1
            ):
                if len(group) >= 4:
                    candidates.append(group)
    if not candidates:
        return None
    p = max(candidates, key=lambda g: (len(g), float(np.median(abs(value[g])))))
    out = dict(
        可测列=int(ok.sum()),
        平行线距mm=rounded(step * dc),
        交替峰数=len(p),
        同号峰距中位mm=rounded(step * np.median(p[2:] - p[:-2])),
        残差范围mm=rounded([value[p].min(), value[p].max()]),
    )
    if detail:
        out["距起点及残差mm"] = rounded(np.stack((p * step, value[p]), axis=1)[:16])
    return out


def broad_tracks(z, valid, step, diameter, angle):
    """Detect long, shallow turns. Require aligned, same-sign maxima at two physical scales.

    Neither a single large edge nor a gradual change of overall curvature can seed a track
    on its own. The two searches are independent. Compare local maxima on the same rows.
    """
    fine, wide = max(3, round(diameter / (64 * step))), max(5, round(diameter / (40 * step)))
    if wide <= fine or 4 * wide + 1 > z.shape[1] or 5 * wide > z.shape[0]:
        return
    weak = track_lines(z, valid, step, wide, angle * 0.6, wide=True)
    long = [
        (i, j, v, a)
        for i, j, v, a in weak
        if len(i) - 1 >= 5 * wide and np.median(v) >= angle * 0.8 and np.percentile(v, 90) >= angle
    ]
    if not long:
        return
    small = track_lines(z, valid, step, fine, angle * 0.5, wide=True)
    for i, j, v, a in long:
        # Shorter traces can break at a weak row. Count at most one match per cross-section.
        matched = np.zeros(len(i))
        for r, c, u, f in small:
            lo, hi = max(r[0], i[0]), min(r[-1], i[-1])
            if lo > hi:
                continue
            m = slice(lo - i[0], hi - i[0] + 1)
            n = slice(lo - r[0], hi - r[0] + 1)
            ok = (a[m] * f[n] > 0) & (abs(j[m] - c[n]) <= 0.6 * wide)
            matched[m] = np.maximum(matched[m], np.where(ok, u[n], 0))
        count = np.count_nonzero(matched)
        if count >= 0.65 * len(i):
            yield (
                i,
                j,
                v,
                a,
                wide,
                dict(
                    半跨mm=rounded(fine * step),
                    同向列数=int(count),
                    同向占比=rounded(count / len(i)),
                    转角中位度=rounded(np.median(matched[matched > 0])),
                ),
            )


def bands(z, valid, step, half, frame, origin, x, y, view, q, diameter):
    found = []
    for trans in (False, True):
        field, good = (z.T, valid.T) if trans else (z, valid)
        angle = q.get("带角", 7.0)
        narrow = [(*t, half, None) for t in track_lines(field, good, step, half, angle)]
        broad = broad_tracks(field, good, step, diameter, angle)
        for a, b, normal, d, width, support in [*narrow, *broad]:
            r, c = (b, a) if trans else (a, b)
            points = np.stack([x[c], y[r], z[r, c]], axis=1) @ frame + origin
            peak = int(normal.argmax())
            mid = len(points) // 2
            span = (len(points) - 1) * step
            record = dict(
                视图=view,
                延伸="横" if trans else "纵",
                半跨格数=width,
                半跨mm=rounded(width * step),
                投影长度mm=round(span, 4),
                起止mm=rounded(points[[0, -1]]),
                中点mm=rounded(points[mid]),
                峰位mm=rounded(points[peak]),
                采样列数=len(points),
                斜率转角中位度=rounded(np.median(normal)),
                斜率转角峰值度=rounded(normal[peak]),
                扣基线起伏中位mm=rounded(np.median(d)),
                横断方向=rounded(frame[1 if trans else 0]),
            )
            if support:
                record["窄跨复现"] = support
                wave = ripples(field, good, a, b, step, width, q.get("接续差", 0.025), q.get("剖面"))
                if wave:
                    axis = frame[1 if trans else 0]
                    k = int(np.argmax(abs(axis)))
                    offset = (y if trans else x)[int(round(float(np.median(b))))]
                    wave.update(中线定轴="XYZ"[k], 中线坐标mm=rounded(origin[k] + axis[k] * offset))
                    record["沿带起伏"] = wave
            if q.get("剖面"):
                z0 = field[a[mid], b[mid]]
                row = field[a[mid], b[mid] - 2 * width : b[mid] + 2 * width + 1]
                record["中点截线mm"] = rounded(row - z0)
            # Keep a sharp line at its native scale if a coarser window redetects it.
            weight = span * np.sqrt(np.median(normal)) * (0.85 if support else 1.0)
            found.append((weight, record, points))
    return found


def opposite_band(points, line, other, origin, step, half, q):
    """Compare opposite lateral first hits at identical world Y/Z; no symmetry assumption."""
    frame, x0, y0, z, valid = other
    plane = (points - origin) @ frame.T
    col = np.rint((plane[:, 0] - x0) / step).astype(int)
    row = np.rint((plane[:, 1] - y0) / step).astype(int)
    u, v = np.rint(frame[:2] @ line["横断方向"]).astype(int)
    shifts = np.arange(-2 * half, 2 * half + 1)
    i = row[:, None] + v * shifts
    j = col[:, None] + u * shifts
    ok = ((i >= 0) & (i < z.shape[0]) & (j >= 0) & (j < z.shape[1])).all(1)
    i, j = i[ok], j[ok]
    ok = valid[i, j].all(1) & (abs(np.diff(z[i, j], axis=1)) < step * 2.15).all(1)
    if not ok.any():
        return dict(可比列数=0)
    profile = z[i[ok], j[ok]]
    L = half * step
    l = (profile[:, half] - profile[:, 0]) / L
    r = (profile[:, -1] - profile[:, 3 * half]) / L
    a = (l + r) * 0.5
    m = (profile[:, 3 * half] - profile[:, half]) / (2 * L)
    n = max(1, half // 2)
    m2 = (profile[:, 2 * half + n] - profile[:, 2 * half - n]) / (2 * n * step)
    angle = np.minimum(abs(np.arctan(m) - np.arctan(a)), abs(np.arctan(m2) - np.arctan(a)))
    info = {}
    if "窄跨复现" in line:
        if u:
            wave = ripples(z, valid, row, col, step, half, q.get("接续差", 0.025), q.get("剖面"))
        else:
            wave = ripples(
                z.T, valid.T, col[::-1], row[::-1], step, half, q.get("接续差", 0.025), q.get("剖面")
            )
            if wave and q.get("剖面"):
                wave["起点"] = "对侧横向以原终点为起点"
        if wave:
            info["沿带起伏"] = wave
    return dict(
        **info,
        可比列数=len(profile),
        斜率转角中位度=rounded(np.median(np.degrees(angle))),
        扣基线起伏中位mm=rounded(np.median((m - a) * 2 * L / np.hypot(1, a))),
    )


def intersection_segment(a, b, eps=1.0e-6):
    """Strict, non-coplanar intersection only. Reject edge contacts and slivers within tolerance."""
    u = np.cross(a[1] - a[0], a[2] - a[0])
    v = np.cross(b[1] - b[0], b[2] - b[0])
    x, y = np.linalg.norm(u), np.linalg.norm(v)
    if min(x, y) < 1e-14:
        return None
    u, v = u / x, v / y
    axis = np.cross(u, v)
    length = np.linalg.norm(axis)
    if length < 1e-8:
        return None
    axis /= length

    def interval(tri, distances):
        if distances.min() >= -eps or distances.max() <= eps:
            return None
        intersections = []
        for i in range(3):
            d0, d1 = distances[i - 1], distances[i]
            if d0 * d1 <= 0 and d0 != d1:
                p = tri[i - 1] + (tri[i] - tri[i - 1]) * (d0 / (d0 - d1))
                intersections.append(p)
        return np.array(intersections)

    first = interval(a, (a - b[0]) @ v)
    second = interval(b, (b - a[0]) @ u)
    if first is None or second is None:
        return None
    base = first[0]
    x = (first - base) @ axis
    y = (second - base) @ axis
    lo, hi = max(x.min(), y.min()), min(x.max(), y.max())
    if hi - lo <= eps:
        return None
    return np.array([base + lo * axis, base + hi * axis])


def self_crossings(mesh, limit=5):
    """Use Blender BVH for candidates, then independently clip each pair in float64."""
    from .live import tree

    p, f = mesh["v"], mesh["f"]
    v = p[:, np.ptp(p, axis=0).argmax()][f]
    low, high = v.min(1), v.max(1)
    cuts = np.unique(np.quantile(low, np.linspace(0, 1, 1 + int(np.ceil(len(f) / 16000)))))
    cuts = np.r_[cuts[:-1], np.inf]
    if len(cuts) == 1:
        cuts = np.r_[-np.inf, np.inf]
    tests = 0
    pairs = []
    segments = []
    for a, b in zip(cuts, cuts[1:]):
        ids = np.flatnonzero((low < b) & (high >= a))
        if not len(ids):
            continue
        points, faces = np.unique(f[ids], return_inverse=True)
        bvh = tree(dict(v=p[points], f=faces.reshape(-1, 3)))
        hits = np.asarray(bvh.overlap(bvh), dtype=np.int64).reshape(-1, 2)
        i, j = ids[hits].T
        own = (i < j) & (np.maximum(low[i], low[j]) >= a)
        for k in (0, 1, 2):
            own &= ~(f[i, k, None] == f[j]).any(1)
        for x, y in zip(i[own], j[own]):
            tests += 1
            segment = intersection_segment(p[f[x]], p[f[y]])
            if segment is not None:
                pairs.append((x, y))
                segments.append(segment)
    result = dict(
        BVH非邻接候选对=tests,
        严格相穿对=len(pairs),
        未证实对=tests - len(pairs),
        范围="全件。排除共顶点、擦边、共面及 1e-6 mm 内接触。按交段涉及的共享顶点合并区域。",
    )
    if not pairs:
        return dict(result, 区域数=0, 问题区=[])
    if len(pairs) <= 2000:
        # Scale sensitivity only, not a second exhaustive search. Re-test these pairs after rounding.
        raw = p[f[np.asarray(pairs)]]
        result["原对扰动复测"] = {
            k: sum(intersection_segment(a, b) is not None for a, b in variant)
            for k, variant in (
                ("世界毫米单精度", raw.astype("f").astype(float)),
                ("圆整到0.0001mm", np.round(raw, 4)),
                ("圆整到0.001mm", np.round(raw, 3)),
            )
        }
    points = f[np.asarray(pairs)].reshape(-1, 6)
    labels = components(len(p), points.ravel(), np.repeat(points[:, 0], 6))
    ids = labels[points[:, 0]]
    order = np.argsort(ids)
    groups = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
    lines = np.asarray(segments)
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    ranking = sorted(groups, key=lambda g: -lengths[g].sum())
    reports = []
    for i, group in enumerate(ranking[:limit], 1):
        k = group[lengths[group].argmax()]
        cloud = lines[group].reshape(-1, 3)
        reports.append(
            dict(
                编号=f"X{i}",
                相穿对数=len(group),
                累计交段mm=rounded(lengths[group].sum()),
                最长交段mm=rounded(lengths[k]),
                位置mm=rounded(lines[k].mean(0)),
                范围mm=rounded([cloud.min(0), cloud.max(0)]),
                求值三角面=[int(j) for j in pairs[k]],
            )
        )
    return dict(result, 区域数=len(groups), 问题区=reports)
