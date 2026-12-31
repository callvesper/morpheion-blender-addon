# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Coverage on fixed source vertices. Inserted vertices are interpolation, not new observations."""

from collections import Counter
import numpy as np

from .core import check
from .landform import Patch, measure, MIN_SAMPLES, MAX_SAMPLES

FACET_LIMIT_MM = 0.001


def material(net, p):
    # Same 0–2 diagonal as the loft's material mesh. Do not mix this grid with posed readback.
    owners = np.repeat(np.arange(len(net.size)), net.size - 2)
    ids = net.start[owners]
    corners = ids[:, None] + np.arange(3)
    second = np.flatnonzero(owners[1:] == owners[:-1]) + 1
    corners[second] = ids[second, None] + [0, 2, 3]
    return dict(v=p, f=net.a[corners].astype("i"), e=net.edges.astype("i"))


def support(patch, j, r, local):
    if not local:
        return patch.support(j, r, strict=True)
    # The patch already contains each original station's full fan. Never fetch
    # disconnected vertices by Euclidean distance alone.
    delta = patch.p - patch.p[j]
    nearby = np.einsum("ij,ij->i", delta, delta) < r * r
    ids = np.flatnonzero(patch.connected(j, nearby))
    check(MIN_SAMPLES <= len(ids) <= MAX_SAMPLES and not patch.bad[ids].any(), "测站邻域不足或越界")
    return ids


def probe(patch, landmarks, scales, local):
    values = {}
    missing = {}
    index = np.searchsorted(patch.ix, landmarks)
    for key, j in zip(landmarks, index):
        for i, r in enumerate(scales):
            addr = (int(key), i)
            try:
                check(
                    j < len(patch.ix) and patch.ix[j] == key and patch.sheet[j] and not patch.bad[j],
                    "原测站不在当前同侧连通区域",
                )
                ids = support(patch, j, r, local)
                row = measure(patch.p, ids, j, patch.n[j], patch.mass, r, 0.01)
                values[addr] = row["残差mm"]
            except ValueError as e:
                missing[addr] = str(e)
    return values, missing


def paired(old, new, marks, scales, local, verbose):
    p, a = probe(old, marks, scales, local)
    q, b = probe(new, marks, scales, local)
    common = p.keys() & q.keys()
    lost = sorted(b.keys() - a.keys())
    found = sorted(a.keys() - b.keys())
    out = dict(原缺测=len(a), 新缺测=len(b), 恢复=len(found), 新增缺测=len(lost), 可比=len(common))
    if common:
        out["可比残差峰值mm"] = [max(x[k] for k in common) for x in (p, q)]
    if verbose:
        out.update(
            恢复点档=found,
            新增缺测点档=lost,
            原缺测原因=dict(Counter(a.values())),
            新缺测原因=dict(Counter(b.values())),
            新缺测点档=sorted(b),
        )
    return out


def compare(draft, zones, verbose=False):
    check(type(zones) is list and 1 <= len(zones) <= 12, "测区给 1–12 组定位和半径")
    a = material(draft.original, draft.coarse)
    b = material(draft.net, draft.fine)
    results = []
    for spec in zones:
        check(type(spec) is dict and set(spec) == {"定位", "半径"}, "测区只接受原网定位与半径")
        k, r = spec["定位"], spec["半径"]
        old, new = Patch(a, k, r), Patch(b, k, r)
        ids, _ = old.stations(39)
        marks = old.ix[ids]
        scales = old.scales(39)
        item = dict(定位=k, 原测站数=len(marks), 尺度mm=scales, 项数=3 * len(marks))
        for label, local in [("原窗口", False), ("逐站沿面", True)]:
            item[label] = paired(old, new, marks, scales, local, verbose)
        if verbose:
            item["测站点号"] = marks.tolist()
        results.append(item)
    return results


def changed(p, f, q, g):
    """Keep all unmatched triangles and all common triangles with a moved vertex."""

    def keys(t):
        a, b, c = np.sort(t.astype(np.int64), axis=1).T
        return (a * 250000 + b) * 250000 + c

    _, a, b = np.intersect1d(keys(f), keys(g), return_indices=True, assume_unique=True)
    same = np.all(p == q[: len(p)], axis=1)[f[a]].all(1)
    left = np.ones(len(f), bool)
    right = np.ones(len(g), bool)
    left[a[same]] = False
    right[b[same]] = False
    return f[left], g[right]


def compare_facets(p, f, q, g, *, samples_out=None):
    """Only search the changed patches. Nearby unchanged layers cannot hide a gap."""
    from .live import tree

    a, b = changed(p, f, q, g)
    if not len(a) and not len(b):
        return dict(原三角面=0, 现三角面=0, 各向采样=[0, 0], 双向峰差mm=0.0, 双向均方根mm=0.0)
    check(len(a) and len(b), "改面两端无法配对")
    origin = p[a[0, 0]]
    p = p - origin
    q = q - origin

    def samples(x, t, y, s):
        ids, idx = np.unique(s.ravel(), return_inverse=True)
        reference = tree(dict(v=y[ids], f=idx.reshape(-1, 3)))
        pick = np.linspace(0, len(t) - 1, min(len(t), 12000), dtype=int)
        tri = t[pick]
        v = x[tri]
        vertex_ids = np.unique(tri)
        vertices = x[vertex_ids]
        edge = np.unique(
            np.sort(np.stack((tri, np.roll(tri, 1, axis=1)), axis=2).reshape(-1, 2), axis=1), axis=0
        )
        points = np.vstack((vertices, x[edge].mean(1), v.mean(1)))
        distances = np.fromiter((reference.find_nearest(tuple(r))[3] for r in points), float)
        check(np.isfinite(distances).all(), "改面距离存在缺测")
        if samples_out is not None:
            # Keep an actual corner address for each sample so a nearby
            # disconnected surface cannot become the entry point to the ROI.
            center = v.mean(1)
            nearest = np.linalg.norm(v - center[:, None, :], axis=2).argmin(1)
            corners = tri[np.arange(len(tri)), nearest]
            samples_out.append((points + origin, distances, np.r_[vertex_ids, edge[:, 0], corners]))
        return distances, points[distances.argmax()] + origin

    u, x = samples(p, a, q, b)
    v, y = samples(q, b, p, a)
    r = np.r_[u, v]
    return dict(
        原三角面=len(a),
        现三角面=len(b),
        各向采样=[len(u), len(v)],
        双向峰差mm=float(r.max()),
        双向均方根mm=round(float(np.sqrt(np.mean(r * r))), 9),
        峰位mm=(x if u.max() >= v.max() else y).round(6).tolist(),
        全部改面取样=max(len(a), len(b)) <= 12000,
    )


def failures_at(row, surface, normal, error=0.0):
    failures = []
    if row["保留点峰差mm"] > 0.001 or row["映射峰差mm"] > 0.001 + error:
        failures.append(dict(名称=row["名称"], 原因="映射求值差超过容差"))
    if row.get("保护点求值差mm", 0) > 0.001:
        failures.append(dict(名称=row["名称"], 原因="保护点实际求值不符"))
    if surface is not None and row["双向峰差mm"] > surface:
        failures.append(dict(名称=row["名称"], 原因="表面采样超过形差上限"))
    if normal is not None and (row["法向缺测"] or max(row["旧点法向差度"], row["新点法向差度"]) > normal):
        failures.append(dict(名称=row["名称"], 原因="点法向缺测或超过上限", 峰点=row["法向峰点"]))
    return failures
