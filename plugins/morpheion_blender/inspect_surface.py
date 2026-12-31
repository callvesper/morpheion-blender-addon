# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Intrinsic surface inspection in mm. No Blender, file, landmark or camera dependency.

Fit a quadratic Monge patch plus a possible V-shaped hinge through each sample.
Only connected vertices may support the local fit. Repeat with one more ring.
"""

import hashlib
import numpy as np
from .continuity import thresholds
from .core import check, components, edge_key, edge_runs

LIMIT = float(thresholds({})[1])
DIRECTIONS = np.arange(12) * np.pi / 12
AXES = np.stack((np.cos(DIRECTIONS), np.sin(DIRECTIONS)))
CAP = 14


def mask(n, values):
    if values is None:
        return np.zeros(n, bool)
    out = np.asarray(values)
    check(out.shape == (n,) and out.dtype == bool, "遮挡和保护需逐点布尔掩码")
    return out


def fingerprint(p, f, protected, occluded, conditions):
    digest = hashlib.sha256(f"hinge-v3:{LIMIT}:{len(p)}:{len(f)}".encode())
    digest.update(conditions.encode())
    for a, t in ((p, "<f8"), (f, "<i4"), (protected, "?"), (occluded, "?")):
        digest.update(np.ascontiguousarray(a, dtype=t))
    return digest.hexdigest()[:20]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-16)


def graph(p, f, *, cap=CAP):
    check(type(cap) is int and 3 <= cap <= 32, "邻接上限应为 3–32")
    n = len(p)
    check(
        p.ndim == 2 and p.shape[1] == 3 and 0 < n <= 500000 and np.isfinite(p).all(),
        "点坐标需为有限毫米三元组，至多 50 万点",
    )
    check(
        f.ndim == 2
        and f.shape[1] == 3
        and 0 < len(f) <= 1000000
        and f.dtype.kind in "iu"
        and f.min() >= 0
        and f.max() < n,
        "三角面索引无效或超过 100 万面",
    )
    i, j = f.ravel().astype(np.int64), f[:, [1, 2, 0]].ravel().astype(np.int64)
    keys = edge_key(i, j, n)
    order, start, count = edge_runs(keys)
    values = keys[order[start]]
    edges = np.stack((values // n, values % n), 1)
    a, b, c = p[f].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    degenerate = np.linalg.norm(normals, axis=1) < 1e-12
    vn = np.zeros_like(p)
    for col in f.T:
        np.add.at(vn, col, normals)
    paired = start[count == 2]
    bad_winding = i[order[paired]] == i[order[paired + 1]]
    bad = np.zeros(n, bool)
    bad[edges[count != 2]] = True
    bad[edges[count == 2][bad_winding]] = True
    bad[f[degenerate]] = True
    bad |= np.linalg.norm(vn, axis=1) < 1e-12
    src, dst = edges.T
    u, v = np.r_[src, dst], np.r_[dst, src]
    degree = np.bincount(u, minlength=n)
    bad |= (degree > cap) | (degree < 3)
    if cap > CAP:
        # Before admitting unusual valences, require exactly one cycle
        # around each interior vertex. Two sheets may share only a vertex.
        twin = np.full(len(i), -1, int)
        one, other = order[paired], order[paired + 1]
        twin[one], twin[other] = other, one
        start_edge = np.full(n, -1, int)
        start_edge[i] = np.arange(len(i))
        at = start_edge.copy()
        live = ~bad
        for count_seen in range(1, min(cap, int(degree.max())) + 1):
            ids = np.flatnonzero(live)
            if not len(ids):
                break
            crossed = twin[at[ids]]
            at[ids] = (crossed // 3) * 3 + (crossed + 1) % 3
            done = (at[ids] == start_edge[ids]) | (crossed < 0)
            bad[ids] |= (crossed < 0) | (done != (degree[ids] == count_seen))
            live[ids] &= ~done & ~bad[ids]
    idx = u.argsort()
    step = np.arange(len(idx)) - np.repeat(np.cumsum(degree) - degree, degree)
    ok = step < cap
    nbr = np.full((n + 1, min(cap, int(degree.max()))), n, np.int32)
    nbr[u[idx[ok]], step[ok]] = v[idx[ok]]
    stats = dict(
        开口边=int((count == 1).sum()),
        多面共边=int((count > 2).sum()),
        同向共边=int(bad_winding.sum()),
        退化面=int(degenerate.sum()),
        孤点=int((degree == 0).sum()),
    )
    return edges, nbr, unit(vn), bad, stats


def ring(nbr, prev, centers):
    # Sentinel n has only sentinel neighbours. Never borrow points across a seam.
    n = len(nbr) - 1
    ids = np.column_stack((prev, nbr[prev].reshape(len(prev), -1)))
    ids.sort(axis=1)
    keep = (ids != n) & (ids != centers[:, None])
    keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    cap = int(keep.sum(1).max(initial=0))
    out = np.full((len(ids), cap), n, np.int32)
    i, j = np.nonzero(keep)
    counts = keep.sum(1)
    out[i, np.arange(len(i)) - np.repeat(np.cumsum(counts) - counts, counts)] = ids[i, j]
    return out


def fit(p, ids, near, normal, reference):
    """Residualize both height and hinge regressors against the same smooth patch."""
    n = len(p)
    keep = near != n
    q = p[np.where(keep, near, ids[:, None])] - p[ids, None]
    # Use one material edge for both rings. A world-axis basis changes the
    # sampled directions even when the object undergoes a rigid rotation.
    t = unit(np.cross(normal, reference))
    b = np.cross(normal, t)
    frame = np.stack((t, b, normal), 2)
    xyh = q @ frame
    reach = np.linalg.norm(xyh[:, :, :2], axis=2).max(1)
    scale = np.maximum(reach, 1e-12)
    x, y, z = (xyh / scale[:, None, None]).transpose(2, 0, 1)
    design = np.stack((x, y, x * x, x * y, y * y), axis=2)
    # The centre is the origin, so a smooth fit has no constant term.
    gram = design.transpose(0, 2, 1) @ design
    eig = np.linalg.eigvalsh(gram)
    good = (keep.sum(1) >= 10) & (eig[:, 0] > 1e-6 * eig[:, -1]) & (reach > 1e-8)
    gram[~good] = np.eye(5)
    basis = np.abs(xyh[:, :, :2] @ AXES) / scale[:, None, None]
    targets = np.concatenate((z[:, :, None], (z*z)[:, :, None], basis), axis=2)
    coef = np.linalg.solve(gram, design.transpose(0, 2, 1) @ targets)
    residual = targets - design @ coef
    height, square, hinge = residual[:, :, 0], residual[:, :, 1], residual[:, :, 2:]
    # A circle satisfies z = k*(x²+z²)/2 exactly. On a cylinder a graph
    # quadratic alone leaves a fourth-order term which looks like a crease.
    # Remove the normal-square term only for a consistent local conic.
    # Unbounded fits can otherwise explain away a true V as a tiny circle.
    squared = np.sum(square*square,axis=1)
    factor = np.sum(square*height,axis=1)/np.maximum(squared,1.e-20)
    adjusted = coef[:,:,0]-factor[:,None]*coef[:,:,1]
    trace = adjusted[:,2]+adjusted[:,4]
    split = np.hypot(adjusted[:,2]-adjusted[:,4],adjusted[:,3])
    dominant = (trace+np.copysign(split,trace))*.5
    usable = (squared>1.e-17)&(factor*dominant>0)&(abs(factor)<=2.2*abs(dominant))&(abs(2*factor)*np.max(abs(z),axis=1)<=1.9)
    height=height-np.where(usable,factor,0.)[:,None]*square
    norm = np.einsum("ijk,ijk->ik", hinge, hinge)
    product = np.einsum("ij,ijk->ik", height, hinge)
    score = np.where(norm > 1.0e-5, product**2 / np.maximum(norm, 1.0e-12), -1.0)
    k = score.argmax(1)
    rows = np.arange(len(ids))
    good &= score[rows, k] >= 0
    slope = product[rows, k] / np.maximum(norm[rows, k], 1e-12)
    angle = 2 * np.degrees(np.arctan(slope))
    direction = t * AXES[0, k, None] + b * AXES[1, k, None]
    curvature = np.where(usable,trace,coef[:, 2, 0] + coef[:, 4, 0]) / scale
    return good, angle, direction, curvature, reach


def scan(p, f, *, protected=None, occluded=None, fields=False, conditions=""):
    p, f = np.asarray(p, float), np.asarray(f)
    edges, nbr, vn, bad, stats = graph(p, f)
    n = len(p)
    locked, hidden = mask(n, protected), mask(n, occluded)
    key = fingerprint(p, f, locked, hidden, conditions)
    blocked = locked | hidden | bad
    extended = np.r_[blocked, False]
    eligible = np.flatnonzero(~blocked & ~extended[nbr[:-1]].any(1))
    angles = np.zeros((n, 2))
    reach = np.zeros_like(angles)
    directions = np.zeros((n, 3))
    curvature = np.zeros(n)
    valid = np.zeros(n, bool)
    for lo in range(0, len(eligible), 1024):
        ids = eligible[lo : lo + 1024]
        near = nbr[ids]
        reference=p[near.min(1)]-p[ids]
        tests = []
        for col in (0, 1):
            near = ring(nbr, near, ids)
            # Use the available connected disk, with a full two-ring minimum.
            ok = ~extended[near].any(1)
            if not near.shape[1]:
                break
            good, a, d, c, r = fit(p, ids, near, vn[ids], reference)
            tests.append(ok & good)
            angles[ids, col] = a
            reach[ids, col] = r
            if col == 0:
                directions[ids] = d
                curvature[ids] = c
            else:
                use = abs(a) > abs(angles[ids, 0])
                directions[ids[use]] = d[use]
        if len(tests) == 2:
            valid[ids] = tests[0] & tests[1]
    peak = np.abs(angles).max(1)
    hit = (peak > LIMIT) & valid
    # Keep all single-scale warnings. Subtract leading O(h²) smooth variation
    # only in the separate, higher-confidence list.
    ratio = (reach[:, 1] / np.maximum(reach[:, 0], 1.0e-10)) ** 2
    intercept = (ratio * angles[:, 0] - angles[:, 1]) / np.maximum(ratio - 1.0, 1.0e-10)
    confidence = np.minimum(abs(intercept), abs(angles).min(1))
    stable = (
        (confidence > LIMIT) & (angles.prod(1) > 0) & (angles[:, 0] * intercept > 0) & (ratio > 1.05) & hit
    )
    coverage = dict(
        已测无超限=int((valid & ~hit).sum()),
        超限=int(hit.sum()),
        保护=int(locked.sum()),
        遮挡=int((hidden & ~locked).sum()),
        采样不足=int((~valid & ~hidden & ~locked).sum()),
    )
    result = dict(
        版本=key, 覆盖=coverage, 拓扑=stats, 阈值度=LIMIT, 候选=[], 两档一致点数=int(stable.sum())
    )
    active = edges[hit[edges].all(1)]
    labels = components(n, *active.T)
    loc = np.flatnonzero(hit)
    if len(loc):
        loc = loc[np.argsort(labels[loc])]
        chunks = np.split(loc, np.flatnonzero(np.diff(labels[loc])) + 1)
        for group in sorted(chunks, key=lambda g: (-peak[g].max(), int(g.min()))):
            k = int(group[np.argmax(peak[group])])
            row = dict(
                编号="J" + str(len(result["候选"]) + 1),
                点=k,
                点数=len(group),
                位置mm=p[k].round(6).tolist(),
                横向=directions[k].round(6).tolist(),
                两档折角度=angles[k].round(6).tolist(),
                跨度半径mm=reach[k].round(6).tolist(),
                两档一致点=int(stable[group].sum()),
                需分档复核点=int((~stable[group]).sum()),
                范围mm=np.array([p[group].min(0), p[group].max(0)]).round(5).tolist(),
            )
            result["候选"].append(row)
    if fields:
        return result, dict(
            valid=valid,
            angles=angles,
            normal=vn,
            curvature=curvature,
            direction=directions,
            edge=edges,
            reach=reach,
            protected=locked,
            occluded=hidden,
            stable=stable,
        )
    return result


def condition_key(regions, view):
    from . import json_io as json

    return json.dumps(
        [view, [[float(x) for x in ball] for ball in regions]], allow_nan=False, separators=(",", ":")
    )


def restrictions(p, f, regions=(), view=None):
    """World-mm exclusion balls, plus optional self-occlusion along an axis."""
    from .routes import vec
    from .projection import visible

    check(type(regions) in (list, tuple) and len(regions) <= 64, "保护球至多 64 个")
    locked = np.zeros(len(p), bool)
    hidden = np.zeros(len(p), bool)
    for region in regions:
        x, y, z, r = vec(region, 4, 1e6, "保护球")
        check(r > 0, "保护球半径应为正")
        locked |= np.linalg.norm(p - [x, y, z], axis=1) <= r
    if view is not None:
        check(view in ("X", "Y", "Z", "-X", "-Y", "-Z"), "视向为 ±X、±Y、±Z")
        axis = "XYZ".index(view[-1])
        xyz = p[:, [i for i in range(3) if i != axis] + [axis]].copy()
        if view[0] == "-":
            xyz[:, 2] *= -1
        hidden = ~visible(xyz, f, np.arange(len(p)))
    return locked, hidden


def brief(report, count=3):
    rows = report["候选"]
    r = dict(
        版本=report["版本"], 覆盖=report["覆盖"], 候选数=len(rows), 两档一致点数=report["两档一致点数"]
    )
    if any(report["拓扑"].values()):
        r["拓扑"] = report["拓扑"]
    if rows:
        r["峰"] = [[v["编号"], v["点"], *np.round(v["两档折角度"], 3).tolist()] for v in rows[:count]]
        r["档冲突区"] = sum(bool(v["需分档复核点"]) for v in rows)
    return r


def issue(report, token):
    key, sep, name = token.partition("/")
    check(sep and key == report["版本"], "版本与当前求值网格或条件不符，请重新诊断")
    for item in report["候选"]:
        if item["编号"] == name:
            return item
    raise ValueError("找不到该版本的编号")


def compare_poses(before,after):
    """Compare corresponding evaluated vertices; topology changes have no implicit mapping."""
    p,f,ids,a=before
    q,g,other,b=after
    if p.shape!=q.shape or ids!=other:
        return dict(可比=False,原因="点数或多边形接线变化，不能沿用点号")
    ok=a["valid"]&b["valid"]
    old=np.max(abs(a["angles"]),axis=1)
    new=np.max(abs(b["angles"]),axis=1)
    rising=ok & (old<=LIMIT)&(new>LIMIT)
    output=dict(可比点=int(ok.sum()),新增缺测=int((a["valid"]&~b["valid"]).sum()),
                新增超限=int(rising.sum()),回落=int((ok&(old>LIMIT)&(new<=LIMIT)).sum()),
                两档一致新增=int((ok&~a["stable"]&b["stable"]).sum()),分面相同=bool(np.array_equal(f,g)))
    if rising.any():
        ii=np.flatnonzero(rising)
        k=int(ii[np.argmax(new[ii]-old[ii])])
        output.update(新增峰点=k,峰位mm=q[k].round(5).tolist(),同点前后度=np.round([old[k],new[k]],5).tolist())
    return output
