# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Target a local second fundamental form on one connected evaluated surface, in millimetres."""

import numpy as np

from . import depth, continuity
from .core import check
from .forms import edited
from .surface import hinges, mesh_key
from .depth import unit, rounded


def design(xy, coef=None):
    return depth.polynomial(xy, 4 if coef is not None and len(coef) == 15 else 2)


def jet(p, scale, robust=False):
    """Quadratic height in an orthonormal frame, z positive inward. Test spatial support first."""
    if len(p) < 10:
        return None
    uv = p[:, :2] / scale
    sectors = np.floor((np.arctan2(uv[:, 1], uv[:, 0]) + np.pi) * (4 / np.pi)).astype(int) % 8
    if np.unique(sectors).size < 8:
        return None
    a = design(uv)
    if np.linalg.cond(a) > 120:
        return None
    if robust:
        c, residual, evidence = depth.reference_fit(uv, p[:, 2])
    else:
        c = np.linalg.lstsq(a, p[:, 2], rcond=None)[0]
        residual = p[:, 2] - a @ c
        evidence = dict(阶数=2)
    c[1:3] /= scale
    c[3:6] /= scale**2
    c[6:10] /= scale**3
    c[10:] /= scale**4
    return c, float(np.percentile(abs(residual), 95)), evidence


def metric(g):
    length = np.sqrt(1 + g @ g)
    root = np.eye(2) + np.outer(g, g) / (1 + length)
    return length, root


def shape(c):
    """Symmetric representation of the shape operator in an orthonormal tangent basis."""
    length, root = metric(c[1:3])
    inv = np.linalg.inv(root)
    h = np.array([[c[3], c[4]], [c[4], c[5]]])
    return inv @ h @ inv / length


def describe(fit, frame):
    c, p95, evidence = fit
    k = shape(c)
    g = c[1:3]
    _, root = metric(g)
    axes = np.linalg.solve(root, frame[:2] + g[:, None] * frame[2])
    eigen, dirs = np.linalg.eigh(k)
    return dict(
        **evidence,
        曲率每mm=rounded([k[0, 0], k[1, 1], k[0, 1]]),
        主曲率每mm=rounded(eigen),
        横纵轴=rounded(axes),
        主方向=rounded(dirs.T @ axes) if np.ptp(eigen) > 1e-5 else None,
        拟合法线=rounded(unit(g @ frame[:2] - frame[2])),
        拟合残差P95mm=rounded(p95),
    )


def requested(current, goal, tri, weights, outward):
    k = (
        np.eye(2) * goal
        if type(goal) in (float, int)
        else np.array(
            [[goal[0], goal[2] if len(goal) == 3 else 0], [goal[2] if len(goal) == 3 else 0, goal[1]]]
        )
    )
    coef = current.copy()
    length, root = metric(coef[1:3])
    h = length * root @ k @ root
    coef[3:] = [h[0, 0], h[0, 1], h[1, 1]]
    # Preserve the actual barycentric hit, even when it falls between vertices.
    coef[0] = 0.0
    coef[0] = -outward - weights @ (design(tri[:, :2]) @ coef)
    return coef


def cut_radius(coords, tri):
    """Projected distance to the closest open, excluded or non-manifold edge."""
    e = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    pairs, num = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    if np.all(num == 2):
        return np.inf
    a, b = coords[pairs[num != 2], :2].transpose(1, 0, 2)
    vec = b - a
    t = np.clip(-(a * vec).sum(1) / np.maximum((vec * vec).sum(1), 1e-16), 0, 1)
    return np.linalg.norm(a + t[:, None] * vec, axis=1).min()


def site(mesh, q):
    p, f = mesh["v"], mesh["f"]
    point, face, view, locator = depth.locate(mesh, q)
    _, normal = depth.normal_at(p, f, face, point, view)
    frame = depth.basis(-normal)
    if "横向" in q:
        u = unit(q["横向"])
        check(abs(u @ normal) < 0.995, "横向几乎平行表面法线，无法确定切向")
        frame[0] = unit(u - normal * (u @ normal))
        frame[1] = np.cross(frame[0], frame[2])
    coords = (p - point) @ frame.T
    radius = q["半径"]
    faces = depth.island(coords, f, face, radius)
    tri = f[faces]
    ids = np.unique(tri)
    dist = np.full(len(p), np.inf)
    dist[ids] = np.linalg.norm(coords[ids, :2], axis=1)
    local = ids[dist[ids] < radius]
    candidates = [q["拟合半径"]] if "拟合半径" in q else [radius * t for t in (0.28, 0.36, 0.42, 0.5)]
    for inner in candidates:
        core = ids[dist[ids] <= inner + 1e-8]
        center = jet(coords[core], inner)
        if center is not None:
            break
    check(center is not None, "中心同片顶点或方向覆盖不足，请加大半径或提高网格密度")
    annulus = ids[(dist[ids] >= radius * 0.62) & (dist[ids] <= radius)]
    ring = jet(coords[annulus], radius, True)
    out = dict(
        测点mm=rounded(point),
        求值三角面=face,
        半径mm=radius,
        拟合半径mm=rounded(inner),
        中心顶点=len(core),
        邻环顶点=len(annulus),
        原形=describe(center, frame),
        邻域=describe(ring, frame) if ring else None,
        口径="单位 1/mm，凸正凹负。曲率依次为横、纵、混合项。固定同片顶点和拟合半径，中心外移为正。",
        **locator,
    )
    return point, frame, coords, tri, dist, local, core, inner, center, ring, out


def recheck(c, tri, radius, inner, q):
    # Independent measurement of the actual interpolated sheet, not the solver's vertex constraints.
    s = np.linspace(-radius, radius, 49)
    z, multi = depth.raster(c, tri, s)
    x, y = np.meshgrid(s, s)
    valid = np.hypot(x, y) <= radius + 1e-8
    check(not multi[valid].any() and np.isfinite(z[valid]).all(), "过渡区有多层折返或缺面，无法建面")
    z[~valid] = np.nan
    grid = continuity.scan(z, radius / 24, q, half=5)
    w = np.hypot(x, y) <= inner * 0.90
    independent = jet(np.stack([x[w], y[w], z[w]], 1), inner)
    k = shape(independent[0]) if independent is not None else None

    def values(region):
        mask = region & (grid["count"] > 0)
        if not mask.any():
            return None
        peak = np.unravel_index(np.where(mask, grid["score"], -1).argmax(), mask.shape)
        return dict(
            超限点=int((grid["score"][mask] > 1).sum()),
            可测点=int(mask.sum()),
            峰位置uvmm=rounded([x[peak], y[peak]]),
            峰值=continuity.metrics(grid["delta"][mask].max(0)),
        )

    return dict(
        表面采样曲率每mm=rounded([k[0, 0], k[1, 1], k[0, 1]]) if k is not None else None,
        中心=values(w),
        过渡=values(valid & ~w),
    )


def transition(coords, ids, dist, inner, radius, first, target):
    """Compare a quintic weight to a direct Hermite extension of the change in the fitted jet."""
    u = coords[ids, :2]
    r = dist[ids]
    width = radius - inner
    t = np.clip((r - inner) / width, 0, 1)
    w0 = (1 - t) ** 3 * (1 + 3 * t + 6 * t * t)
    w1 = t * (1 - t) ** 3 * (1 + 3 * t)
    w2 = t * t * (1 - t) ** 3 / 2
    a = design(u)
    change = (design(u, target) @ target - coords[ids, 2]) * w0
    yield "五次渐退", change
    # Match height, slope and curvature at both ends along each ray. Keep non-quadratic
    # detail in the annulus under the original taper. No influence outside the requested radius.
    b = target[:6] - first
    linear = (a[:, 1:3] @ b[1:3]) / np.maximum(r, 1e-12)
    quad = (a[:, 3:] @ b[3:]) / np.maximum(r**2, 1e-12)
    extra = (w0 * (inner - r) + width * w1) * linear
    extra += (w0 * (inner**2 - r**2) + 2 * width * inner * w1 + 2 * width**2 * w2) * quad
    if np.max(abs(extra[r > inner]), initial=0) > 1e-8:
        yield "五次接弧", change + np.where(r > inner, extra, 0)


def cost(before, after, delta, issues, q):
    """Score the same transition and the same edge pairs. The centre goal is an equality constraint."""
    if not before["过渡"] or not after["过渡"]:
        return np.inf
    diff = [
        (after["过渡"]["峰值"][k] - before["过渡"]["峰值"][k]) / a
        for k, a in zip(continuity.METRICS, continuity.thresholds(q))
    ]
    rise = max([0] + [v["最大增角度"] for v in issues.values()])
    return max(max(diff), 0) + rise / 3 + 0.05 * float(np.max(abs(delta)))


def swept_contacts(coords, after, f, radius):
    """Count moving vertices whose normal segments hit a stationary layer of this object."""
    moving = abs(coords[:, 2] - after[:, 2]) > 1e-7
    active = np.flatnonzero(moving)
    if not len(active):
        return 0
    fixed = f[~moving[f].any(1)]
    fixed = fixed[depth.bounds(coords, fixed, radius)]
    if not len(fixed):
        return 0
    triangles = coords[fixed]
    low, high = triangles.min(1), triangles.max(1)
    ids = active[np.argsort(coords[active, 1])]
    contacts = 0
    for start in range(0, len(ids), 128):
        ix = ids[start : start + 128]
        x, y, z = coords[ix].T
        first = np.minimum(z, after[ix, 2]) - 1e-7
        last = np.maximum(z, after[ix, 2]) + 1e-7
        candidates = np.flatnonzero(
            (low[:, 1] <= y[-1] + 1e-7)
            & (high[:, 1] >= y[0] - 1e-7)
            & (low[:, 2] <= last.max())
            & (high[:, 2] >= first.min())
        )
        hits = np.zeros(len(ix), bool)
        for j in range(0, len(candidates), 1024):
            valid, w = depth.faces_at(triangles[candidates[j : j + 1024]], x, y)
            hits |= (valid & (w >= first) & (w <= last)).any(0)
        contacts += int(hits.sum())
    return contacts


def rebuild(mesh, q):
    """Return a pure array trial plus guards. No scene mutations and no topology change."""
    p, f = mesh["v"], mesh["f"]
    signature = mesh_key(mesh)
    check(len(p) > 0 and len(f) > 0 and np.isfinite(p).all(), "曲率工具需要有效三角网格")
    check(q.get("网格指纹", signature) == signature, "网格指纹已变，重测后再建面")
    point, frame, coords, tri, dist, ids, core, inner, center, ring, out = site(mesh, q)
    out.update(网格指纹=signature)
    if "目标曲率" not in q:
        return out, p
    radius = q["半径"]
    face = f[out["求值三角面"]]
    original = coords[face]
    check(cut_radius(coords, tri) >= radius - 1e-6, "过渡区触及开口、锐折或非流形边，请缩小半径")
    check(dist[face].max() <= inner + 1e-6, "定位三角面太大，拟合中心未完全覆盖")
    weights = np.linalg.solve(np.vstack((original[:, :2].T, np.ones(3))), [0, 0, 1])
    check(weights.min() > -1e-5, "定位不在当前三角面")
    target = q["目标曲率"]
    if target == "邻域":
        check(ring is not None, "外围同片顶点或方向不足，无法从邻域建立曲面")
        coef = ring[0]
    else:
        coef = requested(center[0], target, original, weights, q.get("外移", 0))
    before = recheck(coords, tri, radius, inner, q)
    pins = q.get("保护", [])
    check(all(0 <= i < len(p) for i in pins), "保护点号越界")
    trials = []
    failed = []
    for name, delta in transition(coords, ids, dist, inner, radius, center[0], coef):
        if not np.isfinite(delta).all() or np.max(abs(delta)) > 3.000001:
            failed.append("试修超过 3 mm，请减小目标或缩小范围")
            continue
        moved = p.copy()
        moved[ids] += delta[:, None] * frame[2]
        if pins:
            if np.max(np.linalg.norm(moved[pins] - p[pins], axis=1)) >= 1e-7:
                failed.append("建面会移动保护点，请缩小范围或改定位")
                continue
            moved[pins] = p[pins]
        guards = edited(mesh, moved)
        if guards.get("翻面或垂直"):
            failed.append("试形产生翻面，请减小目标")
            continue
        after = (moved - point) @ frame.T
        contacts = swept_contacts(coords, after, f, radius)
        if contacts:
            failed.append(f"试修有 {contacts} 个点将穿过同件静止面，请减小位移")
            continue
        post = recheck(after, tri, radius, inner, q)
        review = hinges(p, moved, f, dist, inner, radius)
        score = cost(before, post, delta, review, q)
        if not np.isfinite(score):
            failed.append("无法独立复测过渡区")
            continue
        trials.append((score, name, moved, post, review, guards))
    check(trials, "；".join(dict.fromkeys(failed)))
    score, name, moved, post, review, guards = min(trials, key=lambda row: row[0])
    out.update(
        过渡方式=name,
        顶点扫过同件静止面=0,
        同范围比较=[
            dict(
                方式=n,
                过渡峰值=s["过渡"]["峰值"],
                最大增角度=max((v["最大增角度"] for v in b.values()), default=None),
            )
            for _, n, _, s, b, _ in trials
        ],
    )
    after = (moved - point) @ frame.T
    actual = jet(after[core], inner)
    check(actual is not None, "试形后无法拟合")
    if len(coef) > 6:
        # A quartic baseline has varying curvature. Compare to its predicted finite-window jet.
        patch = coords[core].copy()
        patch[:, 2] = design(patch[:, :2], coef) @ coef
        desired = jet(patch, inner)[0]
    else:
        desired = coef
    goal = shape(desired)
    error = float(abs(shape(actual[0]) - goal).max())
    check(error <= 1e-5, "拟合没有达到目标曲率")
    moved_hit = weights @ moved[face]
    shift = -(moved_hit - point) @ frame[2]
    if target != "邻域":
        check(abs(shift - q.get("外移", 0)) < 1e-6, "测点位移未达标")
    out.update(
        目标曲率每mm=rounded([goal[0, 0], goal[1, 1], goal[0, 1]]),
        试形=describe(actual, frame),
        最大曲率误差每mm=round(error, 10),
        新测点mm=rounded(moved_hit),
        中心外移mm=rounded(shift),
        保护点=pins,
        同边复核=review,
        半径外最大位移mm=rounded(
            np.linalg.norm(moved[dist >= radius] - p[dist >= radius], axis=1).max(initial=0)
        ),
        **guards,
    )
    check(not out.get("翻面或垂直"), "试形产生翻面，请减小目标")
    out["前后复测"] = [before, post]
    warnings = []
    area = out.get("面积倍率", [1, 1])
    if area[0] < 0.7 or area[1] > 1.35:
        warnings.append("三角形面积变化超出预筛范围")
    if any(v["最大增角度"] > 3 for v in out["同边复核"].values()):
        warnings.append("同边增角超过 3°，需复查过渡")
    before, post = [s["过渡"] for s in out["前后复测"]]
    if (
        before
        and post
        and any(
            post["峰值"][k] > max(a, 1.2 * before["峰值"][k])
            for k, a in zip(continuity.METRICS, continuity.thresholds(q))
        )
    ):
        warnings.append("过渡区出现增强的截线峰值，换半径复核")
    if warnings:
        out["提示"] = warnings
    return out, moved
