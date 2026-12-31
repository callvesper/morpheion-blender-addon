# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Finite orthographic gap tests and local linear constraints on actual material strips."""

import numpy as np
from .core import check
from .routes import vec, number
from .quad_relief import compliance


def edges(group):
    return np.vstack(
        (
            np.column_stack((group[:, :-1].ravel(), group[:, 1:].ravel())),
            np.column_stack((group[:-1, :].ravel(), group[1:, :].ravel())),
        )
    )


def sample(edge, x, z, u, sign):
    lo = x[edge].min(axis=1)
    hi = x[edge].max(axis=1)
    first = np.searchsorted(u, lo)
    last = np.searchsorted(u, hi, "right")
    length = last - first
    length[hi - lo < 1.0e-10] = 0
    check(int(length.sum()) <= 500000, "剖线投影重叠次数过多")
    col0 = np.repeat(first, length)
    row = np.repeat(np.arange(len(edge)), length)
    col = col0 + np.arange(len(row)) - np.repeat(length.cumsum() - length, length)
    indices = edge[row]
    a, b = indices.T
    t = (u[col] - x[a]) / (x[b] - x[a])
    v = (z[a] + t * (z[b] - z[a])) * sign
    peak = np.full(len(u), -np.inf)
    np.maximum.at(peak, col, v)
    choice = np.full(len(u), -1, dtype=int)
    which = np.flatnonzero(v == peak[col])
    choice[col[which]] = which
    check((choice >= 0).all(), "上下片未完全覆盖测线，拒绝补值")
    return peak * sign, indices[choice], np.column_stack([1 - t[choice], t[choice]])


def aperture(p, groups, yaw, pitch, step=0.05, skip=0.2):
    t, s = np.deg2rad([yaw, pitch])
    x = p[:, 0] * np.cos(t) - p[:, 1] * np.sin(t)
    v = p[:, 2] + np.tan(s) * (p[:, 0] * np.sin(t) + p[:, 1] * np.cos(t))
    central = x[groups[0][2]]
    width = float(np.ptp(central)) - 2 * skip
    check(2 * step < width <= step * 8192, "剖线过窄或超过 8192 列")
    u = np.arange(central.min() + skip, central.max() - skip, step)
    z, a, f = sample(edges(groups[0]), x, v, u, 1.0)
    y, b, g = sample(edges(groups[1]), x, v, u, -1.0)
    # Positive is open. y and z above have the same vertical weight.
    return y - z, np.column_stack((a, b)), np.column_stack((f, -g)), u


def cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def candidates(x, a, b, limit):
    low, high = x[b].min(1), x[b].max(1)
    for i in range(0, len(a), 64):
        group = a[i : i + 64]
        left, right = x[group].min(1), x[group].max(1)
        m = np.ones((len(group), len(b)), bool)
        for j in (0, 1, 2):
            add = 0 if j != 2 else 2.1 * limit
            m &= (left[:, None, j] <= high[None, :, j] + add) & (right[:, None, j] >= low[None, :, j] - add)
        lo, hi = np.where(m)
        ok = ~(group[lo, :, None] == b[hi, None, :]).any(axis=(1, 2))
        if ok.any():
            yield group[lo[ok]], b[hi[ok]]


def obstacles(x, tr, mutable, limit=0.02, tolerance=0.0005):
    # Intersections between two projected triangles can only occur at
    # projected vertices or segment crossings. Retain both orders.
    edges = np.unique(np.sort(np.concatenate([tr[:, [j, (j + 1) % 3]] for j in range(3)]), axis=1), axis=0)
    nodes = np.unique(tr)[:, None]
    groups = []

    def keep(ids, weights):
        diff = (x[ids, 2] * weights).sum(1)
        ok = (abs(diff) < 2.1 * limit) & (abs(diff) > 1.0e-10) & mutable[ids].any(1)
        gap = abs(diff[ok])
        groups.append(
            (ids[ok], weights[ok] * np.sign(diff[ok])[:, None], np.minimum(tolerance, gap * 0.35) - gap)
        )

    for vert, cell in candidates(x, nodes, tr, limit):
        n = vert[:, 0]
        a, b, c = cell.T
        u = x[b] - x[a]
        v = x[c] - x[a]
        d = x[n] - x[a]
        det = cross(u, v)
        div = np.where(abs(det) > 1.0e-12, det, 1.0)
        i, j = cross(d, v) / div, cross(u, d) / div
        ok = (abs(det) > 1.0e-12) & (i >= -1.0e-8) & (j >= -1.0e-8) & (1 - i - j >= -1.0e-8)
        ids = np.column_stack((vert, cell))[ok]
        weights = np.column_stack((np.ones(len(vert)), i + j - 1, -i, -j))[ok]
        keep(ids, weights)
    for ab, cd in candidates(x, edges[mutable[edges].any(1)], edges, limit):
        a, b = ab.T
        c, d = cd.T
        u = x[b] - x[a]
        v = x[d] - x[c]
        w = x[c] - x[a]
        det = cross(u, v)
        div = np.where(abs(det) > 1.0e-12, det, 1.0)
        i, j = cross(w, v) / div, cross(w, u) / div
        ok = (abs(det) > 1.0e-12) & (i > 0) & (i < 1) & (j > 0) & (j < 1)
        ok &= (a < c) | (~mutable[cd].any(1))
        ids = np.column_stack((ab, cd))[ok]
        weights = np.column_stack((1 - i, i, j - 1, -j))[ok]
        keep(ids, weights)
    if not groups:
        return np.empty((0, 4), int), np.empty((0, 4)), np.empty(0)
    return tuple(map(np.concatenate, zip(*groups)))


def data(spec, count):
    required = {"部件", "形态", "档位", "上片", "下片", "可动", "角度", "步长mm", "限移mm"}
    check(
        type(spec) is dict
        and required <= set(spec) <= required | {"端距mm", "叠合mm", "余隙mm", "间距权重", "平顺"},
        "合缝字段不正确",
    )
    strips = []
    for title in ("下片", "上片"):
        rows = spec[title]
        check(
            type(rows) is list
            and 3 <= len(rows) <= 40
            and type(rows[0]) is list
            and 2 <= len(rows[0]) <= 384,
            "上下片各需 3–40 行，每行 2–384 点，第三行指定测量跨度",
        )
        check(
            all(
                type(row) is list
                and len(row) == len(rows[0])
                and all(type(i) is int and 0 <= i < count for i in row)
                for row in rows
            ),
            "片区不是矩形点阵或点号越界",
        )
        arr = np.asarray(rows)
        check(len(np.unique(arr)) == arr.size, "每片内部禁止重复点")
        strips.append(arr)
    shared = np.intersect1d(*strips)
    for row in strips:
        check(not np.isin(row[:, 1:-1], shared).any(), "只允许在首尾列共享边界")
    ids = spec["可动"]
    check(
        type(ids) is list
        and 0 < len(ids) <= 8192
        and all(type(k) is int and 0 <= k < count for k in ids)
        and len(set(ids)) == len(ids),
        "可动点号须在部件内且不重复",
    )
    check(np.isin(ids, np.concatenate([t.ravel() for t in strips])).all(), "可动点须在给定片内")
    angles = spec["角度"]
    check(type(angles) is list and 0 < len(angles) <= 64, "需要 1–64 个检查方向")
    angles = [tuple(vec(a, 2, 180, "角度")) for a in angles]
    check(all(abs(a[1]) <= 85 for a in angles) and len(set(angles)) == len(angles), "俯仰角过大或重复角度")
    limit = number(spec["限移mm"], 0.0001, 0.25, "限移mm")
    return dict(
        strips=strips,
        ids=np.asarray(ids),
        angles=angles,
        step=number(spec["步长mm"], 0.001, 10, "步长mm"),
        skip=number(spec.get("端距mm", 0), 0, 100, "端距mm"),
        limit=limit,
        margin=number(spec.get("叠合mm", 0.00045), 0.00001, limit, "叠合mm"),
        guard=number(spec.get("余隙mm", 0.00015), 0.00001, limit, "余隙mm"),
        priority=number(spec.get("间距权重", 30), 1.0, 200, "间距权重"),
        regular=number(spec.get("平顺", 4), 0.0, 80, "平顺"),
    )


def lines(p, spec, refine=False):
    report = []
    active = []
    for yaw, pitch in spec["angles"]:
        dist, ids, weights, u = aperture(
            p, spec["strips"], yaw, pitch, spec["step"] / (2 if refine else 1), spec["skip"]
        )
        j = int(dist.argmax())
        report.append(
            dict(
                角度=[yaw, pitch],
                列数=len(u),
                开口列数=int((dist > 0).sum()),
                峰横坐标mm=round(float(u[j]), 7),
                峰高mm=round(float(dist[j] * np.cos(np.radians(pitch))), 8),
            )
        )
        sel = np.flatnonzero(dist > -spec["margin"])
        if len(sel) and not refine:
            active.append((ids[sel], weights[sel], dist[sel] + spec["margin"]))
    out = dict(
        分向=report,
        开口列数=sum(r["开口列数"] for r in report),
        测量列数=sum(r["列数"] for r in report),
        最大缝高mm=max(r["峰高mm"] for r in report),
    )
    return out, tuple(map(np.concatenate, zip(*active))) if active else None


def adjust(p, tr, quads, spec):
    # Motion is along +Z or -Z. Orthographic horizontal position and the
    # material interpolation weights of each vertical sample stay constant.
    info, rows = lines(p, spec)
    check(info["开口列数"] and rows is not None, "指定角度和步长下未见可测开口")
    ids, weights, demand = rows
    sel = np.zeros(len(p), bool)
    sel[ids] = True
    for _ in range(3):
        sel[quads[sel[quads].any(1)]] = True
    free = np.zeros(len(p), bool)
    free[spec["ids"]] = True
    sel &= free
    m = np.flatnonzero(sel)
    check(0 < len(m) <= 768, "选定范围没有可动点或活动区超过 768 点")
    # Include triangles of other nearby layers of the same component.
    incident = tr[sel[tr].any(1)]
    check(len(incident), "可动点没有实面")
    hood = p[np.unique(incident)]
    pad = np.array([0.0001, 0.0001, 2.1 * spec["limit"]])
    inside = np.ones(len(tr), bool)
    for i, (a, b) in enumerate(zip(hood.min(0) - pad, hood.max(0) + pad)):
        coord = p[:, i][tr]
        inside &= (coord.max(1) >= a) & (coord.min(1) <= b)
    nearby = tr[inside]
    check(0 < len(nearby) <= 16000, "间距检查窗过大，请分区")
    obs = obstacles(p, nearby, sel, spec["limit"], spec["guard"])
    rev = np.full(len(p), -1)
    rev[m] = np.arange(len(m))
    n = len(ids)
    ids = np.vstack((ids, obs[0]))
    weights = np.vstack((weights, obs[1]))
    g = np.r_[demand, obs[2]]
    check(len(g) * len(m) < 7500000, "合缝约束过多，请按区域拆分")
    a = np.zeros((len(ids), len(m) + 1))
    np.add.at(a, (np.arange(len(ids))[:, None], rev[ids]), weights)
    a = a[:, :-1]
    check((abs(a).sum(1) > 1.0e-9).all(), "有缝隙位于完全保护的行，无法全部试算")
    patch = quads[(rev[quads] >= 0).any(1)]
    change, gap, near = displacement(a, g, n, rev[patch], spec)
    check(np.isfinite(change).all() and np.max(abs(change)) <= spec["limit"], "合缝超出限移或出现非有限数")
    info.update(
        求解点数=len(m),
        投影约束=n,
        间距约束=len(g) - n,
        邻面数=len(nearby),
        叠合软约束欠量mm=round(max(0.0, float(gap)), 9),
        余隙软约束欠量mm=round(max(0.0, float(near)), 9),
        峰移mm=round(float(abs(change).max()), 9),
        点号=m.tolist(),
        纵移mm=change.tolist(),
    )
    return info


def displacement(a, g, n, patch, spec):
    """Accelerated weighted hinge loss. Never infer safety from solver loss."""
    w = np.ones(len(g))
    w[n:] = spec["priority"]
    metric = compliance(patch, a.shape[1], spec["regular"])
    keep = g > -0.6 * spec["limit"]
    L = np.linalg.cholesky(metric)
    A = (a[keep] @ L) * np.sqrt(w[keep])[:, None]
    G = g[keep] * np.sqrt(w[keep])
    alpha = 1.0e-6
    h = np.linalg.eigvalsh(A.T @ A).max() + alpha
    q = np.zeros(a.shape[1])
    prev = q.copy()
    for i in range(1200):
        err = G - A @ q
        x = q + (np.maximum(err, 0.0) @ A - alpha * q) / h
        q = x + (x - prev) * i / (i + 3.0)
        prev = x
    change = L @ x
    full = g - a @ change
    return change, full[:n].max(), full[n:].max(initial=0.0)


def sheet_topology(quads, strips):
    """Every rail and every bridge must be a real consecutive quad edge."""
    expected = []
    for row in strips:
        for i in range(len(row) - 1):
            expected.extend(zip(row[i, :-1], row[i, 1:], row[i + 1, 1:], row[i + 1, :-1]))
    active = np.unique(np.asarray(expected))
    local = quads[np.isin(quads, active).all(1)]

    def canon(x):
        a, b, c, d = x
        return min(
            (a, b, c, d),
            (b, c, d, a),
            (c, d, a, b),
            (d, a, b, c),
            (d, c, b, a),
            (a, d, c, b),
            (b, a, d, c),
            (c, b, a, d),
        )

    available = {canon(line) for line in local}
    check(all(canon(line) in available for line in expected), "片区跳边、交叉或包含非四边面")


def preflight(requests, parts, edits, cases):
    check(type(requests) is list and 1 <= len(requests) <= 4, "合缝需要 1–4 个请求")
    seen = set()
    result = {}
    for i, rec in enumerate(requests):
        check(
            type(rec) is dict and all(type(rec.get(k)) is str for k in ("部件", "形态", "档位")),
            "合缝需要部件、形态和单独姿势",
        )
        name, action, label = (rec[k] for k in ("部件", "形态", "档位"))
        check(
            action in edits and name in edits[action] and name in parts and (name, action) not in seen,
            "找不到对应部件、形态或重复请求",
        )
        check(
            not any(action in names and name in terms for names, _, terms in edits.curves),
            "含弧线补形的部件不能按线性形态合缝",
        )
        check(
            any(
                title == label
                and weights.get(action) == 1
                and not any(rot.get(name, ()))
                and all(not z or k == action or name not in edits[k] for k, z in weights.items())
                for title, weights, rot in cases
            ),
            "合缝只在指定形态单独到达 1 且部件未旋转的档位求解",
        )
        seen.add((name, action))
        parsed = data(rec, len(parts[name]))
        check(np.isin(parsed["ids"], edits[action][name][0]).all(), "可动点超出原形态")
        result.setdefault(label, []).append((i, name, parsed))
    return result
