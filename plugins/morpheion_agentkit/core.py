# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors

import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def smootherstep(t):
    """Quintic transition, zero first and second derivatives at both ends."""
    t = np.clip(t, 0.0, 1.0)
    # Roundoff near the upper endpoint can exceed one even for valid t.
    # Weight consumers check their input strictly, including float32 fields.
    return np.minimum(t**3 * (10.0 + t * (6.0 * t - 15.0)), 1.0)


def face_loops(table):
    """Flatten only the corners present in each indexed triangle or quad."""
    return table[:, 1:][np.arange(4) < table[:, 0, None]].astype(np.int64, copy=False)


def corner_order(sizes):
    """First corner per polygon and next corner per loop, excluding render diagonals."""
    end = np.cumsum(sizes, dtype=np.int64)
    start = end - sizes.astype(np.int64, copy=False)
    nxt = np.arange(1, end[-1] + 1)
    nxt[end - 1] = start
    return start, nxt


def edge_key(a, b, size):
    """Undirected vertex pairs. Widen before multiplying even for int32 mesh IDs."""
    return np.minimum(a, b).astype(np.int64, copy=False) * size + np.maximum(a, b).astype(np.int64, copy=False)


def edge_runs(keys, *, stable=False):
    """Half-edge order, first offset and degree per undirected edge, sorted once."""
    order = np.argsort(keys, kind="stable" if stable else "quicksort")
    ranked = keys[order]
    starts = np.flatnonzero(np.r_[bool(len(keys)), ranked[1:] != ranked[:-1]])
    return order, starts, np.diff(np.r_[starts, len(order)])


def quadratic(x, y, *, dtype=None):
    """Height fit basis with unscaled square terms, ordered as 1,x,y,xx,xy,yy."""
    return np.column_stack((np.ones_like(x, dtype=dtype), x, y, x * x, x * y, y * y))


def components(size, a, b):
    """Minimum vertex ID per connected component, including isolated vertices."""
    labels = np.arange(size)
    while len(a):
        a, b = labels[a], labels[b]
        diff = a != b
        a, b = a[diff], b[diff]
        np.minimum.at(labels, np.maximum(a, b), np.minimum(a, b))
        labels = labels[labels]
    while not np.array_equal(labels, labels[labels]):
        labels = labels[labels]
    return labels


def component_labels(mask, e):
    return components(len(mask), *e[mask[e].all(1)].T)


def groups(mask, e):
    idx = component_labels(mask, e)
    return sorted(
        [np.flatnonzero(mask & (idx == i)) for i in np.unique(idx[mask])], key=len, reverse=True
    )


def sections(p, edges, heights):
    a, b = p[edges].transpose(1, 0, 2)
    out = []
    for h in heights:
        hit = (a[:, 2] < h) != (b[:, 2] < h)
        r, t = a[hit], b[hit]
        check(len(r) >= 10, "有效截面不足")
        q = r + (t - r) * ((h - r[:, 2]) / (t[:, 2] - r[:, 2]))[:, None]
        out.append([*q[:, :2].min(0), *q[:, :2].max(0)])
    return np.array(out)


def risk(p, after, f):
    def n(v):
        a, b, c = v[f].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    old, new = n(p), n(after)
    prod = (old * new).sum(1)
    area = np.linalg.norm(old, axis=1)
    check(area.min() > 1e-10, "局部原三角形退化")
    ratio = np.linalg.norm(new, axis=1) / area
    return dict(
        翻面或垂直=int((prod <= 0).sum()),
        面积倍率=[round(float(ratio.min()), 4), round(float(ratio.max()), 4)],
    )


def distances(data, i, r):
    from heapq import heappop, heappush

    p, e = data["p1"], data["e"]
    check(type(i) is int and 0 <= i < len(p), "无效的求值点号")
    check(type(r) in (int, float) and 0 < r <= 80, "半径应在 (0,80] mm")
    nearby = np.sum((p - p[i]) ** 2, axis=1) <= r * r
    local = e[nearby[e].all(1)]
    graph = {}
    for (a, b), length in zip(local.tolist(), np.linalg.norm(p[local[:, 0]] - p[local[:, 1]], axis=1)):
        graph.setdefault(a, []).append((b, length))
        graph.setdefault(b, []).append((a, length))
    dist = np.full(len(p), np.inf)
    dist[i] = 0
    queue = [(0, i)]
    while queue:
        d, v = heappop(queue)
        if d > dist[v]:
            continue
        for j, w in graph.get(v, []):
            if d + w < min(dist[j], r):
                dist[j] = d + w
                heappush(queue, (d + w, j))
    check(np.isfinite(dist).sum() >= 4, "影响点不足，请增大半径")
    return dist


def normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-14)


def local_delta(p, f, weights, amount):
    ix = np.flatnonzero(weights)
    n = np.zeros_like(p)
    fn = normals(p, f)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    check((np.linalg.norm(n[ix], axis=1) > 1e-10).all(), "局部法线退化")
    n[ix] = unit(n[ix]) * (weights[ix] * amount)[:, None]
    n[weights == 0] = 0
    return n


def bend(p, q, f, outer):
    # Compare fixed triangle pairs across the brush and one adjacent ring.
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    order = np.lexsort(np.sort(edges, axis=1).T)
    pairs = order[:-1][(edges[order[:-1]] == edges[order[1:], ::-1]).all(1)]
    if not len(pairs):
        return {}
    opposite = np.empty(len(order), int)
    opposite[order[:-1]] = order[1:]
    left, right = pairs // 3, opposite[pairs] // 3

    def angles(v):
        n = unit(normals(v, f))
        return np.degrees(np.arccos(np.clip((n[left] * n[right]).sum(1), -1, 1)))

    a, b = angles(p), angles(q)
    rim = outer[edges[pairs]].any(1)
    result = {}
    for label, m in [("内区", ~rim), ("邻区", rim)]:
        if m.any():
            k = np.argmax(np.where(m, b - a, -np.inf))
            result[label] = dict(
                最大增角度=round(float(b[k] - a[k]), 4),
                边=edges[pairs[k]].tolist(),
                该边前后角=[round(float(x[k]), 4) for x in (a, b)],
            )
    return result
