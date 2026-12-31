# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Blend section controls along a material coordinate, without fitting each ring separately."""

import numpy as np


def field(t, controls):
    """Clamped uniform cubic B-spline. Result shape is shape(t) + shape(controls)[1:]."""
    c = np.asarray(controls, float)
    if c.ndim == 0 or len(c) == 0:
        raise ValueError("至少需要一个控制值")
    t = np.clip(np.asarray(t, float), 0, len(c) - 1)
    i = np.floor(t).astype(int)
    # A scalar control per knot needs *no* extra axis. Otherwise a vector of N
    # samples would broadcast against itself and allocate an N-by-N matrix.
    f = (t - i).reshape(t.shape + (1,) * (c.ndim - 1))
    a, b, d, e = [c[np.clip(i + k, 0, len(c) - 1)] for k in (-1, 0, 1, 2)]
    return (
        (1 - f) ** 3 * a
        + (4 - 6 * f * f + 3 * f**3) * b
        + (1 + 3 * f + 3 * f * f - 3 * f**3) * d
        + f**3 * e
    ) / 6


def cut_edges(faces, high):
    """Directed edges in face order, two per cut triangle. Caller assigns on-plane vertices."""
    f = np.asarray(faces)
    side = high[f]
    f = f[side.any(1) & ~side.all(1)]
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    take = high[a] != high[b]
    return a[take], b[take]


def ring_edges(faces, high):
    """Keep material edge IDs distinct even at coincident intersection points."""
    # Raw section scripts also import this module directly without the plugin.
    from .core import edge_key

    a, b = cut_edges(faces, high)
    keys, inverse = np.unique(edge_key(a, b, len(high)), return_inverse=True)
    edges = np.column_stack(divmod(keys, len(high))).astype(a.dtype, copy=False)
    return edges, inverse.reshape(-1, 2)


def ring_paths(size, links):
    """One ordered cycle per component, or None for each open or branched component."""
    graph = [[] for _ in range(size)]
    for i, j in links.tolist():
        graph[i].append(j)
        graph[j].append(i)
    seen = set()
    for seed in range(size):
        if seed in seen:
            continue
        stack = [seed]
        group = []
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                group.append(i)
                # Visit the first face first. In a degree-two component DFS follows the cycle.
                stack.extend(reversed(graph[i]))
        yield group if len(group) >= 3 and all(len(graph[i]) == 2 for i in group) else None



def segments(vertices, faces, distance):
    """Raw triangle sections, including open and disconnected components."""
    d = np.asarray(distance)
    a, b = cut_edges(faces, d >= 0)
    u = (d[a] / (d[a] - d[b]))[:, None]
    return (vertices[a] * (1 - u) + vertices[b] * u).reshape(-1, 2, 3)


def _intersections(lines, i, j):
    a, b = lines[i].transpose(1, 0, 2)
    c, d = lines[j].transpose(1, 0, 2)

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    det = cross(b - a, d - c)
    safe = np.where(abs(det) > 1e-10, det, np.nan)
    s = cross(c - a, d - c) / safe
    t = cross(c - a, b - a) / safe
    keep = (s > 1e-6) & (s < 1 - 1e-6) & (t > 1e-6) & (t < 1 - 1e-6)
    return a[keep] + (b - a)[keep] * s[keep, None]


def crossings(lines):
    """Proper interior crossings of 2D raw segments, in input pair order."""
    lines = np.asarray(lines, float)
    return _intersections(lines, *np.triu_indices(len(lines), 1))


def _candidate_pairs(lines):
    """Interval sweep along the cheaper axis. Only a bounded batch of pairs is built."""
    low, high = lines.min(1), lines.max(1)
    row = np.arange(len(lines), dtype=np.int64)

    def intervals(axis):
        order = np.argsort(low[:, axis], kind="stable")
        stop = np.searchsorted(low[order, axis], high[order, axis], side="right")
        ends = np.cumsum(stop - row - 1)
        return int(ends[-1]), order, stop, ends, 1 - axis

    n, order, stop, ends, other = min(map(intervals, (0, 1)), key=lambda item: item[0])
    for start in range(0, n, 65536):
        # Flatten the triangular rows lazily, including rows that straddle a batch.
        k = np.arange(start, min(n, start + 65536), dtype=np.int64)
        r = np.searchsorted(ends, k, side="right")
        i, j = order[r], order[stop[r] - (ends[r] - k)]
        hit = (high[i, other] >= low[j, other]) & (high[j, other] >= low[i, other])
        if hit.any():
            yield np.minimum(i[hit], j[hit]), np.maximum(i[hit], j[hit])


def has_crossings(lines):
    """Test dense sections using the same strict crossing rule without an N² array."""
    lines = np.asarray(lines, float)
    if len(lines) < 2:
        return False
    if not np.isfinite(lines).all():
        raise ValueError("剖面线段须为有限坐标")
    return any(len(_intersections(lines, i, j)) for i, j in _candidate_pairs(lines))
