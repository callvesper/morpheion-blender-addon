# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Additional triangulations of small mesh disks, without inserting or moving a vertex."""

from functools import lru_cache

import numpy as np

from .core import check

MAX_RING = 8


def triangulations(lo, hi):
    """Root at the last boundary edge, split into the two smaller intervals."""
    if hi - lo == 1:
        yield ()
        return
    for pivot in range(lo + 1, hi):
        for a in triangulations(lo, pivot):
            for b in triangulations(pivot, hi):
                yield a + ((lo, pivot, hi),) + b


def diagonals(triangles):
    edges = set()
    result = []
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            if (v, u) in edges:
                result.append((u, v))
            edges.add((u, v))
    return tuple(result)


@lru_cache(None)
def patterns(k):
    """Stable order, grouping cyclic rotations for vectorized verification.
    Each code is local to a particular degree and starts at the smallest
    original neighbour ID. The original anchor fans use a separate path.
    """
    if not 6 <= k <= MAX_RING:
        return ()
    visited = set()
    result = []
    for tris in triangulations(1, k):
        if set.intersection(*map(set, tris)):
            continue
        rep = tuple(sorted(tris))
        if rep in visited:
            continue
        edges = diagonals(rep)
        for offset in range(k):
            shifted = tuple(sorted(tuple(sorted(1 + (u - 1 + offset) % k for u in face)) for face in rep))
            if shifted not in visited:
                visited.add(shifted)
                result.append((rep, offset, edges))
    return tuple(result)


def pattern(k, code):
    check(code < 0 and -code <= len(patterns(k)), "重划方案号超出邻环范围")
    return patterns(k)[-code - 1]


def decode(mesh):
    """Expose original vertex IDs on disk. Use negative routing codes only in memory."""
    edits = mesh["removals"]
    check(
        edits.dtype.kind in "iu" and edits.ndim == 2 and edits.shape[1] == 2 and (edits >= 0).all(),
        "替换表格式不对",
    )
    if "patch_codes" not in mesh:
        return edits.tolist()
    codes = mesh["patch_codes"]
    check(
        codes.shape == (len(edits),) and codes.dtype == np.dtype(np.int64) and (codes >= 0).all(),
        "重划方案表无效",
    )
    return [(v, -code if code else a) for (v, a), code in zip(edits.tolist(), codes.tolist())]


def assign(old, new, overlap):
    """Give every new triangle a distinct overlapping source face.
    Prefer an unchanged boundary edge. All faces within the disk use the
    same material and smooth state and have continuous UV fields.
    """
    by_face = [[] for _ in new]
    for i, j in zip(*overlap):
        by_face[j].append(int(i))
    for j, choices in enumerate(by_face):
        choices.sort(key=lambda i: (-len(set(old[i]) & set(new[j])), i))
    used = {}

    def take(j, seen):
        for i in by_face[j]:
            if i in seen:
                continue
            seen.add(i)
            if i not in used or take(used[i], seen):
                used[i] = j
                return True
        return False

    for j in sorted(range(len(new)), key=lambda j: len(by_face[j])):
        check(take(j, set()), "局部重划无法分配来源面")
    return [i for i, j in sorted(used.items(), key=lambda item: item[1])]


def overlay(xy, new, cross):
    """Probe the centre and every original spoke versus new interior chord."""
    n, m = xy.shape[:2]
    a, b, c = xy[:, new].transpose(2, 0, 1, 3)
    w = np.stack([cross(b, c), cross(c, a), cross(a, b)], -1)
    w /= w.sum(-1, keepdims=True)
    rows = np.arange(n)
    at = w.min(-1).argmax(-1)
    centre = w[rows, at]
    check((centre >= -1e-8).all(), "重划网格未覆盖原中心")
    u, v = np.asarray(diagonals(new), int).T
    r = xy[:, 1:, None]
    start = xy[:, None, u]
    h = xy[:, None, v] - start
    den = cross(r, h)
    t = np.divide(cross(start, h), den, out=np.zeros_like(den), where=den != 0)
    s = np.divide(cross(start, r), den, out=np.zeros_like(den), where=den != 0)
    spoke = np.arange(1, m)[:, None]
    hit = (spoke != u) & (spoke != v) & (t > 0) & (t < 1) & (s > 0) & (s < 1)
    which, radial, chord = np.nonzero(hit)
    idx = np.arange(n, n + len(which))
    src = np.zeros((n + len(idx), m))
    dst = np.zeros_like(src)
    src[rows, 0] = 1
    dst[rows[:, None], new[at]] = centre
    src[idx, 0] = 1 - t[hit]
    src[idx, radial + 1] = t[hit]
    dst[idx, u[chord]] = 1 - s[hit]
    dst[idx, v[chord]] = s[hit]
    return np.r_[rows, which], src, dst
