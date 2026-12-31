# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Exact piecewise-linear error over an original triangle or quad.

Projected points alone cannot detect two opposite diagonals crossing in the
face interior. Overlay both material triangulations in the same reference
cell. Their 3-D difference is affine on each common polygon. Its Euclidean
norm reaches a maximum at one of the polygon corners.
"""

from functools import lru_cache
import numpy as np
from .core import check


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def crossings(a, b):
    # All local coordinates are binary fractions, including a quad's
    # historical 0–2 diagonal midpoint. Parallel edges need only endpoints.
    p, u = a[:, None, 0], a[:, None, 1] - a[:, None, 0]
    q, v = b[None, :, 0], b[None, :, 1] - b[None, :, 0]
    den = cross(u, v)
    d = np.where(den != 0, den, 1.0)
    t, s = cross(q - p, v) / d, cross(q - p, u) / d
    hit = (den != 0) & (t > 0) & (t < 1) & (s > 0) & (s < 1)
    return (p + t[:, :, None] * u)[hit]


def triangles(faces):
    out = []
    for p in faces:
        out.append(p[:3])
        if len(p) == 4:
            out.append((p[0], p[2], p[3]))
    return np.asarray(out, int)


def coefficients(xy, cells, test):
    v = xy[cells]
    mat = np.concatenate((v, np.ones((*v.shape[:2], 1))), axis=2)
    check((np.linalg.det(mat) > 0).all(), "局部材料图翻转")
    weights = np.column_stack((test, np.ones(len(test)))) @ np.linalg.inv(mat)
    valid = (weights >= -1e-10).all(2)
    check(valid.any(0).all(), "两张网在原面内未完全覆盖")
    owners = valid.argmax(0)
    coeff = np.zeros((len(test), len(xy)))
    rows = np.arange(len(test))
    coeff[rows[:, None], cells[owners]] = weights[owners, rows]
    return coeff


@lru_cache(maxsize=128)
def chart(size, midpoints):
    points = [(0, 0), (2, 0), (2, 2), (0, 2)]
    if size == 3:
        points = [(0, 0), (2, 0), (0, 2)]
    blend = np.eye(size + len(midpoints), size)
    for k, (a, b) in enumerate(midpoints, size):
        check(0 <= a < k and 0 <= b < k and a != b, "材料父点必须先于子点")
        blend[k] = (blend[a] + blend[b]) * 0.5
    return blend, blend @ np.asarray(points)


@lru_cache(maxsize=128)
def projection(size, midpoints, first):
    blend, xy = chart(size, midpoints)
    weights = coefficients(xy, triangles(first), xy)
    check(abs(weights @ blend - blend).max() < 1e-10, "补点偏离原材料三角面")
    return weights


@lru_cache(maxsize=512)
def difference(size, midpoints, first, second):
    blend, xy = chart(size, midpoints)
    a, b = triangles(first), triangles(second)

    def edges(tri):
        return xy[
            np.unique(
                np.sort(np.stack((tri, np.roll(tri, -1, 1)), axis=2).reshape(-1, 2), axis=1), axis=0
            )
        ]

    probes = np.unique(np.vstack((xy, crossings(edges(a), edges(b)))), axis=0)
    delta = coefficients(xy, a, probes) - coefficients(xy, b, probes)
    # Both charts must represent the exact same unedited material field
    # for arbitrary coordinates and arbitrary interpolated pose offsets.
    check(abs(delta @ blend).max() < 1e-10, "补点偏离原材料三角面")
    return delta


class FaceError:
    def __init__(self, d, source, by_face):
        check((np.diff(d.parent) >= 0).all(), "局部加密面序异常")
        self.d = d
        self.start = np.searchsorted(d.parent, np.arange(len(d.original.faces) + 1))
        self.source = source
        self.by_face = by_face

    def indices(self, i, parts):
        old = self.d.original.faces[i]
        mids = sorted(self.by_face[i])
        corners = [*old, *mids]
        local = {k: j for j, k in enumerate(corners)}
        pairs = tuple(tuple(sorted((local[a], local[b]))) for a, b in (self.source[k] for k in mids))

        def convert(polys):
            check(all(k in local for face in polys for k in face), "无法在原面内追溯新增材料点")
            return tuple(tuple(local[k] for k in face) for face in polys)

        full = convert(self.d.net.faces[self.start[i] : self.start[i + 1]])
        return corners, len(old), pairs, convert(parts), full

    def project(self, i, parts):
        corners, size, pairs, first, _ = self.indices(i, parts)
        return corners, projection(size, pairs, first)

    def maximum(self, i, parts, edited):
        corners, size, pairs, first, full = self.indices(i, parts)
        delta = difference(size, pairs, first, full)
        p = edited[corners]
        return float(np.linalg.norm(delta @ (p - p[0]), axis=1).max())
