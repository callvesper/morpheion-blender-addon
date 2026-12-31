# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Barycentric transfer on an explicitly registered source surface."""

import numpy as np


def transfer(vertices, faces, weights, points):
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    hits = [tree.find_nearest(tuple(x)) for x in points]
    p = np.array([tuple(h[0]) for h in hits])
    f = faces[[h[2] for h in hits]]
    a, b, c = vertices[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    denom = (n * n).sum(1)
    if (denom <= 1e-14).any():
        raise ValueError("degenerate source face")

    def component(x, y):
        return (n * np.cross(x - p, y - p)).sum(1) / denom

    w = np.stack([component(b, c), component(c, a), component(a, b)], axis=1).clip(0, 1)
    result = np.einsum("ij,ijk->ik", w, weights[f])
    return result / result.sum(1, keepdims=True)
