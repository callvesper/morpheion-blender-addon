# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Smooth radial falloff on a connected local patch.

Mesh walks exclude disconnected islands and guard against taking a short chord
through a large fold. They do not set the brush profile on a regular sheet.
"""

import numpy as np
from .core import check, distances
from .detail import material_normals
from .relief_field import smooth


def radial(p, edges, normals):
    # A rectilinear grid can overestimate a flat diagonal by sqrt(2).
    # A padded walk is only a connectivity test below this ratio.
    data = dict(p1=p / 1.85, e=edges)

    def at(i, r):
        walk = distances(data, i, r) * 1.85
        chord = np.linalg.norm(p - p[i], axis=1)
        use = np.isfinite(walk) & (chord < r)
        c = chord[use]
        g = walk[use]
        # For a detour around a slit or a fold, taper to *zero influence*,
        # also for a different sheet touching the origin in world space.
        detour = (g - 1.45 * c) / np.maximum(0.4 * c, 1.0e-10)
        cos = normals[use] @ normals[i]
        mask = (1.0 - smooth(detour)) * smooth((cos - 0.15) / 0.55)
        d = np.full(len(p), np.inf)
        d[use] = r - (r - c) * mask
        d[d >= r] = np.inf
        d[i] = 0.0
        check(np.isfinite(d).sum() >= 4, "同侧作用点不足，请扩大半径或另选位置")
        return d

    return at


def connected(mesh):
    return radial(mesh["v"], mesh["e"], material_normals(mesh["v"], mesh["f"]))
