# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bidirectional finite surface probes, without assuming a chart correspondence."""

import numpy as np

from .patch_lod import patches, ring_triangles


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def closest(p, tri):
    # One batch of disks, sample points, opposite triangles. A projected
    # point belongs to the interior if all three directed half-spaces agree.
    a, b, c = tri.transpose(2, 0, 1, 3)
    n = np.cross(b - a, c - a)
    area = dot(n, n)
    valid = area > 0
    n = n / np.sqrt(np.where(valid, area, 1.0))[..., None]
    inside = np.ones((len(p), p.shape[1], len(a[0])), bool)
    distance = np.full(inside.shape, np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        x = p[:, :, None] - u[:, None]
        inside &= dot(x, np.cross(n, e)[:, None]) >= 0
        denom = dot(e, e)
        t = dot(x, e[:, None]) / np.where(denom > 0, denom, 1.0)[:, None]
        residual = x - t.clip(0, 1)[..., None] * e[:, None]
        distance = np.minimum(distance, dot(residual, residual))
    signed = dot(p[:, :, None] - a[:, None], n[:, None])
    result = np.where(inside, signed**2, distance).min(2).max(1)
    return np.where(valid.all(1), np.sqrt(result), np.inf)


def points(faces):
    edges = ((faces + np.roll(faces, -1, axis=2)) * 0.5).reshape(len(faces), -1, 3)
    return np.concatenate((faces.mean(2), edges), axis=1)


def sample(data, changes, ceiling=None):
    """All edge midpoints, triangle centres, and the original deleted site."""
    pos = data.fields["positions"]
    peaks = np.zeros(len(pos))
    rejected = set()
    for rows, codes, replacement in patches(data, changes):
        old, new = ring_triangles(rows.shape[1] - 1)
        if replacement is not None:
            new = replacement
        # Slice both axes. Direct material differences and distances are
        # evaluated against the same source, even on successive retries.
        step = max(1, 512 // len(rows))
        active = np.arange(len(rows))
        for start in range(0, len(pos), step):
            if not len(active):
                break
            p = pos[start : start + step, rows[active]].astype(float)
            x = p.reshape(-1, p.shape[2], 3)
            a, b = x[:, old], x[:, new]
            forward = closest(np.concatenate((x[:, :1], points(a)), axis=1), b)
            reverse = closest(points(b), a)
            value = np.maximum(forward, reverse).reshape(len(p), len(active))
            span = slice(start, start + len(p))
            peaks[span] = np.maximum(peaks[span], value.max(1))
            if ceiling is not None:
                bad = (~np.isfinite(value) | (value > ceiling[span, None])).any(0)
                rejected.update((int(rows[i, 0]), int(codes[i])) for i in active[bad])
                active = active[~bad]
    return peaks, rejected
