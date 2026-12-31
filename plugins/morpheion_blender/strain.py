# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Same-element strain and bending tests in the original physical window (mm)."""

import numpy as np

from .brush_walk import pairs
from .core import check, edge_key, unit

# Relative changes except for the signed hinge rotation (degrees) and the
# change in directional normal curvature (1/mm). These are brush prefilters.
LIMITS = {"边长": 0.15, "面积": 0.25, "主伸缩": 0.18, "折角": 8.0, "曲率": 0.25, "过冲": 0.08, "反向": 0.08}


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def bounds(x):
    return [round(float(x.min()), 7), round(float(x.max()), 7)]


class Meter:
    """Use a fixed triangulation for both states, including unchanged neighbours."""

    def __init__(self, p, f):
        self.p, self.f = p, f
        keys, _, x, y = pairs(f, len(p))
        check(len(x) > 0, "笔区无可复核的相邻三角面")
        self.edges = np.column_stack((keys // len(p), keys % len(p)))
        self.sides = x // 3, y // 3
        self.hinges = np.column_stack((f.ravel()[x], f.ravel()[y]))
        self.base = self.geometry(p)
        self.area = None

    def curvature_integral(self, dk, count):
        # Split the rest area of each triangle equally between its three
        # edges. Normalisation by handle count is constant across radii.
        if self.area is None:
            n = len(self.p)
            u, v = self.edges.T
            a, b = self.f, self.f[:, [1, 2, 0]]
            keys = edge_key(a, b, n)
            indices = np.searchsorted(u * n + v, keys)
            self.area = np.bincount(indices.ravel(), weights=np.repeat(self.base[1] / 6, 3))
        return float(np.sqrt(self.area @ (dk * dk) / count))

    def pin_zones(self, q, indices, pins):
        """Group by minimum edge hops, separately for each pin and each tessellation."""
        *_, k, t = self.geometry(q)
        dk = abs(k - self.base[-2])
        angle = t - self.base[-1]
        turn = np.degrees(abs(np.arctan2(np.sin(angle), np.cos(angle))))
        result = []
        for pin in pins:
            pos = int(np.searchsorted(indices, pin))
            if pos >= len(indices) or indices[pos] != pin:
                result.append(dict(点=pin, 缺测="超出局部窗口"))
                continue
            rings = np.full(len(self.p), 6, dtype=np.int8)
            rings[pos] = 0
            for i in range(1, 6):
                hit = self.edges[(rings[self.edges] == i - 1).any(1)]
                rings[hit] = np.minimum(rings[hit], i)
            sections = {}
            for name, ids, values in (("折角差度", self.hinges, turn), ("曲率差每mm", self.edges, dk)):
                level = rings[ids].min(1)
                zones = []
                for lo, hi in ((0, 2), (2, 5)):
                    ix = np.flatnonzero((level >= lo) & (level < hi))
                    if not len(ix):
                        zones.append(None)
                        continue
                    at = ix[values[ix].argmax()]
                    zones.append(
                        dict(
                            边数=len(ix),
                            峰值=round(float(values[at]), 7),
                            均方根=round(float(np.sqrt(np.mean(values[ix] ** 2))), 7),
                            峰边=indices[ids[at]].tolist(),
                        )
                    )
                sections[name] = zones
            result.append(dict(点=pin, **sections))
        return result

    def geometry(self, q):
        f = self.f
        a, b, c = q[f].transpose(1, 0, 2)
        e, g = b - a, c - a
        cross = np.cross(e, g)
        size = np.linalg.norm(cross, axis=1)
        check(size.min() > 1e-10 and np.isfinite(size).all(), "笔区三角面退化")
        normal = cross / size[:, None]
        gram = dot(e, e), dot(g, g), dot(e, g)
        u, v = self.edges.T
        tangent = q[v] - q[u]
        length = np.linalg.norm(tangent, axis=1)
        vn = np.zeros_like(q)
        for j in range(3):
            np.add.at(vn, f[:, j], cross)
        vn = unit(vn)
        # Component of the normal derivative along an edge, invariant to
        # rigid transforms. The raw triangle hinge also catches alternating
        # folds which average out at the vertices.
        curvature = dot(vn[v] - vn[u], tangent) / (length * length)
        n1, n2 = (normal[side] for side in self.sides)
        i, j = self.hinges.T
        angle = np.arctan2(dot(unit(q[j] - q[i]), np.cross(n1, n2)), dot(n1, n2))
        return gram, size, normal, length, curvature, angle

    def measure(self, q, requested, coverage, indices=None, direction=None, *, handles=0):
        p, f = self.p, self.f
        check(q.shape == p.shape and np.isfinite(q).all(), "试算点无效")
        (a, b, c), s, n, length, k, t = self.base
        (d, e, g), size, normal, new_length, new_k, new_t = self.geometry(q)
        ratio = new_length / length
        jac = size / s
        # Eigenvalues of inv(G0) G1 are the squared principal stretches.
        # Equal areas may still hide a severe shear.
        tr = (d * b + e * a - 2 * c * g) / (s * s)
        hi = np.sqrt(0.5 * (tr + np.sqrt(np.maximum(0, tr * tr - 4 * jac * jac))))
        lo = jac / hi
        strain = np.maximum(np.abs(hi - 1), np.abs(lo - 1))
        dk = np.abs(new_k - k)
        turn = np.rad2deg(np.abs(np.arctan2(np.sin(new_t - t), np.cos(new_t - t))))
        gain = np.rad2deg(np.abs(new_t) - np.abs(t))
        displacement = np.linalg.norm(q - p, axis=1)
        extra = np.maximum(0, displacement / requested - 1)
        fields = [
            ("边长", self.edges, abs(ratio - 1)),
            ("面积", f, abs(jac - 1)),
            ("主伸缩", f, strain),
            ("折角", self.hinges, turn),
            ("曲率", self.edges, dk),
            ("过冲", None, extra),
        ]
        reverse = None
        if direction is not None:
            negative = np.maximum(0, -np.sum((q - p) * direction, axis=1))
            fields.append(("反向", None, negative / requested))
            reverse = round(max(0.0, float(negative.max())), 8)
        flags = []
        heat = np.zeros(len(p))
        peaks = {}
        levels = []
        for name, ids, values in fields:
            level = values / LIMITS[name]
            at = int(level.argmax())
            levels.append(float(level[at]))
            if level[at] > 1.000001:
                flags.append(name)
            if ids is not None:
                for col in ids.T:
                    np.maximum.at(heat, col, level)
                where = ids[at]
            else:
                heat = np.maximum(heat, level)
                where = np.array([at])
            peaks[name] = (where if indices is None else indices[where]).tolist() if level[at] > 1e-7 else []
        flip = dot(n, normal) <= 0
        if flip.any():
            flags.append("翻面")
            heat[f[flip].ravel()] = np.inf
        if displacement.max() > 3.000001:
            flags.append("超过3mm")
        # Integral of displacement over the rest surface. Normalise by a
        # constant footprint for all alternatives, not by their moved area.
        spill = float(s @ displacement[f].mean(1) / (2 * requested * coverage))
        result = dict(
            边长比=bounds(ratio),
            面积比=bounds(jac),
            主伸缩比=[bounds(lo)[0], bounds(hi)[1]],
            折角差度=round(float(turn.max()), 6),
            增角度=round(max(0.0, float(gain.max())), 6),
            曲率差每mm=round(float(dk.max()), 7),
            峰移mm=round(float(displacement.max()), 8),
            过冲比=round(float(extra.max()), 7),
            反向峰移mm=reverse,
            影响点=int((displacement > 1e-7).sum()),
            影响积分比=round(spill, 7),
            超限=flags,
            峰点=peaks,
        )
        # Worst normalised defect dominates. Penalise spill to avoid blindly
        # expanding every small operation to its permitted maximum radius.
        score = max(levels) + 0.25 * sum(levels) + levels[4] + spill
        if handles:
            integral = self.curvature_integral(dk, handles)
            result["曲率差积分根"] = round(integral, 8)
            score += integral
        result["代价"] = round(score, 8)
        return result, heat


def pressure_filter(p, edges, weights, axis):
    """Damp short ripples around the zero-pressure boundary at an active pin."""
    edges = edges[(weights[edges] > 0).any(1)]
    u, v = np.vstack((edges, edges[:, ::-1])).T
    length2 = dot(p[u] - p[v], p[u] - p[v])
    affinity = 1 / length2
    affinity /= np.bincount(u, weights=affinity, minlength=len(p))[u]

    def penalty(values):
        signal = np.sum(values * axis, axis=1)
        # The spectrum of the random-walk Laplacian lies in [0,2].
        # Four passes preferentially suppress alternating vertex motion.
        for _ in range(4):
            signal = np.bincount(u, weights=affinity * (signal[u] - signal[v]), minlength=len(p))
        return (0.15 / 8) * (weights * signal)[:, None] * axis

    return penalty


def hinge_stencil(p, f, weights):
    _, _, x, y = pairs(f, len(p))
    a, b = f.ravel()[x], f.ravel()[y]
    other = f[:, [2, 0, 1]].ravel()
    ids = np.column_stack((a, b, other[x], other[y]))
    ids = ids[(weights[ids] > 0).any(1)]
    if not len(ids):
        return ids, None
    a, b, u, v = ids.T
    line = p[b] - p[a]
    length2 = dot(line, line)

    def projection(i):
        offset = p[i] - p[a]
        t = dot(line, offset) / length2
        height = np.linalg.norm(offset - t[:, None] * line, axis=1)
        check(height.min() > 1e-10, "局部三角面高度不足")
        return t, 1 / height

    i, h = projection(u)
    j, k = projection(v)
    stencil = np.column_stack(((i - 1) * h + (j - 1) * k, -i * h - j * k, h, k))
    return ids, stencil


def limit_bending(p, f, shift, freedom, peak, steps, direction, edges=None):
    """Reduce sharp bends in the *displacement* field with hard zero freedoms.

    An interior edge has two opposite triangle vertices. Each vertex minus
    its linear interpolation on the edge, divided by its altitude, is the
    slope on that side. The sum cancels for a locally affine displacement
    on a flat surface. Simultaneously project excessive slope jumps, leaving
    control handles, pins and the outer boundary exactly fixed.
    """
    from .relief_field import smooth

    weights = smooth(freedom / 0.82)
    ids, stencil = hinge_stencil(p, f, weights)
    if not len(ids):
        return shift
    norm = np.maximum((weights[ids] * stencil**2).sum(1), 0.04 * dot(stencil, stencil))
    factors = weights[ids] * stencil / norm[:, None]
    flat = ids.ravel()
    degree = np.maximum(1, np.bincount(flat, minlength=len(p)))[:, None]
    cap = 0.35 * peak * smooth(freedom / 0.45)

    def bounded(value):
        # Project before enforcing the correction budget. An extreme solution
        # cannot become valid by flattening an entire ridge to the target.
        if direction is not None:
            # Unidirectional pushes should not excavate a trough behind a
            # fixed pin. A mixed push/pull keeps its full vector freedom.
            clipped = direction * np.clip(np.sum(value * direction, axis=1), 0, peak)[:, None]
        else:
            clipped = (
                value * np.minimum(1.0, peak / np.maximum(np.linalg.norm(value, axis=1), 1e-12))[:, None]
            )
        diff = clipped - shift
        scale = np.minimum(1, cap / np.maximum(np.linalg.norm(diff, axis=1), 1e-12))
        return shift + diff * scale[:, None]

    penalty = pressure_filter(p, edges, weights, direction) if edges is not None else None
    limit = np.deg2rad(2.4 if penalty else 2.1)
    current = previous = bounded(shift)
    for _ in range(steps):
        slope = np.einsum("ij,ijk->ik", stencil, current[ids])
        over = 1 - limit / np.maximum(1e-12, np.linalg.norm(slope, axis=1))
        if over.max() <= 1e-6:
            break
        step = slope * np.maximum(0, over)[:, None]
        corrections = (factors[:, :, None] * step[:, None, :]).reshape(-1, 3)
        updates = np.column_stack([np.bincount(flat, weights=c, minlength=len(p)) for c in corrections.T])
        correction = updates / degree
        if penalty:
            correction += penalty(current)
        else:
            correction *= 1.2
        proposed = current - correction + 0.88 * (current - previous)
        previous, current = current, bounded(proposed)
    return current
