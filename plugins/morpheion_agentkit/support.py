# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Planar support geometry and constructive unilateral friction witnesses."""

import numpy as np

from .core import check


def hull(points):
    """Indices of CCW extreme vertices. Preserve input identity, even for collinear sets."""
    p, idx = np.unique(points, axis=0, return_index=True)
    if len(p) <= 2:
        return idx

    def chain(order):
        out = []
        for i in order:
            x, y = coords[i]
            while len(out) >= 2:
                u, v = coords[out[-2]]
                a, b = coords[out[-1]]
                if (a - u) * (y - v) > (b - v) * (x - u):
                    break
                out.pop()
            out.append(i)
        return out[:-1]

    coords = p.tolist()
    order = range(len(p))
    return idx[chain(order) + chain(reversed(order))]


def margin(poly, point):
    """Worst inward edge distance, with zero reserve for a point or line contact."""
    if len(poly) < 3:
        u = poly[-1] - poly[0]
        t = np.clip((point - poly[0]) @ u / (u @ u), 0, 1) if len(poly) == 2 else 0.0
        return -float(np.linalg.norm(point - poly[0] - t * u))
    d = np.roll(poly, -1, axis=0) - poly
    r = point - poly
    return float(((d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]) / np.linalg.norm(d, axis=1)).min())


def nonnegative(a, b):
    """Small-row active-set NNLS. Accept only a direct witness, never the least bad fit."""
    x = np.zeros(a.shape[1])
    active = []
    for _ in range(12 * len(b)):
        residual = b - a @ x
        if np.max(abs(residual)) < 2e-10:
            return x
        slope = residual @ a
        slope[active] = -np.inf
        k = int(slope.argmax())
        if slope[k] < 1e-13:
            break
        active.append(k)
        while active:
            z = np.linalg.lstsq(a[:, active], b, rcond=1e-12)[0]
            if np.min(z) > 0:
                x[active] = z
                break
            old = x[active]
            entering = z <= 0
            ratio = np.divide(old, old - z, out=np.zeros_like(z), where=old > z)
            x[active] = old + (z - old) * ratio[entering].min()
            drop = [j for j in active if x[j] <= 1e-13]
            if not drop:
                return None
            x[drop] = 0.0
            active = [j for j in active if j not in drop]
    return None


def reaction(xy, owner, force, torque, cop, mu, rays, shares):
    """Balance all six equations about COP. Cone rays lie inside the circular cone."""
    rel = (xy - cop) * 0.001
    size = max(float(np.max(abs(rel))), 1e-6)
    xy0 = rel / size
    yaw = torque[2] - (cop[0] * force[1] - cop[1] * force[0]) * 0.001
    fz = force[2]
    if np.linalg.norm(force[:2]) > mu * fz + 1e-9:
        return None
    theta = np.arange(rays if mu else 1) * (2 * np.pi / rays)
    x, y = np.repeat(xy0, len(theta), axis=0).T
    u, v = np.tile([np.cos(theta), np.sin(theta)], len(xy))
    if not mu:
        u *= 0
        v *= 0
    scale = mu or 1.0
    a = [np.ones(len(x)), x, y, u, v, x * v - y * u]
    b = [1.0, 0.0, 0.0, force[0] / (fz * scale), force[1] / (fz * scale), yaw / (size * fz * scale)]
    slack = []
    for group, (lo, hi) in shares.items():
        if lo == 0 and hi == 1:
            continue
        mask = np.repeat(owner == group, len(theta)).astype(float)
        if hi > lo:
            slack.extend([(len(a), -1.0), (len(a) + 1, 1.0)])
            a.extend([mask, mask])
            b.extend([lo, hi])
        else:
            a.append(mask)
            b.append(lo)
    check(len(a) * (len(x) + len(slack)) <= 4_000_000, "接触边界过密，请分组简化")
    matrix = np.pad(a, ((0, 0), (0, len(slack))))
    for j, (row, sign) in enumerate(slack):
        matrix[row, len(x) + j] = sign
    weights = nonnegative(matrix, np.asarray(b))
    if weights is None:
        return None
    ray = np.column_stack((mu * u, mu * v, np.ones(len(x))))
    f = (weights[: len(x), None] * ray).reshape(len(xy), -1, 3).sum(1) * fz
    # Sparse cone rays can introduce opposing tangential loads even at rest.
    # For these same pressures, minimise sum |shear|² / pressure analytically
    # when the shared translation and residual yaw fit the circular cones.
    inertia = f[:, 2] @ np.sum(rel * rel, axis=1)
    if inertia > 1e-18 or abs(yaw) < 1e-12:
        twist = yaw / inertia if inertia > 1e-18 else 0.0
        ratio_xy = force[:2] / fz + twist * rel[:, ::-1] * [-1, 1]
        if (np.linalg.norm(ratio_xy[f[:, 2] > 0], axis=1) <= mu + 1e-10).all():
            f[:, :2] = f[:, 2:3] * ratio_xy
    # Independent check in the input frame, using the actual application points.
    actual = np.column_stack([xy * 0.001, np.zeros(len(xy))])
    df = float(abs(f.sum(0) - force).max())
    dm = float(abs(np.cross(actual, f).sum(0) - torque).max())
    ratio = np.linalg.norm(f[:, :2], axis=1) / np.maximum(f[:, 2], 1e-30)
    if df > 1e-6 or dm > 1e-6 or (f[:, 2] < 0).any() or ratio.max() > mu + 1e-9:
        return None
    for group, (lo, hi) in shares.items():
        if not lo - 1e-8 <= f[owner == group, 2].sum() / fz <= hi + 1e-8:
            return None
    return f, dict(force_error_N=df, torque_error_Nm=dm, peak_mu=float(ratio.max()))


def halfspaces(poly, reserve):
    side = np.roll(poly, -1, axis=0) - poly
    normals = side[:, ::-1] * [1, -1] / np.linalg.norm(side, axis=1)[:, None]
    return normals, np.sum(normals * poly, axis=1) - reserve


def capacity(spec, parts, planes):
    """Exact 1D mass intervals for fixed motion and COP edges only."""
    check(type(spec) is dict and 0 < len(spec) <= 32, "给 1–32 个独立质量参数")
    result = {}
    for key, factors in spec.items():
        check(
            type(factors) is dict
            and factors
            and factors.keys() <= parts.keys()
            and all(type(v) in (int, float) and 1e-9 <= abs(v) <= 1e6 for v in factors.values()),
            "变重方向须指定已有组和非零系数",
        )
        direction = sum(parts[k] * v for k, v in factors.items())
        # The interval also preserves non-negative mass and positive normal load.
        low = max((-1 / v for v in factors.values() if v > 0), default=-np.inf)
        high = min((-1 / v for v in factors.values() if v < 0), default=np.inf)
        lower = upper = None
        for frame, i, a, H in planes:
            b = H @ direction[i]
            if np.any((abs(b) <= 1e-12) & (a > 1e-10)):
                low = np.inf
                break
            neg, pos = b < -1e-12, b > 1e-12
            if neg.any():
                left = float(np.max(-a[neg] / b[neg]))
                if left > low:
                    low, lower = left, frame
            if pos.any():
                right = float(np.min(-a[pos] / b[pos]))
                if right < high:
                    high, upper = right, frame
        feasible = bool(planes) and low <= high and low < np.inf
        result[key] = dict(
            interval=[low if np.isfinite(low) else None, high if np.isfinite(high) else None]
            if feasible
            else None,
            lower_frame=lower,
            upper_frame=upper,
        )
    return result


def closest_shift(constraints, limit):
    """Project zero onto the intersection of planar support half-spaces, in mm."""
    box = np.array([[-limit, -limit], [limit, -limit], [limit, limit], [-limit, limit]], float)
    for poly, point, weight, reserve in constraints:
        if len(poly) < 3:
            return None
        normals, bounds = halfspaces(poly, reserve)
        offsets = bounds - normals @ point
        normals *= weight
        # An edge containing the current feasible box will still contain any subset.
        for v, bound in zip(normals, offsets):
            d = box @ v - bound
            if d.max() <= 1e-10:
                continue
            if d.min() > 1e-10:
                return None
            d[abs(d) < 1e-10] = 0.0
            cut = []
            for j in range(len(box)):
                if d[j - 1] * d[j] < 0:
                    cut.append(box[j - 1] + (box[j] - box[j - 1]) * (d[j - 1] / (d[j - 1] - d[j])))
                if d[j] <= 0:
                    cut.append(box[j])
            if not cut:
                return None
            box = np.array(cut)
    if all(margin(p, c) >= s - 1e-9 for p, c, _, s in constraints):
        return np.zeros(2)
    edge = np.roll(box, -1, axis=0) - box
    h = np.sum(edge * edge, axis=1)
    t = np.divide(-np.sum(box * edge, axis=1), h, out=np.zeros_like(h), where=h > 0)
    pts = box + np.clip(t, 0, 1)[:, None] * edge
    best = pts[np.argmin(np.sum(pts * pts, axis=1))]
    return best if np.linalg.norm(best) <= limit + 1e-8 else None
