# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Oriented cross-patch reconstruction on a measured tangent chart."""

import numpy as np

from .core import smootherstep as ease  # noqa: F401 - public alias
from .core import check
from .landform import directions, extended, measure, quadratic
from .routes import vec


def hermite(a, b, t):
    """Interpolate value, d/dt and d²/dt² at 0 and 1, independently for each row."""
    x, v, g = a
    y, w, h = b
    d = y - x
    c3 = 10 * d - 6 * v - 4 * w - 1.5 * g + 0.5 * h
    c4 = -15 * d + 8 * v + 7 * w + 1.5 * g - h
    c5 = 6 * d - 3 * (v + w) - 0.5 * (g - h)
    return x + t * (v + t * (0.5 * g + t * (c3 + t * (c4 + t * c5))))


def solve(design, height, area):
    check(len(height) >= 12, "侧面样本不足，需两侧各至少 12 点")
    w = np.sqrt(area / area.mean())
    for _ in range(3):
        c, _, rank, s = np.linalg.lstsq(design * w[:, None], height * w, rcond=None)
        check(rank == 6 and s[-1] > 0.002 * s[0], "侧面样本偏在一线，无法复原切向")
        error = abs(design @ c - height)
        bound = max(2e-6, 2 * np.median(error))
        w = np.sqrt(area / area.mean() * np.minimum(1.0, bound / np.maximum(error, 1e-12)))
    return c


def at(c, x, y):
    return (
        c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y,
        c[1] + 2 * c[3] * x + c[4] * y,
        2 * c[3],
    )


def fold_axis(patch):
    """Use a shorter physical span to distinguish a local crease from broad curvature."""
    r = 0.8 * patch.radius
    k = patch.k
    ids = patch.support(k, r)
    if ids is None:
        return
    try:
        row = measure(patch.p, ids, k, patch.n[k], patch.mass, r, 1.0e-6)
        if "横向" in row:
            extended(patch.p, ids, k, patch.n[k], patch.mass, r, row)
    except ValueError:
        return
    if row["类型"] == "短折" and row["解释比"] >= 0.8:
        return row["横向"]


def rounded_crease(patch, coords):
    """Fit an off-centre |x| term after projecting out the smooth quadratic.

    A change to an entire bank can displace a fold to the brush taper. Keep
    the fitted base and all unmodelled relief. Only round the slope jump.
    """
    ids = np.flatnonzero(patch.distance < patch.radius)
    x, y, z = coords[ids].T
    root = np.sqrt(patch.mass[ids] * (1.0 - (patch.d[ids] / patch.radius) ** 2))
    basis = np.linalg.qr(root[:, None] * quadratic(x, y), mode="reduced")[0]
    truth = z * root
    truth -= basis @ (basis.T @ truth)
    power = float(truth @ truth)
    if power < 1.0e-15:
        return
    offsets = np.linspace(-0.18, 0.18, 25)
    best = None
    for angle in np.deg2rad(np.arange(-4, 5)):
        axis = x * np.cos(angle) + y * np.sin(angle)
        along = -x * np.sin(angle) + y * np.cos(angle)
        for width in (0.32, 0.40, 0.5, 0.62, 0.8, 1.2, np.inf):
            envelope = np.exp(-0.5 * (along / width) ** 2)
            design = abs(axis[:, None] - offsets) * (envelope * root)[:, None]
            design -= basis @ (basis.T @ design)
            norm = np.einsum("ij,ij->j", design, design)
            response = truth @ design
            score = response * response / np.maximum(norm, 1.0e-16)
            index = int(score.argmax())
            if norm[index] > 1.0e-12 and (best is None or score[index] > best[0]):
                best = score[index], angle, offsets[index], width, response[index] / norm[index]
    if best is None or best[0] < 0.85 * power:
        return
    _, angle, offset, width, slope = best
    x, y, z = coords.T
    u = x * np.cos(angle) + y * np.sin(angle) - offset
    v = -x * np.sin(angle) + y * np.cos(angle)
    amplitude = slope * np.exp(-0.5 * (v / width) ** 2)
    # The even quartic joins both arms of |u| with matching slope and
    # second derivative. Outside the interval the correction is exactly 0.
    half = 0.42
    t = np.minimum(1.0, abs(u) / half)
    residual = amplitude * half * (0.375 + 0.75 * t * t - 0.125 * t**4 - t)
    return z + residual, angle, offset, float(best[0] / power)


class Bridge:
    def __init__(self, patch, guide=None):
        self.patch = patch
        k = patch.k
        r = patch.radius
        hood = patch.support(k, r)
        check(hood is not None, "顺接窗口有开口、采样不足或太密，请调整半径")
        ids = np.flatnonzero(patch.distance < r * 1.25)
        w = patch.mass[ids]
        normal = directions(patch.p, ids, k, patch.n[k], w / w.sum())[2]
        crease = fold_axis(patch) if guide is None else None
        if crease is not None:
            guide = crease
        if guide is None:
            reading = measure(patch.p, hood, k, patch.n[k], patch.mass, r, 1e-6)
            guide = reading.get("横向")
            check(guide is not None, "没有可分辨的转折方向")
        arrow = np.asarray(vec(guide, 3, 1e6, "横向"))
        axis = arrow - (normal @ arrow) * normal
        check(np.linalg.norm(axis) > max(1e-9, 0.1 * np.linalg.norm(arrow)), "请给跨过转折的切向")
        axis /= np.linalg.norm(axis)
        self.frame = np.stack((axis, np.cross(normal, axis), normal))
        self.origin = patch.p[k]
        self.coords = (patch.p - self.origin) @ self.frame.T / r
        self.x, self.y, self.z = self.coords.T
        self.domain = (patch.distance < 1.25 * r) & ~patch.bad & (patch.n @ normal > 0.55)
        check(self.domain[patch.distance < r].all(), "顺接范围穿过强转面，请缩小半径")
        self.anchor = 0.61
        design = quadratic(self.x, self.y)
        self.coef = []
        self.sides = []
        for side in (-1, 1):
            band = self.domain & (self.x * side >= 0.51) & (abs(self.y) < 0.86)
            check(
                np.count_nonzero(band & (self.y < -0.2)) >= 3
                and np.count_nonzero(band & (self.y > 0.2)) >= 3,
                "外侧采样不完整",
            )
            self.sides.append(int(band.sum()))
            self.coef.append(solve(design[band], self.z[band], patch.mass[band]))
        self.fold = rounded_crease(patch, self.coords) if crease is not None else None
        self.reference = self.fold[0] if self.fold is not None else self.interpolate(self.x, self.y)
        check(np.isfinite(self.reference).all(), "顺接目标非有限")

    def interpolate(self, x, y):
        a = self.anchor
        left, right = (at(c, side * a, y) for side, c in zip((-1, 1), self.coef))

        def scaled(jet):
            z, s, t = jet
            return z, 2 * a * s, (2 * a) ** 2 * t

        target = hermite(scaled(left), scaled(right), (np.clip(x, -a, a) + a) / (2 * a))
        return np.where(x < -a, at(self.coef[0], x, y)[0], np.where(x > a, at(self.coef[1], x, y)[0], target))

    def offset(self):
        return (self.reference - self.z) * self.patch.radius

    def metrics(self, q):
        """Independent inner half fits. Use the same original material indices on both sides."""
        patch = self.patch
        r = patch.radius
        x, y, z = ((q - self.origin) @ self.frame.T / r).T
        inner = patch.distance < 0.62 * r
        check(inner.sum() >= 8, "中心截面缺测")
        side = self.x
        if self.fold is not None:
            ref, angle, offset, _ = self.fold
            c, s = np.cos(angle), np.sin(angle)
            x, y = c * x + s * y - offset, -s * x + c * y
            side = c * self.x + s * self.y - offset
        else:
            ref = self.interpolate(x, y)
        residual = (z - ref) * r
        core = residual[inner]
        out = dict(
            中心残差mm=round(float(residual[patch.k]), 8),
            内区均方根mm=round(float(np.sqrt(np.average(core**2, weights=patch.mass[inner]))), 8),
        )
        fits = []
        for sign in (-1, 1):
            region = inner & (sign * side >= -1e-7)
            try:
                c = solve(quadratic(x[region], y[region]), z[region], patch.mass[region])
            except ValueError:
                return dict(out, 两侧缺测=True)
            h, s, t = at(c, 0.0, 0.0)
            fits.append([h * r, np.degrees(np.arctan(s)), t / (r * (1 + s * s) ** 1.5)])
        diff = abs(np.subtract(*fits))
        return dict(
            out,
            两侧缺测=False,
            高度差mm=round(float(diff[0]), 8),
            切线差度=round(float(diff[1]), 6),
            曲率差每mm=round(float(diff[2]), 8),
            左右高度切线曲率=np.round(fits, 7).tolist(),
        )
