# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Fair an explicit surface patch and measure signed curvature at fixed mm stations."""

from functools import lru_cache
import numpy as np

from .core import check, quadratic
from .jet import ease
from .routes import number, vec


def basis(x, count):
    """Uniform cardinal cubic B-splines, including three exterior controls."""
    t = np.clip(x, 0.0, 1.0) * (count - 3)
    k = np.minimum(t.astype(int), count - 4)
    u = t - k
    values = (
        np.stack(((1 - u) ** 3, 4.0 - 6 * u * u + 3 * u**3, 1.0 + 3 * u + 3 * u * u - 3 * u**3, u**3), 1)
        / 6.0
    )
    result = np.zeros((len(x), count))
    result[np.arange(len(x))[:, None], k[:, None] + np.arange(4)] = values
    return result


@lru_cache(maxsize=16)
def penalty(count):
    # Squared third-order differences, including both mixed directions.
    # Constants, slopes and quadratic design surfaces are in the null space.
    d = [np.diff(np.eye(count), n=i, axis=0) for i in range(4)]
    return tuple(t.T @ t for t in (np.kron(d[3 - i], d[i]) for i in range(4)))


def fit(xyz, area, spans, count=13):
    """Area-weighted least squares. All lengths relative to the brush radius."""
    x, y, z = xyz.T
    m = quadratic(x, y, dtype=float)
    weights = area / area.sum()
    root = weights**0.5
    poly, _, rank, _ = np.linalg.lstsq(m * root[:, None], z * root, rcond=1.0e-8)
    check(rank == 6, "曲带没有完整的二维支撑")
    base = m @ poly
    # Subtract the low-order component before regularizing, including
    # at sparse corners and where the sampling density changes.
    height = z - base
    left, right = (basis((v + 1.25) / 2.5, count) for v in (x, y))
    field = (left[:, :, None] * right[:, None, :]).reshape(len(x), -1)
    design = field.T * weights
    lhs = design @ field
    u, v = np.asarray(spans) * (count - 3) / 2.5
    for i, p in enumerate(penalty(count)):
        lhs += (1, 3, 3, 1)[i] * u ** (6 - 2 * i) * v ** (2 * i) * p / (count - 3) ** 2
    coeff = np.linalg.solve(lhs + np.eye(len(lhs)) * 1.0e-11, design @ height)
    return base + field @ coeff


def heights(p, faces, coords):
    """Interpolate actual triangles, rejecting gaps or multiple depth layers."""
    tri = p[faces]
    a, b, c = tri.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    usable = abs(det) > 1.0e-12
    div = np.where(usable, det, 1.0)
    result = []
    for i in range(0, len(coords), 32):
        u, v = (coords[i : i + 32, None, :] - a[:, :2]).transpose(2, 0, 1)
        j = (u * ac[:, 1] - v * ac[:, 0]) / div
        k = (v * ab[:, 0] - u * ab[:, 1]) / div
        on = usable & (j >= -1.0e-8) & (k >= -1.0e-8) & ((j + k) <= 1.0 + 1.0e-8)
        check(on.any(1).all(), "剖面走到边界或出现缺测，请缩小半径或转动横向")
        z = a[:, 2] + j * ab[:, 2] + k * ac[:, 2]
        upper = np.where(on, z, -np.inf).max(1)
        lower = np.where(on, z, np.inf).min(1)
        check(np.max(upper - lower) < 1.0e-6, "同一剖面穿过多层，停止试修")
        result.extend((upper + lower) * 0.5)
    return np.asarray(result)


def curvature(z, step, half=4):
    """Cubic local jets, evaluated at the centre of each physical window."""
    t = np.arange(-half, half + 1, dtype=float)
    inverse = np.linalg.pinv(np.vander(t, 4, increasing=True))
    rows = np.lib.stride_tricks.sliding_window_view(z, len(t), axis=-1)
    slope, second, third = (rows @ inverse[1:].T).transpose(2, 0, 1)
    slope /= step
    second *= 2 / step**2
    third *= 6 / step**3
    den = 1 + slope * slope
    return second / den**1.5, third / den**2 - 3 * slope * second**2 / den**3


class Ribbon:
    """The same section planes are used for both surfaces, including adjacent rows."""

    def __init__(self, patch, raw):
        self.patch = patch
        radius = patch.radius
        self.center = patch.p[patch.k].copy()
        n = patch.n[patch.k]
        u = np.array(vec(raw.get("横向"), 3, 1.0e5, "横向"))
        u -= n * (n @ u)
        check(np.linalg.norm(u) > 1.0e-8, "横向不能与法向平行")
        u /= np.linalg.norm(u)
        self.frame = np.stack((u, np.cross(n, u), n))
        p = (patch.p - self.center) @ self.frame.T
        self.chart = p / radius
        self.mask = patch.sheet & (patch.d <= 1.25 * radius)
        check(30 <= self.mask.sum() <= 40000, "曲带支撑点需要 30–40000 个")
        self.cells = patch.f[patch.sheet[patch.f].all(1)]
        self.width = number(raw.get("带宽", radius), 0.2 * radius, radius, "带宽")
        widths = vec(raw.get("平顺尺度", [radius * 0.18, radius * 0.10]), 2, radius, "平顺尺度")
        self.spans = np.asarray(widths) / radius
        check(((self.spans >= 0.025) & (self.spans <= 0.8)).all(), "平顺尺度取半径的 2.5%–80%")
        self.lines = np.linspace(-0.42, 0.42, 5) * self.width
        self.x = np.linspace(-0.80, 0.80, 41) * radius
        self.coords = np.stack(np.meshgrid(self.x, self.lines), axis=-1).reshape(-1, 2)

    def envelope(self):
        return ease((1.0 - abs(self.chart[:, 1]) * self.patch.radius / self.width) / 0.68)

    def displacement(self):
        keep = self.mask
        data = self.chart[keep]
        area = self.patch.mass[keep] * np.maximum(self.patch.n[keep] @ self.frame[2], 0.05)
        dz = fit(data, area, self.spans) - data[:, 2]
        raw = np.zeros_like(self.patch.p)
        raw[keep] = (self.patch.radius * dz)[:, None] * self.frame[2]
        return raw

    def metrics(self, points):
        local = (points - self.center) @ self.frame.T
        z = heights(local, self.cells, self.coords).reshape(len(self.lines), len(self.x))
        step = float(self.x[1] - self.x[0])
        curv, variation = curvature(z, step)
        i, j = np.unravel_index(abs(variation).argmax(), variation.shape)
        rms = np.mean(variation**2, axis=1) ** 0.5
        return dict(
            实测点=z.size,
            横步mm=round(step, 7),
            取样窗宽mm=round(step * 8, 6),
            线偏置mm=self.lines.round(6).tolist(),
            各线变化率均方根=rms.round(10).tolist(),
            变化率均方根=round(float(np.mean(variation**2) ** 0.5), 10),
            变化率峰值=round(float(abs(variation[i, j])), 10),
            变化率峰位mm=[round(float(self.x[j + 4]), 6), round(float(self.lines[i]), 6)],
            曲率范围=np.round([curv.min(), curv.max()], 8).tolist(),
        )
