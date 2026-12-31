# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Inspect fixed material triangles and actual transverse cuts in a moving bisector frame."""

import numpy as np

from .bend import Frame, selected
from .core import check
from .routes import number
from .sections import section


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _geometry(p, f):
    a, b, c = p[f].astype(float, copy=False).transpose(1, 0, 2)
    x, y = b - a, c - a
    cross = np.cross(x, y)
    size = np.linalg.norm(cross, axis=1)
    check(np.isfinite(size).all() and size.min() > 1.0e-10, "窗口有退化三角面")
    return _dot(x, x), _dot(x, y), _dot(y, y), cross / size[:, None], size


def principal_max(x, y):
    """Largest singular value of each 3 by 2 map given its two material columns.

    The Gram discriminant is (xx-yy)^2 + 4 xy^2. Evaluating this sum of
    squares directly avoids subtracting two almost equal squared invariants
    in the rigid and isotropic limits.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    check(x.ndim == 2 and x.shape[1] == 3 and x.shape == y.shape, "需要等长的两列三维切向量")
    xx, yy = _dot(x, x), _dot(y, y)
    return np.sqrt(.5 * (xx + yy + np.hypot(xx - yy, 2. * _dot(x, y))))


def faces_for(f, n, ids, inside=False):
    indices = selected(ids, n)
    table = np.asarray(f)
    check(
        table.ndim == 2
        and table.shape[1] == 3
        and table.dtype.kind in "iu"
        and len(table) > 0
        and table.min() >= 0
        and table.max() < n,
        "三角面窗口无效",
    )
    use = np.zeros(n, dtype=bool)
    use[indices] = True
    keep = use[table]
    region = table[keep.all(1) if inside else keep.any(1)]
    check(len(region) > 0, "窗口没有三角面")
    return region


class Window:
    def __init__(self, rest, f):
        self.shape = rest.shape
        self.tri = np.asarray(f)
        check(
            rest.ndim == 2
            and rest.shape[1] == 3
            and self.tri.ndim == 2
            and self.tri.shape[1] == 3
            and self.tri.dtype.kind in "iu"
            and len(self.tri) > 0
            and self.tri.min() >= 0
            and self.tri.max() < len(rest),
            "窗口形状无效",
        )
        self.reference = _geometry(rest, self.tri)

    def area_floor(self, points, time, previous=None):
        """Track compression on fixed rest triangles, even outside the section frames."""
        check(points.shape == self.shape and np.isfinite(time), "窗口点数、维数或时刻无效")
        a, b, c = points[self.tri].astype(float, copy=False).transpose(1, 0, 2)
        ratio = np.linalg.norm(np.cross(b - a, c - a), axis=1) / self.reference[4]
        check(np.isfinite(ratio).all(), "窗口三角面面积非有限")
        i = int(ratio.argmin())
        count = previous["采样数"] + 1 if previous else 1
        if previous and previous["最小面积比"] <= ratio[i]:
            return dict(previous, 采样数=count)
        return dict(最小面积比=float(ratio[i]), 时刻=float(time), 三角点=self.tri[i].tolist(), 采样数=count)

    def values(self, points, *, precise=False):
        check(points.shape == self.shape, "同一窗口的点数或维数不同")
        a, b, c, n, s = self.reference
        u, v, w, m, size = _geometry(points, self.tri)
        tr = (u * c + w * a - 2.0 * v * b) / (s * s)
        ratio = size / s
        disc = 0.25 * tr * tr - ratio * ratio
        high = np.sqrt(np.maximum(0.5 * tr + np.sqrt(np.maximum(disc, 0.0)), 0.0))
        # Reconstruct tangent columns only where the faster trace formula
        # loses significance, or everywhere during an independent recheck.
        use = (disc <= 1.e-9 * tr * tr) | (tr <= 0.) | (s * s < 1.e-6 * a * c)
        if precise or use.any():
            if precise:
                use = slice(None)
            p, q, r = points[self.tri[use]].astype(float, copy=False).transpose(1, 0, 2)
            width = np.sqrt(a[use])[:, None]
            first = (q - p) / width
            second = ((r - p) * width - first * b[use, None]) / s[use, None]
            stable = principal_max(first, second)
            # Preserve exact similarities when the three squared metric entries
            # share the very same scale. Do not round a genuine small shear or
            # compare to a particular acceptance threshold.
            factor = u[use] / a[use]
            exact = (u[use] == factor * a[use]) & (v[use] == factor * b[use]) & (w[use] == factor * c[use])
            scale = np.sqrt(factor)
            exact &= np.abs(stable - scale) <= 8. * np.spacing(scale)
            exact &= np.abs(ratio[use] - factor) <= 8. * np.spacing(factor)
            stable[exact] = scale[exact]
            high[use] = stable
        low = ratio / high
        return low, high, ratio, m

    def read(self, points, *, prior=None):
        low, high, ratio, normal = self.values(points)
        area = self.reference[4]

        def sample(values, idx):
            return [float(values[idx]), self.tri[idx].tolist()]

        result = dict(
            三角数=len(self.tri),
            最短主伸缩=sample(low, low.argmin()),
            最长主伸缩=sample(high, high.argmax()),
            主伸缩低五分位=float(np.percentile(low, 5)),
            最小面积比=sample(ratio, ratio.argmin()),
            最大面积比=sample(ratio, ratio.argmax()),
            面积比=float(ratio @ area / area.sum()),
            超过一点五倍原面积mm2=float(0.5 * area[high > 1.5].sum()),
            压至半长以下原面积mm2=float(0.5 * area[low < 0.5].sum()),
            压至半面积以下原面积mm2=float(0.5 * area[ratio < 0.5].sum()),
        )
        if prior is not None:
            before = self.values(prior)[-1]
            diff = _dot(before, normal)
            result.update(
                相对原姿翻面数=int((diff <= 0.0).sum()),
                原姿法向最大变化度=float(np.rad2deg(np.arccos(np.clip(diff.min(), -1.0, 1.0)))),
            )
        return result


def profile(points, faces, frame, stations=(0.0,)):
    """Only a single closed loop is measurable. No proxy from an open patch."""
    x, z, y = frame.pose.T
    rows = []
    for offset in stations:
        t = number(offset, -1.0e4, 1.0e4, "截面位置")
        center = frame.center + z * t
        rec = section(points, faces, center, z, x)
        radius = (np.asarray(rec.pop("轮廓mm")) - center) @ y
        rows.append(dict(位置mm=t, 外弧mm=float(-radius.min()), 内弧mm=float(radius.max()), **rec))
    return rows


def probe(p, q, f, bend, first, second, offsets):
    """Compare matched axial offsets around a moving material hinge."""
    frame = Frame(bend.params, first, second)
    info = dict(bend.params, 弯向=frame.still[:, 2])
    anchor = Frame(info, np.eye(4), np.eye(4))
    ref = profile(p, f, anchor, offsets)
    test = profile(q, f, frame, offsets)
    rows = []
    for a, b in zip(ref, test, strict=True):
        rows.append(
            dict(
                位置mm=a["位置mm"],
                静止=a,
                当前=b,
                厚度比=b["深mm"] / a["深mm"],
                横宽比=b["宽mm"] / a["宽mm"],
                面积比=b["面积mm2"] / a["面积mm2"],
            )
        )
    return dict(角度=frame.angle, 截面=rows)
