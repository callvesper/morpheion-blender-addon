# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
import numpy as np
from .core import check, distances, normals, unit, bend
def material_normals(p, f):
    acc = np.zeros_like(p)
    n = normals(p, f)
    for i in range(3):
        np.add.at(acc, f[:, i], n)
    return unit(acc)


def fair(data, center, radius, strength):
    """Fit a tilted quadratic to a patch and move only the high-frequency normal residual."""
    check(type(strength) in (int, float) and 0 < strength <= 1, "修顺强度应在 (0,1]")
    dist = distances(data, center, radius)
    ids = np.flatnonzero(np.isfinite(dist))
    check(len(ids) >= 20, "二次拟合需至少 20 点，请增大半径")
    p = data["p1"]
    n = material_normals(p, data["f"])
    z = n[center]
    check(np.min(n[ids] @ z) > 0.35, "跨过自然转面或折返，请缩小半径")
    x = unit(np.cross(z, np.eye(3)[np.argmin(abs(z))])[None])[0]
    y = np.cross(z, x)
    a, b, c = ((p[ids] - p[center]) @ np.stack([x, y, z]).T).T
    a, b = a / radius, b / radius
    design = np.stack([np.ones(len(a)), a, b, a * a, a * b, b * b], axis=1)
    check(np.linalg.cond(design) < 300, "局部拟合条件不足")
    t = dist[ids] / radius
    # Robust fit: keep a central defect from pulling its own target towards the outlier.
    w = 0.25 + 0.75 * np.minimum(1, 2 * t)
    for _ in range(4):
        model = np.linalg.lstsq(design * w[:, None], c * w, rcond=None)[0]
        residual = design @ model - c
        sigma = max(0.002, 1.4826 * np.median(abs(residual - np.median(residual))))
        w = np.minimum(1.0, 2 * sigma / np.maximum(abs(residual), 1e-9)) ** 0.5
    blend = (1 - t * t) ** 3
    amount = strength * blend * residual
    check(abs(amount).max() <= 1.0, "局部拟合超过 1 mm，请先核对原形或缩小半径")
    delta = np.zeros_like(p)
    delta[ids] = n[ids] * amount[:, None]
    f = data["f"]
    near = np.isfinite(dist)
    halo = near.copy()
    halo[f[near[f].any(1)]] = True
    tri = f[halo[f].any(1)]
    after = p + delta
    result = dict(
        中心=p[center].round(3).tolist(),
        中心法向位移=round(float(np.dot(delta[center], z)), 5),
        参考面残差前后=[
            round(float(np.sqrt(np.average(v**2, weights=blend))), 5)
            for v in (residual, residual - amount * (n[ids] @ z))
        ],
        折角=bend(p, after, tri, dist >= 0.7 * radius),
    )
    return delta, result
