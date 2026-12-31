# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit opposite-side reference for a bilateral, periodic head chart.

Correspondence is (u,v) -> (1-u,v). Only observed positions, the marked
window and protection zones enter this fit. No procedural parameters.
"""

import numpy as np

from .core import smootherstep as taper
from .core import check
from .function_mesh import address
from .region import directions, guards, lattice
from .routes import number, vec


def patch(p, info, pen):
    check(
        info["类型"] == "球面" and info["列数"] % 2 == 0, "对侧需要左右材料对应的偶列球面，正中在 U=0.5"
    )
    check(not set(pen) & {"横向", "方向"}, "对侧由两侧材料关系定向")
    r, s = vec(pen["半轴"], 2, 40, "半轴")
    check(r == s and r > 0, "对侧请给等长的正半轴")
    limit = number(pen.get("限移", 1.5), 0.001, 3, "限移")
    center = address(info, pen["定位"])
    grid = lattice(info)
    rows, cols = grid.shape
    j, i = divmod(center, cols)
    frame = directions(p, info, center)
    check(i not in (0, cols // 2), "对侧中心不能在中线上")
    q = p[: grid.size]
    y, x = np.divmod(np.arange(len(q)), cols)
    other = grid[y, -x % cols]
    rho = np.linalg.norm(q - q[center], axis=1) / r
    # Keep only the connected component containing the picked point.
    seen = np.zeros(len(q), bool)
    seen[center] = True
    stack = [center]
    while stack:
        k = stack.pop()
        b, a = divmod(k, cols)
        check(0 < b < rows - 1, "对侧窗口过近极点")
        for t in (k - cols, k + cols, b * cols + (a + 1) % cols, b * cols + (a - 1) % cols):
            if rho[t] < 1.68 and not seen[t]:
                seen[t] = True
                stack.append(t)
    rho[~seen] = np.inf
    blocked = np.zeros(len(q), bool)
    for mask in guards(info, pen.get("保护区", [])).values():
        blocked |= mask
    blocked |= blocked[other]
    check(not blocked[center], "对侧中心或参照落在保护区")
    support = rho < 1
    band = np.flatnonzero((rho >= 1) & (rho < 1.68) & ~support[other] & ~blocked)
    check(len(band) >= 40, "对侧参照环带不足")
    u, v = (x - i + cols // 2) % cols - cols // 2, y - j
    check(len(set(zip((u[band] > 0).tolist(), (v[band] > 0).tolist()))) == 4, "参照缺象限")
    u, v = u / np.std(u[band]), v / np.std(v[band])
    # Cubic trend retains pre-existing asymmetry instead of flattening it.
    basis = np.stack([u**a * v**b for a in range(4) for b in range(4 - a)], axis=1)
    residual = q - q[other] * [-1, 1, 1]
    coeff, _, rank, sv = np.linalg.lstsq(basis[band], residual[band], rcond=None)
    check(rank == 10 and sv[0] < 1000 * sv[-1], "对侧参照病态")
    error = basis @ coeff - residual
    magnitude = np.linalg.norm(error, axis=1)
    rms = float(np.sqrt(np.mean(magnitude[band] ** 2)))
    check(rms <= 0.035, "对侧参照不一致")
    own = (x - cols // 2) * (i - cols // 2) > 0
    active = support & own & ~blocked
    peak = magnitude[active].max()
    check(peak > max(0.04, 5 * rms), "两侧没有可分辨的独立异常")
    strong = error[active & (magnitude > 0.55 * peak)]
    values, vectors = np.linalg.eigh(strong.T @ strong)
    n = vectors[:, -1]
    check(
        len(strong) >= 3 and values[-1] > 12 * values[-2] and abs(n @ frame[2]) > 0.5,
        "对侧异常方向不稳定",
    )
    depth = error @ n
    overlap = support & support[other]
    if overlap.any():
        # At the centre the counterpart can itself contain the edge of the
        # disturbance. X encodes the sum, YZ the difference of paired shifts.
        check(0.1 < abs(n[0]) < 0.9, "跨中线位移不可分辨")
        active |= overlap & ~blocked
        amount = 0.5 * (error[:, 0] / n[0] + error[:, 1:] @ n[1:] / (1 - n[0] ** 2))
        w = np.clip((1 - rho[other]) / 0.38, 0, 1)
        depth[~own] = 0
        depth += w * w * (3 - 2 * w) * (amount - depth)
    ids = np.flatnonzero(active)
    check(12 <= len(ids) <= 1800, "对侧影响区点数需要 12–1800")
    movement = depth[ids] * taper((1 - rho[ids]) / 0.26)
    top = float(abs(movement).max())
    check(top <= limit, "对侧修复超出限移")
    result = p.copy()
    result[ids] += movement[:, None] * n
    stats = dict(
        半轴mm=[r, r],
        横纵法轴=frame.round(10).tolist(),
        对侧拟合均方根mm=round(rms, 7),
        外环点数=len(band),
        保护排除点数=int((support & blocked).sum()),
        估计方向=n.round(7).tolist(),
        影响点=int((abs(movement) > 1e-7).sum()),
        峰值mm=round(top, 7),
    )
    return stats, result, ids, rho[ids]
