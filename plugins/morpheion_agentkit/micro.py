# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Normal detail filtering, tangential edits and signed swept-volume control."""

import numpy as np
from .core import check
from .inspect_surface import ring, unit
from .jet import Bridge
from .routes import number, vec
from .profile_stroke import swept

MODES = ("顺接", "抚平", "填沟", "削峰", "锐化", "捏合", "松弛", "体量补偿")


def directional_smooth(points, edges, mask, axis, *, reference=None, steps=6, gain=0.4):
    """Masked Jacobi steps. Explicit axis=None gives uniform neighbour weights."""
    p = np.asarray(points, float)
    links = np.asarray(edges)
    w = np.asarray(mask, float)
    check(type(steps) is int and 1 <= steps <= 64, "抚平步数需为 1 至 64")
    gain = number(gain, 0., 1., "抚平系数")
    check(p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all(), "需要有限三维点")
    check(
        links.ndim == 2
        and links.shape[1] == 2
        and links.dtype.kind in "iu"
        and len(links)
        and links.min() >= 0
        and links.max() < len(p),
        "需要有效的无向边索引",
    )
    check(
        w.shape == (len(p),) and ((w >= 0) & (w <= 1)).all(), "逐点权重需在 0 到 1 之间"
    )
    i, j = np.vstack([links, links[:, ::-1]]).astype(np.intp).T
    if axis is None:
        check(reference is None, "等权抚平不使用参考边长")
        weight = np.ones(len(i))
    else:
        guide = np.asarray(axis, float)
        norm = np.linalg.norm(guide)
        check(guide.shape == (3,) and np.isfinite(norm) and norm > 1e-9, "抚平方向无效")
        ref = p if reference is None else np.asarray(reference, float)
        check(
            ref.shape == p.shape and np.isfinite(ref).all(),
            "参考网格点序和坐标需与试形对应",
        )
        delta = ref[i] - ref[j]
        length = np.linalg.norm(delta, axis=1)
        check(length.min() > 1e-10, "定向抚平遇到零长边")
        alignment = (delta @ (guide / norm)) / length
        weight = (0.22 + alignment**2) / length
    denom = np.bincount(i, weight, minlength=len(p))
    check(not np.any((denom == 0) & (w > 0)), "定向抚平选中了孤点")
    denom[denom == 0] = 1
    out = p.copy()
    for _ in range(steps):
        avg = np.stack(
            [np.bincount(i, c[j] * weight, minlength=len(p)) / denom for c in out.T], 1
        )
        out += (avg - out) * (gain * w[:, None])
    return out


def fine(patch, weight):
    """Leave-one-out quadratic regression. A smooth parabola has zero detail."""
    p = patch.p
    n = len(p)
    delta = np.zeros_like(p)
    active = np.flatnonzero(weight > 0)
    accepted = 0
    for begin in range(0, len(active), 512):
        ids = active[begin : begin + 512]
        near = ring(patch.nbr, patch.nbr[ids], ids)
        ok = near != n
        ind = np.where(ok, near, ids[:, None])
        v = p[ind] - p[ids, None]
        normal = patch.n[ids]
        ok &= np.sum(normal[:, None] * patch.n[ind], axis=2) > 0.6
        ok &= patch.sheet[ind]
        x = unit(np.cross(normal, np.eye(3)[np.argmin(abs(normal), axis=1)]))
        frame = np.stack((x, np.cross(normal, x), normal), axis=2)
        span = np.linalg.norm(v, axis=2).max(1)
        u, w, z = ((v @ frame) / np.maximum(span, 1e-10)[:, None, None]).transpose(2, 0, 1)
        design = np.stack((np.ones_like(u), u, w, u * u, u * w, w * w), axis=2)
        weights = ok * np.maximum(0, 1.15 - u * u - w * w)
        left = design.transpose(0, 2, 1) * weights[:, None]
        matrix = left @ design
        values = np.linalg.eigvalsh(matrix)
        valid = (ok.sum(1) >= 10) & (values[:, 0] > values[:, -1] * 0.0001)
        if not valid.any():
            continue
        rhs = left[valid] @ z[valid, :, None]
        result = np.linalg.solve(matrix[valid], rhs)[:, 0, 0]
        delta[ids[valid]] = normal[valid] * (result * span[valid])[:, None]
        accepted += int(valid.sum())
    check(accepted > 0 and accepted >= 0.8 * len(active), "抚平有效邻域不足八成")
    return delta, len(active) - accepted


def compensate(p, f, q, direction, target):
    """Newton correction along fixed material directions. Refuse singular fits."""
    eps = 0.0001
    for _ in range(6):
        residual = swept(p, q, f)[0] - target
        if abs(residual) < 1e-9:
            return q
        rate = (swept(p, q + eps * direction, f)[0] - target - residual) / eps
        check(abs(rate) > 1e-8, "没有足够的体量补偿区")
        q = q - direction * (residual / rate)
    check(abs(swept(p, q, f)[0] - target) < 1e-7, "体量补偿未收敛")
    return q


def build(patch, weight, raw):
    mode = raw["精修"]
    p, n = patch.p, patch.n
    info = {}
    bridge = None
    check(mode in MODES, "未知精修方式")
    check("横向" not in raw or mode in ("顺接", "填沟", "削峰", "捏合", "抚平"), "此笔不接受横向")
    check(("补量mm3" in raw) == (mode == "体量补偿"), "体量补偿需指定有向补量mm3")
    if mode in ("顺接", "填沟", "削峰"):
        bridge = Bridge(patch, raw.get("横向"))
        scalar = bridge.offset()
        if mode != "顺接":
            sign = 1 if mode == "填沟" else -1
            check(sign * scalar[patch.k] > 1e-6, "中心不符合指定凹凸方向")
            scalar = sign * np.maximum(0, scalar * sign)
        delta = scalar[:, None] * bridge.frame[2]
    elif mode == "抚平" and "横向" in raw:
        axis = np.asarray(vec(raw["横向"], 3, 1e6, "横向"), float)
        axis -= n[patch.k] * (axis @ n[patch.k])
        check(np.linalg.norm(axis) > 1e-9, "抚平方向不能与中心法向平行")
        axis /= np.linalg.norm(axis)
        q = directional_smooth(p, patch.edges, weight, axis)
        return q - p, None, dict(横向=axis.round(7).tolist())
    elif mode in ("抚平", "锐化"):
        delta, info["跳过点"] = fine(patch, weight)
        if mode == "锐化":
            delta *= -0.7
    elif mode == "捏合":
        guide = raw.get("横向")
        if guide is None:
            axis = Bridge(patch).frame[0]
        else:
            axis = np.asarray(vec(guide, 3, 1e6, "横向"))
            axis -= n[patch.k] * (axis @ n[patch.k])
            check(np.linalg.norm(axis) > 1e-9, "捏合横向不能与法向平行")
            axis /= np.linalg.norm(axis)
        tangent = axis - (n @ axis)[:, None] * n
        delta = -0.13 * ((p - p[patch.k]) @ axis)[:, None] * tangent
        info["横向"] = axis.round(7).tolist()
    elif mode == "松弛":
        # Remove the normal part to redistribute material samples with minimal shrinkage.
        i, j = patch.edges.T
        delta = np.zeros_like(p)
        np.add.at(delta, i, p[j] - p[i])
        np.add.at(delta, j, p[i] - p[j])
        degree = np.bincount(patch.edges.ravel(), minlength=len(p))
        delta /= np.maximum(degree, 1)[:, None]
        delta -= n * np.sum(n * delta, axis=1)[:, None]
    else:
        target = number(raw["补量mm3"], -1e5, 1e5, "补量mm3")
        check("强度" not in raw and not raw.get("保持体量"), "补量已指定，不另设强度或保持体量")
        adjusted = compensate(p, patch.f, p, weight[:, None] * n, target)
        return adjusted - p, None, dict(请求补量mm3=target)
    return weight[:, None] * delta, bridge, info
