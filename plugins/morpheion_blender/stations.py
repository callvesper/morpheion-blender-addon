# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explain missing material measurements without changing the accepted sample set."""

from collections import Counter

import numpy as np

from .core import check
from .density import probe, support
from .landform import Patch, measure, window, MIN_SAMPLES, MAX_SAMPLES, NORMAL_MIN
from .routes import number


def distribution(patch, j, r, mask, frontier, include_ids):
    ids = np.flatnonzero(mask)
    d = np.linalg.norm(patch.p[ids] - patch.p[j], axis=1) / r
    row = dict(
        样本数=len(ids),
        内中外圈=np.bincount(np.minimum((3 * d).astype(int), 2), minlength=3).tolist(),
        触边点数=int(patch.bad[ids].sum()),
        外环方向数=0,
        最大缺口度=None,
        转向落入缺口=0,
    )
    if include_ids:
        row.update(样本点号=patch.ix[ids[:128]].tolist(), 省略=max(0, len(ids) - 128))
    if not 3 <= len(ids) <= MAX_SAMPLES:
        return row
    try:
        _, axes, _, _, _, angles = window(patch.p, ids, j, patch.n[j], patch.mass, r)
    except ValueError as exc:
        row["方向不可用"] = str(exc)
        return row
    if not len(angles):
        return row
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    at = int(gaps.argmax())
    center = angles[at] + gaps[at] * 0.5
    v = np.cos(center) * axes[0] + np.sin(center) * axes[1]
    row.update(
        外环方向数=len(angles),
        最大缺口度=round(float(np.degrees(gaps[at])), 4),
        缺口中向=v.round(6).tolist(),
        方位分布=np.histogram(angles, bins=12, range=(-np.pi, np.pi))[0].tolist(),
        方位零轴=axes[0].round(6).tolist(),
        拟合法向=axes[2].round(6).tolist(),
    )
    if len(frontier):
        xy = (patch.p[frontier] - patch.p[j]) @ axes[:2].T
        phi = np.arctan2(xy[:, 1], xy[:, 0])
        rel = (phi - angles[at]) % (2 * np.pi)
        hit = (rel > 1e-8) & (rel < gaps[at] - 1e-8) & (np.linalg.norm(xy, axis=1) > 1e-8)
        row["转向落入缺口"] = int(hit.sum())
        if hit.any():
            row["转向例点"] = patch.ix[frontier[hit][:4]].tolist()
    return row


def alternative(patch, j, r, sparse):
    """Advisory scales only. The fixed-scale record is immutable."""
    factors = (1.15, 1.4, 1.8, 2.4) if sparse else (0.85, 0.7, 0.55, 0.4)
    for factor in factors:
        scale = min(r * factor, patch.radius)
        if scale == r or scale < 0.01:
            continue
        try:
            ids = support(patch, j, scale, True)
            value = measure(patch.p, ids, j, patch.n[j], patch.mass, scale, 0.01)
            return dict(另测半径mm=scale, 样本数=len(ids), 残差mm=value["残差mm"])
        except ValueError:
            pass
    return None


def explain(patch, key, r, missed, local_miss, include_ids=False):
    """The centre window, the station window and a non-measuring topological witness."""
    j = int(np.searchsorted(patch.ix, key))
    row = dict(点号=key, 半径mm=r, 原窗缺测=missed, 沿面缺测=local_miss)
    if j < len(patch.ix) and patch.ix[j] == key and patch.bad[j]:
        return dict(**row, 归因="触边待判", 建议="测站触及开口或异常点")
    if j >= len(patch.ix) or patch.ix[j] != key or not patch.sheet[j]:
        return dict(**row, 归因="测站失配", 建议="检查同源点位和所在面")
    delta = patch.p - patch.p[j]
    close = np.einsum("ij,ij->i", delta, delta) < r * r
    contiguous = patch.component(j, close)
    local = patch.connected(j, close)
    fixed = patch.connected(j, close & patch.sheet)
    check(not np.any(local & ~contiguous) and not np.any(fixed & ~local), "同侧测站越出连通分量")
    near = np.unique(patch.nbr[np.flatnonzero(local & ~patch.bad)].ravel())
    near = near[near < len(local)]
    dots = patch.n @ patch.n[j]
    front = near[close[near] & ~patch.bad[near] & (dots[near] <= NORMAL_MIN)]
    first = distribution(patch, j, r, fixed, [], include_ids)
    second = distribution(patch, j, r, local, front, include_ids)
    row.update(
        球内点数=int(close.sum()),
        球内不连通=int((close & ~contiguous).sum()),
        连通点数=int(contiguous.sum()),
        同侧排除=int((contiguous & ~local).sum()),
        原窗另裁=int((local & ~fixed).sum()),
        转向边界点=len(front),
        原窗口=first,
        逐站沿面=second,
    )
    if not missed and not local_miss:
        category, advice = "可测", "保留原尺度"
    elif not local_miss and row["原窗另裁"]:
        category, advice = "中心窗裁切", "查看逐站沿面读数，原窗仍记缺测"
    elif first["触边点数"] or second["触边点数"]:
        category, advice = "触边待判", "检查开口边与邻接关系"
    elif row["连通点数"] < MIN_SAMPLES:
        category, advice = "点数不足", "核查原始采样密度或增大测量尺度"
    elif second["样本数"] > MAX_SAMPLES:
        category, advice = "样本过多", "缩小窗口"
    elif (
        local_miss
        and second["转向落入缺口"]
        and (local_miss == "邻域方向缺口过大" or second["样本数"] < MIN_SAMPLES)
    ):
        category, advice = "表面转向", "核对折返和截面，保留同侧约束"
    else:
        category, advice = "待判", "复核邻点分布和局部法向"
    row.update(归因=category, 建议=advice)
    if local_miss and category in ("点数不足", "表面转向", "待判", "样本过多"):
        alt = alternative(patch, j, r, category == "点数不足")
        if alt:
            row["另尺度参考"] = alt
    return row


def summarize(patch, marks, scales, verbose, focus=None):
    fixed, f = probe(patch, marks, scales, False)
    local, l = probe(patch, marks, scales, True)
    rows = []
    # Aggregate every gap. A requested station never narrows the measurement.
    for k in marks:
        k = int(k)
        for i, r in enumerate(scales):
            key = k, i
            if key in f or key in l or key == focus or verbose:
                list_ids = verbose and (key == focus if focus else k == patch.ix[patch.k])
                rec = explain(patch, k, r, f.get(key), l.get(key), list_ids)
                rec.update(档=i, 原窗残差mm=fixed.get(key), 沿面残差mm=local.get(key))
                rows.append(rec)
    holes = [r for r in rows if r["原窗缺测"] or r["沿面缺测"]]
    out = dict(
        原窗缺测=len(f),
        沿面缺测=len(l),
        归因=dict(Counter(r["归因"] for r in holes)),
        另尺度可测=sum("另尺度参考" in r for r in holes),
        沿面新增缺测=len(l.keys() - f.keys()),
    )
    if verbose:
        out.update(逐站=rows)
    else:
        out["缺测示例"] = [[x["点号"], x["档"], x["归因"]] for x in holes[:3]]
    if focus is not None:
        out["查站"] = next((r for r in rows if (r["点号"], r["档"]) == focus), None)
    return out, f, l


def assess(before, after, zones, verbose=False, *, reference=None, focus=None, develop=False, nearby=False):
    develop = develop or nearby
    check(type(zones) is list and 1 <= len(zones) <= 12, "需要 1–12 个测区")
    out = []
    for z in zones:
        check(
            type(z) is dict and {"定位", "半径"} <= set(z) <= {"定位", "半径", "尺度"},
            "测区需给定位和半径，可选尺度",
        )
        k, r = z["定位"], z["半径"]
        a = Patch(before, k, r)
        ref = a if reference is None else Patch(reference, k, r)
        ids, _ = ref.stations(39)
        marks = ref.ix[ids]
        scales = z["尺度"] if "尺度" in z else ref.scales(39)
        check(type(scales) is list and 1 <= len(scales) <= 5, "尺度需给 1–5 个半径")
        scales = [number(v, 0.01, r, "尺度") for v in scales]
        check(scales == sorted(set(scales)), "尺度需按升序给出且不重复")
        row = dict(定位=k, 半径mm=r, 测站数=len(marks), 尺度mm=scales, 项数=len(marks) * len(scales))
        row["原网"], f, l = summarize(a, marks, scales, verbose or develop, focus)
        if after is not None:
            b = Patch(after, k, r)
            row["密网"], g, m = summarize(b, marks, scales, verbose or develop, focus)
            for name, left, right in (("原窗口", f, g), ("逐站沿面", l, m)):
                row[name] = dict(
                    恢复=len(left.keys() - right.keys()), 新增缺测=len(right.keys() - left.keys())
                )
                if verbose:
                    row[name].update(
                        恢复点档=sorted(left.keys() - right.keys()),
                        新增缺测点档=sorted(right.keys() - left.keys()),
                    )
        if develop:
            from .develop import attach

            views = {"原网": a}
            if after is not None:
                views["密网"] = b
            attach(row, views, ref, marks, scales, verbose, focus, nearby)
        if verbose:
            row["原测站点号"] = marks.tolist()
        out.append(row)
    return out
