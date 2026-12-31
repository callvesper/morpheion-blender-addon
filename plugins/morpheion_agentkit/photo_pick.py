# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Recover visible and occluded triangle addresses at specified image pixels."""

from collections import Counter
from hashlib import sha256

import numpy as np

from .core import check
from .locks import count
from .photo_cover import _label, _mesh, _project, clip_limits
from .photo_profile import _cross
from .photo_recipe import lens, matrix
from .pose import stamp
from .routes import number


def points(view, requests):
    w, h = view["尺寸"]
    check(type(requests) is list and 1 <= len(requests) <= 1024, "请给出 1 至 1024 个像素")
    for row in requests:
        check(type(row) is list and len(row) == 2, "请以 [列,行] 指定像素")
        count(row[0], 0, w - 1, "像素列")
        count(row[1], 0, h - 1, "像素行")
    check(len(set(map(tuple, requests))) == len(requests), "不重复测相同像素")
    return np.array(requests, dtype=np.float64) + 0.5


def partitions(xy, lo, hi, ids, faces):
    """Split at the median along the wider axis, passing boundary triangles to both children."""
    block = xy[ids]
    left, right = block.min(0), block.max(0)
    inside = (
        (hi[faces, 0] >= left[0])
        & (lo[faces, 0] <= right[0])
        & (hi[faces, 1] >= left[1])
        & (lo[faces, 1] <= right[1])
    )
    faces = faces[inside]
    if not len(faces):
        return
    if len(ids) <= 8 or len(ids) * len(faces) <= 320:
        for ix in ids:
            x, y = xy[ix]
            f = faces[(lo[faces, 0] <= x) & (hi[faces, 0] >= x) & (lo[faces, 1] <= y) & (hi[faces, 1] >= y)]
            if len(f):
                yield ix, f
        return
    order = ids[np.argsort(block[:, (right - left).argmax()], kind="stable")]
    mid = len(ids) // 2
    yield from partitions(xy, lo, hi, order[:mid], faces)
    yield from partitions(xy, lo, hi, order[mid:], faces)


def samples(xyz, triangles, targets, perspective, budget):
    """Barycentric weights belong to the world triangle, including for perspective cameras."""
    for start in range(0, len(triangles), 75000):
        tri = triangles[start : start + 75000]
        block = xyz[tri]
        u, v, w = block.transpose(1, 0, 2)
        lo = np.minimum(u[:, :2], np.minimum(v[:, :2], w[:, :2])) - 1.0e-8
        hi = np.maximum(u[:, :2], np.maximum(v[:, :2], w[:, :2])) + 1.0e-8
        for ix, idx in partitions(targets, lo, hi, np.arange(len(targets)), np.arange(len(tri))):
            budget[0] -= len(idx)
            check(budget[0] >= 0, "像素下的三角面过密，请分批测量")
            a, b, c = u[idx], v[idx], w[idx]
            p = b[:, :2] - a[:, :2]
            q = c[:, :2] - a[:, :2]
            d = targets[ix] - a[:, :2]
            det = _cross(p, q)
            active = np.abs(det) > 1.0e-12
            safe = np.where(active, det, 1.0)
            r = _cross(d, q) / safe
            s = _cross(p, d) / safe
            weights = np.column_stack((1.0 - r - s, r, s))
            valid = active & (weights.min(1) >= -1.0e-10)
            if not valid.any():
                continue
            weights = np.maximum(weights[valid], 0.0)
            subs = idx[valid]
            z = block[subs, :, 2]
            if perspective:
                weights /= z
            weights /= weights.sum(axis=1, keepdims=True)
            depth = (z * weights).sum(axis=1)
            yield int(ix), start + subs, depth, weights


def segments(table, size):
    if table is None:
        return np.zeros(size, "i"), [("", 0, size, 0)]
    check(type(table) is list and 1 <= len(table) <= 4096, "分段表为空或超过 4096 段")
    owner = np.empty(size, "i")
    rows = []
    used = set()
    start = 0
    for i, spec in enumerate(table):
        check(
            type(spec) is dict and {"名称", "点数"} <= set(spec) <= {"名称", "点数", "横点"},
            "分段需要名称与点数",
        )
        n = count(spec["点数"], 3, size, "分段点数")
        k = _label(spec["名称"])
        cols = 0
        if "横点" in spec:
            cols = count(spec["横点"], 2, n, "分段横点")
            check(n % cols == 0, "分段横点不能整除点数")
        end = start + n
        check(k not in used and end <= size, "分段重名或超出网格")
        used.add(k)
        owner[start:end] = i
        rows.append((k, start, end, cols))
        start = end
    check(start == size, "分段须按顺序覆盖全部顶点")
    return owner, rows


def _collect(name, p, f, xyz, targets, view, table, bins, budget):
    owner, spans = segments(table, len(p))
    if table is not None:
        check(
            np.all(owner[f[:, 0]] == owner[f[:, 1]]) and np.all(owner[f[:, 0]] == owner[f[:, 2]]),
            "有三角面跨过分段",
        )
    for ix, ids, depth, weights in samples(xyz, f, targets, view["镜头"] == "透视", budget):
        hits = bins[ix]
        for j, face in enumerate(ids):
            part = int(owner[f[face, 0]])
            k, start, end, cols = spans[part]
            key = name, k
            distance = float(depth[j])
            prior = hits.get(key)
            # Shared edges and caps do not constitute a second named layer.
            if prior is not None and (prior["轴深mm"], prior["三角序"]) <= (distance, int(face)):
                continue
            ids0 = f[face]
            coord = weights[j] @ p[ids0]
            row = dict(
                对象=name,
                分段=k,
                三角序=int(face),
                点号=ids0.tolist(),
                重心权=weights[j].tolist(),
                轴深mm=distance,
                落点mm=coord.tolist(),
            )
            if cols:
                local = ids0.astype(np.int64) - start
                row.update(
                    环号=(local // cols).tolist(),
                    横号=(local % cols).tolist(),
                    总环数=(end - start) // cols,
                )
            if prior is None:
                budget[1] -= 1
                check(budget[1] >= 0, "取面记录过密，请将像素分批")
            hits[key] = row
        check(len(hits) <= 16384, "单像素层数过多，请分组选取")


def capture(meshes, camera, pixels, *, groups=None, limit=4, tolerance=0.001, clip_mm=None):
    view = lens(camera)
    xy = points(view, pixels)
    check(type(meshes) is dict and 1 <= len(meshes) <= 256, "请选择 1–256 件网格")
    count(limit, 1, 64, "返回层数")
    tol = number(tolerance, 0.0, 1000.0, "并列容差mm")
    if groups is None:
        groups = {}
    check(type(groups) is dict and set(groups) <= set(meshes), "分段表需要对应所选网格")
    clips = clip_limits(view, clip_mm)
    basis = matrix(view, 1.0)
    bins = [{} for _ in pixels]
    geometry = {}
    budget = [12000000, 98304]
    total = 0
    for k in sorted(_label(k) for k in meshes):
        p, f = _mesh(meshes[k])
        check(
            np.all(f[:, 0] != f[:, 1]) and np.all(f[:, 1] != f[:, 2]) and np.all(f[:, 0] != f[:, 2]),
            "三角面存在重复点号",
        )
        total += len(f)
        check(total <= 8000000, "请分组检查，至多八百万个三角面")
        xyz = _project(p, view, basis, *view["尺寸"], clips)
        sub = groups.get(k)
        if k in groups:
            check(sub is not None, "请提供明确分段表")
        _collect(k, p, f, xyz, xy, view, sub, bins, budget)
        h = sha256()
        for data in (p.astype("<f8", copy=False), f.astype("<i8", copy=False)):
            h.update(np.ascontiguousarray(data))
        geometry[k] = [len(p), len(f), h.hexdigest(), stamp(sub)]
    out = []
    for pix, hits in zip(pixels, bins, strict=True):
        layers = sorted(hits.values(), key=lambda r: (r["轴深mm"], r["对象"], r["分段"]))
        front = 0
        for row in layers:
            row["距首层mm"] = row["轴深mm"] - layers[0]["轴深mm"]
            if row["距首层mm"] <= tol:
                front += 1
        state = "未命中" if not front else "独占" if front == 1 else "共深待判"
        out.append(
            dict(
                像素=pix,
                结果=state,
                总层数=len(layers),
                首层数=front,
                遗漏层数=max(len(layers) - limit, 0),
                逐层=layers[:limit],
            )
        )
    return dict(
        机位=view,
        并列容差mm=tol,
        返回层数=limit,
        裁切mm=list(clips),
        场景几何=stamp(geometry),
        对象数=len(geometry),
        三角面=total,
        统计=dict(Counter(r["结果"] for r in out)),
        逐点=out,
        范围="左上角为 [0,0]，像素中心。只看所列双面网格，每件或分段保留最近三角面。共深不指定胜者。忽略颜色、透明、实例和像素滤波。",
    )
