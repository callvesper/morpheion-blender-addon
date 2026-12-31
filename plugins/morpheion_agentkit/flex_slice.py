# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Closed plane sections through evaluated material, in the moving frame of a joint."""

import numpy as np

from .core import check
from .profile_field import ring_edges, ring_paths
from .sections import paired_spans


def rings(p, tri, rest, station, *, with_edges=False):
    """Join actual edge crossings by edge id. Never bridge a missing contour with a hull."""
    d = p[:, 2]
    sides, paths = ring_edges(tri, d >= 0)
    if not len(sides):
        return [], 0
    va, vb = sides.T
    t = d[va] / (d[va] - d[vb])
    xy = p[va, :2] * (1.0 - t[:, None]) + p[vb, :2] * t[:, None]
    axial = rest[va] * (1.0 - t) + rest[vb] * t
    closed = []
    skipped = 0
    for path in ring_paths(len(sides), paths):
        if path is None:
            skipped += 1
            continue
        line = xy[path]
        u, v = line.T
        area = abs(np.dot(u, np.roll(v, 1)) - np.dot(v, np.roll(u, 1))) * 0.5
        if area < 1.0e-9:
            skipped += 1
            continue
        record = (float(np.median(abs(axial[path] - station))), line, float(area))
        if with_edges:
            record += (sides[path],)
        closed.append(record)
    return sorted(closed, key=lambda x: x[0]), skipped


class Gauge:
    """Distinguish the intended ring from other intersections when the limb is folded."""

    def __init__(self, arc, reference, faces):
        self.arc = arc
        ids = arc.support
        mask = np.zeros(len(reference), bool)
        mask[ids] = True
        self.ids = ids
        self.rest = (arc.opt["中心mm"] - reference[ids]) @ arc.axes[:, 2]
        self.tri = np.searchsorted(ids, faces[mask[faces].all(1)])
        check(len(self.tri) > 0, "选区内没有完整的截面三角")

    def layers(self, pose, points, s):
        """Keep each closed loop and its source edges, even when one ring cannot be selected."""
        origin, axis = pose.plane(s, 2.375 * self.arc.r)
        q = (points[self.ids] - origin) @ axis
        lines, skipped = rings(q, self.tri, self.rest, s, with_edges=True)
        return [
            dict(材料中偏mm=dev, 面积mm2=area, 截线mm=line,
                 空间点mm=origin + line @ axis[:, :2].T, 原边=self.ids[edges])
            for dev, line, area, edges in lines
        ], skipped

    def read(self, pose, points, s, *, detail=False):
        r = self.arc.r
        origin, axis = pose.plane(s, 2.375 * r)
        q = (points[self.ids] - origin) @ axis
        lines, open_count = rings(q, self.tri, self.rest, s)
        result = dict(轴位mm=s, 闭环数=len(lines), 开口数=open_count)
        if not lines or lines[0][0] > max(1.4 * r, self.arc.opt["层距mm"] * 2.0):
            return dict(result, 状态="缺测")
        if len(lines) > 1 and lines[1][0] - lines[0][0] < 0.2 * r:
            return dict(result, 状态="多圈接近")
        dev, a, area = lines[0]
        length = np.linalg.norm(a - np.roll(a, 1, axis=0), axis=1).sum()
        lo = a.min(axis=0)
        hi = a.max(axis=0)
        w, h = hi - lo
        result.update(
            状态="完整",
            横宽mm=float(w),
            厚度mm=float(h),
            周长mm=float(length),
            面积mm2=area,
            对径mm=float(2.0 * np.sqrt(area / np.pi)),
            窝侧mm=float(hi[1]),
            外弧mm=float(-lo[1]),
            横中mm=float((hi[0] + lo[0]) * 0.5),
            材料中偏mm=dev,
        )
        if detail:
            result.update(截线mm=a.tolist(), 原点mm=origin.tolist(), 坐标轴=axis.T.tolist())
        return result

    def scan(self, pose, points, *, detail=False):
        values = [self.read(pose, points, s, detail=detail) for s in self.arc.opt["测站mm"]]
        rates = []
        for a, b in zip(values, values[1:]):
            if a["状态"] == b["状态"] == "完整":
                distance = b["轴位mm"] - a["轴位mm"]
                row = {
                    key: (b[k] - a[k]) / distance
                    for key, k in (("厚变率", "厚度mm"), ("宽变率", "横宽mm"), ("对径变率", "对径mm"))
                }
                rates.append(dict(区间mm=[a["轴位mm"], b["轴位mm"]], **row))
        spans = paired_spans(self.arc.opt["测站mm"], [r.get("窝侧mm") for r in values],
                             [r.get("外弧mm") for r in values])
        return dict(截面=values, 缺测=sum(r["状态"] != "完整" for r in values), 相邻变化=rates, 沿段=spans)
