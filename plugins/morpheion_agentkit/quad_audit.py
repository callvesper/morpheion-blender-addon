# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Compare editable polygon corners with the actual evaluated tessellation."""

import numpy as np
from .core import check


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def angle_field(p):
    """Signed scaled Jacobian in the face plane, independent of pose and scale."""
    out = np.roll(p, -1, axis=1) - p
    back = -np.roll(out, 1, axis=1)
    cross = np.cross(out, back)
    normal = cross.sum(axis=1)
    area = np.linalg.norm(normal, axis=1)
    axis = normal / np.maximum(area[:, None], 1.0e-25)
    product = np.linalg.norm(out, axis=2) * np.linalg.norm(back, axis=2)
    signed = dot(cross, axis[:, None]) / np.maximum(product, 1.0e-25)
    return signed, axis, area


class QuadAudit:
    """Measure the same ordered quads on each frame. Never infer Blender's diagonal."""

    def __init__(self, quads, ids, groups):
        self.q = np.asarray(quads, dtype=int).reshape(-1, 4)
        self.ids = np.asarray(ids, dtype=int)
        self.groups = groups
        self.original = None
        check(len(self.q) == len(self.ids) and (np.diff(self.ids) > 0).all(), "四边面编号无效")

    @classmethod
    def from_mesh(cls, mesh, groups):
        from .live import array

        starts = array(mesh.polygons, "loop_start", 1, "i").ravel()
        ids = np.flatnonzero(np.diff(np.r_[starts, len(mesh.loops)]) == 4)
        corners = array(mesh.loops, "vertex_index", 1, "i").ravel()
        return cls(corners[starts[ids, None] + np.arange(4)], ids, groups)

    def read(self, p, tri, owner):
        check(np.isfinite(p).all(), "含非有限坐标")
        a, b, c = p[tri].transpose(1, 0, 2)
        collapsed = np.linalg.norm(np.cross(b - a, c - a), axis=1) <= 1.0e-12
        base = dict(全部退化三角数=int(collapsed.sum()), 退化面号=np.unique(owner[collapsed])[:64].tolist())
        if not len(self.q):
            return dict(
                **base,
                四边面数=0,
                局部非凸面数=0,
                反向三角面数=0,
                换对角数=0,
                非凸面号=[],
                新增疑点面数=0,
                重点=[],
            )
        check(len(owner) == len(tri) and (np.diff(owner) >= 0).all(), "求值三角面顺序变化")
        start = np.searchsorted(owner, self.ids)
        check((np.searchsorted(owner, self.ids, side="right") - start == 2).all(), "四边面没有一对三角面")
        two = tri[start[:, None] + np.arange(2)]
        # Both triangles together contain each boundary vertex and the two
        # diagonal endpoints a second time. Check membership before comparing.
        counts = (self.q[:, :, None] == two.reshape(-1, 1, 6)).sum(axis=2)
        diagonal = counts[:, 0] == 2
        check(
            (
                (counts[:, 0] == counts[:, 2])
                & (counts[:, 1] == counts[:, 3])
                & (counts[:, 0] + counts[:, 1] == 3)
                & (counts.min(axis=1) == 1)
            ).all(),
            "实际三角面与记录的四边面不符",
        )
        values, normal, area = angle_field(p[self.q])
        a, b, c = p[two].transpose(2, 0, 1, 3)
        axes = np.cross(b - a, c - a)
        length = np.linalg.norm(axes, axis=2)
        bad_tri = (length <= 1.0e-12) | (dot(axes, normal[:, None]) <= 0)
        worst = values.min(axis=1)
        concave = (worst <= 0) | (area <= 1.0e-12)
        affected = concave | bad_tri.any(axis=1)
        if self.original is None:
            self.original = diagonal.copy(), affected.copy()
        before, existing = self.original
        peaks = np.flatnonzero(affected)
        peaks = peaks[np.argsort(worst[peaks], kind="stable")]
        points = np.unique(self.q[peaks].ravel())
        details = []
        for k in peaks[:64]:
            face = int(self.ids[k])
            local = int(values[k].argmin())
            names = [tag for first, stop, tag, _ in self.groups if first <= face < stop]
            valid = length[k].min() > 1.0e-12
            cosine = dot(*axes[k]) / length[k].prod() if valid else None
            details.append(
                dict(
                    面号=face,
                    面组=names,
                    点号=self.q[k].tolist(),
                    最差角点=int(self.q[k, local]),
                    最小有向正弦=round(float(worst[k]), 7),
                    实际对角=self.q[k, (0 if diagonal[k] else 1) :: 2].tolist(),
                    换对角=bool(before[k] != diagonal[k]),
                    非正三角数=int(bad_tri[k].sum()),
                    面内折角度=round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 5)
                    if valid
                    else None,
                    中心mm=p[self.q[k]].mean(axis=0).round(6).tolist(),
                )
            )
        return dict(
            **base,
            非凸面号=self.ids[concave][:4096].tolist(),
            四边面数=len(self.q),
            局部非凸面数=int(concave.sum()),
            反向三角面数=int(bad_tri.sum()),
            新增疑点面数=int((affected & ~existing).sum()),
            换对角数=int((before != diagonal).sum()),
            最小有向正弦=round(float(worst.min()), 7),
            重点=details,
            省略面数=max(0, len(peaks) - len(details)),
            点号=points[:1024].tolist(),
            省略点数=max(0, len(points) - 1024),
        )


def summarize(rows):
    result = {}
    for name in rows[0]["面角"]:
        readings = [(r["名称"], r["面角"][name]) for r in rows]
        peak, rec = max(readings, key=lambda item: item[1]["局部非凸面数"])
        result[name] = dict(
            四边面数=rec["四边面数"],
            局部非凸峰档=peak if rec["局部非凸面数"] else None,
            局部非凸面峰数=rec["局部非凸面数"],
            首次非凸档=next((label for label, row in readings if row["局部非凸面数"]), None),
            退化三角峰数=max(row["全部退化三角数"] for _, row in readings),
            反向三角峰数=max(row["反向三角面数"] for _, row in readings),
            换对角峰数=max(row["换对角数"] for _, row in readings),
            峰档示例=rec["重点"][:2],
        )
    return result
