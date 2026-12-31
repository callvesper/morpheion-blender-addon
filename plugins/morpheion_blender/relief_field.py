# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Local world-space displacement for a batch of depth handles, in mm.

Solve the handles together. Compact C4 radial weights keep one handle from
becoming a row or column of a tensor-product surface. Only the displacement
is fitted. The source vertices and their connectivity are never smoothed.
"""

import numpy as np
from .core import smootherstep as smooth
from .core import check
from .routes import vec, number


def kernel(xy, centers, radii):
    # Wendland C4 for dimensions two and three, normalized at the centre.
    ab = (xy[:, None, :] - centers) / radii
    r = np.minimum(1, np.sqrt(np.einsum("ijk,ijk->ij", ab, ab)))
    return (1 - r) ** 6 * (1 + 6 * r + (35 / 3) * r * r)


class DepthField:
    def __init__(self, spec):
        allowed = {"视向", "深度窗", "支撑", "落点", "镜像", "正则", "边窗", "限移"}
        check(
            type(spec) is dict and {"视向", "深度窗", "支撑", "落点"} <= set(spec) <= allowed,
            "纵深笔需要视向、深度窗、支撑及散点",
        )
        view = spec["视向"]
        check(view in ("X", "Y", "Z", "-X", "-Y", "-Z"), "深度方向无效")
        self.axis = "XYZ".index(view[-1])
        self.axes = [j for j in range(3) if j != self.axis]
        self.sign = -1 if view.startswith("-") else 1
        self.a, self.b = vec(spec["深度窗"], 2, 1.0e5, "深度窗")
        check(self.b > self.a, "深度窗由远至近给出")
        self.radii = np.asarray(vec(spec["支撑"], 2, 1.0e4, "支撑半径"))
        check(self.radii.min() >= 0.05, "支撑半径太小")
        self.limit = number(spec.get("限移", 24), 0.001, 1.0e3, "限移")
        self.gate = spec.get("边窗")
        if self.gate is not None:
            check(type(self.gate) is list and len(self.gate) == 2, "边窗给每个平面轴四个数")
            self.gate = [vec(a, 4, 1.0e5, "边窗") for a in self.gate]
            check(all(a < b <= c < d for a, b, c, d in self.gate), "边窗需从低到高，内边界可以重合")
        sym = spec.get("镜像", False)
        check(type(sym) is bool, "镜像为布尔值")
        samples = spec["落点"]
        check(type(samples) is list and 1 <= len(samples) <= 160, "纵深笔需1到160个落点")
        a = np.array([vec(v, 3, 1.0e5, "落点") for v in samples])
        if sym:
            check(np.all(a[:, 0] >= 0), "镜像时只在横轴非负侧给落点")
            a = np.vstack((a, a[a[:, 0] > 0] * [-1.0, 1.0, 1.0]))
            if self.gate is not None:
                left = self.gate[0]
                check(left[0] == -left[3] and left[1] == -left[2], "镜像横向边窗需对称")
        self.centers = a[:, :2]
        target = a[:, 2]
        check(len(np.unique(self.centers, axis=0)) == len(a), "落点重复，合并同点约束")
        check(abs(target).max() <= self.limit, "落点超过限移")
        check(np.all(self.weight(self.centers) > 1 - 1.0e-10), "落点必须位于边窗全权区内")
        K = kernel(self.centers, self.centers, self.radii)
        reg = number(spec.get("正则", 0.012), 0, 1, "正则")
        system = K + np.eye(len(K)) * reg
        check(np.linalg.cond(system) < 1.0e9, "落点过密，请减少约束或增大正则")
        self.coeff = np.linalg.solve(system, target)
        self.residual = float(np.max(np.abs(K @ self.coeff - target)))

    def weight(self, xy):
        w = np.ones(len(xy))
        if self.gate is not None:
            for v, (a, b, c, d) in zip(xy.T, self.gate):
                w *= smooth((v - a) / (b - a)) * smooth((d - v) / (d - c))
        return w

    def sample(self, xy):
        xy = np.asarray(xy, float)
        check(xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), "纵深采样需要有限平面点")
        out = self.weight(xy)
        active = np.flatnonzero(out > 0)
        for i in range(0, len(active), 2048):
            ids = active[i : i + 2048]
            out[ids] *= kernel(xy[ids], self.centers, self.radii) @ self.coeff
        return out

    def apply(self, points):
        p = np.array(points, float, copy=True)
        check(p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all(), "纵深输入不是有限三维点")
        k = self.axis
        t = (self.sign * p[:, k] - self.a) / (self.b - self.a)
        use = t > 0
        du = self.sample(p[use][:, self.axes])
        check(np.max(np.abs(du), initial=0) <= self.limit, "深度场超出限移")
        # max slope of the quintic ramp is 1.875. A single column must
        # remain monotone through the entire depth window, not just at handles.
        check(np.all(du > -(self.b - self.a) / 1.875), "纵深场可能折返，请加宽深度窗")
        p[use, k] += self.sign * du * smooth(t[use])
        return p


def edit(mesh, pen):
    """Common loft and add-on path for the depth brush."""
    from .function_mesh import check_quads
    from .forms import edited

    check(set(pen) == {"散点纵深"}, "散点纵深单独成笔")
    field = DepthField(pen["散点纵深"])
    p = mesh["v"]
    q = field.apply(p)
    check_quads(q, mesh["四边形"])
    result = edited(mesh, q)
    check(result["影响点"] > 0, "落点未触及深度窗内的材料点")
    check(not result.get("翻面或垂直"), "散点纵深导致翻面或垂直")
    k = int(np.argmax(abs(q[:, field.axis] - p[:, field.axis])))
    result.update(
        距离="散点纵深",
        拟合峰差mm=round(field.residual, 8),
        落点含镜像=len(field.centers),
        控点=[dict(点=k, 实移mm=(q[k] - p[k]).round(6).tolist())],
    )
    return result, q


def fair(coords, depth, selected, radii):
    """Fit local planes on a single-valued projected patch. Do not mix hidden layers."""
    coords, depth, radii = [np.asarray(p, float) for p in (coords, depth, radii)]
    selected = np.asarray(selected, bool)
    check(
        coords.shape == (*depth.shape, 2)
        and selected.shape == radii.shape == depth.shape
        and depth.size
        and all(np.isfinite(x).all() for x in (coords, radii, depth))
        and (radii[selected] > 0).all(),
        "局部拟合需同域有限值与正半径",
    )
    xy = coords.reshape(-1, 2)
    heights = depth.ravel()
    filtered = heights.copy()
    # Gaussian local linear regression removes first-order sampling bias near
    # the corner of a patch. No dependency outside the supplied surface.
    active = np.flatnonzero(selected.ravel())
    step = max(1, 480000 // len(xy))
    for start in range(0, len(active), step):
        ids = active[start : start + step]
        width = radii.ravel()[ids]
        delta = xy[None, :, :] - xy[ids, None, :]
        dist2 = np.einsum("ijk,ijk->ij", delta, delta) / width[:, None] ** 2
        i, j = np.where(dist2 < 9)
        local = np.column_stack((np.ones(len(i)), delta[i, j]))
        w = np.exp(-0.5 * dist2[i, j])
        st = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
        mat = np.add.reduceat(local[:, :, None] * local[:, None, :] * w[:, None, None], st, axis=0)
        rhs = np.add.reduceat(local * (w * heights[j])[:, None], st, axis=0)
        solution = np.linalg.solve(mat + 1e-9 * np.eye(3), rhs[:, :, None])[:, 0, 0]
        filtered[ids] = solution
    return filtered.reshape(depth.shape)
