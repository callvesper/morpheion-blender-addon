# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Source-only deformation masks. No skeleton, axis, vertex naming or scene assumptions."""

import numpy as np

from .core import check


def options(value):
    if value is False:
        return None
    if value is True:
        value = {}
    check(
        isinstance(value, dict) and value.keys() <= {"stretch", "bend", "rim"},
        "guard 只接受布尔或 stretch、bend、rim",
    )
    params = dict({"stretch": 0.15, "bend": 20.0, "rim": True}, **value)
    for name in ("stretch", "bend"):
        x = params[name]
        check(type(x) in (float, int) and np.isfinite(x) and x > 0, f"guard.{name} 应为有限正数")
    check(params["bend"] <= 180 and type(params["rim"]) is bool, "折角上限为 180 度，rim 应为布尔")
    return params


def policy_for_plan(value, plan):
    """Keep the effective settings on later CLI checks, even without --guard."""
    if plan is None or "guard_config" not in plan:
        return options(value)
    saved = plan["guard_config"]
    check(saved.shape == (3,) and saved.dtype == np.dtype(float) and saved[2] in (0, 1), "索引的保护配置损坏")
    params = options(dict(stretch=float(saved[0]), bend=float(saved[1]), rim=bool(saved[2])))
    check(
        value is True or value is False or options(value) == params,
        "保护配置与原方案不符，请用原配置复验或重新生成",
    )
    return params


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def hinges(f):
    # Input faces are already consistently wound. Adjacent normals must be
    # ordered consistently between frames, not by an angle-dependent rule.
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.sort(e, axis=1)
    order = np.lexsort((edges[:, 0], edges[:, 1]))
    pairs = np.all(edges[order[1:]] == edges[order[:-1]], axis=1)
    left = order[:-1][pairs]
    right = order[1:][pairs]
    check(
        np.array_equal(e[left], e[right, ::-1]) and not (pairs[1:] & pairs[:-1]).any(), "保护检测要求有向流形"
    )
    single = np.ones(len(e), bool)
    single[left] = single[right] = False
    return e[left], left // 3, right // 3, e[single]


def measurements(x, f, edge, left, right):
    a, b, c = x[f].transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    area = np.sqrt(dot(n, n))
    base = np.sqrt(dot(u, u))
    check(np.all(np.isfinite(area) & (area > 0) & (base > 0)), "保护检查遇到退化面")
    # Local upper triangular coordinates, removing rigid motion.
    frame = base, dot(u, v) / base, area / base
    n /= area[:, None]
    axis = x[edge[:, 1]] - x[edge[:, 0]]
    axis /= np.sqrt(dot(axis, axis))[:, None]
    l, r = n[left], n[right]
    angle = np.arctan2(dot(axis, np.cross(l, r)), dot(l, r))
    return frame, angle


def strain(reference, now):
    """Both singular values of the 2x2 tangent map, including off-axis shear."""
    a, b, c = reference
    d, e, h = now
    x = d / a
    y = (e - x * b) / c
    z = h / c
    hi = (np.hypot(x + z, y) + np.hypot(x - z, y)) * 0.5
    lo = x * z / hi
    return np.maximum(hi - 1, 1 - lo)


def per_vertex(size, vertices, values):
    peak = np.zeros(size)
    for col in vertices.T:
        np.maximum.at(peak, col, values)
    return peak


class Guard:
    """Protect affected triangles and each marked point's complete incident faces."""

    def __init__(self, poses, triangles, params, cells=None, switch=None):
        self.params = params
        self.size = len(poses[0])
        check(len(poses) >= 2, "动态保护至少需要两个姿势")
        f = triangles
        edge, left, right, border = hinges(f)
        chart, angle = measurements(np.asarray(poses[0], float), f, edge, left, right)
        shape = np.zeros(len(f))
        fold = np.zeros(len(edge))
        for p in poses[1:]:
            current, a = measurements(np.asarray(p, float), f, edge, left, right)
            shape = np.maximum(shape, strain(chart, current))
            # Signed rotation in (-pi,pi], including folds changing sign.
            diff = a - angle
            fold = np.maximum(fold, np.abs(np.arctan2(np.sin(diff), np.cos(diff))))
        check(np.isfinite(shape).all() and np.isfinite(fold).all(), "保护检查出现无效度量")
        self.stretch = per_vertex(self.size, f, shape)
        self.bend = per_vertex(self.size, edge, np.degrees(fold))
        flags = np.zeros(self.size, np.uint8)
        flags[self.stretch >= params["stretch"]] |= 1
        flags[self.bend >= params["bend"]] |= 2
        if params["rim"]:
            flags[border] |= 4
        if switch is not None:
            flags[cells[switch]] |= 8
        faces = f if cells is None else cells
        affected = np.any(flags[faces] != 0, axis=1)
        self.flags = flags
        self.blocked = flags != 0
        self.blocked[faces[affected]] = True
        self.protected_faces = np.flatnonzero(affected)

    def config(self):
        return np.array([self.params[k] for k in ("stretch", "bend", "rim")], float)

    def report(self):
        return dict(
            参数=self.params,
            拉伸点=int(np.count_nonzero(self.flags & 1)),
            折叠点=int(np.count_nonzero(self.flags & 2)),
            开边点=int(np.count_nonzero(self.flags & 4)),
            换对角点=int(np.count_nonzero(self.flags & 8)),
            标记点=int(np.count_nonzero(self.flags)),
            含邻面保护点=int(self.blocked.sum()),
            原样面数=len(self.protected_faces),
            最大主伸长变化=float(self.stretch.max()),
            最大折角变化度=float(self.bend.max()),
        )

    def save(self, path):
        with path.open("xb") as stream:
            np.savez(
                stream,
                flags=self.flags,
                blocked=self.blocked,
                stretch=self.stretch,
                bend=self.bend,
                protected_faces=self.protected_faces,
            )

    def verify(self, original, mesh):
        # Exact source IDs, not just the survival of the marked vertices.
        ids = self.protected_faces
        source = mesh["source_faces"]
        check(np.isin(ids, source).all(), "保护面丢失")
        check(np.array_equal(original[ids], mesh["triangles"][np.searchsorted(source, ids)]), "保护面已改变")


def grid_guard(data, grid, params):
    cells = grid.cells
    poses = data["positions"].reshape(len(data["positions"]), grid.size, 3)
    side = data.get("diagonal")
    switch = np.zeros(len(cells), bool)
    if side is not None:
        first = side[0].ravel()
        switch = np.any(side != side[0], axis=0).ravel()
        cells = np.where(first[:, None], cells, np.roll(cells, -1, axis=1))
    # Dynamic diagonals make a common hinge undefined. Freeze the entire
    # switching cell and its neighbours rather than testing a fictitious edge.
    f = cells[~switch][:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    return Guard(poses, f, params, grid.cells, switch)
