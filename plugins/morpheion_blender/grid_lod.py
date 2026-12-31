# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Conforming longest-edge bisection for motion samples on regular quad grids."""

import numpy as np

from .core import check
from .lod_guard import grid_guard, policy_for_plan


class Grid:
    """A forest of paired binary triangles. Indices are row-major source IDs."""

    def __init__(self, rows, cols, wrap, tile, protect=()):
        width = cols if wrap else cols - 1
        check(
            type(wrap) is bool and type(tile) is int and tile in (2, 4, 8, 16, 32, 64),
            "闭环须为布尔，块宽须为 2 至 64 的二次幂",
        )
        check(rows > 1 and width > 0 and (not wrap or cols >= 3), "网格至少两行两列，闭环至少三列")
        # Use the requested width as an upper bound. Never merge opposite arcs
        # into a single edge, or extrapolate geometry into a partial tile.
        while tile > 2 and (rows - 1 < tile or width < (3 if wrap else 1) * tile):
            tile //= 2
        check(rows * cols < 2**31, "网格过大")
        self.shape = rows, cols
        self.width = width
        self.size = rows * cols
        self.lock = np.zeros(self.shape, bool)
        self.lock[[0, -1]] = True
        if not wrap:
            self.lock[:, [0, -1]] = True
        ids = np.asarray(protect)
        if ids.size:
            check(
                ids.ndim == 1 and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < self.size,
                "保护点号越界或格式错误",
            )
            self.lock.flat[ids] = True

        def index(points):
            return points[..., 0] * cols + points[..., 1] % cols

        # Keep column numbers unwrapped until the midpoints have been computed.
        x, y = np.indices((rows - 1, width), dtype=np.int32)
        corners = np.stack((x, y), axis=-1).reshape(-1, 1, 2)
        offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.int32)
        self.cells = index(corners + offsets)
        self.main = ((x + y) % 2 == 0).ravel()
        height = (rows - 1) // tile * tile
        span = width // tile * tile if not wrap or width >= 3 * tile else 0
        self.fringe = ((x >= height) | (y >= span)).ravel()
        # A unit-quad band and all its corners stay intact, including the
        # column-0 wrap seam. Split closure propagates the boundary inward.
        self.lock.flat[self.cells[self.fringe]] = True
        origins = np.stack((x[:height:tile, :span:tile], y[:height:tile, :span:tile]), -1).reshape(-1, 1, 2)
        squares = origins + offsets * tile
        abc = squares[:, [[1, 2, 0], [3, 0, 2]]].reshape(-1, 3, 2)
        self.lock.flat[index(squares)] = True
        self.levels = []
        self.stencils = []
        for _ in range(2 * (tile.bit_length() - 1)):
            a, b, c = abc.transpose(1, 0, 2)
            d = (b + c) // 2
            mid = index(d)
            tri = index(abc)
            self.levels.append((mid, tri))
            unique, at = np.unique(mid, return_index=True)
            self.stencils.append((unique, tri[at, 1], tri[at, 2]))
            abc = np.stack((d, a, b, d, c, a), axis=1).reshape(-1, 3, 2)
        self.leaves = index(abc)
        self.cell_ids = abc[:, :, 0].min(1) * width + abc[:, :, 1].min(1)

    def close(self, keep):
        """Mark both parents of every active diamond, including across the seam."""
        keep |= self.lock.ravel()
        for (mid, _), (child, _) in zip(self.levels[-2::-1], self.levels[:0:-1]):
            keep[mid[keep[child].reshape(-1, 2).any(1)]] = True

    def faces(self, keep):
        active = np.ones(len(self.levels[0][0]), bool)
        parts = []
        for mid, tri in self.levels:
            halves = keep[mid]
            parts.append(tri[active & ~halves])
            active = np.repeat(active & halves, 2)
        # Preserve the original quad (including its native diagonal) if unmodified.
        full = np.bincount(self.cell_ids[active], minlength=len(self.cells)) == 2
        parts.append(self.leaves[active & ~full[self.cell_ids]])
        full |= self.fringe
        return np.vstack(parts), self.cells[full], full

    def interpolate(self, values, keep):
        out = values.copy()
        for mid, a, b in self.stencils:
            drop = ~keep[mid]
            out[mid[drop]] = (out[a[drop]] + out[b[drop]]) * 0.5
        return out

    def errors(self, values, diag, keep, full):
        """All original nodes and all possible diagonal crossings in parameter space."""
        out = self.interpolate(values, keep)
        j = np.flatnonzero(~full & (self.main != diag))
        a, b, c, d = self.cells[j].T
        # If a new diagonal crosses an old one, its midpoint is an overlay vertex.
        u, v = np.where(self.main[j], [a, c], [b, d])
        p, q = np.where(self.main[j], [b, d], [a, c])
        return out - values, j, ((out[u] - values[p]) + (out[v] - values[q])) * 0.5


def peak(delta, vectors):
    if vectors:
        return np.linalg.norm(delta, axis=1)
    return np.abs(delta).max(axis=1)


def fields(data, grid, limits):
    """Yield position / normal vectors per sample and optional point attributes."""
    shape = grid.shape
    pos = data["positions"]
    check(pos.ndim == 4 and pos.shape[0] > 0 and pos.shape[1:] == (*shape, 3), "positions 尺寸错误")
    diag = data.get("diagonal")
    if diag is not None:
        check(
            diag.shape == (len(pos), shape[0] - 1, grid.width) and diag.dtype == bool,
            "diagonal 须逐样本逐格给布尔值",
        )
    default = np.ones(len(grid.cells), bool)
    for name in ("positions", "normals", "attributes"):
        if name not in data:
            continue
        val = data[name]
        vector = name != "attributes"
        if vector:
            check(val.shape == pos.shape, "法线须逐姿逐点提供")
        else:
            check(val.ndim == 3 and val.shape[:2] == shape and val.shape[2] > 0, "属性须为静态逐点通道")
            val = val[None]
        check(val.dtype.kind in "fiu" and np.isfinite(val).all(), "坐标、法线或属性非法")
        limit = limits[name]
        check(type(limit) in (int, float) and np.isfinite(limit) and limit > 0, "各误差上限必须为正有限数")
        for i, sample in enumerate(val):
            v = np.asarray(sample, dtype=float).reshape(grid.size, -1)
            if name == "normals":
                check(np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5), "法线须为单位向量")
            if diag is None:
                diagonals = (default,)
            elif vector:
                diagonals = (diag[i].ravel(),)
            else:
                # Static attributes may see either diagonal as the grid deforms.
                diagonals = (diag.all(0).ravel(), diag.any(0).ravel())
            for side in diagonals:
                yield name, v, side, vector, limit


def reduce_grid(
    data,
    *,
    wrap=False,
    tile=4,
    protect=(),
    motion=None,
    velocity=None,
    max_gap=None,
    verify=None,
    repair=False,
    guard=False,
    guard_report=None,
    **limits,
):
    """Return source-indexed triangles, intact quads and measured interpolation errors."""
    check("positions" in data and data["positions"].ndim == 4, "需要 positions[姿势,行,列,3]")
    check(
        set(data) <= {"diagonal", "positions", "attributes", "normals", "times", "clips"}
        and set(limits) == set(data) - {"diagonal", "times", "clips"},
        "须为每种输入场提供对应限差",
    )
    grid = Grid(*data["positions"].shape[1:3], wrap, tile, protect)
    keep = grid.lock.ravel().copy()
    inputs = list(fields(data, grid, limits))
    check(not repair or verify is not None, "局部恢复需已有网格索引")
    count = len(data["positions"])
    if "times" in data:
        from .lod_motion import timelines
        from .patch_lod import limit as positive_limit

        check(count >= 2 and velocity is not None, "带时间的网格需要至少两姿和 velocity")
        velocity = positive_limit(velocity)
        tracks = timelines(
            data["times"], count, None if max_gap is None else positive_limit(max_gap), data.get("clips")
        )
        times = tracks[0][1][0]
        start = {}
        order = []
        for _, (_, sequence) in tracks:
            start[len(order)] = inputs[sequence.min()]
            order.extend(sequence)
        inputs = [inputs[i] for i in order] + inputs[count:]
    else:
        check("clips" not in data and velocity is None and max_gap is None, "动作分组及速度需要 times")
    if motion is not None:
        check(
            type(motion) in (int, float)
            and np.isfinite(motion)
            and motion > 0
            and len(data["positions"]) >= 2,
            "运动限差需给定正有限值及至少两个样本",
        )
    policy = policy_for_plan(guard, verify)
    mask = grid_guard(data, grid, policy) if policy else None
    if mask is not None and guard_report is not None:
        guard_report.update(mask.report())
    if verify is not None:
        check(
            set(verify) - {"guard_config"} == {"ids", "triangles", "quads"}
            and all(v.dtype.kind in "iu" for k, v in verify.items() if k != "guard_config"),
            "网格索引字段不完整",
        )
        ids = verify["ids"]
        check(ids.ndim == 1 and ids.size and ids.min() >= 0 and ids.max() < grid.size, "保留网格点号无效")
        keep[ids] = True
    else:
        for _, values, _, vectors, limit in inputs:
            for mid, a, b in grid.stencils:
                err = peak(values[mid] - (values[a] + values[b]) * 0.5, vectors)
                keep[mid[err > limit]] = True
    # A midpoint can pass locally and still drift when both endpoints change.
    # Re-evaluate the entire piecewise linear field and reinsert failing sites.
    while True:
        grid.close(keep)
        tri, quad, full = grid.faces(keep)
        if verify is not None:
            check(
                np.array_equal(np.flatnonzero(keep), ids)
                and np.array_equal(tri, verify["triangles"])
                and np.array_equal(quad, verify["quads"]),
                "原拓扑、必保点或共边细化层级不匹配",
            )
        if mask is not None:
            if (mask.blocked & ~keep).any():
                check(verify is None or repair, "已有网格改动了动态保护区")
                keep |= mask.blocked
                verify = None
                continue
            check(full[mask.protected_faces].all(), "保护区未能保留原四边面")
        add = np.zeros_like(keep)
        worst = {}
        ref = prev = None
        if motion is not None or velocity is not None:
            # Cell centres include crossings even when the pose diagonals change.
            a, b, c, d = grid.cells.T
            u, v = np.where(grid.main, [a, c], [b, d])

            def residual(raw, cell, crossing):
                mid = (raw[u] + raw[v]) * 0.5
                mid[cell] = crossing
                return raw, mid

        for i, (name, values, diag, vectors, limit) in enumerate(inputs):
            raw, cell, crossing = grid.errors(values, diag, keep, full)
            e, ec = peak(raw, vectors), peak(crossing, vectors)
            worst[name] = float(max(worst.get(name, 0), e.max(), ec.max(initial=0)))
            add[e > limit] = True
            add[grid.cells[cell[ec > limit]]] = True
            if name == "positions" and (motion is not None or velocity is not None):
                if velocity is not None and i in start:
                    prev = None
                    if motion is not None:
                        _, base, side, _, _ = start[i]
                        ref = residual(*grid.errors(base, side, keep, full))
                now = residual(raw, cell, crossing)

                def compare(key, prior, bound, step=1.0):
                    diff = peak(now[0] - prior[0], True) / step
                    cdiff = peak(now[1] - prior[1], True) / step
                    worst[key] = float(max(worst.get(key, 0), diff.max(), cdiff.max()))
                    add[diff > bound] = True
                    add[grid.cells[cdiff > bound]] = True

                if motion is not None:
                    if ref is None:
                        ref = now
                    compare("motion", ref, motion)
                if velocity is not None:
                    if prev is not None:
                        compare("velocity", prev, velocity, times[order[i]] - times[order[i - 1]])
                    prev = now
        if not add.any():
            break
        check(verify is None or repair, f"已有网格在给定姿势下超差 {worst}")
        verify = None  # The old connectivity was checked before allowing additions.
        check((add & ~keep).any(), "未能消除对角形差")
        keep |= add
    result = dict(ids=np.flatnonzero(keep), triangles=tri, quads=quad)
    if mask is not None:
        result["guard_config"] = mask.config()
    return result, worst
