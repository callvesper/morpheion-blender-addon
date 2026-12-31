# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Affine prolongation and conservative return to the original material grid."""

import hashlib
import numpy as np

from .core import check


class Stencil:
    """Only modified rows are stored. Original point IDs always remain a prefix."""

    def __init__(self, n, count, updates):
        self.n, self.count = n, count
        self.ids = np.asarray(sorted(updates), int)
        self.old = self.ids[self.ids < n]
        check(
            np.array_equal(self.ids[len(self.old) :], np.arange(n, count)) and (self.ids >= 0).all(),
            "缺少新增点的来源",
        )
        rows = [updates[i] for i in self.ids]
        width = np.fromiter(map(len, rows), int)
        self.start = np.cumsum(width) - width
        self.row = np.repeat(self.ids, width)
        self.col = np.fromiter((i for r in rows for i in r), int)
        self.w = np.fromiter((w for r in rows for w in r.values()), float)
        check(
            (width > 0).all()
            and (self.w >= 0).all()
            and (self.col >= 0).all()
            and (self.col < n).all()
            and np.allclose(np.add.reduceat(self.w, self.start), 1, rtol=0, atol=1e-12),
            "点权重不守恒或来源越界",
        )

    def apply(self, x):
        x = np.asarray(x, dtype=float)
        check(x.ndim in (1, 2) and len(x) == self.n and np.isfinite(x).all(), "映射输入的点数或取值不符")
        out = np.empty((self.count, *x.shape[1:]), float)
        out[: self.n] = x
        w = self.w if x.ndim == 1 else self.w[:, None]
        out[self.ids] = np.add.reduceat(x[self.col] * w, self.start, axis=0)
        return out

    def transpose(self, y):
        out = y[: self.n].copy()
        out[self.old] = 0.0
        weighted = y[self.row] * (self.w[:, None] if out.ndim == 2 else self.w)
        np.add.at(out, self.col, weighted)
        return out

    def describe(self, k):
        check(type(k) is int and 0 <= k < self.count, "点号越界")
        j = int(np.searchsorted(self.ids, k))
        if j == len(self.ids) or self.ids[j] != k:
            return {k: 1.0}
        span = slice(self.start[j], self.start[j + 1] if j + 1 < len(self.start) else None)
        return dict(zip(self.col[span].tolist(), self.w[span].tolist()))

    def stamp(self):
        h = hashlib.sha256()
        for x, t in (([self.n, self.count], "<i8"), (self.row, "<i8"), (self.col, "<i8"), (self.w, "<f8")):
            h.update(np.ascontiguousarray(x, dtype=t))
        return h.hexdigest()


class Transfer:
    def __init__(self, n):
        self.n = self.count = n
        self.steps = []

    def append(self, step):
        check(step.n == self.count, "相邻两次布线映射未对齐")
        self.steps.append(step)
        self.count = step.count

    def apply(self, x):
        check(len(x) == self.n, "粗网点数变化")
        for step in self.steps:
            x = step.apply(x)
        return x

    def transpose(self, y):
        check(len(y) == self.count, "密网点数变化")
        for step in reversed(self.steps):
            y = step.transpose(y)
        return y

    def describe(self, k):
        data = {k: 1.0}
        for step in reversed(self.steps):
            before = {}
            for i, w in data.items():
                for j, t in step.describe(i).items():
                    before[j] = before.get(j, 0.0) + w * t
            data = before
        return [[i, w] for i, w in sorted(data.items())]

    def movable(self):
        moved = np.zeros(self.n, bool)
        for step in self.steps:
            moved[step.old[step.old < self.n]] = True
        return moved

    def restrict(self, dense):
        """Fix every interpolatory source vertex. Solve only for smoothed vertices.

        High-frequency detail unsupported by the coarse grid is measured by
        a second forward pass. The caller must enforce the error budget.
        """
        dense = np.asarray(dense, float)
        check(dense.shape == (self.count, 3) and np.isfinite(dense).all(), "回传需要密网逐点位移")
        result = dense[: self.n].copy()
        free = self.movable()
        iterations = 0
        if free.any():
            r = self.transpose(dense - self.apply(result))
            r[~free] = 0
            p = r.copy()
            norm = (r * r).sum()
            for _ in range(96):
                if norm <= 1e-22:
                    break
                ax = self.apply(p)
                denom = (ax * ax).sum()
                check(denom > 1e-24, "细分约束退化，无法回传")
                alpha = norm / denom
                result += alpha * p
                r -= alpha * self.transpose(ax)
                r[~free] = 0
                new = (r * r).sum()
                p = r + p * (new / norm)
                norm = new
                iterations += 1
        gap = np.linalg.norm(self.apply(result) - dense, axis=1)
        return result, gap, iterations

    def to_data(self):
        """Bounded passive rows for direct comparison of two Blender evaluations."""
        import base64
        import zlib

        steps = []
        for s in self.steps:
            raw = s.row.astype("<u4").tobytes() + s.col.astype("<u4").tobytes() + s.w.astype("<f8").tobytes()
            steps.append(
                dict(
                    点数=s.count,
                    项=len(s.row),
                    数据=base64.b64encode(zlib.compress(raw, 4)).decode("ascii"),
                    摘要=s.stamp(),
                )
            )
        return dict(源点数=self.n, 映射=steps)

    @classmethod
    def from_data(cls, data):
        import base64
        import zlib

        check(
            type(data) is dict
            and set(data) == {"源点数", "映射"}
            and type(data["源点数"]) is int
            and 3 <= data["源点数"] <= 250000
            and type(data["映射"]) is list
            and 1 <= len(data["映射"]) <= 16,
            "无效跨密度数据",
        )
        obj = cls(data["源点数"])
        terms = 0
        for r in data["映射"]:
            check(
                type(r) is dict
                and set(r) == {"点数", "项", "数据", "摘要"}
                and type(r["点数"]) is int
                and obj.count <= r["点数"] <= 250000
                and type(r["项"]) is int
                and r["项"] >= 0
                and type(r["数据"]) is str,
                "无效点映射",
            )
            count = r["项"]
            terms += count
            check(terms <= 8000000 and len(r["数据"]) <= count * 24 + 128, "点映射过大")
            stream = zlib.decompressobj()
            try:
                raw = stream.decompress(base64.b64decode(r["数据"], validate=True), count * 16 + 1)
            except (ValueError, zlib.error) as e:
                raise ValueError("点映射损坏") from e
            check(
                len(raw) == count * 16
                and stream.eof
                and not stream.unused_data
                and not stream.unconsumed_tail,
                "点映射长度错误",
            )
            step = Stencil(obj.count, obj.count, {})
            step.count = r["点数"]
            step.row, step.col = (
                np.frombuffer(raw, dtype="<u4", count=count * 2).reshape(2, count).astype(int)
            )
            step.w = np.frombuffer(raw, dtype="<f8", offset=count * 8)
            step.ids, step.start = np.unique(step.row, return_index=True)
            step.old = step.ids[step.ids < obj.count]
            check(
                (np.diff(step.row) >= 0).all()
                and (step.col < step.n).all()
                and (step.w >= 0).all()
                and np.array_equal(step.ids[len(step.old) :], np.arange(step.n, step.count))
                and np.allclose(np.add.reduceat(step.w, step.start), 1, atol=1e-12, rtol=0)
                and step.stamp() == r["摘要"],
                "点映射无效或摘要改变",
            )
            obj.append(step)
        return obj
