# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transfer material-stretch corrections from a second pose into one editable shape.

A sample maps each anchor displacement into world millimetres using a 3 by 3
linear map. The derivative of the smaller singular value or the area ratio
travels back with the transpose of that map. A proposal is not an acceptance.
Call confirm() on every actual evaluation, including the intervening poses.
"""

from copy import copy

import numpy as np

from .bend_pack import Skin, lengths
from .core import check
from .hinge import Hinge, points
from .routes import number


def _vectors(data, shape, label):
    a = np.asarray(data)
    check(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(), label + " 形状或有限性错误")
    return a.astype(float, copy=False)


def _inverse_frame(window):
    # In the material tangent frame, the first edge points along the positive x axis.
    a, b, _, _, s = window.reference
    width = np.sqrt(a)
    check(np.all(width > 1.0e-10) and np.all(s > 1.0e-10), "折角窗有退化材料")
    inverse = np.zeros((len(a), 2, 2))
    inverse[:, 0, 0] = 1.0 / width
    inverse[:, 0, 1] = -b / (width * s)
    inverse[:, 1, 1] = width / s
    return inverse


def derivative(vertices, inverse, *, area=False, upper=False):
    """Corner derivatives of the minor stretch, major stretch or area ratio."""
    vertices = np.asarray(vertices)
    check(vertices.ndim == 3 and 1 <= len(vertices) <= 500000, "需要一组材料三角面")
    count = len(vertices)
    p = _vectors(vertices, (count, 3, 3), "三角面")
    m = _vectors(inverse, (count, 2, 2), "静止面逆基")
    check(type(area) is bool and type(upper) is bool and not (upper and area)
          and np.all(np.linalg.det(m) > 0.0), "材料基底或求导类型异常")
    deformation = (p[:, 1:] - p[:, :1]).transpose(0, 2, 1) @ m
    u, s, vh = np.linalg.svd(deformation, full_matrices=False)
    check(np.isfinite(s).all() and np.all(s[:, 1] > 1.0e-9), "已退化的三角面需先复原")

    def singular(k):
        direction = (m @ vh[:, k, :, None])[:, :, 0]
        barycentric = np.column_stack([-direction.sum(1), direction])
        return np.einsum("ni,nj->nij", barycentric, u[:, :, k])

    if area:
        return singular(1) * s[:, 0, None, None] + singular(0) * s[:, 1, None, None]
    selected = singular(0 if upper else 1)
    # At a repeated singular value the individual axes are undefined. Average the
    # symmetric subgradients to avoid privileging an arbitrary numerical basis.
    same = (s[:, 0] - s[:, 1]) <= 1.0e-10 * s[:, 0]
    if same.any():
        selected[same] = 0.5 * (selected[same] + singular(1 if upper else 0)[same])
    return selected


def options(raw=None):
    raw = {} if raw is None else raw
    params = {
        "下限": (0.5, 0.01, 1.0),
        "面积下限": (0.0, 0.0, 1.0),
        "步长": (0.72, 0.01, 1.0),
        "限移mm": (0.1, 0.0001, 1000.0),
    }
    check(type(raw) is dict and raw.keys() <= set(params) | {"迭代", "守住半长边界"}, "回传参数有未知项")
    result = {k: number(raw.get(k, default), lo, hi, k) for k, (default, lo, hi) in params.items()}
    rounds = raw.get("迭代", 7)
    guard = raw.get("守住半长边界", False)
    check(
        type(rounds) is int
        and 0 <= rounds <= 96
        and type(guard) is bool
        and (not guard or result["下限"] >= 0.5),
        "回传迭代与半长边界不匹配",
    )
    return dict(result, 迭代=rounds, 守住半长边界=guard)


class Relay:
    """Use the same material faces, hinge thresholds and point order as a Hinge."""

    def __init__(self, hinge, *, mobility=None):
        check(isinstance(hinge, Hinge), "需要已校验的折角窗")
        self.hinge = hinge
        self.ids = ids = hinge.ids.copy()
        self.n = len(ids)
        if mobility is None:
            mobility = np.ones(self.n)
        weight = _vectors(mobility, (self.n,), "增量权重")
        check(
            np.all((weight >= 0.0) & (weight <= 1.0)) and np.any(weight > 0.0),
            "增量权重要在 0 到 1 之间且有可动点",
        )
        self.weight = hinge.gain[hinge.movable] * weight
        self.nodes, local = np.unique(hinge.window.tri, return_inverse=True)
        self.local = local.reshape(-1, 3)
        self.positions = np.searchsorted(self.nodes, ids)
        check(np.all(self.nodes[self.positions] == ids), "折角窗包含未参与材料的点")
        self.inverse = _inverse_frame(hinge.window)
        known = np.full(len(self.nodes), -1, dtype=int)
        known[self.positions] = np.arange(self.n)
        locations = known[self.local]
        self.chosen = locations >= 0
        self.index = np.maximum(locations, 0)
        self.weights = self.chosen * self.weight[self.index]
        # Values need only the local triangle indices and the rest metric.
        self.window = copy(hinge.window)
        self.window.shape = (len(self.nodes), 3)
        self.window.tri = self.local
        self.window.reference = hinge.window.reference

    def transport(self, skin, anchor, sample, strength=1.0):
        """Map anchor-world displacements into a sample, with the actual shape coefficient."""
        check(isinstance(skin, Skin) and np.array_equal(skin.ids, self.ids), "回传和蒙皮点号必须同序")
        amount = number(strength, -1.0, 1.0, "形态系数")

        def field(matrices):
            v = skin.matrices(matrices)
            return (skin.w @ v.reshape(-1, 9)).reshape(-1, 3, 3)

        start = field(anchor)
        end = field(sample)
        s = np.linalg.svd(start, compute_uv=False)
        check(np.all(s[:, -1] > 1.0e-5), "校准姿势的混合蒙皮接近奇异")
        result = (end @ np.linalg.inv(start)) * amount
        return self._maps(result)

    def _maps(self, mapping):
        if mapping is None:
            return np.broadcast_to(np.eye(3), (self.n, 3, 3))
        maps = _vectors(mapping, (self.n, 3, 3), "位移映射")
        check(np.abs(maps).max() <= 1.0e4, "位移映射放大过大")
        return maps

    def _shift(self, d):
        data = _vectors(d, (self.n, 3), "校准位移")
        check(np.max(np.abs(data)) <= 1.0e5 and not np.any(data[self.weight == 0.0]), "位移过大或移动保护点")
        return data

    def move(self, delta, mapping=None):
        return np.einsum("nij,nj->ni", self._maps(mapping), self._shift(delta))

    def propose(self, delta, current, mapping=None, settings=None, *, guide=None, bound=None):
        """Adjust an anchor proposal by the pressure in one mapped sample.

        limit controls this pass only. bound, when supplied, limits total travel
        from the explicit guide (zero by default). Repeated passes must use the
        same guide if an aggregate budget is required.
        """
        cfg = options(settings)
        base = self._shift(delta)
        maps = self._maps(mapping)
        start = points(current, self.hinge.n)[self.nodes]
        seed = np.zeros_like(base) if guide is None else self._shift(guide)
        if bound is not None:
            ceiling = number(bound, 0.0001, 1000.0, "总限移mm") * self.weight
            check(np.all(lengths(base - seed) <= ceiling + 1.0e-8), "起始位移已越过总限移")
        active = np.linalg.norm(maps, axis=(1, 2)) * self.weight
        if not cfg["迭代"] or not np.any(active):
            return base.copy()
        limit = cfg["限移mm"] * self.weight
        low, _, _, _ = self.window.values(start)
        cutoff = np.full_like(low, cfg["下限"])
        if cfg["守住半长边界"]:
            # Avoid recruiting intact faces into severe compression while protecting
            # the prior minimum on the already-compressed side of the boundary.
            cutoff = np.where(low >= 0.5, np.minimum(low, cutoff), low.min())
        steps = [(0, cutoff)]
        if cfg["面积下限"] > 0.0:
            steps.append((2, np.full_like(low, cfg["面积下限"])))
        work = base.copy()
        q = start.copy()
        for _ in range(cfg["迭代"]):
            q[self.positions] = start[self.positions] + np.einsum("nij,nj->ni", maps, work)
            values = self.window.values(q)
            total = np.zeros_like(work)
            for index, target in steps:
                debt = target - values[index]
                cells = np.flatnonzero(debt > 1.0e-5)
                if not len(cells):
                    continue
                gradient = derivative(q[self.local[cells]], self.inverse[cells], area=index == 2)
                ix = self.index[cells]
                # A row gradient multiplied by the map equals the transpose map
                # applied to the same gradient in column-vector notation.
                grad = np.einsum("qij,qijk->qik", gradient, maps[ix])
                drive = grad * self.weights[cells, :, None]
                norm = (grad * drive).sum((1, 2))
                scale = np.divide(debt[cells], norm, out=np.zeros_like(norm), where=norm > 1.0e-12)
                np.add.at(total, ix.ravel(), (drive * scale[:, None, None]).reshape(-1, 3))
            if not np.any(total):
                break
            movement = work - base + cfg["步长"] * total
            movement *= np.minimum(1.0, limit / np.maximum(lengths(movement), 1.0e-14))[:, None]
            work = base + movement
            if bound is not None:
                whole = work - seed
                whole *= np.minimum(1.0, ceiling / np.maximum(lengths(whole), 1.0e-14))[:, None]
                work = seed + whole
        check(np.all(lengths(work - base) <= limit + 1.0e-8), "本次回传超出限移")
        return self._shift(work)

    def confirm(self, before, after, frame):
        """Reject shape drift, transferred hinge peaks, new severe compression and foldovers."""
        p = points(before, self.hinge.n)
        q = points(after, self.hinge.n)
        visited = np.zeros(len(p), bool)
        visited[self.ids[self.weight > 0.0]] = True
        check(np.array_equal(p[~visited], q[~visited]), f"第 {frame} 帧保护点变化")
        original = self.hinge.read(p)
        self.hinge.confirm(original, q, frame)
        current = self.hinge.read(q, prior=p)
        check(
            all(current[k] <= original[k] for k in ("超限边数", "超过60度", "超过100度"))
            and current["超额平方和"] <= original["超额平方和"] + 1.0e-7
            and all(
                current["应变"][k] <= original["应变"][k] + 1.0e-7
                for k in ("压至半长以下原面积mm2", "压至半面积以下原面积mm2")
            ),
            f"第 {frame} 帧原始计数有新增折角或严重受压",
        )
        check(
            current["应变"]["相对原姿翻面数"] == 0
            and current["应变"]["原姿法向最大变化度"] <= self.hinge.cfg["法向限角度"],
            f"第 {frame} 帧相对翻面或法向变化过大",
        )
        return dict(帧=frame, 原姿=original, 修正=current, 最大移动mm=float(lengths((q - p)[visited]).max()))

    def assess(self, delta, series):
        """Evaluate every explicit observation. The caller must also test contacts on real geometry."""
        check(isinstance(series, (list, tuple)) and 1 <= len(series) <= 1201, "需要明确的逐帧采样")
        rows = []
        for frame, p, mapping in series:
            q = points(p, self.hinge.n).copy()
            q[self.ids] += self.move(delta, mapping)
            rows.append(self.confirm(p, q, frame))
        return rows

    def select(self, seed, trial, series):
        """Find an admissible correction between a verified seed and a pressure proposal.

        Relative to the seed, never lower the minimum stretch or increase either
        severely compressed area on an observed pose. The hinge/strain guard is
        always relative to the original mesh. Never silently accept a bad seed.
        """
        a = self._shift(seed)
        b = self._shift(trial)
        first = self.assess(a, series)

        def vector(rows):
            return np.array(
                [
                    [
                        r["修正"]["应变"]["压至半长以下原面积mm2"],
                        r["修正"]["应变"]["压至半面积以下原面积mm2"],
                        -r["修正"]["应变"]["最短主伸缩"][0],
                        r["修正"]["超额平方和"],
                    ]
                    for r in rows
                ]
            )

        def score(m):
            return (float(m[:, 0].sum()), float(m[:, 1].sum()), float(m[:, 2].max()), float(m[:, 3].sum()))

        base = vector(first)
        best = score(base)
        output = a.copy()
        fit = 0.0
        chosen = first
        failures = []
        samples = 0
        if not np.array_equal(a, b):
            for scale in (1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0625):
                d = a + (b - a) * scale
                samples += 1
                try:
                    rows = self.assess(d, series)
                except ValueError as exc:
                    failures.append(dict(比例=scale, 原因=str(exc)))
                    continue
                values = vector(rows)
                if np.any(values[:, :3] > base[:, :3] + 1.0e-8):
                    failures.append(dict(比例=scale, 原因="相对输入补形新增严重压缩或最短主伸缩下降"))
                    continue
                current = score(values)
                if current < best:
                    best = current
                    output = d
                    chosen = rows
                    fit = scale
        return output, dict(比例=fit, 试算次数=samples, 拦截=failures, 分帧=chosen)
