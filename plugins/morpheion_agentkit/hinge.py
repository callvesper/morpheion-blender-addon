# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rest-aware hinge inequalities on a fixed triangle graph, independent of any scene."""

from .activity import measured
import numpy as np

from .bend import selected
from .bend_membrane import Membrane
from .bend_pack import lengths
from .bend_probe import Window, faces_for
from .core import check
from .routes import number


def options(raw=None):
    raw = {} if raw is None else raw
    params = {
        "折角度": (38.0, 1.0, 175.0),
        "原折余量度": (10.0, 0.0, 90.0),
        "限移mm": (1.5, 0.0001, 1000.0),
        "步长": (0.18, 0.01, 0.35),
        "保持": (0.008, 0.0, 0.5),
        "应变配比": (1.0, 0.0, 6.0),
        "下限": (0.60, 0.05, 1.0),
        "上限": (1.42, 1.0, 4.0),
        "法向限角度": (75.0, 1.0, 89.9),
    }
    check(type(raw) is dict and raw.keys() <= set(params) | {"迭代"}, "折角参数不完整或含未知项")
    cfg = {name: number(raw.get(name, d), a, b, name) for name, (d, a, b) in params.items()}
    count = raw.get("迭代", 36)
    check(type(count) is int and 0 <= count <= 96, "折角迭代需要 0 至 96 的整数")
    check(cfg["步长"] * cfg["应变配比"] <= 1.2, "应变配比过高，请调整步长")
    return dict(cfg, 迭代=count)


def points(data, n=None):
    p = np.asarray(data)
    check(
        p.ndim == 2
        and p.shape[1:] == (3,)
        and p.dtype.kind in "iuf"
        and 3 <= len(p) <= 1_000_000
        and (n is None or len(p) == n)
        and np.isfinite(p).all()
        and np.max(np.abs(p.astype(float))) <= 1.0e7,
        "点需要有限世界毫米坐标，保持点数和点序不变",
    )
    return p.astype(float, copy=False)


def vectors(p, t):
    a, b, c = p[t].transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    area = lengths(n)
    check(np.isfinite(area).all() and area.min() > 1.0e-10, "折角窗口有退化面")
    return u, v, n / area[:, None], area


def angles(n, a, b):
    return np.arccos(np.clip(np.sum(n[a] * n[b], axis=1), -1.0, 1.0))


def adjacency(n, t, gain):
    pairs = np.column_stack([t.ravel(), t[:, [1, 2, 0]].ravel()])
    codes = pairs.min(1).astype(np.int64) * n + pairs.max(1)
    order = np.argsort(codes)
    hit = np.diff(codes[order]) == 0
    check(not np.any(hit[1:] & hit[:-1]), "折角窗口有非流形边")
    j = np.flatnonzero(hit)
    left, right = order[j], order[j + 1]
    a, b = left // 3, right // 3
    relevant = np.maximum(gain[t[a]].max(1), gain[t[b]].max(1)) > 0.0
    check(relevant.any(), "窗口没有可测内边")
    check(
        np.array_equal(pairs[left[relevant]], pairs[right[relevant], ::-1]),
        "相邻三角面绕向不同，请核对面序",
    )
    return a[relevant], b[relevant], np.sort(pairs[left[relevant]], axis=1)


def affected(ids, n, weights=None, protected=()):
    ids = selected(ids, n)
    if weights is None:
        w = np.ones(len(ids))
    else:
        raw = np.asarray(weights)
        check(
            raw.shape == (len(ids),) and raw.dtype.kind in "iuf" and np.all((raw >= 0.0) & (raw <= 1.0)),
            "影响权重需要与选点同序且在 0 至 1 之间",
        )
        w = raw.astype(float)
    mark = np.asarray(protected)
    check(mark.ndim == 1, "保护点需要一维点号")
    if len(mark):
        locked = selected(mark, n)
        w[np.isin(ids, locked)] = 0.0
    check(np.any(w > 0.0), "保护后没有可动点")
    return ids[w > 0.0].copy(), w[w > 0.0]


class Hinge:
    """Edges adjacent to the affected faces, including the fixed rim.

    Source coordinates and weights are never mutated. The projected increment
    is returned in the order of self.ids. Existing creases have their own floor.
    """

    def __init__(self, rest, tri, ids, settings=None, *, influence=None, protected=()):
        p = points(rest)
        self.n = len(p)
        self.cfg = options(settings)
        self.ids, w = affected(ids, self.n, influence, protected)
        tri = np.asarray(tri)
        check(len(tri) <= 2_000_000 if tri.ndim else False, "三角片数量异常")
        active = faces_for(tri, len(p), self.ids)
        self.window = Window(p, active)
        mask = np.zeros(len(p), bool)
        mask[np.unique(active)] = True
        ring = tri[mask[tri].any(1)]
        check(len(ring) <= 500000, "折角窗口过大，请缩小作用范围")
        self.nodes, faces = np.unique(ring, return_inverse=True)
        self.t = t = faces.reshape(-1, 3)
        self.movable = np.searchsorted(self.nodes, self.ids)
        self.gain = np.zeros(len(self.nodes))
        self.gain[self.movable] = w
        self.a, self.b, pairs = adjacency(len(p), t, self.gain)
        self.edges = self.nodes[pairs]
        self.corner = np.column_stack([t[self.a], t[self.b]])
        normal = vectors(p[self.nodes], t)[2]
        self.rest = angles(normal, self.a, self.b)
        self.target = np.maximum(
            self.rest + np.radians(self.cfg["原折余量度"]), np.radians(self.cfg["折角度"])
        )
        self.film = None
        if self.cfg["应变配比"] > 0.0:
            self.film = Membrane(p, tri, self.ids, dict(下限=self.cfg["下限"], 上限=self.cfg["上限"]))
            self.inner = np.searchsorted(self.nodes, self.film.nodes)

    def degrees(self, current):
        n = vectors(points(current, self.n)[self.nodes], self.t)[2]
        return np.degrees(angles(n, self.a, self.b))

    def read(self, current, *, prior=None, detail=0):
        check(type(detail) is int and 0 <= detail <= 128, "边明细需要 0 至 128 的整数")
        cur = points(current, self.n)
        value = self.degrees(cur)
        rest = np.degrees(self.rest)
        limit = np.minimum(180.0, np.degrees(self.target))
        excess = np.maximum(0.0, value - limit)

        def item(j):
            return dict(
                点号=self.edges[j].tolist(),
                原折角度=float(rest[j]),
                折角度=float(value[j]),
                限角度=float(limit[j]),
                超额度=float(excess[j]),
            )

        out = dict(
            可动点数=len(self.ids),
            同窗边数=len(value),
            最大折角=item(int(np.argmax(value))),
            最大超额=item(int(np.argmax(excess))),
            超额平方和=float(excess @ excess),
            超限边数=int((excess > 1.0e-6).sum()),
            超过60度=int((value > 60.0).sum()),
            超过100度=int((value > 100.0).sum()),
            应变=self.window.read(cur, prior=None if prior is None else points(prior, self.n)),
        )
        if detail:
            order = np.argsort(-excess)[:detail]
            out["超限边"] = [item(int(j)) for j in order if excess[j] > 1.0e-6]
        return out

    def confirm(self, previous, sample, frame):
        """Recheck compression using the actual deformed mesh and the same material window.

        A peak by itself can stay constant when another edge folds. Use a
        0.1 degree allowance per native edge, not a scalar tolerance times
        all mesh edges. Ignore only near-threshold area noise under 0.0005.
        """
        q = points(sample, self.n)
        angle = self.degrees(q)
        excess = np.maximum(angle - np.degrees(self.target), 0.0)
        relaxed = np.maximum(excess - 0.1, 0.0)
        pre = f"第 {frame} 帧实际回装"
        check(
            angle.max() <= previous["最大折角"]["折角度"] + 0.1
            and excess.max() <= previous["最大超额"]["超额度"] + 0.1
            and relaxed @ relaxed <= previous["超额平方和"] + 1e-8
            and np.count_nonzero(relaxed) <= previous["超限边数"]
            and np.count_nonzero(angle > 60.1) <= previous["超过60度"]
            and np.count_nonzero(angle > 100.1) <= previous["超过100度"],
            pre + "出现新增折角或超限边",
        )
        low, high, ratio, _ = self.window.values(q)
        rest = self.window.reference[-1] * 0.5
        old = previous["应变"]
        check(
            rest[low < 0.4995].sum() <= old["压至半长以下原面积mm2"] + 1e-8
            and rest[ratio < 0.4995].sum() <= old["压至半面积以下原面积mm2"] + 1e-8
            and low.min() >= min(old["最短主伸缩"][0], self.cfg["下限"]) - 0.0055
            and high.max() <= max(old["最长主伸缩"][0], self.cfg["上限"]) + 0.0055,
            pre + "出现新增严重压缩或拉伸",
        )

    def _correction(self, p, limit):
        u, v, n, area = vectors(p, self.t)
        theta = angles(n, self.a, self.b)
        ix = np.flatnonzero(theta > limit + 1.0e-11)
        if not len(ix):
            return np.zeros_like(p)
        a, b = self.a[ix], self.b[ix]
        theta = theta[ix]
        dist = np.cos(theta)
        sin = np.sin(theta)
        check(np.min(sin) > 1.0e-7, "已完全折返的两片需先修正蒙皮或接触")

        def push(a, b):
            g = (n[b] - dist[:, None] * n[a]) / (area[a] * sin)[:, None]
            y, z = np.cross(v[a], g), np.cross(g, u[a])
            return np.stack([-y - z, y, z], axis=1)

        grad = np.column_stack([push(a, b), push(b, a)])
        cells = self.corner[ix]
        # Both adjacent faces contribute a derivative at each endpoint of the shared edge.
        for j in range(3):
            for k in range(3, 6):
                same = cells[:, j] == cells[:, k]
                grad[same, j] += grad[same, k]
                grad[same, k] = 0.0
        denom = np.sum(grad**2, axis=(1, 2))
        step = grad * ((theta - limit[ix]) / np.maximum(denom, 1.0e-12))[:, None, None]
        return np.array(
            [np.bincount(cells.ravel(), weight, minlength=len(p)) for weight in step.reshape(-1, 3).T]
        ).T

    def project(self, source):
        """Project residuals only. Call solve() or inspect read() before applying to a scene."""
        return self._project(source, 0.0, 1.0)

    def _project(self, source, reserve, strain):
        q = points(source, self.n)
        cfg = self.cfg
        start = q[self.nodes]
        current = start.copy()
        theta = angles(vectors(start, self.t)[2], self.a, self.b)
        if not cfg["迭代"] or np.all(theta <= self.target + 1.0e-11):
            return np.zeros((len(self.ids), 3))
        # Additional headroom can avoid transferring a strong crease to a neighbouring edge.
        # Never contract the allowance on a pre-existing crease below its rest angle + margin.
        limit = self.target
        if reserve > 0.0:
            floor = self.rest + np.radians(cfg["原折余量度"])
            limit = np.maximum(floor, self.target - np.radians(reserve))
            limit = np.where(theta < self.target, np.maximum(theta, limit), limit)
        for _ in range(cfg["迭代"]):
            shift = self._correction(current, limit)
            if self.film is not None:
                pressure = self.film.step(current[self.inner])
                if pressure is not None:
                    shift[self.inner] += (cfg["应变配比"] * strain) * pressure
            delta = (1.0 - cfg["保持"]) * (current - start) + cfg["步长"] * shift * self.gain[:, None]
            size = lengths(delta)
            delta *= np.minimum(1.0, cfg["限移mm"] * self.gain / np.maximum(size, 1.0e-14))[:, None]
            current = start + delta
        return (current - start)[self.movable]

    @measured
    def solve(self, current, *, detail=0):
        """Reject new fold peaks, extra over-limit edges, severe strain and excessive normal turns."""
        q = points(current, self.n)
        before = self.read(q, detail=detail)
        old = before["应变"]
        result = dict(原姿=before, 修正=before, 比例=0.0, 最大移动mm=0.0, 状态="无需修正")
        zero = np.zeros((len(self.ids), 3))
        if not self.cfg["迭代"] or not before["超限边数"]:
            return zero, result
        result["状态"] = "未找到兼顾受压和折角的候选"
        best = None
        allowance = min(8.0, 0.3 * self.cfg["折角度"])
        for reserve, strain in ((0.0, 1.0), (allowance * 0.56, 1.0), (allowance, 1.0), (allowance, 0.35)):
            raw = self._project(q, reserve, strain)
            for scale in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625):
                trial = q.copy()
                trial[self.ids] += raw * scale
                try:
                    row = self.read(trial, prior=q, detail=detail)
                except ValueError:
                    continue
                data = row["应变"]
                if (
                    data["相对原姿翻面数"] != 0
                    or data["原姿法向最大变化度"] > self.cfg["法向限角度"]
                    or row["超额平方和"] >= before["超额平方和"] - 1.0e-8
                    or row["最大超额"]["超额度"] > before["最大超额"]["超额度"] + 1.0e-7
                    or row["最大折角"]["折角度"] > before["最大折角"]["折角度"] + 1.0e-7
                    or any(row[k] > before[k] for k in ("超限边数", "超过60度", "超过100度"))
                    or data["最短主伸缩"][0] + 0.005 < min(old["最短主伸缩"][0], self.cfg["下限"])
                    or data["最长主伸缩"][0] > max(old["最长主伸缩"][0], self.cfg["上限"]) + 0.005
                    or data["压至半长以下原面积mm2"] > old["压至半长以下原面积mm2"] + 1.0e-8
                    or data["压至半面积以下原面积mm2"] > old["压至半面积以下原面积mm2"] + 1.0e-8
                ):
                    continue
                objective = (
                    row["超额平方和"],
                    row["最大超额"]["超额度"],
                    float(lengths(raw).max() * scale),
                )
                if best is None or objective < best[0]:
                    best = objective, raw * scale
                    result.update(
                        修正=row,
                        比例=scale,
                        保留空间度=reserve,
                        应变倍率=strain,
                        最大移动mm=objective[2],
                        状态="可复验",
                    )
                break
        return (best[1] if best is not None else zero), result
