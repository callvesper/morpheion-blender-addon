# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Joint, support-bounded brush search. Evaluation and replay share one solver."""

from hashlib import sha256

import numpy as np

from .brush_walk import Reach
from .core import check
from .detail import material_normals
from .function_mesh import check_quads
from .patch_distance import radial
from .routes import number
from .strain import Meter, limit_bending
from .surface import mesh_key, resolve_point


def resolve(mesh, raw):
    from .loft import brush_for, snap

    q = brush_for(mesh, raw)
    stamp = mesh_key(mesh)
    check(q.get("网格指纹", stamp) == stamp, "网格指纹变化，请重新试算")

    def point(src, pos):
        i, info = resolve_point(mesh, pos, q["容差"])
        if isinstance(src, dict) and set(src) & {"UV", "截面"}:
            info.update(snap(mesh, src))
            check(info["吸附距离mm"] <= q["容差"], "材料点吸附超出容差，请增加采样密度")
        return i, info

    picks = [point(a["定位"], b["定位"]) for a, b in zip(raw["控点"], q["控点"])]
    pins = [point(a, b)[0] for a, b in zip(raw.get("保护", []), q["保护"])]
    ids = [i for i, _ in picks]
    check(len(set(ids + pins)) == len(ids) + len(pins), "控点重复或与保护点冲突")
    recipe = dict(
        半径=q["半径"], 网格指纹=stamp, 保护=pins, 控点=[dict(c, 定位=i) for c, i in zip(q["控点"], ids)]
    )
    return recipe, picks


def local_mesh(mesh, ids, radius):
    # A control walk is shorter than 1.85R. The endpoints of an active
    # pin correction are each within R of a control, and any point on
    # the connecting walk is within .925R of at least one of its ends.
    # Include two rings for adjacent triangles and full vertex-normal fans.
    p, f = mesh["v"], mesh["f"]
    d = np.full(len(p), np.inf)
    for i in ids:
        d = np.minimum(d, np.linalg.norm(p - p[i], axis=1))
    active = d <= 2 * radius
    for _ in range(2):
        active[f[active[f].any(1)]] = True
    ix = np.flatnonzero(active)
    check(len(ix) <= 150000, "局部试算超过 15 万点，请缩小半径或拆分远隔控点")
    reverse = np.full(len(p), -1, int)
    reverse[ix] = np.arange(len(ix))

    def take(faces):
        return reverse[faces[active[faces].all(1)]]

    tri = take(f)
    check(len(tri) > 0, "作用域缺少三角面")
    return ix, reverse, p[ix], tri, take(mesh["e"]), d[ix]


class Trial:
    def __init__(self, mesh, raw):
        self.mesh = mesh
        recipe, self.picks = resolve(mesh, raw)
        self.recipe = recipe
        self.radius = recipe["半径"]
        ids = [i for i, _ in self.picks]
        self.ix, rev, p, tri, edges, self.distance = local_mesh(mesh, ids, self.radius)
        self.p, self.f, self.e = p, tri, edges
        self.ids = rev[ids].tolist()
        self.pins = [int(rev[i]) for i in recipe["保护"] if rev[i] >= 0]
        self.quads = []
        if "四边形" in mesh and len(mesh["四边形"]):
            quads = rev[mesh["四边形"]]
            self.quads = quads[(quads >= 0).all(1)]
        self.n = material_normals(p, tri)
        check((np.linalg.norm(self.n[self.ids], axis=1) > 0.99).all(), "控点法线退化")
        target = np.zeros((len(ids), 4))
        for j, c in enumerate(recipe["控点"]):
            if "法向" in c:
                target[j, 3] = c["法向"]
            elif "目标" in c:
                target[j, :3] = c["目标"] - p[self.ids[j]]
            else:
                target[j, :3] = c["位移"]
        self.target = target
        self.requested = target[:, :3] + self.n[self.ids] * target[:, 3:]
        self.peak = float(np.linalg.norm(self.requested, axis=1).max())
        check(1e-7 < self.peak <= 3.000001, "最大目标位移需大于 0.0000001 且不超过 3 mm")
        self.direction = None
        if not target[:, :3].any():
            if target[:, 3].min() >= 0 or target[:, 3].max() <= 0:
                self.direction = self.n if target[:, 3].max() > 0 else -self.n
        elif not target[:, 3].any():
            lengths = np.linalg.norm(self.requested, axis=1)
            axis = self.requested[lengths.argmax()] / self.peak
            if np.max(abs(self.requested - lengths[:, None] * axis)) < 1e-10:
                self.direction = axis
        self.meter = Meter(p, tri)
        self.reach = Reach(p, tri, self.n, self.radius)
        # A nearby disconnected or back-facing pin must not change the score
        # of any candidate, even if its Euclidean distance is within range.
        self.bufferable = (
            self.direction is not None
            and bool(self.pins)
            and any(
                ((d[self.pins] < self.radius) & (gate[self.pins] > 0)).any()
                for d, gate in map(self.reach.field, self.ids)
            )
        )
        self.coverage = np.pi * self.radius**2 * len(ids)

    def options(self):
        """Estimate a footprint from sampling, curvature and the requested strain."""
        u, v = self.e.T
        # Ignore overlapping shells and the back of a fold when estimating
        # local spacing. Only the reachable side should influence the radius.
        sample = np.zeros(len(self.p), dtype=bool)
        for i in self.ids:
            d, gate = self.reach.field(i)
            sample |= (d < self.radius * 0.55) & (gate > 0.5)
        near = sample[u] | sample[v]
        check(near.any(), "落点没有邻边")
        u, v = u[near], v[near]
        e = self.p[v] - self.p[u]
        length = np.linalg.norm(e, axis=1)
        check(length.min() > 1e-10, "笔区含零长边")
        k = abs(((self.n[v] - self.n[u]) * e).sum(1)) / (length * length)
        spacing = float(np.quantile(length, 0.75))
        bend = float(np.quantile(k, 0.8))
        tangent = float(np.linalg.norm(np.cross(self.requested, self.n[self.ids]), axis=1).max())
        # A narrower footprint on sharply turning surfaces and a wider one on
        # sparse meshes. The hard upper bound always belongs to the caller.
        aim = max(4 * spacing, 14 * tangent, 8 * np.sqrt(self.peak) / (1 + 3 * bend))
        r = self.radius
        mid = min(0.9 * r, max(0.30 * r, aim))
        radii = sorted({float(max(0.01, min(r, x))) for x in (0.74 * mid, mid, (mid + r) / 2, r)})
        summary = dict(
            边长P75mm=round(spacing, 5),
            曲率P80每mm=round(bend, 6),
            目标峰移mm=round(self.peak, 6),
            切向峰移mm=round(tangent, 6),
            建议起径mm=round(float(aim), 5),
            半径上限mm=r,
            试径mm=[round(x, 6) for x in radii],
        )
        blends = ["插值", "并合"] if len(self.ids) > 1 else ["插值"]
        return summary, [dict(半径=x, 指数=k, 叠加=b) for x in radii for k in (3, 5) for b in blends]

    def solve(self, option, *, old=False):
        from .loft import constrain

        check(
            type(option) is dict and set(option) - {"顺接步数"} == {"半径", "指数", "叠加"},
            "需要固定的试算参数",
        )
        steps = option.get("顺接步数", 0)
        check(type(steps) is int and steps in (0, 12, 96, 176, 188), "无效顺接步数")
        r = number(option["半径"], 0.01, self.radius, "试算半径")
        power = option["指数"]
        buffered = option["叠加"] in ("缓冲", "收束")
        check(
            (
                not old
                and type(power) is float
                and power == 2.8
                and steps == (188 if option["叠加"] == "收束" else 176)
                and self.bufferable
            )
            if buffered
            else (
                type(power) is int and power in (3, 5) and option["叠加"] in ("插值", "并合") and steps < 176
            ),
            "无效衰减或叠加方式",
        )
        reach = radial(self.p, self.e, self.n) if old else self.reach

        def basis(i):
            t = np.minimum(1, reach(i, r) / r)
            return (1 - t * t) ** power

        fields = np.column_stack([basis(i) for i in self.ids])
        if buffered or option["叠加"] == "并合":
            # A smooth partition over the covered union. Equal nearby pushes
            # need not add up to a dome between the exact handle constraints.
            weights = fields.sum(1)
            active = weights > 0
            cover = 1 - np.prod(1 - fields[active], axis=1)
            ratio = cover / weights[active]
            # Retain a fraction of the summed pressure between tightly
            # constrained handles, with compact independent pin corrections.
            fields[active] *= (0.435 + 0.565 * ratio if buffered else ratio)[:, None]
        if buffered:
            from .pin_field import Anchors

            anchors = Anchors(self.p, self.ids, [i for i in self.pins if active[i]], r, reach)
            constrain(fields, anchors.influence, self.pins)
        elif self.pins:
            constrain(fields, basis, self.pins)
        matrix = fields[self.ids]
        check(np.linalg.cond(matrix) < 1e6, "控点约束病态，请分开相邻目标或缩小半径")
        coeff = np.linalg.solve(matrix, self.target)
        field = fields @ coeff
        shift = field[:, :3] + self.n * field[:, 3:]
        if steps:
            free = np.maximum.reduce([1 - np.minimum(1, reach(i, r) / r) ** 2 for i in self.ids])
            pins = [i for i in self.pins if free[i] > 0]
            damp = steps > 12 and self.direction is not None and bool(pins)
            free[self.ids + self.pins] = 0.0
            if buffered:
                from .pin_field import buffered as solve_buffer

                shift = solve_buffer(
                    self.p,
                    self.f,
                    shift,
                    free,
                    self.peak,
                    self.direction,
                    self.meter.edges,
                    anchors,
                    compact=option["叠加"] == "收束",
                )
            else:
                shift = limit_bending(
                    self.p,
                    self.f,
                    shift,
                    free,
                    self.peak,
                    steps,
                    self.direction,
                    self.meter.edges if damp else None,
                )
        q = self.p + shift
        error = np.linalg.norm(q[self.ids] - self.p[self.ids] - self.requested, axis=1).max()
        check(error < 1e-6, "控点未达到目标")
        check(np.array_equal(q[self.pins], self.p[self.pins]), "保护点发生移动")
        outside = self.distance >= r
        check(np.array_equal(q[outside], self.p[outside]), "试算超出作用半径")
        result, heat = self.meter.measure(
            q,
            self.peak,
            self.coverage,
            self.ix,
            self.direction,
            handles=len(self.ids) if self.bufferable else 0,
        )
        result.update(参数=option, 最大目标误差mm=round(float(error), 9), 保护峰移mm=0.0, 界外峰移mm=0.0)
        if len(self.quads):
            try:
                check_quads(q, self.quads)
            except ValueError as exc:
                result["超限"].append(str(exc))
        return result, q, heat

    def compact(self):
        """Explicit comparison against the original protected stroke."""
        check(self.bufferable, "收束需要同向推拉和可达保护点")
        params = dict(半径=self.radius, 指数=2.8, 叠加="缓冲", 顺接步数=176)
        ref, _, _ = self.solve(params)
        row, q, heat = self.solve(dict(params, 叠加="收束", 顺接步数=188))
        check(not ref["超限"] and not row["超限"], "缓冲或收束未过几何预筛")
        for key in ("影响点", "影响积分比", "折角差度", "曲率差每mm"):
            check(row[key] <= ref[key], "收束使" + key + "升高，保留原笔")
        return row, q, heat

    def search(self):
        sampling, options = self.options()
        baseline = dict(半径=self.radius, 指数=5, 叠加="插值")
        rows = []
        best = None

        def test(option, old=False):
            nonlocal best
            i = len(rows)
            try:
                row, q, heat = self.solve(option, old=old)
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append(dict(参数=option, 超限=[str(exc)]))
                return
            rows.append(row)
            if i:
                key = (bool(row["超限"]), row["代价"], i)
                if best is None or key < best[0]:
                    best = key, q, heat

        test(baseline, old=True)
        for option in options:
            test(option)
        # Recheck the leading result and a broad blended support. A narrow
        # winner may have avoided overshoot by pushing a bend onto a pin.
        if best is not None:
            source = rows[best[0][-1]]
            if (
                source["增角度"] > 3
                or source["过冲比"] > 0.01
                or (source["反向峰移mm"] or 0) > 0.01 * self.peak
            ):
                refine = [source["参数"]]
                if len(self.ids) > 1 and options[-1] != source["参数"] and self.pins:
                    refine.append(options[-1])
                for option in refine:
                    for steps in (12, 96):
                        test(dict(option, 顺接步数=steps))
        if self.bufferable:
            test(dict(半径=self.radius, 指数=2.8, 叠加="缓冲", 顺接步数=176))
        info = dict(
            采样=sampling, 原笔=rows[0], 试算=rows[1:], 合格数=sum(not row["超限"] for row in rows[1:])
        )
        if best is None:
            return info, None, None
        key, q, heat = best
        info["选择"] = rows[key[-1]]
        if not key[0]:
            info["重放笔"] = self.pen(info["选择"], q)
        return info, q, heat

    def pen(self, row, q):
        check(not row["超限"], "不能生成超限重放笔")
        return dict(
            自适应=dict(
                版本={"缓冲": 2, "收束": 3}.get(row["参数"]["叠加"], 1),
                请求=self.recipe,
                解=row["参数"],
                位移摘要=self.signature(q),
            )
        )

    def signature(self, q):
        """Material-indexed displacement in nanometres. Reject incompatible replays."""
        offsets = np.zeros(self.mesh["v"].shape, dtype="<i8")
        offsets[self.ix] = np.rint((q - self.p) * 1e6).astype("<i8")
        return sha256(offsets).hexdigest()

    def expanded(self, q):
        moved = self.mesh["v"].copy()
        moved[self.ix] = q
        return moved

    def report(self, q, row):
        return dict(
            网格指纹=self.recipe["网格指纹"],
            保护点=self.recipe["保护"],
            目检=["局部增角超过 3°，复看折角峰点和邻面"] if row["增角度"] > 3 else [],
            最大目标误差mm=row["最大目标误差mm"],
            距离="展开面片",
            质量=row,
            控点=[
                dict(
                    点=i,
                    原坐标mm=self.p[j].round(6).tolist(),
                    现坐标mm=q[j].round(6).tolist(),
                    实移mm=(q[j] - self.p[j]).round(6).tolist(),
                    法线=self.n[j].round(6).tolist(),
                    **source,
                )
                for (i, source), j in zip(self.picks, self.ids)
            ],
        )


def verified_solution(mesh, pen):
    spec = pen["自适应"]
    check(
        set(pen) == {"自适应"}
        and type(spec) is dict
        and set(spec) == {"版本", "请求", "解", "位移摘要"}
        and type(spec["版本"]) is int
        and type(spec["解"]) is dict
        and type(spec["解"].get("叠加")) is str
        and spec["版本"] == {"缓冲": 2, "收束": 3}.get(spec["解"].get("叠加"), 1)
        and type(spec["请求"]) is dict
        and "网格指纹" in spec["请求"],
        "需要带网格指纹的自适应重放笔",
    )
    trial = Trial(mesh, spec["请求"])
    if spec["版本"] == 3:
        row, q, _ = trial.compact()
        check(row["参数"] == spec["解"], "收束参数与重放笔不一致")
    else:
        row, q, _ = trial.solve(spec["解"])
    check(not row["超限"], "自适应重放超限，" + "、".join(row["超限"]))
    check(trial.signature(q) == spec["位移摘要"], "自适应重放位移摘要变化，请重新试算")
    return trial, row, q


def replay(mesh, pen):
    trial, row, q = verified_solution(mesh, pen)
    return trial.report(q, row), trial.expanded(q)


def verify_live(trial, q, base, after):
    """Audit each native triangle layout against itself, never across diagonal switches."""
    p, f = base
    v, g = after
    check(p.shape == v.shape == trial.mesh["v"].shape and f.shape == g.shape, "回装前后点面数变化")
    ix = trial.ix
    rev = np.full(len(p), -1, int)
    rev[ix] = np.arange(len(ix))
    expected = trial.expanded(q)
    before = trial.mesh["v"]
    rounding = max(
        float(np.linalg.norm(p - before, axis=1).max()), float(np.linalg.norm(v - expected, axis=1).max())
    )
    check(rounding <= 0.0001, "回装坐标偏离离线点位超过 0.0001 mm")
    ids = ix[trial.ids]
    target = float(np.linalg.norm(v[ids] - p[ids] - trial.requested, axis=1).max())
    pins = trial.recipe["保护"]
    fixed = np.all(expected == before, axis=1)
    check(np.array_equal(p[pins], v[pins]) and np.array_equal(p[fixed], v[fixed]), "回装影响了保护点或静区")
    results = []
    for faces in (f,) if np.array_equal(f, g) else (f, g):
        part = rev[faces]
        local = part[(part >= 0).all(1)]
        meter = Meter(p[ix], local)
        row, _ = meter.measure(
            v[ix],
            trial.peak,
            trial.coverage,
            ix,
            trial.direction,
            handles=len(trial.ids) if trial.bufferable else 0,
        )
        if pins:
            row["保护邻圈"] = meter.pin_zones(v[ix], ix, pins)
        results.append(row)
    flags = sorted({x for r in results for x in r["超限"]})
    if target > min(0.0001, 0.01 * trial.peak):
        flags.append("回装目标误差")
    return dict(
        求值峰差mm=round(rounding, 9),
        最大目标误差mm=round(target, 9),
        保护峰移mm=0.0,
        静区峰移mm=0.0,
        三角划分数=len(results),
        实测=results,
        超限=flags,
    )
