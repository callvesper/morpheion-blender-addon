# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Choose subframes using only measurements already made. Audit against a separate uniform sweep."""

from math import ceil
from .core import check
from .peak import METRICS, score


def sample_grid(cases, steps):
    """Linear weights and unwrapped, componentwise XYZ Euler angles."""
    check(type(steps) is int and 2 <= steps <= 48, "每段 2–48 步")
    samples = [None]
    for i, ((_, wa, ra), (label, wb, rb)) in enumerate(zip(cases, cases[1:]), 1):
        for j in range(1, steps + 1):
            t = j / steps

            def blend(a, b, t=t):
                return (1 - t) * a + t * b

            weights = {k: blend(wa.get(k, 0), wb.get(k, 0)) for k in sorted(wa.keys() | wb.keys())}
            angles = {
                k: [blend(x, y) for x, y in zip(ra.get(k, [0] * 3), rb.get(k, [0] * 3))]
                for k in sorted(ra.keys() | rb.keys())
            }
            if not any(weights.values()) and not any(any(v) for v in angles.values()):
                samples.append(None)
                continue  # Rest is always measured by the observer.
            samples.append(
                dict(名称=label if j == steps else f"段{i}·{j}/{steps}", 形态=weights, 旋转度=angles)
            )
    titles = [s["名称"] for s in samples if s]
    check(len(set(titles)) == len(titles), "插值档名与关键档冲突，请更改关键档名称")
    return samples


class Schedule:
    def __init__(self, grid, steps):
        check(
            steps in (4, 8, 16, 32) and len(grid) > steps and (len(grid) - 1) % steps == 0,
            "追峰每段用 4、8、16 或 32 等分定位",
        )
        self.steps = steps
        self.count = (len(grid) - 1) // steps
        self.grid = grid
        self.titles = [s["名称"] if s else "静止" for s in grid]
        self.index = {t: j for j, t in enumerate(self.titles) if t != "静止"}
        self.index["静止"] = 0
        check(
            self.titles[0] == "静止" and len(self.index) == 1 + sum(bool(s) for s in grid),
            "姿势名称重复或未从静止出发",
        )
        self.all = [0] + [i for i, s in enumerate(grid) if s]
        self.base = [i for i in self.all if i % (steps // 2) == 0]

    def segment(self, k):
        return range(k * self.steps, (k + 1) * self.steps + 1)

    def resolve(self, i):
        return i if self.grid[i] else 0

    def interval(self, points, j, rows, scales, violations):
        """A measured rise in either time direction matters. Reward a bracketed interior maximum."""
        left, right = points[j : j + 2]
        x, y = (rows[self.resolve(i)] for i in (left, right))
        best = None
        for metric in METRICS:
            a, b = score(x, metric), score(y, metric)
            scale = scales[metric]
            # Local concave interpolation is a scheduling hint, never an observed value.
            bracket = False
            for start in (j - 1, j):
                if start < 0 or start + 2 >= len(points):
                    continue
                p, q, r = points[start : start + 3]
                f, g, h = (score(rows[self.resolve(k)], metric) for k in (p, q, r))
                up = (g - f) / (q - p)
                down = (h - g) / (r - q)
                if up >= 0 >= down and up > down:
                    top = (p + q + up * (r - p) / (up - down)) / 2
                    bracket |= left < top < right
            gain = abs(a - b) / scale
            magnitude = max(a, b) / scale
            rank = gain + (1.35 if bracket else 0.35) * magnitude
            item = (rank, metric, bracket, a, b)
            if best is None or rank > best[0]:
                best = item
        rank, metric, bracket, a, b = best
        warning = any(t["名称"] in violations or t["法向缺测"] for t in (x, y))
        rank += (1.5 if warning else 0.0) + 0.1 * (right - left) / self.steps
        mid = (left + right) // 2
        return dict(
            序号=mid,
            段=left // self.steps + 1,
            区间=[left, right],
            档位=self.titles[mid],
            依据=metric,
            两端=[a, b],
            升向="右" if b > a else ("左" if a > b else "持平"),
            内峰提示=bracket,
            邻档异常=bool(warning),
            优先值=round(rank, 10),
        )

    def choose(self, rows, budget, round_no, violations=()):
        """No reference samples are accepted. Subdivide at most one level per round."""
        check(set(self.base) <= rows.keys() <= set(self.all), "首轮或已测档位不全")
        if not budget:
            return []
        # Keep raw residuals in all reports. During prioritization, avoid amplifying
        # tiny variations below 1/100 of the ordinary 0.001 mm error budget.
        scales = {metric: max(1.0e-5, max(score(r, metric) for r in rows.values())) for metric in METRICS}
        options = []
        for k in range(self.count):
            known = [i for i in self.segment(k) if self.resolve(i) in rows]
            for j, (l, r) in enumerate(zip(known, known[1:])):
                if r - l > 1:
                    options.append(self.interval(known, j, rows, scales, violations))
        # Preserve budgets for refinements after the next measurements.
        depth = max(1, self.steps.bit_length() - 2 - round_no)
        limit = ceil(budget / depth)
        ordered = sorted(options, key=lambda x: (-x["优先值"], x["序号"]))
        return ordered[:limit]

    def summarize(self, actual, ref, verbose):
        check(
            set(ref) == set(self.all) and actual.keys() <= ref.keys() and set(self.base) <= actual.keys(),
            "密采或追峰档位不全",
        )
        check(all(row == ref[index] for index, row in actual.items()), "追峰与独立密采的同档读数不一致")
        # The uniform comparator is a subset of the independent dense reference.
        stride = 1
        while sum(i % stride == 0 for i in self.all) > len(actual):
            stride *= 2
        balanced = {i: ref[i] for i in self.all if i % stride == 0}
        return dict(
            同档一致=True,
            追峰=self.compare(actual, ref, verbose),
            同预算等分=dict(每段步数=self.steps // stride, **self.compare(balanced, ref, verbose)),
            首轮=self.compare({i: actual[i] for i in self.base}, ref, False),
        )

    def compare(self, actual, ref, verbose):
        def measure(indices):
            report = {}
            for metric in METRICS:
                readings = {i: score(ref[self.resolve(i)], metric) for i in indices}
                selected = [i for i in indices if self.resolve(i) in actual]
                k = max(selected, key=readings.get)
                pk = max(indices, key=readings.get)
                high, found = readings[pk], readings[k]
                report[metric] = dict(
                    实测档=self.titles[k],
                    实测峰值=found,
                    密采档=self.titles[pk],
                    密采峰值=high,
                    密采并列档数=sum(v == high for v in readings.values()),
                    单位="度" if metric == "法向" else "mm",
                    少计=high - found,
                    相对少计=(high - found) / high if high else 0.0,
                    漏峰=found < high,
                )
            return report

        peaks = measure(self.all)
        per_segment = [measure(self.segment(k)) for k in range(self.count)]
        missed = [
            (k + 1, m, row[m]["少计"])
            for k, row in enumerate(per_segment)
            for m in METRICS
            if row[m]["漏峰"]
        ]
        result = dict(
            实测档数=len(actual),
            全程=peaks,
            漏峰项目数=sum(r["漏峰"] for r in peaks.values()),
            漏峰段项数=len(missed),
            分段最大少计={m: max(r[m]["少计"] for r in per_segment) for m in METRICS},
        )
        if verbose:
            result.update(分段=per_segment)
        elif missed:
            result["漏峰示例"] = [
                dict(段=k, 项目=m, 密采档=per_segment[k - 1][m]["密采档"], 少计=loss)
                for k, m, loss in missed[:3]
            ]
        return result

    def walk(self, measure, limit, fixed=False):
        """A bounded live sweep; replay can substitute previously recorded readbacks."""
        check(type(fixed) is bool and type(limit) is int and 0 <= limit <= 1536, "加测上限或模式无效")
        rows = {}
        failed = set()
        batches = []

        def observe(ids):
            ids = sorted(ids)
            for pos in range(0, len(ids), 16):
                batch = ids[pos : pos + 16]
                values, issues = measure(batch)
                check(len(values) == len(batch), "追峰读数未覆盖整批")
                for i, r in zip(batch, values):
                    check(i not in rows and r["名称"] == self.titles[i], "追峰档位重复或交错")
                    rows[i] = r
                batches.append(len(batch))
                failed.update(issues)

        observe(self.all if fixed else self.base)
        left = 0 if fixed else min(limit, len(self.all) - len(self.base))
        rounds = []
        while left:
            todo = self.choose(rows, left, len(rounds), failed)
            check(todo, "追峰加测中断")
            observe([item["序号"] for item in todo])
            rounds.append(todo)
            left -= len(todo)
        return dict(每批档数=batches, 加测记录=rounds)
