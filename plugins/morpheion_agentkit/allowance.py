# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Relieve pressure on a moving cloth in material and time coordinates.
Samples are grouped by material vertex so both skins translate equally.
"""

import numpy as np

from .core import check
from .hem import Plan as Panel
from .interpose import maximum, reduce_samples
from .locks import count
from .pose import stamp
from .routes import number


class Plan:
    def __init__(self, spec):
        required = {"承载", "名称", "裁片", "保护行", "限移mm", "主伸缩范围", "点距mm", "半径mm"}
        optional = {
            "邻件",
            "留键容差mm",
            "时段",
            "过渡行",
            "时间半窗帧",
            "预留mm",
            "最多推移",
            "加密时段",
            "联片",
        }
        check(
            type(spec) is dict and required <= set(spec) <= required | optional,
            "适衣需给出裁片、保护行、点距、扩散半径、限移与主伸缩范围",
        )
        from .contact_plan import name

        self.support = name(spec["承载"])
        group = spec.get("邻件", [])
        check(
            type(group) is list
            and len(group) <= 64
            and all(name(k) == k for k in group)
            and len(set(group)) == len(group)
            and self.support not in group,
            "邻件请给出 0 至 64 个不同对象，勿重复承载",
        )
        self.others = list(group)
        method = {
            k: v
            for k, v in spec.items()
            if k in ("名称", "裁片", "保护行", "限移mm", "主伸缩范围", "时段", "留键容差mm")
        }
        self.template = Panel(dict(method, 纵向站=[[0, 1, 0, 0, 0], [1, 1, 0, 0, 0]]))
        core = self.template
        self.times = core.times or [1.0]
        if "加密时段" in spec:
            from .contact_plan import clock

            extra = clock(spec["加密时段"])
            check(
                core.times and extra[0] >= self.times[0] and extra[-1] <= self.times[-1],
                "加密窗口须在主时段内",
            )
            self.times = sorted(set(self.times) | set(extra))
            check(len(self.times) <= 4096, "采样过多，请分段")
        self.gap = number(spec["点距mm"], 0.0, 100.0, "点距mm")
        self.radius = number(spec["半径mm"], 0.01, 1.0e4, "半径mm")
        self.pad = number(spec.get("预留mm", 0.8), 0.01, 20.0, "预留mm")
        self.span = number(spec.get("时间半窗帧", 0.0), 0.0, 16.0, "时间半窗帧")
        check(core.times or self.span == 0, "静止裁片不设时间半窗")
        self.blend = count(spec.get("过渡行", 0), 0, 10000, "过渡行")
        self.steps = count(spec.get("最多推移", 8192), 1, 65536, "最多推移")
        self.limit = core.limit
        self.tol = core.cost
        check(
            self.tol < self.pad,
            "留键容差须小于预留",
        )
        self.digest = stamp(spec)
        self.probe = self.limit + self.gap + self.pad + 1.0
        self.name = core.name
        self.panel = core.panel
        self.joined = None
        if "联片" in spec:
            from .locks import label

            other = spec["联片"]
            check(
                type(other) is list
                and len(other) <= 127
                and all(label(k) == k for k in other)
                and len(set(other)) == len(other)
                and self.panel not in other,
                "联片请给出主裁片以外的不同裁片名",
            )
            self.joined = list(other)

    def bind(self, cloth):
        if self.joined is not None:
            from .allowance_join import Joined

            bound = Joined(self, cloth)
        else:
            bound = self.template.bind(cloth)
        return Load(self, bound)


def taper(length2):
    return np.maximum(0.0, 1.0 - length2) ** 3


def peak_step(v, times):
    if len(v) < 2:
        return 0.0
    return max(maximum((v[i + 1] - v[i]) / (times[i + 1] - times[i])) for i in range(len(times) - 1))


def compress(t, delta, tol):
    ids = [0]
    if len(t) > 1:
        inside, _ = reduce_samples(t, delta, tol)
        ids.extend([*inside, len(t) - 1])
    check(len(ids) <= 2048, "留键超过 2048 个，请分段或调大容差")
    reduced = delta[ids].copy()
    err = 0.0
    for i, j in zip(ids, ids[1:]):
        for k in range(i + 1, j):
            a = (t[k] - t[i]) / (t[j] - t[i])
            actual = (1.0 - a) * delta[i] + a * delta[j]
            err = max(err, maximum(delta[k] - actual))
            delta[k] = actual
    check(err <= tol + 1.0e-8, "删键误差超出容差")
    return [float(t[i]) for i in ids], reduced, err


class Load:
    def __init__(self, plan, bound):
        self.bound = bound
        self.plan = plan
        self.cloth = c = bound.cloth
        self.ids = bound.idx
        self.times = np.asarray(plan.times)
        check(len(self.times) * len(c.skin) <= 12000000, "裁片点数与时刻过多，请缩短时段")
        check(plan.blend <= len(self.ids) - plan.template.keep, "裁片剩余行数不足")
        self.mask = bound.mask.copy()
        free = self.mask[: c.n].astype(float)
        if plan.joined is not None:
            free = bound.free.copy()
        elif plan.blend:
            for j in range(plan.blend):
                u = (j + 1.0) / (plan.blend + 1.0)
                free[self.ids[j + plan.template.keep]] = u * u * (3.0 - 2.0 * u)
        self.free = free
        self.index = np.arange(len(c.skin)) % c.n
        self.rows = []
        self.work = 0
        self.totals = []

    def charge(self, j, idx, normal, distance):
        """Supply nearest outward normals and signed distances for one sample, in local mm."""
        idx = np.asarray(idx)
        n = np.asarray(normal, dtype=float)
        d = np.asarray(distance, dtype=float)
        check(
            j == len(self.totals)
            and 0 <= j < len(self.times)
            and idx.dtype.kind in "iu"
            and idx.ndim == 1
            and d.shape == idx.shape
            and n.shape == (len(idx), 3)
            and np.isfinite(n).all()
            and np.isfinite(d).all()
            and np.all((idx >= 0) & (idx < len(self.index)))
            and np.all(abs(np.linalg.norm(n, axis=1) - 1.0) < 0.001),
            "接触采样点、方向或顺序异常",
        )
        p = self.plan
        active = d < p.gap + p.pad
        self.totals.append(
            [
                float(self.times[j]),
                len(d),
                int((d < 0.0).sum()),
                int((d < p.gap).sum()),
                float(d.min()) if len(d) else None,
            ]
        )
        if not active.any():
            return
        i = self.index[idx[active]]
        gap = d[active]
        mobile = self.free[i]
        check(
            not np.any((gap < p.gap) & (mobile == 0)),
            f"时刻 {self.times[j]:g} 固定区或其他裁片低于指定点距",
        )
        take = mobile > 0
        target = p.gap + p.pad * mobile - gap
        take &= target > 1.0e-7
        if not take.any():
            return
        self.work += int(take.sum())
        check(self.work <= 2000000, "接触样本过多，请分区处理")
        self.rows.append((np.full(take.sum(), j, dtype=int), i[take], n[active][take], target[take]))

    def solve(self):
        plan = self.plan
        times = self.times
        rest = self.cloth.rest
        check(len(self.totals) == len(times), "缺少时刻，无法推移")
        delta = np.zeros((len(times), *rest.shape), dtype=float)
        log = []
        if self.rows:
            at, ids, norm, depth = [np.concatenate(z) for z in zip(*self.rows, strict=True)]
            peak = 0.0
            for step in range(plan.steps + 1):
                k = int(depth.argmax())
                if depth[k] <= 1.0e-5:
                    break
                check(step < plan.steps, "推移次数达到上限，尝试调整空间半径或时间半窗")
                frame, spot = at[k], ids[k]
                t = times[frame]
                # A compact positive kernel over the undeformed panel and a second one over time.
                # Split the two film sides only for measurement. They retain a common offset.
                if plan.joined is not None:
                    spatial = self.free * taper(self.bound.path2(spot, plan.radius))
                else:
                    offset = rest - rest[spot]
                    spatial = self.free * taper(np.sum(offset**2, axis=1) / (plan.radius**2))
                temporal = (
                    taper(((times - t) / plan.span) ** 2) if plan.span else (times == t).astype(float)
                )
                axis = norm[k]
                step_size = float(depth[k] + 0.00001) / self.free[spot]
                push = axis * step_size
                js = np.flatnonzero(temporal > 0.0)
                for j in js:
                    delta[j] += spatial[:, None] * (temporal[j] * push)
                a, b = np.searchsorted(at, [js[0], js[-1] + 1])
                depth[a:b] -= temporal[at[a:b]] * spatial[ids[a:b]] * (norm[a:b] @ push)
                peak = max(peak, float(np.linalg.norm(delta[frame, spot])))
                check(peak <= plan.limit * 2.0, f"时刻 {t:g} 压力冲突，超过位移预算")
                log.append([float(t), int(spot), float(step_size)])
        first = max(map(maximum, delta))
        check(first <= plan.limit + 1.0e-8, f"适衣峰移 {first:.4f} mm 超过限移")
        check(first > 1.0e-7, "当前样本没有需要放量的部位")
        keep, reduced, err = compress(times, delta, plan.tol)
        vals = [r for r in self.totals if r[-1] is not None]
        worst = min(vals, key=lambda r: r[-1])
        peak = 0.0
        worst_at = None
        for j, row in enumerate(delta):
            size = np.linalg.norm(row, axis=1)
            i = int(np.argmax(size))
            if size[i] > peak:
                peak = float(size[i])
                worst_at = [float(times[j]), i]
        check(
            np.array_equal(delta[:, self.free == 0], np.zeros_like(delta[:, self.free == 0])), "保护点漂移"
        )
        report = dict(
            采样时刻数=len(times),
            采样点数=sum(v[1] for v in vals),
            原负向点次=sum(v[2] for v in vals),
            原点距不足时刻数=sum(1 for v in vals if v[3]),
            原最小点距mm=worst[4],
            原最小点距时刻=worst[0],
            峰移mm=peak,
            峰移位置=worst_at,
            改量每帧峰差mm=peak_step(delta, times),
            保护点数=int((~self.mask).sum()),
            传播次数=len(log),
            留键=keep,
            留键数=len(keep),
            留键峰差mm=err,
            推移摘要=stamp(log),
        )
        if plan.joined is not None:
            report.update(self.bound.report(delta))
        return delta[:, self.index], reduced[:, self.index], report
