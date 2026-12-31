# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read-only comparison of the same material points under paired poses."""

import numpy as np

from .adaptive import Trial, replay
from .core import check
from .loft import build
from .pose import matrices
from .strain import Meter
from .surface import mesh_key


def gauge(items, count):
    check(type(items) is list and 1 <= len(items) <= 32, "量尺给 1–32 组长宽点对")
    gauges = {}
    for entry in items:
        check(type(entry) is dict and set(entry) == {"名称", "长", "宽"}, "量尺需要名称和长、宽两组点号")
        name = entry["名称"]
        check(
            type(name) is str and name.isprintable() and 0 < len(name) <= 64 and name not in gauges,
            "量尺名称无效或重复",
        )
        ends = [entry["长"], entry["宽"]]
        for pair in ends:
            check(
                type(pair) is list
                and len(pair) == 2
                and all(type(i) is int and 0 <= i < count for i in pair)
                and pair[0] != pair[1],
                "长宽各给两个不重复的有效点号",
            )
        gauges[name] = np.asarray(ends)
    return gauges


def readings(p, q, gauges):
    def distances(v, ends):
        a, b = v[ends].transpose(1, 0, 2)
        return np.linalg.norm(b - a, axis=1)

    rows = {}
    for name, ends in gauges.items():
        a, b = distances(p, ends), distances(q, ends)
        rows[name] = dict(
            无笔长宽mm=a.round(7).tolist(),
            有笔长宽mm=b.round(7).tolist(),
            长宽差mm=(b - a).round(7).tolist(),
            退化=bool(np.minimum(a, b).min() < 1e-7),
        )
    return rows


def drift(vectors, mask, tolerance):
    values = np.linalg.norm(vectors, axis=1)
    tested = np.flatnonzero(mask)
    hit = tested[values[tested] >= tolerance] if tolerance else tested[values[tested] > 0]
    order = hit[np.argsort(-values[hit], kind="stable")[:128]]
    return dict(
        实测点=len(tested),
        峰移mm=round(float(values[tested].max(initial=0)), 9),
        超差点=len(hit),
        点号=order.tolist(),
        省略=len(hit) - len(order),
    )


def resolve_stroke(item, pen):
    mesh, _ = build(item["形体"])
    if type(pen) is list:
        return combined(mesh, pen)
    check(type(pen) is dict, "试笔需要控点请求或重放笔")
    if set(pen) & {"精修", "精修笔", "联解笔"}:
        return combined(mesh, [pen])
    if "自适应" in pen:
        _, moved = replay(mesh, pen)
        t = Trial(mesh, pen["自适应"]["请求"])
    else:
        t = Trial(mesh, pen)
        info, q, _ = t.search()
        check("重放笔" in info, "本笔未通过几何预筛")
        pen = info["重放笔"]
        moved = t.expanded(q)
    return t, moved - mesh["v"], pen


def deformation(trial, before, after, rotation):
    """Measure on *posed* geometry, with both native triangle layouts."""
    ix = trial.ix
    p, q = before["v"], after["v"]
    f, g = before["f"], after["f"]
    check(p.shape == q.shape == trial.mesh["v"].shape and f.shape == g.shape, "动作前后拓扑数量变化")
    lookup = np.full(len(p), -1, int)
    lookup[ix] = np.arange(len(ix))
    axis = trial.direction
    if axis is not None:
        axis = axis @ rotation.T
    results = []
    for faces in (f,) if np.array_equal(f, g) else (f, g):
        ids = lookup[faces]
        meter = Meter(p[ix], ids[(ids >= 0).all(1)])
        row, _ = meter.measure(q[ix], trial.peak, trial.coverage, ix, axis)
        results.append(row)
    return dict(
        划分数=len(results),
        折角差度=max(r["折角差度"] for r in results),
        增角度=max(r["增角度"] for r in results),
        折角峰边=max(results, key=lambda r: r["折角差度"])["峰点"]["折角"],
        峰移mm=max(r["峰移mm"] for r in results),
        曲率差每mm=max(r["曲率差每mm"] for r in results),
        主伸缩比=[min(r["主伸缩比"][0] for r in results), max(r["主伸缩比"][1] for r in results)],
        超限=sorted({k for r in results for k in r["超限"]}),
    )


class PosePair:
    def __init__(self, item, pen, rulers):
        self.name = item["名称"]
        self.trial, self.delta, self.pen = resolve_stroke(item, pen)
        self.gauges = gauge(rulers, len(self.delta)) if rulers is not None else {}
        self.fixed = ~self.delta.any(1)
        self.anchors = np.zeros(len(self.fixed), bool)
        self.anchors[self.trial.recipe["保护"]] = True
        self.targets = self.trial.ix[self.trial.ids]
        self.rest = None

    def compare(self, before, after, edits, weights, angles):
        p, q = before["v"], after["v"]
        check(p.shape == q.shape == self.delta.shape, "动作点号数量不一致")
        rotation = matrices(angles)
        if self.rest is None:
            self.rest = (p.copy(), q.copy())
        # Rigid motion moves all material points. Rotate the expected offset
        # as a vector; never classify a turning part as a leaking static area.
        motion = np.zeros(len(p), bool)
        for action, gain in weights.items():
            if gain and self.name in edits[action]:
                motion[edits[action][self.name][0]] = True
        if any(angles):
            motion[:] = True
        offset = q - p
        error = offset - self.delta @ rotation.T
        target_error = float(np.linalg.norm(error[self.targets], axis=1).max())
        tolerance = 0.001
        row = dict(
            无笔指纹=mesh_key(before),
            有笔指纹=mesh_key(after),
            控点误差mm=round(target_error, 9),
            重叠点=int(np.sum(~self.fixed & motion)),
            保护=drift(offset, self.anchors, 0),
            笔外=drift(offset, self.fixed, 0),
            无笔静区=drift(p - self.rest[0], ~motion, tolerance),
            有笔静区=drift(q - self.rest[1], ~motion, tolerance),
            笔迹残差=drift(error, ~self.fixed, tolerance),
            量尺=readings(p, q, self.gauges),
        )
        flags = [k for k in ("保护", "笔外", "无笔静区", "有笔静区", "笔迹残差") if row[k]["超差点"]]
        if target_error > min(tolerance, 0.01 * self.trial.peak):
            flags.append("控点")
        if any(v["退化"] for v in row["量尺"].values()):
            flags.append("量尺退化")
        try:
            row["形变"] = deformation(self.trial, before, after, rotation)
            flags.extend(row["形变"]["超限"])
        except ValueError as exc:
            row["缺测"] = str(exc)
            flags.append("形变缺测")
        row["未过"] = flags
        return row


def combined(mesh, ops):
    """Use the union of touched patches and a single net material displacement."""
    from types import SimpleNamespace
    from .series import Stack

    stack = Stack(mesh).apply(ops)
    check(stack.effective, "动作试笔至少保留一笔")
    delta = stack.mesh["v"] - mesh["v"]
    peak = float(np.linalg.norm(delta, axis=1).max())
    check(1e-7 < peak <= 3.000001, "累计试笔峰移应大于 0.0000001 且不超过 3 mm")
    ix = np.unique(np.concatenate([r["ix"] for r in stack.effective]))
    check(len(ix) <= 150000, "累计试笔局部超过 15 万点")
    targets = sorted({i for r in stack.effective for i in r["targets"]})
    pins = sorted({i for r in stack.effective for i in r["pins"]})
    # A previous handle locked at its new position is a target, not a rest pin.
    check(not delta[sorted(set(pins) - set(targets))].any(), "累计试笔移动了保护点，请逐笔保持")
    pins = [i for i in pins if not delta[i].any()]
    trial = SimpleNamespace(
        mesh=mesh,
        peak=peak,
        direction=None,
        ix=ix,
        ids=np.searchsorted(ix, targets),
        coverage=sum(np.pi * r["radius"] ** 2 * len(r["targets"]) for r in stack.effective),
        recipe=dict(保护=pins),
    )
    return trial, delta, [r["pen"] for r in stack.effective]
