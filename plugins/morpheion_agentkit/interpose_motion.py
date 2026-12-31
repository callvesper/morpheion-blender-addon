# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Build proposed intervals from a supplied bone or the nonlinear motion of a supplied shell."""

from collections import defaultdict

import numpy as np

from .cloth_clearance import clearance, relieve
from .cloth_fit import Support
from .contact_plan import split
from .continuity import self_crossings
from .core import check
from .interpose import Surface, geometry, maximum, reduce_samples, rigid
from .live import array
from .lock_guard import evaluated
from .orn_socket import matrix
from .pose import stamp


def seek(c, t):
    i, u = split(t)
    c.scene.frame_set(i, subframe=u)
    check(c.scene.frame_current == i and c.scene.frame_subframe == u, "时刻超出可用范围")
    return c.evaluated_depsgraph_get()


def read(dg, obj, rule, unit):
    if not rule.surface:
        check(
            obj.type == "ARMATURE" and obj.data.pose_position == "POSE" and rule.bone in obj.pose.bones,
            "需要有效的承载骨 " + rule.bone,
        )
        return matrix(obj, rule.bone, dg, unit)
    check(obj.type == "MESH", "随面需要承载网格")
    mesh = obj.evaluated_get(dg).data
    return (
        *evaluated(obj, dg, unit),
        array(mesh.loops, "vertex_index", 1, "i"),
        array(mesh.polygons, "loop_total", 1, "i"),
    )


def support_key(rule):
    return rule.driver, None if rule.surface else rule.bone


def transfer(target, base, left, right, deltas, drivers, times):
    r = target.rule
    ref = drivers[0]
    if r.surface:
        for p, _, loops, lengths in drivers[1:]:
            check(
                p.shape == ref[0].shape
                and np.array_equal(loops, ref[2])
                and np.array_equal(lengths, ref[3]),
                f"{r.driver} 在第 {base} 帧附近变更了点面顺序",
            )
        fit = Surface(r, left, right, ref[0], drivers[-1][0], ref[1])
    for j, t in enumerate(times[1:-1], 1):
        u = t - base
        if r.surface:
            inc = fit.transport(drivers[j][0], u)
        else:
            inc = rigid(left, right, ref, drivers[-1], drivers[j], u) - ((1.0 - u) * left + u * right)
        deltas[j] = inc * target.mask[:, None]


def clearance_adjust(target, raw, shift, drivers, times):
    """Try the centre first. Carry that local correction to both sides with zero endpoint weight."""
    r = target.rule
    cloth = target.cloth
    peak = 0.0
    center = len(times) // 2
    n = cloth.n
    extra = np.zeros_like(shift[center])
    for j in [center, *[k for k in range(1, len(times) - 1) if k != center]]:
        u = times[j] - times[0]
        surface = Support(*drivers[j][:2])
        shift[j] += extra * (4.0 * u * (1.0 - u))
        goal = (raw[j] + shift[j])[:n]
        safe, _ = relieve(
            cloth,
            goal,
            surface,
            r.gap + 0.005,
            radius=r.radius,
            budget=r.budget,
            rounds=20,
            levels=7,
            free=target.mask[:n],
        )
        bump = np.tile(safe - goal, (r.layers, 1))
        if j == center:
            extra = bump
        shift[j] += bump
        applied = maximum(bump) if j == center else maximum(bump + extra * (4.0 * u * (1.0 - u)))
        check(applied <= r.budget + 1.0e-8, "整面累计避让超限")
        peak = max(peak, applied)
    return peak


def segment(target, base, cache):
    r = target.rule
    times = [base, *r.period[base], base + 1]
    key = support_key(r)
    drivers = [cache[t][key] for t in times]
    left, right = target.original_at(base), target.original_at(base + 1)
    raw = np.array([target.raw[t] for t in times])
    shift = np.zeros_like(raw)
    transfer(target, base, left, right, shift, drivers, times)
    clearance_peak = 0.0
    if r.gap:
        clearance_peak = clearance_adjust(target, raw, shift, drivers, times)
    norms = np.linalg.norm(shift, axis=2)
    high = float(norms.max())
    i, j = np.unravel_index(norms.argmax(), norms.shape)
    check(high <= r.limit + 1.0e-8, f"{r.target} 在第 {times[i]} 帧超出限移 {high:.4f} mm，点号 {j}")
    positions = raw + shift
    if r.gap:
        chosen = list(range(1, len(times) - 1))
        residue = 0.0
    else:
        chosen, residue = reduce_samples(times, shift, r.error)
    return dict(
        起帧=base,
        峰移mm=high,
        峰帧=times[i],
        点号=int(j),
        留键=[times[j] for j in chosen],
        面距避让峰移mm=clearance_peak,
        未留样峰差mm=residue,
    ), {t: p for t, p in zip(times, positions, strict=True)}


def solve(c, recipe, objects, targets, progress):
    seq = sorted(recipe.schedule)
    trial = {k: {} for k in targets}
    readings = {k: [] for k in targets}
    cache = {}
    for step, i in enumerate(seq, 1):
        jobs = recipe.schedule[i]
        queue = defaultdict(dict)
        for k in jobs:
            rule = recipe.rules[k]
            for t in [i, *rule.period[i], i + 1]:
                queue[t][support_key(rule)] = rule
        cache = {i: cache[i]} if i in cache else {}
        for t in sorted(queue):
            if t not in cache:
                cache[t] = {}
            dg = seek(c, t)
            for k in jobs:
                obj = targets[k]
                if t in (i, i + 1) or t in obj.rule.period[i]:
                    obj.raw[t] = evaluated(obj.o, dg, obj.unit)[0]
            for key, r in queue[t].items():
                if key not in cache[t]:
                    cache[t][key] = read(dg, objects[r.driver], r, targets[r.target].unit)
        for k in jobs:
            row, results = segment(targets[k], i, cache)
            readings[k].append(row)
            trial[k].update(results)
        if progress:
            progress("计算", step, len(seq))
    return trial, readings


def review(c, targets, trial, readings, progress):
    checks = defaultdict(list)
    logs = {}
    for k, items in trial.items():
        for t in items:
            checks[t].append(k)
        rows = readings[k]
        peak = max(rows, key=lambda x: x["峰移mm"])
        logs[k] = dict(
            峰移mm=peak["峰移mm"],
            峰帧=peak["峰帧"],
            点号=peak["点号"],
            时刻数=len(items),
            保护点数=int((targets[k].mask == 0.0).sum()),
            原帧核对=0,
            新增键数=len(targets[k].live),
            面积倍率=[1.0, 1.0],
            面距下界mm=None,
            面距避让峰移mm=max(q["面距避让峰移mm"] for q in rows),
            留键回读峰差mm=0.0,
            取样峰差mm=0.0,
            分段摘要=stamp(rows),
        )
    held = {k: {t for row in rows for t in row["留键"]} for k, rows in readings.items()}
    for n, t in enumerate(sorted(checks), 1):
        dg = seek(c, t)
        for k in checks[t]:
            target = targets[k]
            row = logs[k]
            r = target.rule
            got, f = evaluated(target.o, dg, target.unit)
            goal = trial[k][t]
            if isinstance(t, int):
                check(np.array_equal(got, target.raw[t]), f"{k} 原整数帧 {t} 实际顶点改变")
                row["原帧核对"] += 1
                continue
            error = maximum(got - goal)
            check(error <= r.error + 0.0015, f"{k} 第 {t} 帧超出取样容差 {error:.6f} mm")
            row["取样峰差mm"] = max(row["取样峰差mm"], error)
            if t in held[k]:
                check(error < 0.0015, f"{k} 第 {t} 帧补样键超差 {error:.6f} mm")
                row["留键回读峰差mm"] = max(row["留键回读峰差mm"], error)
            old = target.raw[t]
            a, b = geometry(old, got, f)
            check(
                maximum(got - old) <= r.limit + 0.0015
                and np.max(abs(got - old) * (1.0 - target.mask[:, None])) < 0.0015,
                "补样实装超出限移或影响保护点",
            )
            row["面积倍率"] = [min(a, row["面积倍率"][0]), max(b, row["面积倍率"][1])]
            check(not self_crossings(dict(v=got, f=f), limit=1)["严格相穿对"], f"{k} 第 {t} 帧有自穿")
            if r.gap:
                surface = Support(*evaluated(target.driver, dg, target.unit))
                status = clearance(surface, got, f, r.gap, levels=7)
                check(status["通过"], f"{k} 第 {t} 帧面距未通过 " + status["结论"])
                lower = status["绝对间距下界mm"]
                row["面距下界mm"] = lower if row["面距下界mm"] is None else min(row["面距下界mm"], lower)
        if progress and (n % 12 == 1 or n == len(checks)):
            progress("复读", n, len(checks))
    return logs
