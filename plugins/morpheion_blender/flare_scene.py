# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Cut, trial and individually undo a matched set of moving mouths in a Blender scene."""

from . import json_io as json

import numpy as np

from . import cloth_mesh as link
from . import surface_track as tracks
from .allowance import compress, peak_step
from .cloth import Cloth
from .continuity import self_crossings
from .core import check
from .flare import Plan, Shape
from .interpose import maximum
from .interpose_motion import seek
from .live import array, fingerprint
from .lock_guard import evaluated
from .orn_probe import Shell
from .pose import stamp
from .workbench import fingerprint as mesh_key

ATTR = "造型台扩口"


def garments(items, unit):
    sources = {}
    cloths = {}
    for k, o in items.items():
        m = o.data
        check(
            o.get("生成器") == link.OWNER
            and link.SOURCE in o
            and o.get("裁片单位") == unit
            and o.get(link.GUIDE)
            and m.uv_layers.get(link.UV),
            "需要有引导、单位一致的造型台裁片 " + k,
        )
        guide = o[link.GUIDE]
        piece = Cloth(json.loads(o[link.SOURCE]))
        check(
            guide.type == "MESH"
            and guide.get("生成器") == link.OWNER
            and guide.get("引导网格")
            and guide.get("衣件") == piece.name == o["衣件"]
            and len(m.vertices) == len(piece.skin)
            and np.all(array(m.polygons, "loop_total", 1, "i") == 4)
            and np.array_equal(array(m.loops, "vertex_index", 1, "i").ravel(), piece.faces.ravel()),
            "引导、点序或拓扑不同 " + k,
        )
        check(
            not o.modifiers or tracks.cohort_scene.ATTR in o or ATTR in o,
            "扩口前只接受绝对键、静止裁片或同移裁片",
        )
        sources[k] = [stamp(o[link.SOURCE]), guide.name, mesh_key(guide.data)]
        cloths[k] = piece
    return sources, cloths


def record(c, member):
    d, items = tracks.saved(c, member, ATTR)
    check(garments(items, d["来源"]["单位"])[0] == d["附加"], "原裁片引导或配方变化，请保留手改")
    return d, items


def verify(c, member):
    return record(c, member)[0]["实测"]


def revoke(c, member):
    d, items = record(c, member)
    clock = c.scene.frame_current, c.scene.frame_subframe
    tracks.clear(items.values(), ATTR)
    c.scene.frame_set(clock[0], subframe=clock[1])
    check(tracks.basis(c, items, ATTR, False) == d["来源"], "撤回后底件不同")
    a = d["实测"]
    return dict(撤回件数=len(items), 撤回键数=a["留键数"], 批次=a["批次"], 保留同移=a["底层同移数"])


def geometry(dg, items, unit, primary):
    out = {}
    proof = []
    for k, o in items.items():
        if primary:
            p = o.evaluated_get(dg)
            check(
                np.array_equal(np.asarray(p.matrix_world), np.eye(4))
                and len(p.data.vertices) == len(o.data.vertices),
                "扩口求值的变换或点序不同 " + k,
            )
        points, f = evaluated(o, dg, unit)
        out[k] = Shell(points, f)
        proof.append([k, fingerprint(points), fingerprint(f)])
    return out, stamp(proof)


def check_loaded(surfaces, neighbours):
    against = dict(neighbours)
    for k, shape in surfaces.items():
        check(not self_crossings(dict(v=shape.p, f=shape.f), limit=1)["严格相穿对"], k + " 自身相穿")
        for n, other in against.items():
            hits = shape.query(other)
            check(not hits, f"{k} 和 {n} 相交 {len(hits)} 对")
        against[k] = shape


def readback(c, plan, items, unit, process, progress):
    refs = tracks.objects(c, plan.neighbours)
    samples = []
    for j, t in enumerate(plan.times):
        dg = seek(c, t)
        try:
            after, key = geometry(dg, items, unit, True)
            near, seal = geometry(dg, refs, unit, False)
            check_loaded(after, near)
            if process:
                process(j, after, seal)
        except ValueError as exc:
            raise ValueError(f"扩口第 {t:g} 帧 · {exc}") from exc
        samples.append([key, seal])
        if progress:
            progress(j + 1 + (len(plan.times) if process else 0), t)
    return stamp(samples)


def replay(c, member, progress=None):
    d, items = record(c, member)
    expect = d["实测"]
    clock = c.scene.frame_current, c.scene.frame_subframe
    try:
        key = readback(c, Plan(d["配方"]), items, d["来源"]["单位"], None, progress)
        check(key == expect["形态摘要"], "扩口、导向或邻件原生求值变化")
        return expect
    finally:
        c.scene.frame_set(clock[0], subframe=clock[1])


def collect(c, plan, items, unit, cloths, progress):
    refs = tracks.objects(c, plan.neighbours)
    raw = {k: np.empty((len(plan.times), len(o.data.vertices), 3)) for k, o in items.items()}
    shifts = {k: np.empty_like(raw[k]) for k in raw}
    checks = []
    forms = {}
    trace = {k: [] for k in items}
    for j, t in enumerate(plan.times):
        dg = seek(c, t)
        main, base = geometry(dg, items, unit, True)
        near, key = geometry(dg, refs, unit, False)
        checks.append([base, key])
        for g in plan.cuts:
            k = g.target
            p = main[k].p
            raw[k][j] = p
            if j == 0:
                forms[k] = Shape(plan, g, cloths[k], p)
            try:
                tip = near[g.tip].p.mean(0) if g.tip else None
                delta, row = forms[k].deform(p, tip)
            except ValueError as exc:
                raise ValueError(f"{k} 第 {t:g} 帧 · {exc}") from exc
            shifts[k][j] = delta
            trace[k].append(dict(row, 时刻=t))
        if progress:
            progress(j + 1, t)
    return raw, shifts, forms, trace, checks


def evaluate(c, member, spec, *, install=False, expected=None, validator=None, progress=None):
    plan = Plan(spec)
    items = tracks.objects(c, plan.targets)
    check(member in items.values(), "指定对象须属于本批扩口组")
    base = tracks.basis(c, items, ATTR, False)
    unit = base["单位"]
    count = len(plan.times)
    check(
        count * sum(len(o.data.vertices) for o in items.values()) <= 18000000,
        "扩口采样超过 1800 万点，请分件或缩短时段",
    )
    check(
        (plan.times[0] <= c.scene.frame_start and plan.times[-1] >= c.scene.frame_end)
        or (not plan.tips and not any(o.data.shape_keys or o.modifiers for o in items.values())),
        "运动裁片和屈曲导向须覆盖整个回放时段",
    )
    guides, cloths = garments(items, unit)
    with tracks.Tracks(c, items, base, ATTR, "扩口") as layer:
        raw, shift, forms, trace, checks = collect(c, plan, items, unit, cloths, progress)
        proof = stamp([plan.digest, base, guides, checks])
        check(expected is None or expected == proof, "扩口参数、原衣、导向或邻件变化，请重新试算")
        stats = {}
        for k in items:
            times, weights, err = compress(plan.times, shift[k], plan.tol)
            check(np.any(weights), "未产生扩口 " + k)
            stats[k] = dict(
                保护点数=int(forms[k].mask.sum()),
                留键数=len(times),
                留键=times,
                删键峰差mm=err,
                单位帧峰移mm=peak_step(shift[k], plan.times),
            )
            layer.add(k, times, weights)

        def measure(j, after, seal):
            check(seal == checks[j][1], "扩口后导向或邻件被改动")
            for k, surface in after.items():
                p, q = raw[k][j], surface.p
                err = maximum(q - p - shift[k][j])
                check(err <= 0.0015, f"{k} 原生回读超差 {err:.6f} mm")
                trace[k][j].update(forms[k].measure(p, q), 原生峰差mm=err)

        digest = readback(c, plan, items, unit, measure, progress)
        for k, rows in trace.items():

            def level(field, op):
                return op(row[field] for row in rows)

            row = max(rows, key=lambda r: r["峰移mm"])
            stats[k].update(
                峰移mm=row["峰移mm"],
                峰帧=row["时刻"],
                峰点=row["峰点"],
                主伸缩下界=level("主伸缩下界", min),
                主伸缩上界=level("主伸缩上界", max),
                最小法向余弦=level("最小法向余弦", min),
                口沿倍数=[level("口沿倍数", min), level("口沿倍数", max)],
                屈角峰度=level("屈角度", max),
                轴误差mm=level("轴误差mm", max),
                原生峰差mm=level("原生峰差mm", max),
            )
        winner = max(stats, key=lambda k: stats[k]["峰移mm"])
        peak = stats[winner]
        summary = dict(
            名称=plan.name,
            批次=proof,
            成员=plan.targets,
            分件=stats,
            时刻数=count,
            邻件=plan.neighbours,
            底层同移数=sum("同移" in row for row in base["成员"].values()),
            形态摘要=digest,
            轨迹摘要=stamp(trace),
            峰件=winner,
            峰帧=peak["峰帧"],
            峰移mm=peak["峰移mm"],
            留键数=sum(x["留键数"] for x in stats.values()),
            自身相穿=0,
            组内相交=0,
            邻件相交=0,
        )
        layer.register(summary, spec, guides)
        out = dict(summary, 写入=install, 逐件轨迹=trace)
        if validator:
            out["联查"] = validator(c, items, plan)
            check(out["联查"] is not False, "扩口联查未过")
        verify(c, member)
        layer.keep = install
        return out
