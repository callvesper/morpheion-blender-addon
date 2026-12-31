# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A reversible allowance layer above absolute cloth keys, inbetweens, or a fitted hem."""

from . import json_io as json

import numpy as np

from . import cloth_mesh
from . import hem_native as hem
from . import interpose_delta as delta
from .allowance import Plan
from .cloth import Cloth
from .cloth_fit import nearest
from .continuity import self_crossings
from .core import check
from .interpose_motion import seek
from .live import array, fingerprint
from .lock_guard import evaluated
from .orn_probe import Shell
from .pose import stamp
from .routes import canonical

ATTR = "造型台适衣"


def original(c, o, attached, *, upper=False):
    check(not (upper and attached), "适衣与外接轨不能占用同一末端层")
    check(o and o.type == "MESH" and (ATTR in o) == attached, "请选择相应的裁片，已有适衣先单撤")
    fitted = hem.ATTR in o
    base = hem.reference(c, o, fitted, upper=attached or upper)
    if fitted:
        pack = json.loads(o[hem.ATTR])
        e = pack["记录"]
        check(
            pack["校验"] == stamp(e)
            and e["原件"] == base
            and e["增量"] == hem.state(o, -2 if attached or upper else -1),
            "已装改摆或其保护区变化",
        )
    return dict(base, 改摆=stamp(e) if fitted else None)


def attachable(c, o, plan):
    mesh = o.data
    cloth = Cloth(json.loads(o[cloth_mesh.SOURCE]))
    check(
        o["衣件"] == cloth.name
        and mesh.uv_layers.get(cloth_mesh.UV)
        and len(mesh.vertices) == len(cloth.skin)
        and np.all(array(mesh.polygons, "loop_total", 1, "i") == 4)
        and np.array_equal(array(mesh.loops, "vertex_index", 1, "i").ravel(), cloth.faces.ravel()),
        "原裁片拓扑、点序或坐标层不同",
    )
    check(bool(mesh.shape_keys) == bool(plan.template.times), "绝对键裁片需要时段，静止裁片省去时段")
    refs = []
    for name in [plan.support, *plan.others]:
        obj = c.view_layer.objects.get(name)
        check(
            obj
            and obj.type == "MESH"
            and obj != o
            and obj != o[cloth_mesh.GUIDE]
            and not obj.hide_render
            and not obj.data.is_editmode
            and not obj.library
            and not obj.override_library,
            "请提供同视图层的其他可渲染网格 " + name,
        )
        refs.append(obj)
    return plan.bind(cloth), refs


def saved(c, o):
    ref = original(c, o, True)
    pack = json.loads(o[ATTR])
    e = pack["记录"]
    check(
        stamp(e) == pack["校验"] and e["原件"] == ref and e["增量"] == hem.state(o),
        "保留已编辑的适衣层或原裁片",
    )
    return e


def verify(c, o):
    return saved(c, o)["实测"]


def remove(o):
    mod, g, helper, keys = hem.channel(o)
    delta.clear(o, mod, g, helper, helper.data, keys.animation_data.action)
    if ATTR in o:
        del o[ATTR]


def revoke(c, o):
    rec = saved(c, o)
    f = c.scene.frame_current
    t = c.scene.frame_subframe
    remove(o)
    c.scene.frame_set(f, subframe=t)
    check(original(c, o, False) == rec["原件"], "原衣层未还原")
    return dict(
        批次=rec["实测"]["批次"],
        撤回键数=rec["实测"]["留键数"],
        保留改摆=bool(rec["原件"]["改摆"]),
        保留补样=bool(rec["原件"]["补样"]),
    )


def shape(shell):
    return [len(shell.p), len(shell.f), fingerprint(shell.p), fingerprint(shell.f)]


def local(dg, o, refs, unit):
    m = np.asarray(o.matrix_world, dtype=float)
    mesh = o.evaluated_get(dg).data
    x = array(mesh.vertices, "co", 3).astype(float) * unit
    f = array(mesh.loop_triangles, "vertices", 3, "i")
    panel = Shell(x, f)
    surfaces = []
    for obj in refs:
        ob = obj.evaluated_get(dg)
        check(
            np.linalg.det(np.asarray(ob.matrix_world)[:3, :3]) > 0.0, "承载和邻件需应用负缩放 " + obj.name
        )
        p, tri = evaluated(obj, dg, unit)
        surfaces.append(Shell((p - m[:3, 3] * unit) @ m[:3, :3], tri))
    return panel, surfaces, stamp([[o.name, shape(s)] for o, s in zip(refs, surfaces, strict=True)])


def contacts(panel, body, reach):
    bvh, _ = body.crop(panel.low - reach - 0.1, panel.high + reach + 0.1)
    if bvh is None:
        return np.empty(0, dtype=int), np.empty((0, 3)), np.empty(0), 0
    _, n, _, d = nearest(bvh, panel.p)
    at = np.flatnonzero(np.abs(d) <= reach)
    return at, n[at], d[at], len(bvh.overlap(panel.build()))


def check_loaded(o, t, panel, refs, surfaces, plan):
    idx, n, d, hits = contacts(panel, surfaces[0], plan.probe)
    check(not hits, f"时刻 {t:g} 原生衣片与承载仍有 {hits} 对相交，请增加预留或加密裁片")
    if len(d):
        k = int(d.argmin())
        check(
            d[k] + 1.0e-5 >= plan.gap,
            f"时刻 {t:g} 点 {idx[k]} 点距 {d[k]:.5f} mm 不足，请增加预留或减小扩散",
        )
    for ref, surface in zip(refs[1:], surfaces[1:], strict=True):
        pairs = panel.query(surface)
        check(not pairs, f"时刻 {t:g} 与邻件 {ref.name} 相交 {len(pairs)} 对，保留原件")
    crossed = self_crossings(dict(v=panel.p, f=panel.f), limit=1)
    check(not crossed["严格相穿对"], f"时刻 {t:g} 裁片自身相穿")
    return [t, shape(panel), float(d.min()) if len(d) else None, len(d)]


def replay(c, o, progress=None):
    record = saved(c, o)
    expected = record["实测"]
    plan = Plan(record["配方"])
    load, refs = attachable(c, o, plan)
    clock = c.scene.frame_current, c.scene.frame_subframe
    series = []
    try:
        for j, t in enumerate(plan.times):
            panel, surfaces, sig = local(seek(c, t), o, refs, record["原件"]["单位"])
            series.append([check_loaded(o, t, panel, refs, surfaces, plan), sig])
            if progress:
                progress(j + 1, t)
        check(
            stamp(series) == expected["求值摘要"]
            and stamp([x[0][:2] for x in series]) == expected["形态摘要"],
            "裁片、承载或邻件的原生求值发生变化",
        )
        return expected
    finally:
        c.scene.frame_set(clock[0], subframe=clock[1])


def evaluate(c, o, spec, *, install=False, expected=None, validator=None, progress=None):
    before = original(c, o, False)
    plan = Plan(spec)
    load, refs = attachable(c, o, plan)
    clock = c.scene.frame_current, c.scene.frame_subframe
    unit = before["单位"]
    loaded = keep = False
    try:
        raw = np.empty((len(plan.times), *load.cloth.skin.shape))
        signatures = []
        hits = []
        for j, t in enumerate(plan.times):
            panel, surfaces, sig = local(seek(c, t), o, refs, unit)
            idx, n, d, h = contacts(panel, surfaces[0], plan.probe)
            check(
                panel.p.shape == load.cloth.skin.shape and len(panel.f) == len(load.cloth.tri),
                "求值点面数变化",
            )
            raw[j] = panel.p
            signatures.append(sig)
            load.charge(j, idx, n, d)
            hits.append(h)
            if progress:
                progress(j + 1, t)
        shift, weights, metrics = load.solve()
        if plan.template.times:
            check(
                (plan.times[0] <= c.scene.frame_start or not shift[0].any())
                and (plan.times[-1] >= c.scene.frame_end or not shift[-1].any()),
                "所选区间外仍有首尾位移，请扩展时段",
            )
        token = stamp([plan.digest, before, metrics, fingerprint(raw), fingerprint(weights), signatures])
        check(expected is None or token == expected, "承载、邻件、原衣或参数变化，请重新试算")
        layer = hem.create(c, o, metrics["留键"], weights, unit, label="适衣", group="放量")
        loaded = True
        peak = 0.0
        samples = []
        extents = []
        for j, t in enumerate(plan.times):
            panel, surfaces, sig = local(seek(c, t), o, refs, unit)
            check(sig == signatures[j], f"时刻 {t:g} 承载或邻件发生联动改变")
            q = panel.p
            dif = float(np.linalg.norm(q - raw[j] - shift[j], axis=1).max())
            check(
                dif <= 0.001 and np.array_equal(q[~load.mask], raw[j, ~load.mask]),
                f"时刻 {t:g} 读回或保护点漂移",
            )
            peak = max(peak, dif)
            try:
                measure = load.bound.measure(raw[j], q)
            except ValueError as e:
                raise ValueError(f"时刻 {t:g} 适衣 · {e}") from e
            samples.append([check_loaded(o, t, panel, refs, surfaces, plan), sig])
            extents.append(measure)
            if progress:
                progress(len(plan.times) + j + 1, t)
        close = [s[0] for s in samples if s[0][2] is not None]
        minimum = min(close, key=lambda s: s[2]) if close else None
        data = dict(
            metrics,
            批次=token,
            目标=o.name,
            名称=plan.name,
            承载=plan.support,
            邻件=plan.others,
            保留改摆=bool(before["改摆"]),
            保留补样=bool(before["补样"]),
            承载原相交时刻数=sum(bool(h) for h in hits),
            承载原相交峰值=max(hits),
            采后最小点距mm=minimum[2] if minimum else None,
            最小点距时刻=minimum[0] if minimum else None,
            探距mm=plan.probe,
            承载相交=0,
            邻件相交=0,
            自身相穿=0,
            读回峰差mm=peak,
            实测主伸缩=[min(m["主伸缩下界"] for m in extents), max(m["主伸缩上界"] for m in extents)],
            求值摘要=stamp(samples),
            形态摘要=stamp([r[0][:2] for r in samples]),
        )
        entry = dict(原件=before, 增量=layer, 配方=spec, 实测=data)
        o[ATTR] = canonical(dict(记录=entry, 校验=stamp(entry)))
        result = dict(data, 写入=install)
        if validator is not None:
            result["联查"] = validator(c, o, plan)
            check(result["联查"] is not False, "适衣联查未过")
        check(verify(c, o) == data, "装入后适衣层变化")
        keep = install
        return result
    finally:
        if loaded and not keep:
            remove(o)
        c.scene.frame_set(clock[0], subframe=clock[1])
        if not keep:
            check(original(c, o, False) == before, "原裁片或既有修改改变")
