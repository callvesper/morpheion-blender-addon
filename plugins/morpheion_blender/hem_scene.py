# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Independent add-on layer for one open, explicitly identified garment panel."""

from . import json_io as json

import numpy as np

from . import cloth_mesh
from . import hem_native as native
from .cloth import Cloth
from .continuity import self_crossings
from .core import check
from .hem import Plan
from .interpose_motion import seek
from .live import array, fingerprint
from .pose import stamp
from .routes import canonical


def bind(o, spec):
    plan = Plan(spec)
    cloth = Cloth(json.loads(o[cloth_mesh.SOURCE]))
    bound = plan.bind(cloth)
    mesh = o.data
    check(
        o["衣件"] == cloth.name
        and mesh.uv_layers.get(cloth_mesh.UV)
        and len(mesh.vertices) == len(cloth.skin)
        and np.array_equal(array(mesh.loops, "vertex_index", 1, "i").ravel(), cloth.faces.ravel())
        and np.all(array(mesh.polygons, "loop_total", 1, "i") == 4),
        "裁片点序或面序与配方不同",
    )
    check(bool(o.data.shape_keys) == bool(plan.times), "绝对键衣片须给出时段，静止衣片省去时段")
    return bound


def read(c, o, t, unit):
    mesh = o.evaluated_get(seek(c, t)).data
    p = array(mesh.vertices, "co", 3)
    check(len(p) == len(o.data.vertices) and np.isfinite(p).all(), "原生求值点数变化或含非有限数")
    return p.astype(float) * unit


def saved(c, o):
    original = native.reference(c, o, True)
    box = json.loads(o[native.ATTR])
    entry = box["记录"]
    check(
        stamp(entry) == box["校验"] and entry["原件"] == original and entry["增量"] == native.state(o),
        "改摆位移、原片、引导或动作变化",
    )
    return entry


def verify(c, o):
    return saved(c, o)["实测"]


def replay(c, o):
    entry = saved(c, o)
    p = Plan(entry["配方"])
    times = p.times or [1.0]
    clock = c.scene.frame_current, c.scene.frame_subframe
    try:
        digest = stamp([[t, fingerprint(read(c, o, t, entry["原件"]["单位"]))] for t in times])
        check(digest == entry["实测"]["形态摘要"], "实际形态与装入时不同")
    finally:
        c.scene.frame_set(clock[0], subframe=clock[1])
    return entry["实测"]


def revoke(c, o):
    entry = saved(c, o)
    clock = c.scene.frame_current, c.scene.frame_subframe
    native.remove(o)
    c.scene.frame_set(clock[0], subframe=clock[1])
    check(native.reference(c, o, False) == entry["原件"], "撤回时原片有变化")
    return dict(
        批次=entry["实测"]["批次"],
        撤回键数=entry["实测"]["留键数"],
        保留补样=entry["原件"]["补样"] is not None,
    )


def evaluate(c, o, spec, *, install=False, expected=None, validator=None, progress=None):
    before = native.reference(c, o, False)
    bound = bind(o, spec)
    plan = bound.plan
    clock = c.scene.frame_current, c.scene.frame_subframe
    times = plan.times or [1.0]
    unit = before["单位"]
    keep = loaded = False
    try:
        raw = np.array([read(c, o, t, unit) for t in times])
        shift, weights, report = bound.series(raw, before["帧率"])
        proof = stamp([before, plan.digest, report, fingerprint(raw), fingerprint(weights)])
        check(expected is None or expected == proof, "裁片、时刻或参数已变化，请重新试算")
        layer = native.create(c, o, report["留键"], weights, unit)
        loaded = True
        greatest = 0.0
        samples = []
        for j, t in enumerate(times):
            q = read(c, o, t, unit)
            diff = q - raw[j]
            peak = float(np.linalg.norm(diff - shift[j], axis=1).max())
            check(
                peak <= 0.001 and np.array_equal(q[~bound.mask], raw[j, ~bound.mask]),
                f"时刻 {t:g} 读回精度超差或保护点有变化",
            )
            greatest = max(greatest, peak)
            try:
                reading = bound.measure(raw[j], q)
            except ValueError as e:
                raise ValueError(f"时刻 {t:g} 读回 · {e}") from e
            f = array(o.evaluated_get(c.evaluated_depsgraph_get()).data.loop_triangles, "vertices", 3, "i")
            check(len(f) == len(bound.cloth.tri), "求值面数有变化")
            crossed = self_crossings(dict(v=q, f=f))
            check(not crossed["严格相穿对"], f"时刻 {t:g} 裁片有 {crossed['严格相穿对']} 对面相穿")
            samples.append(
                [t, fingerprint(q), reading["峰移mm"], reading["主伸缩下界"], reading["主伸缩上界"]]
            )
            if progress is not None:
                progress(j + 1, t)
        data = dict(
            report,
            批次=proof,
            名称=plan.name,
            目标=o.name,
            保留补样=before["补样"] is not None,
            实测主伸缩=[min(q[3] for q in samples), max(q[4] for q in samples)],
            读回峰差mm=greatest,
            求值摘要=stamp(samples),
            形态摘要=stamp([r[:2] for r in samples]),
            自身相穿=0,
        )
        entry = dict(实测=data, 原件=before, 增量=layer, 配方=spec)
        o[native.ATTR] = canonical(dict(记录=entry, 校验=stamp(entry)))
        result = dict(data, 写入=install)
        if validator is not None:
            result["联查"] = validator(c, o, plan)
            check(result["联查"] is not False, "改摆联查未过")
        check(verify(c, o) == data, "装入后形态变化")
        keep = install
        return result
    finally:
        if loaded and not keep:
            native.remove(o)
        c.scene.frame_set(clock[0], subframe=clock[1])
        if not keep:
            check(native.reference(c, o, False) == before, "保留原件失败")
