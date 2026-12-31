# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Fit, attach, check or remove exactly one layer, including a paired photography scene."""

import numpy as np

from . import cladding_native as native
from .cladding import Plan
from .continuity import self_crossings
from .core import check
from .interpose_motion import seek
from .layer_scene import Layer
from .live import fingerprint
from .lock_guard import evaluated
from .orn_probe import Shell
from .pose import stamp


def geometry(p, f):
    return [fingerprint(p), fingerprint(f)]


def inspect(c, o, source, plan, unit, progress=None):
    # Read positions from the actual modifier and a second computation against source indices.
    rows = []
    greatest = 0.0
    lo, hi = 1.0e20, -1.0e20
    for j, t in enumerate(plan.times):
        dg = seek(c, t)
        target, p, f = native.sample(dg, source, plan, unit)
        q, tri = evaluated(o, dg, unit)
        check(
            q.shape == target.shape and len(tri) == int(np.sum(plan.counts - 2)),
            f"时刻 {t:g} 覆层点面数变化",
        )
        peak = float(np.linalg.norm(q - target, axis=1).max())
        check(peak <= 0.001, f"时刻 {t:g} 随面误差 {peak:.6f} mm 超标")
        greatest = max(peak, greatest)
        separation = np.linalg.norm(q - p[plan.source], axis=1)
        lo = min(lo, float(separation.min()))
        hi = max(hi, float(separation.max()))
        skin = Shell(q, tri)
        check(
            not self_crossings(dict(v=q, f=tri), limit=1)["严格相穿对"],
            f"时刻 {t:g} 覆层自身相穿，请减小离面距离",
        )
        nearby = []
        for name, xyz, faces in [
            (source.name, p, f),
            *[(x.name, *evaluated(x, dg, unit)) for x in plan.neighbours],
        ]:
            hits = skin.query(Shell(xyz, faces))
            check(not hits, f"时刻 {t:g} 与 {name} 相交 {len(hits)} 对，首对 {min(hits) if hits else None}")
            nearby.append([name, *geometry(xyz, faces)])
        rows.append([t, geometry(q, tri), nearby])
        if progress:
            progress(j + 1, t)
    return dict(
        承载=source.name,
        目标=o.name,
        名称=plan.title,
        方式=plan.mode,
        承载拓扑=plan.reference,
        点数=len(plan.source),
        面数=len(plan.ids),
        时刻=len(rows),
        邻件=plan.others,
        随面峰差mm=greatest,
        对应点距mm=[lo, hi],
        自身相穿=0,
        承载相交=0,
        邻件相交=0,
        求值摘要=stamp(rows),
        形态摘要=stamp([r[:2] for r in rows]),
    )


_api = Layer(native, Plan, inspect)
resolve = _api.resolve
saved = _api.saved
verify = _api.verify
replay = _api.replay
revoke = _api.revoke
evaluate = _api.evaluate
