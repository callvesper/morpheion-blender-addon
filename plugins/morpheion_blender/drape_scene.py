# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Verify every requested sample in the actual scene, with independent rail reconstruction."""

import numpy as np

from . import drape_native as native
from .bend_probe import Window
from .continuity import self_crossings
from .core import check
from .drape import Plan
from .interpose_motion import seek
from .layer_scene import Layer
from .live import fingerprint
from .lock_guard import evaluated
from .orn_probe import Shell
from .pose import stamp


def inspect(c, o, source, plan, unit, progress=None):
    rows = []
    peak = far = hi = 0.0
    close = lo = 1.0e20
    worst = None
    window = None
    sag = None
    for j, t in enumerate(plan.times):
        dg = seek(c, t)
        target, p, f = native.sample(dg, source, plan, unit)
        q, tri = evaluated(o, dg, unit)
        if plan.drop:
            a, m = plan.sag(p)
            if sag is None or m > sag["峰移mm"]:
                sag = dict(峰移mm=m, 峰时刻=t, 启用量=a)
        check(q.shape == target.shape and len(tri) == 2 * len(plan.quads), f"时刻 {t:g} 叠片点面数量变化")
        diff = float(np.max(np.linalg.norm(q - target, axis=1)))
        check(diff <= 0.001, f"时刻 {t:g} 与独立计算相差 {diff:.6f} mm")
        peak = max(peak, diff)
        if window is None:
            window = Window(q, plan.triangles)
        l, h, _, _ = window.values(q)
        if hi == 0 or max(1 / l.min(), h.max()) > max(1 / lo, hi):
            worst = t
        lo = min(lo, float(l.min()))
        hi = max(hi, float(h.max()))
        check(lo >= plan.lo and hi <= plan.hi, f"时刻 {t:g} 叠片主伸缩 {lo:.5f}–{hi:.5f} 超限")
        check(not self_crossings(dict(v=q, f=tri), limit=1)["严格相穿对"], f"时刻 {t:g} 叠片自身相穿")
        skin = Shell(q, tri)
        origin = Shell(p, f)
        distances = [origin.build().find_nearest(v)[-1] for v in q[: plan.cols]]
        far = max(far, float(max(distances)))
        close = min(close, float(min(distances)))
        check(plan.near is None or far <= plan.near, f"时刻 {t:g} 叠片起边离承载 {far:.5f} mm 超限")
        nearby = []

        def visit(key, shell):
            hits = skin.query(shell)
            check(not hits, f"时刻 {t:g} 与 {key} 相交 {len(hits)} 对，首对 {min(hits) if hits else None}")
            nearby.append([key, fingerprint(shell.p), fingerprint(shell.f)])

        visit(source.name, origin)
        for x in plan.neighbours:
            visit(x.name, Shell(*evaluated(x, dg, unit)))
        rows.append([t, fingerprint(q), fingerprint(tri), nearby])
        if progress:
            progress(j + 1, t)
    return dict(
        承载=source.name,
        目标=o.name,
        名称=plan.title,
        承载拓扑=plan.reference,
        行列=[plan.rows, plan.cols],
        下垂=sag,
        点数=plan.size,
        面数=len(plan.quads),
        时刻=len(rows),
        邻件=plan.others,
        随面峰差mm=peak,
        实测主伸缩=[lo, hi],
        峰帧=worst,
        起边点距mm=[close, far],
        自身相穿=0,
        承载相交=0,
        邻件相交=0,
        求值摘要=stamp(rows),
        形态摘要=stamp([r[:3] for r in rows]),
    )


_api = Layer(native, Plan, inspect)
resolve = _api.resolve
saved = _api.saved
verify = _api.verify
replay = _api.replay
revoke = _api.revoke
evaluate = _api.evaluate
