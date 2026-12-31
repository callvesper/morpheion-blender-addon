# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Anchor a single corrective shape at a selected frame and check explicit in-between samples."""

import numpy as np

from .bend_pack import Skin, lengths
from .bend_replay import Contact
from .bend_scene import group_arrays
from .core import check
from .hinge import Hinge
from .hinge_keys import Overlay, open_layer
from .pose import stamp
from .relay_stroke import coefficients, solve, timing
from .stretch_relay import Relay


def evaluate(c, patch, settings, stroke, *, install=False, detail=False):
    check(type(patch) is dict and type(install) is bool and type(detail) is bool, "需要明确关节")
    groups = [patch[k] for k in ("影响组", "保护组") if patch.get(k)]
    check(all(type(k) is str for k in groups), "组名无效")
    s, prior = open_layer(c, extra=groups)
    extra = sorted(set(groups) - set(s.groups))
    if extra:
        v = group_arrays(s.obj, extra)
        s.groups.update({name: v[:, i] for i, name in enumerate(extra)})
    bend, parent, distal = s.patch(patch)
    cfg = timing(stroke, s.frames)
    weights = coefficients(cfg)
    check(
        len(weights) * len(s.rest) <= 20_000_000
        and len(weights) * len(bend.ids) <= 4_000_000
        and len(s.frames) * len(bend.ids) <= 30_000_000,
        "选区和采样占用过大，请缩短校准区间、降低采样密度或缩小作用组",
    )
    op = Hinge(s.rest, s.tri, bend.ids, settings, influence=np.clip(bend.weight, 0.0, 1.0))
    skin = Skin(op.ids, s.weights, s.names)
    samples = {}
    s.check_pose()
    # Keep the current action intact and collect only this window, not the complete mesh for every frame.
    try:
        for tick in weights:
            s.scene.frame_set(int(np.floor(tick)), subframe=float(tick - np.floor(tick)))
            samples[tick] = s.capture()
    finally:
        s.scene.frame_set(s.tick)
    layer, delta, stats = solve(op, skin, s.frames, samples, cfg, detail=detail)
    write = install and layer is not None
    tape = Overlay(s, prior, op.ids, extra=groups) if write else None
    static = np.zeros((len(op.ids), 3))
    timeline = []
    for frame, q, m in s.before():
        signature = s.signature((q, m))
        timeline.append(signature)
        if frame in samples:
            check(s.signature(samples[frame]) == signature, "本轮采样不稳定")
        if write:
            tape.keep(frame, q, m, delta.get(frame, static))
    if prior:
        check(stamp(timeline) == prior["参数"]["回放"], "上游补形或动作已变")
    stats.update(远端骨=distal, 近端骨=parent, 原生写入=False, 底层补形=bool(prior), 回读采样数=0)
    if not write:
        return stats
    relay = Relay(op)
    before = cfg["起止"][0]
    end = cfg["起止"][1]
    peak = 0.0
    seen = []

    def verify(i, q, m, *, check_contact=False):
        nonlocal peak
        p, t = samples[i]
        check(s.signature((p, t))[1] == s.signature((q, m))[1], f"第 {i} 帧骨架时钟改变")
        err = float(lengths(q[op.ids] - p[op.ids] - delta[i]).max())
        peak = max(peak, err)
        check(err < 0.001, f"第 {i} 帧原生回读超差 {err:.7f} mm")
        relay.confirm(p, q, i)
        if check_contact:
            hit = Contact(s.live_tri, len(q), op.ids).find(q)
            check(not hit, f"第 {i} 帧增量区自穿 {hit}")
        seen.append(i)

    def audit(i, q, m):
        if i < before or i > end:
            check(s.signature((q, m)) == timeline[i - s.frames.start], f"第 {i} 帧校准区外变化")
            return
        if i > before and cfg["分段"] > 1:
            try:
                for k in range(1, cfg["分段"]):
                    t = k / cfg["分段"]
                    s.scene.frame_set(i - 1, subframe=t)
                    verify(i - 1 + t, *s.capture(), check_contact=True)
            finally:
                s.scene.frame_set(i)
        verify(i, q, m)
        if i == end:
            check(list(weights) == seen, "采样时刻缺失")

    proof = tape.commit([layer], dict(关节=patch, 折角=op.cfg, 回传=cfg), budget=0.001, audit=audit)
    stats.update(proof)
    stats.update(原生写入=True, 回读采样数=len(seen), 过渡与整帧峰差mm=peak)
    return stats
