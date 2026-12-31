# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Evaluate and optionally attach one additive layer to a selected linear rig.

Every install reads the entire original timeline before mutation. Every changed
frame is then queried from Blender, including the original unmodified vertices.
"""

import numpy as np

from . import flex_drive, flex_keys
from .bend_pack import compress
from .core import check
from .flex_arc import Series
from .flex_plan import Study, group_names, plan, sample_frames
from .hinge_keys import Overlay
from .live import fingerprint
from .pose import stamp


def _reference(s, doc, frame):
    s.check_pose()
    try:
        s.scene.frame_set(frame)
        p, m = s.capture()
        for spec in doc["关节"]:
            a, b = [k for k in (spec["近端骨"], spec["远端骨"])]
            check(a in m and b in m, "缺少声明的近端或远端骨")
            check(
                max(np.max(np.abs(m[k][:3, :3] - np.eye(3))) for k in (a, b)) < 1.0e-4
                and max(np.linalg.norm(m[k][:3, 3]) for k in (a, b)) < 0.02,
                "静帧的关节应处于绑定姿势，请指定正确静帧",
            )
        return p
    finally:
        s.scene.frame_set(s.tick)


def _compress_motion(ids, sequence, doc):
    """Discard exact duplicate samples and uniformly negligible channels, then scatter.

    The full-frame signature remains in the trial token. Omitted vectors and all retained
    samples are bounded separately in world mm. No per-axis/RMS tolerance is used.
    """
    from .bend_pack import Layer

    seen = {}
    keys = []
    order = []
    peak = np.zeros(len(ids))
    for i, x in enumerate(sequence):
        label = fingerprint(x)
        j = seen.get(label)
        if j is None:
            j = len(keys)
            keys.append(i)
            seen[label] = j
            peak = np.maximum(peak, np.einsum("ij,ij->i", x, x))
        else:
            check(np.array_equal(x, sequence[keys[j]]), "材料样本摘要重复但数值不同")
        order.append(j)
    bound = doc["材料误差mm"]
    pick = np.flatnonzero(peak > (bound * 0.2) ** 2)
    check(len(pick), "运动轨需要非零体表修正")
    small = sequence[np.ix_(keys, pick)]
    slim = compress("关节弧", ids[pick], small, bound, doc["形态预算"])
    out = np.zeros((len(slim.targets), len(ids), 3), dtype=slim.targets.dtype)
    out[:, pick] = slim.targets
    peak[pick] = 0.0
    return Layer(
        slim.name,
        ids,
        out,
        slim.values[order].copy(),
        [keys[i] for i in slim.anchors],
        max(slim.error, float(np.sqrt(peak.max()))),
    )


def evaluate(c, raw, *, install=False, expected=None, detail=False, progress=None, audit=None):
    check(type(install) is bool and type(detail) is bool, "请明确试算或装入")
    doc = plan(raw)
    groups = group_names(doc)
    s, prior, extra = flex_keys.open_source(c, groups)
    source_id = flex_keys.signature(s.obj, prior, groups)
    idle, measure = sample_frames(doc, s.frames)
    reference = _reference(s, doc, idle)
    chain = Series(
        reference, s.tri, doc["关节"], groups=s.groups, strain=doc["应变"], regions=doc.get("跨区应变")
    )
    motion = flex_drive.Motion(s, doc["运动轨"], chain.ids) if "运动轨" in doc else None
    ids = motion.ids if motion else chain.ids
    ticks = motion.ticks if motion else list(s.frames)
    times = {v: i for i, v in enumerate(ticks)}
    check(len(ids) * len(ticks) <= 40_000_000, "采样窗口过大，请缩小作用范围")
    tape = Overlay(s, prior, ids, extra=groups) if install else None
    study = Study(chain, doc, measure)
    sequence = np.empty((len(ticks), len(ids), 3), dtype="f")
    records = []
    for i, p, m in s.before():
        native, posed, prediction = motion.pose(i, p, m) if motion else (p, p, m)
        q, poses = chain.solve(posed, prediction)
        records.append(s.signature((p, m)))
        study.read(i, p, q, poses, source=m if motion else None)
        sequence[times[i]] = q[ids] - native[ids]
        if tape:
            tape.keep(i, p, m, q[ids] - p[ids])
        if motion and i + 0.5 in times:
            t = i + 0.5
            s.scene.frame_set(i, subframe=0.5)
            x, b = s.capture()
            act, live, bones = motion.pose(t, x, b)
            y, _ = chain.solve(live, bones)
            study.sample_area(t, y)
            motion.remember(t, x, y, b, tape)
            sequence[times[t]] = y[ids] - act[ids]
        if progress:
            progress("读取", i)
    base = stamp(records)
    if prior:
        check(prior["参数"]["回放"] == base, "原补形回放已经变化")
    check(s.signature(s.capture()) == s.initial, "试算未复位")
    material = (
        _compress_motion(ids, sequence, doc)
        if motion
        else compress("关节弧", ids, sequence, doc["材料误差mm"], doc["形态预算"])
    )
    n = len(material.targets)
    check(n > 0 and (n + 1) * len(reference) <= 40_000_000, "关节弧为空或超出位移轨容量")
    # The token depends on the entire input, rig, masks and computed displacement at each requested frame.
    shape = fingerprint(sequence)
    del sequence
    token = stamp(
        [doc, s.binding, source_id, base, shape, ids.tolist(), *([motion.input_rows] if motion else [])]
    )
    check(expected is None or expected == token, "试算已经过期，请先重新试算")
    result = study.result(detail)
    result.update(
        名称=doc["名称"],
        批次=token,
        输入=stamp(doc),
        原轨迹=base,
        作用区域=fingerprint(ids),
        形态数=n,
        位移序列=shape,
        材料峰差mm=material.error,
        原网格=source_id["网格"],
        写入=False,
    )
    if motion:
        result["运动轨"] = motion.summary()
        result["中间帧数"] = len(motion.input_rows)
    if chain.regions:
        result["跨区应变"] = [z.result() for z in chain.regions]
    if not install:
        return result
    check(not any(d["缺测"] for d in result["分项"].values()), "存在截面缺测，请调整选区或对照测站")
    check(
        not (
            s.obj.animation_data
            and any(curve.data_path.startswith("modifiers[") for curve in s.obj.animation_data.drivers)
        ),
        "已有修改器驱动，保留当前设置",
    )
    cfg = dict(批次=token, 输入=stamp(doc), 配方=doc, 原轨迹=base, 附加组=extra)

    def checked(frame, p, m):
        if audit:
            audit(frame, p, m)
        if progress:
            progress("回读", frame)

    proof = flex_keys.commit(
        tape, material, cfg, bound=doc["材料误差mm"] + 0.002, audit=checked, motion=motion
    )
    result.update(proof)
    result.update(写入=True, 原网格不变=True)
    return result


def verify(c, progress=None):
    return flex_keys.verify(c, progress)


def revoke(c, progress=None):
    return flex_keys.revoke(c, progress)


def track(c, raw, detail=False, progress=None):
    from .flex_motion import Tracker

    check(c.active_object, "需要活动网格")
    bundle = None
    if flex_keys.ATTR in c.active_object:
        s, item = flex_keys.inspect(c)
        expect = item["回放"]
        bundle = flex_drive.recover(s, item.get("独立骨层"))
    else:
        s, prior, _ = flex_keys.open_source(c, [])
        expect = prior["参数"]["回放"] if prior else ""
    monitor = Tracker(raw, s.scene.render.fps / s.scene.render.fps_base)
    traces = []
    for i, p, m in s.before():
        monitor.record(i, bundle.effective(m) if bundle else m)
        traces.append(s.signature((p, m)))
        if progress:
            progress("量链", i)
    check(not expect or stamp(traces) == expect, "原动作已经变化")
    check(s.signature(s.capture()) == s.initial, "量链复位失败")
    return dict(monitor.result(detail), 写入=False, 原轨迹=stamp(traces))
