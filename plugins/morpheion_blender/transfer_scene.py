# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A verified shared field above existing rig, garment and hem operations."""

from . import json_io as json

import numpy as np

from . import allowance_scene, cloth_mesh, cohort_drive
from . import transfer_native as native
from .core import check
from .flare_scene import geometry
from .interpose import maximum
from .interpose_motion import seek
from .pose import stamp
from .routes import canonical
from .surface_track import objects
from .transfer import Plan

ATTR = "造型台动作转移"


def source(c, items, installed):
    sc = c.scene
    r = sc.render
    unit = sc.unit_settings.scale_length * 1000.0
    check(
        c.mode == "OBJECT" and r.frame_map_new == r.frame_map_old and 1.0e-6 <= unit <= 1.0e8,
        "请在物体模式核对单位和时间重映射",
    )
    records = {}
    for k, o in items.items():
        check(
            (ATTR in o) == installed
            and o.data.users == 1
            and len(o.data.polygons) > 0
            and not o.show_only_shape_key
            and np.array_equal(np.asarray(o.matrix_world), np.eye(4)),
            "转移成员须为独立网格、应用物体变换且无重复装入 " + k,
        )
        if o.get("生成器") == cloth_mesh.OWNER:
            records[k] = dict(衣件=allowance_scene.original(c, o, False, upper=installed))
        else:
            records[k] = dict(网格=cohort_drive.identity(o, installed=installed))
    return dict(成员=records, 单位=unit, 帧率=r.fps / r.fps_base, 范围=[sc.frame_start, sc.frame_end])


def saved(c, member):
    check(member and member.type == "MESH" and ATTR in member, "请选择已装转移组成员")
    code = member[ATTR]
    pack = json.loads(code)
    data = pack["记录"]
    check(stamp(data) == pack["校验"], "转移记录校验不符")
    keys = data["实测"]["成员"]
    items = objects(c, keys)
    check(
        len(items) == len(keys)
        and member in items.values()
        and all(o.get(ATTR) == code for o in items.values()),
        "转移成员记录不完整",
    )
    check(
        native.state(items) == data["增量"] and source(c, items, True) == data["底件"],
        "原件、轨迹或节点被编辑，请保留手改",
    )
    return data, items


def verify(c, member):
    return saved(c, member)[0]["实测"]


def revoke(c, member):
    data, items = saved(c, member)
    time = c.scene.frame_current, c.scene.frame_subframe
    native.clear(*native.inspect(items))
    for o in items.values():
        del o[ATTR]
    c.scene.frame_set(time[0], subframe=time[1])
    check(source(c, items, False) == data["底件"], "撤回后未复原")
    summary = data["实测"]
    return dict(批次=summary["批次"], 撤回件数=len(items), 撤回节点数=summary["轨迹节点数"])


def contacts(plan, group, near):
    from .continuity import self_crossings

    others = dict(near)
    for k, s in group.items():
        for n, v in others.items():
            pairs = s.query(v)
            check(not pairs, f"{k} 和 {n} 有 {len(pairs)} 对相交")
        others[k] = s
        if k in plan.self_test:
            check(not self_crossings(dict(v=s.p, f=s.f), limit=1)["严格相穿对"], "自身相穿 " + k)


def review(c, plan, items, unit, progress, measure=None):
    adjacent = objects(c, plan.neighbours)
    proof = []
    for j, t in enumerate(plan.times):
        dg = seek(c, t)
        try:
            current, key = geometry(dg, items, unit, True)
            near, seal = geometry(dg, adjacent, unit, False)
            contacts(plan, current, near)
            if measure:
                measure(j, t, current, seal)
            proof.append([key, seal])
        except ValueError as e:
            raise ValueError(f"转移第 {t:g} 帧 · {e}") from e
        if progress:
            progress((len(plan.times) if measure else 0) + j + 1, t)
    return stamp(proof)


def replay(c, member, progress=None):
    data, items = saved(c, member)
    old = data["实测"]
    time = c.scene.frame_current, c.scene.frame_subframe
    try:
        if "柔摆来源" in data:
            from .transfer_capture import sway

            refreshed, report = sway(c, data["柔摆来源"])
            check(
                stamp(refreshed) == stamp(data["配方"]) and report == old["柔摆"],
                "柔摆驱动或帧率发生变化，请撤回后重新采集",
            )
        seal = review(c, Plan(data["配方"]), items, data["底件"]["单位"], progress)
        check(seal == old["形态摘要"], "原生形态或邻件发生变化")
        return old
    finally:
        c.scene.frame_set(time[0], subframe=time[1])


def collect(c, plan, items, unit, progress):
    adjacent = objects(c, plan.neighbours)
    raw = {k: np.empty((len(plan.times), len(o.data.vertices), 3), dtype="f") for k, o in items.items()}
    checks = []
    for j, t in enumerate(plan.times):
        dg = seek(c, t)
        src, key = geometry(dg, items, unit, True)
        _, seal = geometry(dg, adjacent, unit, False)
        for k in items:
            raw[k][j] = src[k].p / unit
        checks.append([key, seal])
        if progress:
            progress(j + 1, t)
    return raw, checks


def evaluate(c, member, spec, *, install=False, expected=None, validator=None, progress=None):
    original = None
    if type(spec) is dict and "柔摆" in spec:
        from .transfer_capture import sway

        original = spec
        spec, motion = sway(c, spec)
    plan = Plan(spec)
    keys = plan.targets
    items = objects(c, keys)
    check(member in items.values(), "指定对象不在转移组中")
    base = source(c, items, False)
    unit = base["单位"]
    check(
        plan.times[0] <= c.scene.frame_start and plan.times[-1] >= c.scene.frame_end,
        "转移轨迹须覆盖场景时段",
    )
    check(
        len(plan.times) * sum(len(o.data.vertices) for o in items.values()) <= 45000000,
        "转移复查超过 4500 万点，请分批",
    )
    time = c.scene.frame_current, c.scene.frame_subframe
    keep = False
    loaded = False
    marked = []
    try:
        raw, signs = collect(c, plan, items, unit, progress)
        basis = [plan.digest, base, signs]
        if original is not None:
            basis.extend([original, motion])
        token = stamp(basis)
        check(expected is None or expected == token, "原动作、邻件或配方有变化，需重试")
        stream = native.create(c, items, plan, unit)
        loaded = True
        trace = {k: [] for k in keys}
        prev = {}

        def measure(j, t, current, seal):
            check(signs[j][1] == seal, "转移后邻件发生联动改变")
            for k, s in current.items():
                p = raw[k][j].astype(float) * unit
                shift, mask = plan.shift(t, p)
                actual = s.p - p
                err = maximum(actual - shift)
                check(err < 0.0015, f"{k} 原生回读超差 {err:.6f} mm")
                info = plan.validate(k, p, s.f, s.p, mask)
                rate = maximum((actual - prev[k]) / (t - plan.times[j - 1])) if j else 0.0
                check(rate <= plan.step, f"{k} 单位帧位移 {rate:.4f} mm 超限")
                trace[k].append(dict(info, 时刻=t, 原生峰差mm=err, 单位帧峰移mm=rate))
                prev[k] = actual

        digest = review(c, plan, items, unit, progress, measure)
        stats = {}
        for k, rows in trace.items():
            peak = max(rows, key=lambda a: a["峰移mm"])
            info = dict(
                峰帧=peak["时刻"],
                峰移mm=peak["峰移mm"],
                峰点=peak["峰点"],
                指定守点=len(plan.protect.get(k, [])),
            )
            for key in ("主伸缩下界", "最小面积比", "最小法向余弦", "锚定点数"):
                info[key] = min(v[key] for v in rows)
            for key in ("主伸缩上界", "原生峰差mm", "单位帧峰移mm"):
                info[key] = max(v[key] for v in rows)
            stats[k] = info
        best = max(keys, key=lambda k: stats[k]["峰移mm"])
        check(stats[best]["峰移mm"] > 0.0001, "未产生转移，请检查方向、锚点和作用段")
        summary = dict(
            名称=plan.name,
            成员=keys,
            分件=stats,
            批次=token,
            轨迹摘要=stamp(trace),
            时刻数=len(plan.times),
            轨迹节点数=len(plan.knots),
            控制点数=7,
            形态摘要=digest,
            方式=plan.mode,
            峰件=best,
            峰帧=stats[best]["峰帧"],
            峰移mm=stats[best]["峰移mm"],
            组内相交=0,
            邻件相交=0,
            邻件=plan.neighbours,
            自查=plan.self_test,
            未查自身=sorted(set(keys) - set(plan.self_test)),
        )
        data = dict(实测=summary, 配方=spec, 底件=base, 增量=stream)
        if original is not None:
            summary["柔摆"] = motion
            data["柔摆来源"] = original
        code = canonical(dict(记录=data, 校验=stamp(data)))
        for o in items.values():
            o[ATTR] = code
            marked.append(o)
        out = dict(summary, 写入=install, 逐件读数=trace)
        if validator:
            out["联查"] = validator(c, items, plan)
            check(out["联查"] is not False, "转移联查失败")
        verify(c, member)
        keep = install
        return out
    finally:
        if not keep:
            for o in marked:
                del o[ATTR]
            if loaded:
                native.clear(*native.inspect(items))
        c.scene.frame_set(time[0], subframe=time[1])
        if not keep:
            check(source(c, items, False) == base, "转移试算未恢复")
