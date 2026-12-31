# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Shared rigid interframe corrections for explicitly supplied moving meshes."""

import hashlib
from . import json_io as json

import numpy as np

from . import cohort_drive as drive
from .cohort import Roster, solve
from .core import check
from .flow_grid import apply
from .interpose import maximum
from .interpose_motion import seek
from .live import array
from .orn_socket import matrix
from .pose import stamp
from .routes import canonical

ATTR = "造型台同移"


def verify_inputs(c, objects, plan):
    check(
        c.mode == "OBJECT"
        and type(objects) is dict
        and set(objects) == set(plan.members) | plan.rigs
        and all(o and c.view_layer.objects.get(o.name) == o for o in objects.values())
        and len(set(objects.values())) == len(objects),
        "请明确给出全部同移成员和承载，不得重复",
    )
    check(c.scene.render.frame_map_new == c.scene.render.frame_map_old, "请关闭时间重映射")
    for g in plan.groups:
        arm = objects[g.rig]
        check(
            arm.type == "ARMATURE" and arm.data.pose_position == "POSE" and g.bone in arm.pose.bones,
            "未找到指定的姿态骨 " + g.bone,
        )
    base = {}
    for k in plan.members:
        o = objects[k]
        check(ATTR not in o, "已在同移组 " + k)
        base[k] = drive.identity(o)
    check(
        sum(len(g.times) * sum(len(objects[k].data.vertices) for k in g.members) for g in plan.groups)
        <= 45000000,
        "同移复查超过 4500 万点，请分批或缩小时段",
    )
    return base


def points(o, dg):
    part = o.evaluated_get(dg)
    check(
        np.array_equal(np.asarray(part.matrix_world), np.eye(4))
        and len(part.data.vertices) == len(o.data.vertices),
        "成员出现物体变换或拓扑改变 " + o.name,
    )
    p = array(part.data.vertices, "co", 3)
    check(np.isfinite(p).all(), "求值出现无效坐标 " + o.name)
    return p


def emit(progress, phase, j, size):
    if progress and (j % 10 == 1 or j == size):
        progress(phase, j, size)


def prepare(c, objects, plan, unit, progress):
    measured = {}
    bones = {g.name: {} for g in plan.groups}
    proof = hashlib.sha256()
    for j, t in enumerate(plan.times, 1):
        dg = seek(c, t)
        now = measured[t] = {}
        for g in plan.at[t]:
            m = matrix(objects[g.rig], g.bone, dg, unit)
            bones[g.name][t] = m
            proof.update(m)
            for k in g.members:
                now[k] = points(objects[k], dg)
                proof.update(now[k])
        emit(progress, "读取", j, len(plan.times))
    return measured, bones, proof.hexdigest()


def adjust(rule, measured, motion, unit):
    def ref(t):
        return np.vstack([measured[t][k] for k in rule.refs]).astype(float) * unit

    frames = []
    log = []
    for t in rule.times:
        if t.is_integer():
            frames.append(np.eye(4))
            continue
        i = int(np.floor(t))
        try:
            m, row = solve(ref(i), ref(i + 1), motion[i], motion[i + 1], motion[t], t - i, ref(t), rule)
        except ValueError as exc:
            raise ValueError(f"第 {t:g} 帧 {exc}") from exc
        step = {}
        for k in rule.members:
            p = measured[t][k].astype(float) * unit
            step[k] = maximum(apply(m, p) - p)
        key = max(step, key=step.get)
        check(step[key] <= rule.limit, f"{key} 第 {t:g} 帧同移超限 {step[key]:.5f} mm")
        if step[key] < 0.0001:
            m = np.eye(4)
        row.update(时刻=t, 峰移件=key, 峰移mm=step[key])
        log.append(row)
        frames.append(m)
    check(any(not np.array_equal(x, np.eye(4)) for x in frames), "给定时间内没有有效同移 " + rule.name)
    peak = max(log, key=lambda x: x["峰移mm"])
    stats = dict(
        峰移mm=peak["峰移mm"],
        峰移件=peak["峰移件"],
        峰帧=peak["时刻"],
        补前峰差mm=max(x["补前峰差mm"] for x in log),
        拟合峰差mm=max(x["拟合峰差mm"] for x in log),
        角峰度=max(x["转角度"] for x in log),
        时刻数=len(rule.times),
        件数=len(rule.members),
        轨迹摘要=stamp(log),
        原帧数=0,
        原生峰差mm=0.0,
    )
    return frames, stats, log


def review(c, objects, plan, unit, measured, results, progress):
    index = {g.name: dict(zip(g.times, results[g.name][0], strict=True)) for g in plan.groups}
    for i, t in enumerate(plan.times, 1):
        dg = seek(c, t)
        for g in plan.at[t]:
            m = index[g.name][t]
            stats = results[g.name][1]
            if t.is_integer():
                stats["原帧数"] += 1
            for k in g.members:
                p = points(objects[k], dg)
                src = measured[t][k]
                if t.is_integer():
                    check(np.array_equal(p, src), f"{k} 原整数帧 {t:g} 已改变")
                else:
                    e = maximum(p.astype(float) * unit - apply(m, src.astype(float) * unit))
                    check(e < 0.0015, f"{k} 第 {t:g} 帧同移回读超差 {e:.6f} mm")
                    stats["原生峰差mm"] = max(stats["原生峰差mm"], e)
        emit(progress, "复读", i, len(plan.times))


def existing(c, member, *, above=()):
    """Only the owner of a verified upper stream may inspect the layer below it."""
    check(c.mode == "OBJECT" and member and member.type == "MESH" and ATTR in member, "请指定已同移成员")
    input = member[ATTR]
    box = json.loads(input)
    d = box["记录"]
    check(
        stamp(d) == box["校验"] and d["单位"] == c.scene.unit_settings.scale_length * 1000.0,
        "同移记录或单位不同",
    )
    cohort = []
    members = []
    for group in d["组"]:
        objects = []
        for rec in group["成员"]:
            o = c.view_layer.objects.get(rec["对象"])
            check(
                o and o.get(ATTR) == input and drive.identity(o, installed=True, upper=o in above) == rec,
                "同移组成员或其上游已改动 " + rec["对象"],
            )
            objects.append(o)
        items = drive.attached(objects, above=above)
        check(drive.state(items) == group["轨迹"], "同移曲线、节点或共享关系已改动")
        members.extend(objects)
        cohort.append(items)
    check(member in members and len(set(members)) == len(members), "批次缺少成员或有重复")
    return d, members, cohort


def verify(c, member):
    return existing(c, member)[0]["测量"]


def revoke(c, member):
    data, objects, resources = existing(c, member)
    clock = c.scene.frame_current, c.scene.frame_subframe
    for part in resources:
        drive.clear(*part)
    for o in objects:
        del o[ATTR]
    c.scene.frame_set(clock[0], subframe=clock[1])
    return dict(撤回件数=len(objects), 撤回组数=len(resources), 批次=data["测量"]["批次"])


def evaluate(c, objects, spec, *, install=False, expected=None, validator=None, progress=None):
    plan = Roster(spec)
    base = verify_inputs(c, objects, plan)
    unit = c.scene.unit_settings.scale_length * 1000.0
    clock = c.scene.frame_current, c.scene.frame_subframe
    resources = []
    keep = False
    marked = []
    try:
        measured, tracks, digest = prepare(c, objects, plan, unit, progress)
        token = stamp([plan.digest, base, digest, unit, {k: objects[k].name for k in sorted(plan.rigs)}])
        check(expected is None or expected == token, "原动作、成员或同移表已改，请重新试算")
        results = {g.name: adjust(g, measured, tracks[g.name], unit) for g in plan.groups}
        for g in plan.groups:
            resources.append(drive.create(c, objects, g, results[g.name][0]))
        review(c, objects, plan, unit, measured, results, progress)
        report = dict(名称=plan.name, 批次=token, 组={g.name: results[g.name][1] for g in plan.groups})
        rows = [
            dict(名称=g.name, 成员=[base[k] for k in g.members], 轨迹=drive.state(data))
            for g, data in zip(plan.groups, resources, strict=True)
        ]
        payload = dict(单位=unit, 配方=spec, 组=rows, 测量=report)
        code = canonical(dict(记录=payload, 校验=stamp(payload)))
        for k in plan.members:
            objects[k][ATTR] = code
            marked.append(objects[k])
        out = dict(**report, 写入=install, 逐组轨迹={k: x[2] for k, x in results.items()})
        if validator is not None:
            out["联查"] = validator(c, objects, plan)
            check(out["联查"] is not False, "同移后联查未过")
        c.scene.frame_set(clock[0], subframe=clock[1])
        verify(c, marked[0])
        keep = install
        return out
    finally:
        if not keep:
            for o in marked:
                del o[ATTR]
            for part in reversed(resources):
                drive.clear(*part)
            c.scene.frame_set(clock[0], subframe=clock[1])
            for k in plan.members:
                check(drive.identity(objects[k]) == base[k], "同移试算未复原 " + k)
