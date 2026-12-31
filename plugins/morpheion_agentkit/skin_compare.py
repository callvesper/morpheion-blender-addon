# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Compare four treatments on identical material points, with held targets for scoring only."""

import numpy as np

from .core import check, face_loops
from .local_guard import Protection
from .pose import stamp
from .pose_correct import apply
from .skinfield import Binding, fit_binding, weight_inputs

MODES = ("原样", "仅调权", "仅补形", "调权后补形")


def posed(rig, rest, pose):
    _, ref, rot, _ = pose
    return rig.deform(rig.positions(rest, ref), rot)


def correction(doc, ctrl, rig, rest, ids, delta, template, base):
    """Fit only the residual under this binding. A held observation is never a key target."""
    main = template["姿势"]
    active = {main, *template.get("同用", {})}
    rows = {}
    for i, pose in enumerate(rig.poses[1:]):
        name, _, _, train = pose
        if train and name in active:
            shift = delta[i]
            if rig is not base:
                shift = shift - (posed(rig, rest, pose)[ids] - posed(base, rest, pose)[ids])
            rows[name] = shift
    # Keep the selection for scoring, even if part of it needs no stored key.
    keep = np.flatnonzero(np.max(np.linalg.norm(list(rows.values()), axis=2), axis=0) > 1e-6)
    check(len(keep), "校准残差无需新增补形")
    keep = keep[np.argsort(ids[keep])]
    offsets = {name: [[int(ids[j]), *shift[j].tolist()] for j in keep] for name, shift in rows.items()}
    row = dict(template, 点移mm=offsets.pop(main))
    if offsets:
        # Score the returned compromise (including its calibration errors) below.
        row.update(联合目标mm=offsets, 容差mm=1e4)
    spec = dict(来源=stamp(doc), 控制=stamp(ctrl), 绑定=stamp(rig.raw), 补形=[row])
    program, raw, notes = apply(doc, ctrl, rig.raw, spec)
    note = notes[row["名称"]]
    # The one common acceptance tolerance belongs to the comparison, not this intermediate fit.
    note.pop("容差mm", None)
    return program, raw, note


def compare(doc, ctrl, raw, task, verify=None):
    check(type(task) is dict and {"调权档", "补形"} <= task.keys(), "比较需调权档和单键补形计划")
    spec = task.copy()
    cases, template = spec.pop("调权档"), spec.pop("补形")
    folds = spec.pop("内褶", [])
    inputs = weight_inputs(doc, ctrl, raw, spec)
    base, ids, rest, f, delta, _, _ = inputs
    poses = base.poses[1:]
    train = {p[0] for p in poses if p[-1]}
    check(
        type(cases) is list
        and cases
        and all(type(k) is str and k in train for k in cases)
        and len(cases) == len(set(cases)),
        "调权档应为不重复的校准档",
    )
    check(
        type(template) is dict
        and {"名称", "姿势", "限移mm"}
        <= template.keys()
        <= {"名称", "姿势", "限移mm", "同用", "驱动值", "作用域"}
        and type(template["姿势"]) is str
        and template["姿势"] in train
        and type(template.get("同用", {})) is dict,
        "补形主姿须为校准档，点移由同一目标自动计算",
    )
    guard = Protection(base.count, face_loops(f), f[:, 0], ids, base.pins, folds=folds)
    binding, fit = fit_binding(
        doc, ctrl, spec, inputs, stage=[p[0] in cases for p in poses], edges=guard.edges
    )
    report = dict(
        保护点数=len(base.pins),
        内褶点数=len(guard.folds),
        邻环点数=len(guard.parts["邻环"]),
        调权档=cases,
        调权=fit,
        方案={},
        推荐=None,
        容差mm=spec["容差mm"],
    )
    valid = {}

    def motion(pose):
        # Pose names alone cannot make a repeated calibration pose independent.
        _, ref, rot, _ = pose
        return stamp([base.cases[ref][0], base.transforms(rot).round(9).tolist()])

    seen = {motion(p) for p in poses if p[-1]}
    independent = {p[0] for p in poses if not p[-1] and motion(p) not in seen}
    for mode in MODES:
        weighted = mode in ("仅调权", "调权后补形")
        keyed = mode in ("仅补形", "调权后补形")
        failed = []
        record = report["方案"][mode] = dict(未过=failed)
        if weighted and fit["未过"]:
            failed.extend(fit["未过"])
            continue
        program, bound, rig = ctrl, raw, base
        if weighted:
            bound = binding
            rig = Binding(doc, ctrl, bound)
        changed = (abs(rig.w - base.w) > 1e-12).any(1)
        record["调权点数"] = int(changed.sum())
        if keyed:
            uncorrected = rig
            try:
                program, bound, key = correction(doc, ctrl, rig, rest, ids, delta, template, base)
            except ValueError as exc:
                failed.append(str(exc))
                continue
            rig = Binding(doc, program, bound)
            changed[rig.morphs[template["名称"]][base.name][0]] = True
            record["补形"] = key
        record.update(
            改动点数=int(changed.sum()),
            新增键数=int(keyed),
            校准峰差mm=0.0,
            留出峰差mm=0.0,
            邻环峰移mm=0.0,
            保护峰移mm=0.0,
            逐姿={},
        )
        visible = False
        for i, (a, b) in enumerate(zip(base.poses, rig.poses, strict=True)):
            name, _, _, calibration = a
            before, after = posed(base, rest, a), posed(rig, rest, b)
            diff = after - before
            if not i:
                record["静止峰移mm"] = float(np.linalg.norm(diff, axis=1).max())
                if record["静止峰移mm"] > 1e-9:
                    failed.append("静止形体改变")
                continue
            err = np.linalg.norm(diff[ids] - delta[i - 1], axis=1)
            label = "校准峰差mm" if calibration else "留出峰差mm"
            record[label] = max(record[label], float(err.max()))
            audit = guard.evaluate(before, after)
            for zone in ("邻环", "保护"):
                peak = audit["区域"][zone]["位移峰"]
                if peak:
                    record[zone + "峰移mm"] = max(record[zone + "峰移mm"], peak["值"])
            row = record["逐姿"][name] = dict(峰差mm=float(err.max()), 点号=int(ids[err.argmax()]))
            for kind in ("拦截", "提示"):
                if audit[kind]:
                    row[kind] = [
                        dict(
                            区域=x["区域"],
                            检查=x["检查"],
                            数量=x["数量"],
                            峰值=x["峰值"]["值"],
                            点号=x["峰值"]["点号"],
                        )
                        for x in audit[kind]
                    ]
            if audit["拦截"]:
                failed.append(name + "局部保护拦截")
            if keyed and name in independent and key["同用"].get(name, 0) > 0:
                effect = after[ids] - posed(uncorrected, rest, a)[ids]
                visible |= np.linalg.norm(effect, axis=1).max() > spec["容差mm"]
        record["提示档"] = [k for k, v in record["逐姿"].items() if "提示" in v]
        if keyed and not visible:
            failed.append("留出动作未独立验证补形")
        for group in ("校准", "留出"):
            if record[group + "峰差mm"] > spec["容差mm"]:
                failed.append(group + "超差")
        if verify:
            record["复验"] = verify(mode, program, bound)
            if record["复验"]["未过"]:
                failed.append("实际求值未过")
        if not failed:
            cost = (record["邻环峰移mm"], record["改动点数"], int(keyed), record["留出峰差mm"])
            valid[mode] = (cost, program, bound)
    if not valid:
        return report, None
    winner = report["推荐"] = min(valid, key=lambda k: valid[k][0])
    for mode in valid:
        if mode != winner:
            report["方案"][mode]["未选原因"] = (
                "按邻环峰移、改动点数、新增键数、留出峰差依次比较，排序靠后"
            )
    return report, valid[winner][1:]
