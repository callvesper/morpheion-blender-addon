# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transient material-space edits. Cache only changed vertices for undo and redo."""

from copy import deepcopy
import numpy as np
from .adaptive import Trial, verified_solution
from .core import check
from .profile_stroke import expand, swept
from .routes import number
from .surface import mesh_key


class Stack:
    def __init__(self, mesh):
        self.mesh = dict(mesh, v=mesh["v"].copy())
        self.base = dict(mesh, v=mesh["v"].copy())
        self.origin = mesh_key(mesh)
        self.past, self.future = [], []

    @property
    def effective(self):
        start = next((i for i, r in reversed(list(enumerate(self.past))) if r.get("replace")), 0)
        return self.past[start:]

    def push(self, entry):
        from .stroke_check import review

        row = entry["row"]
        if entry.get("replace"):
            row["联解调整"] = review(self.mesh, entry, self.effective)
        else:
            row["复查"] = review(self.mesh, entry, self.effective)
        self.mesh["v"][entry["ids"]] = entry["new"]
        self.past.append(entry)
        self.future.clear()
        return entry

    def join(self):
        from .joint import optimize

        check(not any(r.get("replace") for r in self.past), "已有联解，请先退回原笔序")
        from .stroke_check import review

        event = optimize(self.base, self.past, self.mesh["v"])
        event["row"]["复查"] = review(self.base, event, [])
        # The replay replaces the whole prefix. The undo delta goes only
        # from the current preview to the jointly solved preview.
        v = self.base["v"].copy()
        v[event["ids"]] = event["new"]
        ids = np.flatnonzero(np.any(v != self.mesh["v"], axis=1))
        check(len(ids), "联解未改变当前预览")
        event.update(ids=ids, old=self.mesh["v"][ids], new=v[ids], replace=True)
        return self.push(event)

    def stroke(self, raw):
        check(type(raw) is dict and len(self.effective) < 16, "需要笔迹对象，累计至多16笔")
        if "联解笔" in raw:
            from .joint import read

            return self.push(read(self.mesh, raw))
        request = deepcopy(raw)
        compact = request.pop("收束", False)
        keep = request.pop("保持前笔", False)
        check(type(compact) is bool and type(keep) is bool, "收束和保持前笔用布尔值")
        if keep:
            pins = request.get("保护", [])
            check(type(pins) is list and all(type(i) is int for i in pins), "保持前笔请用保护点号")
            request["保护"] = sorted(set(pins).union(*(e["anchors"] for e in self.past)))
        limit = number(request.pop("扫量上限mm3", 1e15), 0, 1e15, "扫量上限")
        if "精修" in request or "精修笔" in request:
            from .finish import finish

            check(not compact, "收束仅用于同向自适应笔")
            if "精修笔" in request:
                check(request == raw, "重放笔不能追加参数")
            trial, q, row, pen, targets, pins = finish(self.mesh, request)
        elif "自适应" in request:
            check(raw == request, "重放笔不能追加参数")
            trial, row, q = verified_solution(self.mesh, request)
        else:
            trial = Trial(self.mesh, expand(self.mesh, request))
            if compact:
                row, q, _ = trial.compact()
            else:
                report, q, _ = trial.search()
                check("重放笔" in report, "没有通过预筛的笔迹")
                row = report["选择"]
        if isinstance(trial, Trial):
            pen = trial.pen(row, q)
            targets = [i for i, _ in trial.picks]
            pins = trial.recipe["保护"]
        net, volume = swept(trial.p, q, trial.f)
        check(volume <= limit, "逐面扫量超限，减小推量或半径")
        row = dict(row, 净扫量mm3=round(net, 9), 绝对扫量mm3=round(volume, 9))
        moved = (q != trial.p).any(1)
        ids = trial.ix[moved]
        old = self.mesh["v"][ids]
        new = q[moved]
        check(len(ids) > 0, "本笔没有位移")
        entry = dict(
            ix=trial.ix,
            ids=ids,
            old=old,
            new=new,
            pen=pen,
            raw=deepcopy(raw),
            row=row,
            anchors=set(pins + targets),
            targets=targets,
            pins=pins,
            radius=trial.radius,
        )
        index = {int(i): j for j, i in enumerate(ids)}
        entry["goals"] = {
            i: (new[index[i]] if i in index else self.mesh["v"][i]).copy() for i in entry["anchors"]
        }
        return self.push(entry)

    def step(self, redo=False):
        source, dest = (self.future, self.past) if redo else (self.past, self.future)
        check(source, "没有可恢复的笔" if redo else "没有可撤回的笔")
        entry = source[-1]
        a, b = ("old", "new") if redo else ("new", "old")
        check(np.array_equal(self.mesh["v"][entry["ids"]], entry[a]), "笔区已被修改")
        self.mesh["v"][entry["ids"]] = entry[b]
        dest.append(source.pop())

    def seek(self, index):
        check(type(index) is int and 0 <= index <= len(self.past) + len(self.future), "历史步骤无效")
        start = len(self.past)
        try:
            while len(self.past) != index:
                self.step(index > len(self.past))
        except ValueError:
            while len(self.past) != start:
                self.step(start > len(self.past))
            raise

    def apply(self, operations):
        check(type(operations) is list and 0 < len(operations) <= 64, "请给 1–64 个顺序操作")
        for i, op in enumerate(operations, 1):
            try:
                if op == "联解":
                    self.join()
                elif op in ("撤回", "恢复"):
                    self.step(op == "恢复")
                else:
                    self.stroke(op)
            except ValueError as e:
                raise ValueError(f"操作 {i} 失败，{e}") from e
        return self
