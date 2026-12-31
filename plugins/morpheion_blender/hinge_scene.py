# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Blender entry for an explicitly selected skinned mesh. No scene is opened or saved."""

import numpy as np

from .bend_pack import Skin, compress
from .bend_scene import group_arrays
from .core import check
from .hinge import Hinge, options
from .hinge_case import summarize
from .hinge_keys import Overlay, open_layer, revoke
from .pose import stamp


def evaluate(c, patch, settings=None, *, install=False, detail=False, tolerance=0.0002, budget=32):
    check(type(patch) is dict and type(install) is bool and type(detail) is bool, "需要单个明确关节")
    groups = [patch[k] for k in ("影响组", "保护组") if patch.get(k)]
    check(all(type(k) is str for k in groups), "顶点组名称无效")
    s, item = open_layer(c, extra=groups)
    extra = sorted(set(groups) - set(s.groups))
    if extra:
        values = group_arrays(s.obj, extra)
        s.groups.update({name: values[:, i] for i, name in enumerate(extra)})
    bend, a, b = s.patch(patch)
    opt = options(settings)
    op = Hinge(s.rest, s.tri, bend.ids, opt, influence=np.clip(bend.weight, 0.0, 1.0))
    skin = Skin(op.ids, s.weights, s.names)
    check(len(op.ids) * len(s.frames) <= 50_000_000, "逐帧材料过大，请缩小选择")
    tape = Overlay(s, item, op.ids, extra=groups) if install else None
    capture = []
    samples = []
    rows = []
    for i, v, mats in s.before():
        delta, log = op.solve(v, detail=4 if detail else 0)
        log.update(帧=i, 保护峰差mm=0.0)
        rows.append(log)
        capture.append(s.signature((v, mats)))
        local = skin.project(mats, delta, opt["限移mm"] * 12.0) if np.any(delta) else np.zeros_like(delta)
        samples.append(local.astype("f"))
        if install:
            tape.keep(i, v, mats, delta)
    if item:
        check(stamp(capture) == item["参数"]["回放"], "已有姿势已手改，请先保留")
    layer = compress("折角", op.ids, np.asarray(samples), tolerance, budget)
    result = summarize(rows, layer, detail)
    result.update(远端骨=b, 近端骨=a, 附加到已有动作=bool(item), 写入=False)
    if not install or not len(layer.targets):
        return result

    def audit(i, actual, mats):
        loc = i - s.frames.start
        row = rows[loc]["原姿"]
        op.confirm(row, actual, i)

    result.update(tape.commit([layer], dict(关节=patch, 折角=opt), budget=tolerance + 0.002, audit=audit))
    result["写入"] = True
    return result


def rollback(c):
    return revoke(c)
