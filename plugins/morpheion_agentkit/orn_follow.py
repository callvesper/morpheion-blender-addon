# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A fixed material triangle drives rigid mounts. Source motion never overwrites the source mesh."""

import numpy as np

from .core import check
from .flow_grid import transform
from .locks import count
from .orn_mount import Mounts
from .routes import vec
from .sweep import normalized


def moving(frame, origin, steps):
    rows = frame["三角轨"]
    check(
        type(rows) is list and len(rows) == steps and all(type(t) is list and len(t) == 3 for t in rows),
        "三角轨应按每帧的同一三点顺序输入",
    )
    p = np.array([[vec(q, 3, 2.0e5, "挂面点") for q in t] for t in rows])
    weights = np.array(vec(frame["重心"], 3, 1.0, "挂面重心"))
    check(weights.min() >= 0.0 and abs(weights.sum() - 1.0) < 1e-8, "挂面重心须为非负且和为 1")
    off = vec(frame.get("局部偏移mm", [0.0, 0.0, 0.0]), 3, 1.0e4, "挂点局部偏移")
    if "邻域" in frame:
        from .orn_patch import follow_patch

        return follow_patch(p, weights, off, origin, frame["邻域"])
    x = normalized(p[:, 1] - p[:, 0], "挂面首边坍缩")
    z = normalized(np.cross(x, p[:, 2] - p[:, 0]), "挂面退化")
    r = np.stack([x, np.cross(z, x), z], axis=2)
    center = np.einsum("nij,i->nj", p, weights / weights.sum()) + r @ off
    check(np.linalg.norm(center[0] - origin) < 1.0e-5, "挂点首帧与支点不一致")
    cosine = ((r[1:] * r[:-1]).sum((1, 2)) - 1.0) * 0.5
    check(cosine.min() >= -1e-6, "挂面单步转动超过 90 度，检查点序或加密采样")
    m = np.repeat(np.eye(4)[None], len(p), axis=0)
    m[:, :3, :3] = r @ r[0].T
    m[:, :3, 3] = center - m[:, :3, :3] @ origin
    residual = np.linalg.norm(m[:, :3, :3] @ origin + m[:, :3, 3] - center, axis=1)
    return transform(m), dict(
        支点峰差mm=float(residual.max()),
        最大单步转角度=float(np.degrees(np.arccos(np.clip(cosine.min(), -1.0, 1.0)))),
        移动峰距mm=float(np.linalg.norm(center - origin, axis=1).max()),
    )


def follow(template, paths, *, shift=0.0, scale=1.0, turn=0.0, fps=24):
    """Paths are frame × seat × triangle vertex × mm. Emit replayable static and motion inputs."""
    p = np.asarray(paths, float)
    check(
        p.ndim == 4
        and p.shape[2:] == (3, 3)
        and 2 <= len(p) <= 1200
        and 1 <= p.shape[1] <= 256
        and len(p) * p.shape[1] <= 60000
        and np.isfinite(p).all(),
        "挂面轨迹规模或形状不符",
    )
    n = p.shape[1]
    records = [
        dict(
            编号=str(i + 1), 面=i, 重心=[1.0 / 3] * 3, 局部偏移mm=[0.0, 0.0, shift], 比例=scale, 转角度=turn
        )
        for i in range(n)
    ]
    seats = Mounts(p[0].reshape(-1, 3), np.arange(n * 3).reshape(-1, 3), records)
    raw = seats.stamp(template)
    joints = []
    for i, record in enumerate(records):
        name = "挂" + record["编号"]
        joints.append(
            dict(
                名称=name,
                带动层=[name],
                支点=seats.base[i, :3, 3].tolist(),
                重心=record["重心"],
                局部偏移mm=record["局部偏移mm"],
                三角轨=p[:, i].tolist(),
            )
        )
    for part in raw["零件"]:
        part["层"] = "挂" + part["名"].split(".")[0]
    run = dict(帧率=count(fps, 1, 240, "帧率"), 关节=joints, 帧=[{} for _ in p])
    return raw, run
