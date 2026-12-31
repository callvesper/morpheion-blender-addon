# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Plan a whole pendant's deflection around moving spheres with fixed pivot and reach.

The free rod and a preferred vector define a fan at each sample. A finite capsule
can intersect a sphere only inside a spherical cap. Project every cap to blocked
angle intervals, then find a feasible path across the remaining intervals.
"""

import numpy as np

from .core import check
from .flow_grid import transform
from .locks import count
from .routes import number, vec
from .sweep import normalized


def balls(p, tri, *, radius, near=None, budget=300000):
    """Conservatively cover supplied material triangles, optionally within reach of a pivot."""
    p = np.asarray(p, float)
    f = np.asarray(tri)
    limit = number(radius, 0.01, 1.0e5, "细分覆盖球半径")
    count(budget, 1, 3_000_000, "覆盖球预算")
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and len(p) >= 3
        and np.isfinite(p).all()
        and f.ndim == 2
        and f.shape[1] == 3
        and len(f)
        and np.issubdtype(f.dtype, np.integer)
        and f.min() >= 0
        and f.max() < len(p),
        "覆盖球需要合法三角网格",
    )
    if near is not None:
        pivot = np.asarray(near[0], float)
        reach = float(near[1])
        check(
            pivot.shape == (3,) and np.isfinite(pivot).all() and np.isfinite(reach) and reach > 0,
            "覆盖球需要支点和触及半径",
        )
        # Cull only where all three corners are on the same exterior side.
        code = ((p < pivot - reach).astype(np.uint8) + 2 * (p > pivot + reach).astype(np.uint8)) @ np.array(
            [1, 4, 16], np.uint8
        )
        side = code[f]
        f = f[(side[:, 0] & side[:, 1] & side[:, 2]) == 0]
    check(len(f) <= budget, "覆盖球面数超出预算，请指定邻域")
    t = p[f]
    done = []
    amount = 0
    for _ in range(26):
        if not len(t):
            break
        center = t.mean(1)
        r = np.sqrt(np.square(t - center[:, None]).sum(-1).max(1))
        take = r <= limit
        keep = (
            np.ones(len(t), bool)
            if near is None
            else np.linalg.norm(center - pivot, axis=1) <= reach + r + 1e-8
        )
        use = take & keep
        amount += int(np.sum(use))
        if use.any():
            done.append(np.column_stack((center[use], r[use] + 1.0e-8)))
        t = t[~take & keep]
        if not len(t):
            break
        check(4 * len(t) + amount <= budget, "覆盖球细分超过预算，请缩小范围或提高允许半径")
        a, b, c = t.transpose(1, 0, 2)
        u, v, w = (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5
        t = np.concatenate([np.stack(x, 1) for x in ((a, u, w), (b, v, u), (c, w, v), (u, v, w))])
    check(not len(t), "覆盖球细分深度不足")
    return np.vstack(done) if done else np.empty((0, 4))


def obstacles(frame):
    if isinstance(frame, np.ndarray):
        a = np.asarray(frame, float)
        check(
            a.ndim == 2 and a.shape[1] == 4 and np.isfinite(a).all() and np.max(abs(a), initial=0.0) <= 1e6,
            "障碍球坐标不符",
        )
    else:
        check(type(frame) is list, "每帧障碍应为球列")
        a = np.array([vec(x, 4, 1e6, "障碍球") for x in frame], float).reshape(-1, 4)
    check(len(a) <= 300000 and np.all(a[:, 3] > 0.0), "障碍球半径或数量不符")
    return a


def gaps(pivot, direction, length, radius, block):
    d = block[:, :3] - pivot
    s = np.clip(d @ direction, 0.0, length)
    return np.linalg.norm(d - s[:, None] * direction, axis=1) - block[:, 3] - radius


def free_angles(centers, radii, length, rest, side, grid):
    """Return safe angular samples in [0,pi). Reach and tangency both constrain the cap."""
    distance = np.linalg.norm(centers, axis=1)
    if np.any(distance <= radii):
        return np.zeros(len(grid), bool)
    possible = distance <= length + radii
    if not possible.any():
        return np.ones(len(grid), bool)
    v = centers[possible]
    a = distance[possible] ** 2 - radii[possible] ** 2
    h = np.minimum(np.sqrt(a), length)
    projection = (a + h * h) / (2.0 * h)
    x, y = v @ rest, v @ side
    norm = np.hypot(x, y)
    ok = norm >= projection - 1e-9
    if not ok.any():
        return np.ones(len(grid), bool)
    half = np.arccos(np.clip(projection[ok] / np.maximum(norm[ok], 1e-12), 0.0, 1.0))
    center = np.arctan2(y[ok], x[ok])
    d = np.zeros(len(grid) + 1, int)
    for arc in (center, center + 2.0 * np.pi):
        l = np.searchsorted(grid, arc - half - 1.0e-10)
        r = np.searchsorted(grid, arc + half + 1.0e-10, side="right")
        np.add.at(d, l, 1)
        np.add.at(d, r, -1)
    return d.cumsum()[:-1] == 0


def plan(free, grid, fan, cap, smooth):
    """Minimum squared deflection plus first differences, with exact angular speed limit."""
    check(free[0, 0] and free[-1, 0], "摆件首尾为锁定姿势，需要先留出间隙")
    active = ~free[:, 0]
    if not active.any():
        speed = np.sum(fan[1:, 0] * fan[:-1, 0], axis=1)
        if speed.min() >= np.cos(cap) - 1e-10:
            return np.zeros(len(free), int)
    old = np.full(len(grid), np.inf)
    old[0] = 0.0
    back = np.zeros(free.shape, int)
    bend = smooth * (grid[None] - grid[:, None]) ** 2
    for i in range(1, len(free)):
        angle = fan[i - 1] @ fan[i].T
        cost = np.where(angle >= np.cos(cap) - 1e-10, old[:, None] + bend, np.inf)
        back[i] = np.argmin(cost, axis=0)
        old = np.where(free[i], cost.min(0) + grid**2, np.inf)
        check(np.isfinite(old).any(), f"第 {i + 1} 帧找不到满足单步转角的避让路径")
    check(np.isfinite(old[0]), "摆件无法在末帧按限速回位")
    chosen = np.zeros(len(free), int)
    for i in range(len(free) - 1, 0, -1):
        chosen[i - 1] = back[i, chosen[i]]
    return chosen


def steer(
    frames,
    pivot,
    axis,
    reach,
    radius,
    tracks,
    prefer,
    *,
    gap=0.2,
    limit=80.0,
    samples=161,
    cap=24.0,
    smooth=4.0,
):
    """Adjust a rigid pendant only about its own anchor. The input transform is never edited."""
    from .orn_motion import between

    m = transform(frames)
    n = len(m)
    check(2 <= n <= 2000 and len(tracks) == n, "摆杆与障碍轨迹帧数不同")
    samples = count(samples, 3, 721, "摆向采样数")
    check(samples * samples * n <= 45_000_000, "摆向路径规模过大，请减少角度采样数")
    length = number(reach, 0.001, 1.0e5, "包络长mm")
    radius = number(radius, 0.001, 1.0e4, "包络半径mm")
    gap = number(gap, 0.0, 1.0e4, "避让间距mm")
    cap = np.radians(number(cap, 0.01, 90.0, "单步转角度"))
    smooth = number(smooth, 0.0, 1.0e4, "顺摆系数")
    grid = np.linspace(0.0, np.radians(number(limit, 0.01, 165.0, "最大偏转度")), samples)
    p = np.asarray(pivot, float)
    axis = np.asarray(axis, float)
    v = np.asarray(prefer, float)
    check(
        p.shape == axis.shape == (3,)
        and v.shape in ((3,), (n, 3))
        and np.isfinite(p).all()
        and np.isfinite(axis).all()
        and np.isfinite(v).all(),
        "支点、摆杆方向或避让方向异常",
    )
    anchors = m[:, :3, :3] @ p + m[:, :3, 3]
    direction = normalized(m[:, :3, :3] @ normalized(axis, "摆杆无方向"), "摆杆变换无效")
    side = normalized(v - ((direction * v).sum(1))[:, None] * direction, "避让方向不可与摆杆平行")
    fan = direction[:, None] * np.cos(grid)[None, :, None] + side[:, None] * np.sin(grid)[None, :, None]
    ok = []
    barriers = []
    amount = 0
    for i, row in enumerate(tracks):
        amount += len(row)
        check(amount <= 12_000_000, "障碍球总量过大，请分段或裁剪")
        b = obstacles(row)
        barriers.append(b)
        valid = free_angles(
            b[:, :3] - anchors[i], b[:, 3] + radius + gap + 1e-6, length, direction[i], side[i], grid
        )
        check(valid.any(), f"第 {i + 1} 帧没有可用摆向，请检查支点、偏转范围或方向")
        ok.append(valid)
    ok = np.array(ok)
    selected = plan(ok, grid, fan, cap, smooth)
    choose = fan[np.arange(n), selected]
    out = m.copy()
    for i in np.flatnonzero(selected):
        r = between(direction[i], choose[i]) @ m[i, :3, :3]
        out[i, :3, :3] = r
        out[i, :3, 3] = anchors[i] - r @ p
    near = []
    for i, b in enumerate(barriers):
        if len(b):
            d = gaps(anchors[i], choose[i], length, radius, b)
            near.append((float(d.min()), int(i + 1), int(d.argmin())))
    minimum = min(near, default=None)
    check(minimum is None or minimum[0] >= gap, "避让后包络距未通过")
    drift = float(abs(out[:, :3, :3] @ p + out[:, :3, 3] - anchors).max())
    speed = np.arccos(np.clip((choose[1:] * choose[:-1]).sum(1), -1.0, 1.0))
    check(
        drift < 0.000001 and speed.max() < cap + 1.0e-6 and np.array_equal(m[[0, -1]], out[[0, -1]]),
        "支点、速度或回位错误",
    )
    return transform(out), dict(
        避让前不足帧数=int((~ok[:, 0]).sum()),
        改动帧数=int((selected != 0).sum()),
        首次偏转帧=int(np.flatnonzero(selected)[0] + 1) if selected.any() else None,
        支点峰差mm=drift,
        最大修正度=float(np.degrees(grid[selected].max())),
        最大单步摆角度=float(np.degrees(speed.max())),
        间距最小=None if minimum is None else dict(余距mm=minimum[0], 帧=minimum[1], 球号=minimum[2]),
        障碍球样本=amount,
        逐帧偏转度=np.degrees(grid[selected]).tolist(),
    )


def deflect(assembly, record, frames, origin):
    raw = record["避让"]
    check(
        type(raw) is dict
        and {"包络长mm", "半径mm", "方向", "球轨"}
        <= raw.keys()
        <= {
            "包络长mm",
            "半径mm",
            "方向",
            "球轨",
            "间距mm",
            "预留mm",
            "最大偏转度",
            "采样数",
            "单步转角度",
            "顺摆系数",
        },
        "摆件避让参数不同",
    )
    axis = normalized(np.array(vec(record.get("垂向", [0.0, 0.0, -1.0]), 3, 1e5, "垂向")), "向量为零")
    reach = number(raw["包络长mm"], 0.001, 1e5, "包络长mm")
    radius = number(raw["半径mm"], 0.001, 1e4, "包络半径mm")
    check(record["带动层"], "摆件避让需要直接带动至少一层")
    for layer in record["带动层"]:
        for key in assembly.layers[layer]:
            d = assembly.parts[key].points - origin
            back = d - np.clip(d @ axis, 0.0, reach)[:, None] * axis
            check(np.linalg.norm(back, axis=1).max() <= radius, "包络未覆盖 " + key)
    tracks = raw["球轨"]
    check(
        type(tracks) is list
        and len(tracks) == len(frames)
        and all(type(row) is list and row and len(row) == len(tracks[0]) for row in tracks),
        "每帧需给出等量同序的障碍球列",
    )
    return steer(
        frames,
        origin,
        axis,
        reach,
        radius,
        tracks,
        vec(raw["方向"], 3, 1e5, "避让方向"),
        gap=number(raw.get("间距mm", 0.2), 0.0, 1e4, "间距mm")
        + number(raw.get("预留mm", 0.01), 0.0, 1e4, "预留mm"),
        limit=raw.get("最大偏转度", 80.0),
        samples=raw.get("采样数", 161),
        cap=raw.get("单步转角度", 24.0),
        smooth=raw.get("顺摆系数", 4.0),
    )


def sample(rig, run, dg, unit, tick):
    """Check the actual posed bone in a native scene. Interpolate same-index spheres on half frames."""
    from .orn_rig import PREFIX

    i, half = divmod(tick, 2)
    result = None
    for joint in run["关节"]:
        if "避让" not in joint:
            continue
        raw = joint["避让"]
        key = PREFIX + joint["名称"]
        actual = rig.evaluated_get(dg)
        pose = actual.pose.bones[key]
        local = np.asarray(pose.matrix) @ np.linalg.inv(np.asarray(pose.bone.matrix_local))
        m = np.asarray(actual.matrix_world) @ local
        m[:3, 3] *= unit
        pivot = m[:3, :3] @ joint["支点"] + m[:3, 3]
        axis = normalized(m[:3, :3] @ np.asarray(joint.get("垂向", [0.0, 0.0, -1.0])), "摆杆朝向退化")
        frames = raw["球轨"]
        a = obstacles(frames[i])
        if half:
            a = (a + obstacles(frames[i + 1])) * 0.5
        distances = gaps(pivot, axis, raw["包络长mm"], raw["半径mm"], a)
        k = int(distances.argmin())
        margin = float(distances[k] - raw.get("间距mm", 0.2))
        check(margin >= 0.0, f"{joint['名称']} 与障碍球 {k} 间距不够 {margin:.6f} mm")
        if result is None or result["余量mm"] > margin:
            result = dict(
                余量mm=margin, 间距mm=float(distances[k]), 帧=1 + 0.5 * tick, 球号=k, 关节=joint["名称"]
            )
    return result
