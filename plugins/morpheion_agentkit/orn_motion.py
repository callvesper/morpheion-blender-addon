# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Rigid hierarchy with explicit axes and anchor-driven, damped point pendulums."""

import numpy as np

from .core import check
from .flow_grid import transform
from .jet import ease
from .locks import count, label
from .orn_float import separation, spaces, suspend
from .orn_follow import moving
from .orn_mount import hinge, rigid
from .routes import number, vec
from .sweep import normalized


def between(a, b):
    # Shortest rotation of two unit vectors, constrained away from antipodes.
    x, y, z = np.cross(a, b)
    v = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    dot = a @ b
    check(dot > -0.999999, "摆杆翻转，需缩小单步转角")
    return np.eye(3) + v + v @ v / (1.0 + dot)


def pendulum(
    roots,
    origin,
    length,
    *,
    axis=(0.0, 0.0, -1.0),
    damping=0.83,
    angle=36.0,
    fps=24.0,
    substeps=6,
    settle=0,
):
    """Follow a moving mount in world millimetres with an inextensible pivot.
    The initial rod direction is also the local gravity direction at rest.
    Local body rotation transports twist, but gravity remains in the first world frame.
    """
    check(2 <= len(roots) <= 10000, "摆动输入应为 2–10000 帧")
    base = transform(roots)
    length = number(length, 0.01, 2.0e4, "摆长mm")
    damping = number(damping, 0.0, 1.0, "每帧保速")
    fps = number(fps, 1.0, 480.0, "帧率")
    steps = count(substeps, 1, 128, "子步")
    count(settle, 0, len(base) - 1, "收尾帧")
    limit = np.radians(number(angle, 0.0, 86.0, "限摆度"))
    down = normalized(np.array(vec(axis, 3, 1.0e5, "垂向")), "摆动方向不可为零")
    center = np.array(vec(origin, 3, 1.0e5, "支点"))
    anchors = base[:, :3, :3] @ center + base[:, :3, 3]
    # Evaluated float32 rotations need not be exactly orthogonal. Preserve their measured pivot.
    correction = 0.0
    if np.max(abs(base[:, :3, :3].transpose(0, 2, 1) @ base[:, :3, :3] - np.eye(3))) > 1.0e-10:
        r, _, v = np.linalg.svd(base[:, :3, :3])
        clean = r @ v
        correction = float(np.max(abs(clean - base[:, :3, :3])))
        base = base.copy()
        base[:, :3, :3] = clean
        base[:, :3, 3] = anchors - clean @ center
    direction = base[0, :3, :3] @ down
    last = anchors[0]
    pos = last + length * direction
    velocity = np.zeros(3)
    dt = 1.0 / (fps * steps)
    damping = damping ** (1.0 / steps)
    frames = [base[0].copy()]
    angles = [0.0]
    for i, end in enumerate(anchors[1:], 1):
        for j in range(1, steps + 1):
            point = last + (end - last) * (j / steps)
            goal = pos + velocity * dt * damping + direction * (9810.0 * dt * dt)
            d = normalized(goal - point, "摆杆预测点与支点重合")
            s = d @ direction
            if s < np.cos(limit):
                side = d - direction * s
                if np.linalg.norm(side) < 1.0e-10:
                    d = direction.copy()
                else:
                    d = direction * np.cos(limit) + normalized(side, "摆向无效") * np.sin(limit)
            new = point + length * d
            velocity = (new - pos) / dt
            pos = new
        last = end
        if settle:
            w = ease((i + 1 - len(base) + settle) / settle)
            d = normalized(d + w * (base[i, :3, :3] @ down - d), "回位方向冲突")
        if i == len(base) - 1 and settle:
            frames.append(base[i].copy())
        else:
            r = between(base[i, :3, :3] @ down, d) @ base[i, :3, :3]
            frames.append(rigid(r, end - r @ center))
        check(direction @ d >= np.cos(limit) - 1.0e-8, "收尾刚性方向超过限摆角，请调整末帧姿态")
        angles.append(float(np.rad2deg(np.arccos(np.clip(direction @ d, -1.0, 1.0)))))
    out = transform(frames)
    delta = float(abs(out[:, :3, :3] @ center + out[:, :3, 3] - anchors).max())
    tip = out[:, :3, :3] @ (center + down * length) + out[:, :3, 3]
    distance = float(abs(np.linalg.norm(tip - anchors, axis=1) - length).max())
    check(max(delta, distance) < 0.00001, "摆杆长度或挂点不符")
    return out, dict(
        支点峰差mm=delta,
        旋转校正峰差=correction,
        杆长峰差mm=distance,
        相对静止峰角度=max(angles),
        峰角帧=1 + int(np.argmax(angles)),
    )


def protect(assembly, pairs):
    check(type(pairs) is list and len(pairs) <= 1024, "隔离须给层名对")
    items = set()
    for row in pairs:
        check(
            type(row) is list
            and len(row) == 2
            and all(type(z) is str and z in assembly.layers for z in row)
            and row[0] != row[1],
            "两层须存在且不同",
        )
        pair = tuple(sorted(row))
        check(pair not in items, "隔离层对重复")
        items.add(pair)
    return sorted(items)


def sockets(assembly, rows, pairs):
    check(type(rows) is list and len(rows) <= 4096, "连接须给零件对和允许间距")
    edges = {}
    for item in rows:
        check(
            type(item) is list
            and len(item) == 3
            and item[0] != item[1]
            and all(type(k) is str and k in assembly.parts for k in item[:2]),
            "连接需要两个不同的零件名",
        )
        a, b = sorted(item[:2])
        gap = number(item[2], 0.0, 100.0, "连接间距mm")
        check((a, b) not in edges, "连接重复")
        check(
            gap > 0 or tuple(sorted([assembly.parts[x].layer for x in (a, b)])) not in pairs,
            "隔离层之间不得指定强制相交",
        )
        edges[(a, b)] = gap
    return [[a, b, r] for (a, b), r in edges.items()]


def animate(assembly, data, *, tracks=None):
    check(
        type(data) is dict
        and {"关节", "帧"}
        <= data.keys()
        <= {"关节", "帧", "隔离", "帧率", "收尾帧", "连接", "留空", "柔链"},
        "需要关节和帧记录",
    )
    pairs = protect(assembly, data.get("隔离", []))
    links = sockets(assembly, data.get("连接", []), pairs)
    free = spaces(assembly, data.get("留空", []), links)
    joints = data["关节"]
    keys = data["帧"]
    check(
        type(keys) is list and 2 <= len(keys) <= 1200 and type(joints) is list and 1 <= len(joints) <= 256,
        "关节或帧数越界",
    )
    n = len(keys)
    check(n * assembly.n <= 8000000 and n * len(joints) <= 60000, "动态规模过大，请拆分组或缩短时长")
    check(
        sum(
            len(s["邻域"].get("权重", []))
            for s in joints
            if type(s) is dict and type(s.get("邻域")) is dict and type(s["邻域"].get("权重")) is list
        )
        * n
        <= 1_200_000,
        "挂面邻域总轨迹超预算",
    )
    fps = count(data.get("帧率", 24), 1, 240, "帧率")
    settle = count(data.get("收尾帧", 0), 0, n - 1, "收尾帧")
    static = [np.eye(4)] * n
    bind = {}
    refs = {}
    active = set()
    for spec in joints:
        check(
            type(spec) is dict and {"名称", "支点", "带动层"} <= spec.keys(), "关节需要名称、支点与带动层"
        )
        name = label(spec["名称"])
        parent = label(spec["上级"]) if "上级" in spec else None
        check(name not in refs and (parent is None or parent in refs), "关节重名、循环或上级不在前面")
        base = {"名称", "支点", "带动层", "上级"}
        if "转轴" in spec:
            check(spec.keys() <= base | {"转轴"}, "转轴不能同时带摆动参数")
            active.add(name)
        elif "三角轨" in spec:
            check(
                "重心" in spec
                and "上级" not in spec
                and spec.keys() <= base | {"三角轨", "重心", "局部偏移mm", "邻域"},
                "挂面轨迹使用世界坐标，需要重心且不能指定上级",
            )
        elif "悬浮基点" in spec:
            check(spec.keys() <= base | {"悬浮基点", "随位置", "随朝向"}, "悬浮关节参数有误")
        else:
            check(
                "摆长mm" in spec
                and spec.keys() <= base | {"摆长mm", "保速", "限摆度", "垂向", "子步", "避让"},
                "摆动关节参数有误",
            )
        refs[name] = spec
        layers = spec["带动层"]
        check(type(layers) is list, "带动层须为列表")
        for layer in layers:
            check(
                type(layer) is str and layer in assembly.layers and layer not in bind,
                "不存在的层或多处绑定",
            )
            bind[layer] = name
    from .orn_lace import deform, validate

    flex = data.get("柔链", {})
    check(
        type(flex) is dict and not set(flex) & bind.keys() and all(type(v) is dict for v in flex.values()),
        "柔链需要未绑定的独立层",
    )
    bind.update(flex)
    validate(assembly, bind, set(refs))
    check(
        bind and all(type(row) is dict and set(row) == active for row in keys),
        "每帧需给出各转轴的角度，且须有带动层",
    )
    frames = {}
    reports = {}
    maximum = 0.0
    for name, item in refs.items():
        origin = np.asarray(vec(item["支点"], 3, 1.0e5, "支点"))
        parent = np.asarray(frames.get(item.get("上级"), static))
        if name in active:
            axis = vec(item["转轴"], 3, 1000.0, "转轴")
            angles = [number(row[name], -3600.0, 3600.0, "角度") for row in keys]
            seq = parent @ np.asarray([hinge(origin, axis, a) for a in angles])
            check(max(abs(np.diff(angles))) <= 90.0, "相邻帧转角超过 90 度")
            reports[name] = dict(最低角度=min(angles), 最高角度=max(angles))
        elif "三角轨" in item:
            seq, reports[name] = moving(item, origin, n)
            maximum = max(maximum, reports[name]["支点峰差mm"])
        elif "悬浮基点" in item:
            seq, reports[name] = suspend(
                parent,
                item["悬浮基点"],
                origin.tolist(),
                orbit=item.get("随位置", 1.0),
                facing=item.get("随朝向", 1.0),
            )
        else:
            seq, reports[name] = pendulum(
                parent,
                origin.tolist(),
                item["摆长mm"],
                axis=item.get("垂向", [0.0, 0.0, -1.0]),
                damping=item.get("保速", 0.83),
                angle=item.get("限摆度", 36.0),
                fps=fps,
                substeps=item.get("子步", 6),
                settle=settle,
            )
            if "避让" in item:
                from .orn_swing import deflect

                seq, reports[name]["避让"] = deflect(assembly, item, seq, origin)
        frames[name] = seq
        if "悬浮基点" in item or "三角轨" in item:
            continue
        diff = (seq[:, :3, :3] - parent[:, :3, :3]) @ origin + seq[:, :3, 3] - parent[:, :3, 3]
        maximum = max(maximum, float(abs(diff).max()))
    check(maximum < 1.0e-6, "关节支点发生漂移")
    seq = np.repeat(assembly.points[None, :, :], n, axis=0)
    for layer, name in bind.items():
        if type(name) is dict:
            for key in assembly.layers[layer]:
                seq[:, assembly.spans[key]] = deform(assembly.parts[key], name, frames)
            continue
        f = frames[name]
        for key in assembly.layers[layer]:
            span = assembly.spans[key]
            seq[:, span, :] = assembly.points[span] @ f[:, :3, :3].transpose(0, 2, 1) + f[:, None, :3, 3]
    shift = np.linalg.norm(seq - assembly.points, axis=-1)
    closest = None
    if free:
        work = sum(len(assembly.parts[k].points) for a, b, _ in free for k in (a, b))
        check(n * work <= 8000000 and n * len(free) <= 50000, "留空检验规模过大，请分段")
        for i, p in enumerate(seq, 1):
            try:
                rec = separation(assembly, p, free)
            except ValueError as exc:
                raise ValueError(f"第 {i} 帧 {exc}") from exc
            if closest is None or rec["余量mm"] < closest["余量mm"]:
                closest = dict(rec, 帧=i)
    if tracks is not None:
        tracks.update(frames)
    return seq, dict(
        帧数=n,
        帧率=fps,
        关节=reports,
        绑定=bind,
        支点峰差mm=maximum,
        静止层=sorted(set(assembly.layers) - bind.keys()),
        隔离层对=[list(p) for p in pairs],
        连接=links,
        留空=free,
        最小留空余量=closest,
        峰移mm=float(shift.max()),
        首尾峰差mm=float(abs(seq[0] - seq[-1]).max()),
    )
