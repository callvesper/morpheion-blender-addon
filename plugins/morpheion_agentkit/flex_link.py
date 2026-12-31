# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Mobile-centre two-link kinematics and explicit motion transfer, in world mm.

Columns act on points. The joint's local +Y faces the inside of the bend,
local -Z points along the straight distal segment, +X is their cross product
(-Z) × (+Y). Rows control flexion, off-plane angle, axial twist and joint glide.
There are no implicit skeleton or anatomical presets.
"""

import numpy as np

from .bend import matrix
from .core import check
from .flex_arc import basis, cubic
from .locks import label
from .routes import number, vec


def axis_rotation(axis, degrees):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    angle = np.radians(degrees)
    a = np.eye(3)
    a[i, i] = a[j, j] = np.cos(angle)
    a[i, j], a[j, i] = -np.sin(angle), np.sin(angle)
    return a


def rigid(rotation, anchor, target):
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = target - rotation @ anchor
    return matrix(m)


def unit(v):
    length = np.linalg.norm(v)
    check(length > 1.0e-8, "两段链端点重合")
    return v / length


def swing(a, b):
    """Smallest rotation matching a direction. Reject the ambiguous antipode."""
    x, y = unit(a), unit(b)
    u, v, w = np.cross(x, y)
    m = np.array([[0.0, -w, v], [w, 0.0, -u], [-v, u, 0.0]])
    den = float(1.0 + x @ y)
    check(den > 1.0e-7, "方向相反，请给出明确的近端朝向")
    return np.eye(3) + m + m @ m / den


class RollingPair:
    """Solve a two-bone chain with an optional double-sided rotation and glide table.

    The caller supplies a separate pole preference for each sample. It fixes the
    underdetermined twist around the line joining the two chain endpoints.
    """

    def __init__(self, root, joint, tip, shaft, inside, guide):
        self.root, self.joint, self.tip = (
            np.asarray(vec(v, 3, 1.0e5, "骨链端点"), float) for v in (root, joint, tip)
        )
        self.upper = self.joint - self.root
        self.lower = self.tip - self.joint
        self.axes = basis(vec(shaft, 3, 1.0e5, "骨向"), vec(inside, 3, 1.0e5, "弯向"))
        size = min(np.linalg.norm(self.upper), np.linalg.norm(self.lower))
        check(size > 1.0e-4 and unit(self.lower) @ (-self.axes[:, 2]) > 0.45, "端点或骨向不符")
        check(type(guide) is list and 2 <= len(guide) <= 256, "请提供二至二百五十六行屈伸曲线")
        rows = np.asarray([vec(q, 5, 1.0e4, "屈曲角、离面角、扭转角、前移量和横移量") for q in guide])
        check(
            np.all(rows[0] == 0.0)
            and np.all(np.diff(rows[:, 0]) > 1.0e-5)
            and rows[-1, 0] <= 174.0
            and np.max(abs(rows[:, 1:3])) <= 65.0
            and np.linalg.norm(rows[:, 3:], axis=1).max() <= 0.4 * size,
            "曲线须从零递增，扭转或滑移超限",
        )
        self.rows = rows

    def at(self, theta):
        value = number(theta, 0.0, float(self.rows[-1, 0]), "屈伸角")
        out, twist, ap, ml = cubic(self.rows[:, 0], self.rows[:, 1:], np.asarray([value]))[0]
        u = (
            self.axes
            @ axis_rotation(0, value)
            @ axis_rotation(1, -out)
            @ axis_rotation(2, twist)
            @ self.axes.T
        )
        gap = u @ self.axes @ np.array([ml, -ap, 0.0])
        return self.upper + gap + u @ self.lower, u, gap

    def forward(self, origin, preference, theta):
        o = np.asarray(vec(origin, 3, 1.0e5, "近端根"), float)
        a = rigid(np.asarray(preference, float), self.root, o)
        _, q, dist = self.at(theta)
        b = rigid(a[:3, :3] @ q, self.joint, o + a[:3, :3] @ (self.upper + dist))
        return a, b

    def reach(self, origin, preference, target, *, branch=None, tolerance=1.0e-5):
        """Bracket the requested reach on a stated flexion branch. Never stretch."""
        o = np.asarray(vec(origin, 3, 1.0e5, "近端根"), float)
        target = np.asarray(vec(target, 3, 1.0e5, "远端定位"), float)
        bound = float(self.rows[-1, 0])
        lo, hi = [0.0, bound] if branch is None else vec(branch, 2, 180.0, "屈伸分支")
        check(0.0 <= lo < hi <= bound, "请指定可达的屈伸分支")
        tol = number(tolerance, 1.0e-9, 0.1, "端点容差mm")
        d = target - o
        length = np.linalg.norm(d)
        err = lambda k: float(np.linalg.norm(self.at(k)[0]) - length)
        a, b = err(lo), err(hi)
        check(abs(a) <= tol or abs(b) <= tol or a * b < 0.0, "目标超出两段链可达范围")
        for _ in range(48):
            k = lo if abs(a) <= tol else hi if abs(b) <= tol else 0.5 * (lo + hi)
            e = err(k)
            if abs(e) <= tol:
                break
            if a * e < 0.0:
                hi, b = k, e
            else:
                lo, a = k, e
        check(abs(e) <= tol, "两段链定位未收敛")
        pref = np.asarray(preference, float)
        rot = swing(pref @ self.at(k)[0], d) @ pref
        tf1, tf2 = self.forward(o.tolist(), rot, k)
        return tf1, tf2, k


def packet(times, trajectory, *, split="", source="", limits=(), max_step=120.0, max_turn=32.0):
    """Build a JSON-ready motion attachment from sampled rest-world -> pose-world rigid matrices."""
    parts = list(trajectory)
    return parse(
        dict(
            时刻=list(map(float, times)),
            接管骨=[p for p in parts if p != split],
            分流骨=split,
            来源=source,
            步距mm=max_step,
            步角度=max_turn,
            连接=list(limits),
            变换={
                name: [matrix(v)[:3].reshape(-1).tolist() for v in values]
                for name, values in trajectory.items()
            },
        )
    )


def parse(raw):
    needed = {"时刻", "接管骨", "变换"}
    optional = {"分流骨", "来源", "连接", "步距mm", "步角度"}
    check(
        type(raw) is dict and needed <= raw.keys() <= needed | optional,
        "运动轨需要给出时刻、接管骨及每骨的世界变换",
    )
    seg = raw["接管骨"]
    check(type(seg) is list and 1 <= len(seg) <= 24, "接管骨需要一至二十四根骨")
    active = [label(p) for p in seg]
    fork = raw.get("分流骨", "")
    check(type(fork) is str, "分流骨名无效")
    fork = label(fork) if fork else ""
    parts = [*active, *([fork] if fork else [])]
    check(len(set(parts)) == len(parts), "接管骨重复或与分流骨重名")
    source = raw.get("来源", "")
    check(type(source) is str and len(source) <= 1024, "运动来源过长")
    points = raw["时刻"]
    check(type(points) is list and 2 <= len(points) <= 2401, "运动轨需要二至二千四百零一个采样点")
    times = [number(v, -1.0e6, 1.0e6, "帧号") for v in points]
    steps = np.diff(times)
    check(
        times[0].is_integer()
        and times[-1].is_integer()
        and np.all((steps == 0.5) | (steps == 1.0))
        and set(range(int(times[0]), int(times[-1]) + 1)) <= set(times),
        "运动轨需包含首尾间所有整数帧，可加半帧",
    )
    check(len(times) * len(parts) <= 30000, "运动轨超过三万根骨样本")
    moves = raw["变换"]
    check(type(moves) is dict and set(moves) == set(parts), "变换和接管骨列表不同")
    data = {}
    for name in parts:
        rows = moves[name]
        check(type(rows) is list and len(rows) == len(times), "时刻数或变换数不符")
        data[name] = [vec(row, 12, 1.0e6, "刚体矩阵，按行填前三行") for row in rows]
        mats = np.asarray(data[name]).reshape(-1, 3, 4)
        a = mats[:, :, :3]
        check(
            np.max(abs(a.transpose(0, 2, 1) @ a - np.eye(3))) < 1.0e-5 and (np.linalg.det(a) > 0).all(),
            "接管变换需保持正向且无缩放",
        )
    limits = raw.get("连接", [])
    check(type(limits) is list and len(limits) <= 64, "连接约束最多六十四条")
    links = []
    for item in limits:
        check(
            type(item) is dict and set(item) == {"近端骨", "远端骨", "中心mm", "限移mm"},
            "连接需给出近远端骨、中心和限移",
        )
        a, b = label(item["近端骨"]), label(item["远端骨"])
        check(a != b and {a, b}.intersection(parts), "连接不涉及运动轨或引用同一根骨")
        links.append(
            dict(
                近端骨=a,
                远端骨=b,
                中心mm=vec(item["中心mm"], 3, 1.0e5, "连接中心"),
                限移mm=number(item["限移mm"], 1.0e-4, 1.0e4, "连接限移"),
            )
        )
    return dict(
        接管骨=active,
        分流骨=fork,
        时刻=times,
        变换=data,
        连接=links,
        来源=source,
        步距mm=number(raw.get("步距mm", 120.0), 0.001, 1.0e5, "单帧最大步距mm"),
        步角度=number(raw.get("步角度", 32.0), 0.01, 179.99, "单帧最大步角度"),
    )


def unpack(spec):
    n = len(spec["时刻"])
    out = {}
    for key, rows in spec["变换"].items():
        values = np.repeat(np.eye(4)[None], n, axis=0)
        values[:, :3] = np.asarray(rows).reshape(-1, 3, 4)
        out[key] = values
    return out


def check_path(times, maps, rest, spec):
    """Check all entered keys, including half samples. Limits apply to both bone ends."""
    delta = np.diff(times)
    speed = turn = gap = 0.0
    for name, mats in maps.items():
        r = mats[:, :3, :3]
        angular = np.degrees(
            np.arccos(np.clip((np.einsum("ijk,ijk->i", r[:-1], r[1:]) - 1.0) * 0.5, -1.0, 1.0))
        )
        turn = max(turn, float((angular / delta).max()))
        pts = rest[name] @ r.transpose(0, 2, 1) + mats[:, None, :3, 3]
        travel = np.linalg.norm(np.diff(pts, axis=0), axis=2)
        speed = max(speed, float(np.max(travel / delta[:, None])))
    for link in spec["连接"]:
        p = np.asarray(link["中心mm"])

        def pose(name):
            v = maps[name]
            return v[:, :3, :3] @ p + v[:, :3, 3]

        err = np.linalg.norm(pose(link["近端骨"]) - pose(link["远端骨"]), axis=1).max()
        check(err <= link["限移mm"] + 1.0e-7, "连接限移被突破")
        gap = max(gap, float(err))
    check(speed <= spec["步距mm"] and turn <= spec["步角度"], "运动轨超出步距或角步长")
    return dict(采样数=len(times), 单帧峰位移mm=speed, 单帧峰转度=turn, 连接峰差mm=gap)


class Transfer:
    """Use the same normalized linear skin map before and after changing the rigid transforms."""

    def __init__(self, names, weights, moving, additional):
        check(set(moving) <= set(names), "运动轨包含未蒙皮的骨")
        ids = [names.index(k) for k in moving]
        mask = np.any(weights[:, ids] > 0, axis=1)
        self.skin = np.flatnonzero(mask)
        self.ids = np.unique(np.r_[self.skin, additional]).astype(int)
        active = np.flatnonzero(np.any(weights[self.skin] > 0, axis=0))
        check(len(self.skin) > 0 and len(active) > 0, "接管区没有作用点")
        w = weights[np.ix_(self.skin, active)].astype(float)
        den = w.sum(axis=1, keepdims=True)
        check(np.isfinite(w).all() and (w >= 0.0).all() and den.min() > 1.0e-7, "接管区有负权或空权")
        self.w = w / den
        self.names = [names[i] for i in active]

    def blend(self, trans):
        m = np.stack([trans[k][:3].ravel() for k in self.names])
        return (self.w @ m).reshape(-1, 3, 4)

    def pair(self, points, before, native, effective):
        old = self.blend(before)
        a = old[:, :, :3]
        check(np.linalg.det(a).min() > 1.0e-4, "原蒙皮接近奇异，无法反求材料点")
        q = np.linalg.solve(a, (points[self.skin] - old[:, :, 3])[:, :, None])[:, :, 0]

        def target(m):
            x = points.copy()
            z = self.blend(m)
            check(np.linalg.det(z[:, :, :3]).min() > 1.0e-4, "新姿蒙皮翻转或接近奇异")
            x[self.skin] = np.einsum("ijk,ik->ij", z[:, :, :3], q) + z[:, :, 3]
            return x

        posed = target(native)
        return posed, (posed if effective is native else target(effective))
