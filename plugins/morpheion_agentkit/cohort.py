# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""One orientation-preserving adjustment per moving group, in rest-space millimetres."""

import numpy as np

from .contact_plan import clock, name
from .core import check
from .flow_grid import apply
from .interpose import maximum, rigid
from .locks import label
from .pose import stamp
from .routes import number


def fit(source, goal):
    """Least-squares rigid transform. Every reference point has equal weight."""
    p, q = np.asarray(source, float), np.asarray(goal, float)
    check(
        p.shape == q.shape
        and p.ndim == 2
        and p.shape[1] == 3
        and len(p) >= 3
        and np.isfinite(p).all()
        and np.isfinite(q).all(),
        "需要至少三个同序参照点",
    )
    a, b = p.mean(0), q.mean(0)
    u, d, v = np.linalg.svd((p - a).T @ (q - b))
    check(d[1] > max(d[0] * 1e-10, 1.0e-12), "参照点共线或退化")
    rotation = v.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(v.T @ u.T))]) @ u.T
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = b - rotation @ a
    return m


def solve(a, b, m0, m1, m, t, observed, rule):
    goal = rigid(a, b, m0, m1, m, t)
    delta = fit(observed, goal)
    after = apply(delta, observed)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) * 0.5, -1.0, 1.0))))
    before = maximum(observed - goal)
    error = maximum(after - goal)
    check(
        angle <= rule.angle and error <= rule.error,
        f"{rule.name} 转角 {angle:.5f} 度或参照残差 {error:.5f} mm 超限，请拆分运动条件不同的部件",
    )
    return delta, dict(补前峰差mm=before, 拟合峰差mm=error, 转角度=angle)


class Group:
    def __init__(self, raw):
        check(
            type(raw) is dict
            and set(raw)
            <= {"名称", "参照", "随行", "骨架", "骨名", "时段", "拟合容差mm", "角限度", "限移mm"},
            "请检查同移组的字段",
        )
        self.name = label(raw.get("名称"))
        self.rig = name(raw.get("骨架"))
        self.bone = name(raw.get("骨名"))
        self.refs = raw.get("参照")
        self.follow = raw.get("随行", [])
        check(
            type(self.refs) is list and type(self.follow) is list and self.refs,
            "需要至少一件参照，随行应为清单",
        )
        self.members = self.refs + self.follow
        check(
            2 <= len(self.members) <= 64
            and all(name(k) for k in self.members)
            and len(set(self.members)) == len(self.members),
            "每组需要 2–64 个不同的参照或随行件",
        )
        self.times = clock(raw.get("时段"))
        check(all(a < b and s >= 2 for a, b, s in raw["时段"]), "至少需要半帧窗口")
        self.error = number(raw.get("拟合容差mm", 0.5), 0.0001, 1.0e3, "拟合容差mm")
        self.angle = number(raw.get("角限度", 15.0), 0.001, 80.0, "角限度")
        self.limit = number(raw.get("限移mm", 50.0), 0.001, 1.0e4, "限移mm")


class Roster:
    def __init__(self, spec):
        check(
            type(spec) is dict
            and set(spec) == {"名称", "组"}
            and type(spec["组"]) is list
            and 1 <= len(spec["组"]) <= 32,
            "请提供名称和 1–32 个同移组",
        )
        self.name = label(spec["名称"])
        self.groups = [Group(d) for d in spec["组"]]
        self.rigs = {g.rig for g in self.groups}
        self.members = [k for g in self.groups for k in g.members]
        check(
            len(self.members) <= 128
            and len(set(self.members)) == len(self.members)
            and not self.rigs.intersection(self.members)
            and len({g.name for g in self.groups}) == len(self.groups),
            "分组重名、物件重复或总件数超过 128",
        )
        self.digest = stamp(spec)
        self.times = sorted(set(t for g in self.groups for t in g.times))
        self.at = {t: [] for t in self.times}
        for g in self.groups:
            for t in g.times:
                self.at[t].append(g)
