# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transport a rig edit across explicit meshes using a shared smooth displacement field.
Each knot has seven vectors regardless of mesh size. The affine difference is
faded around a moving anchor before it reaches the original attachment area.
"""

import numpy as np

from .bend_probe import Window
from .contact_plan import clock, name
from .core import check
from .jet import ease
from .locks import label
from .pose import stamp
from .routes import number, vec


def rotation(r):
    a = np.asarray(r, dtype=float)
    check(
        a.shape == (3, 3)
        and np.isfinite(a).all()
        and np.linalg.det(a) > 0.0
        and np.max(abs(a.T @ a - np.eye(3))) < 2.0e-5,
        "基向须为正交旋转矩阵，不能含缩放或镜像",
    )
    return a


def world(m):
    a = np.asarray(m, dtype=float)
    check(
        a.shape == (4, 4) and np.isfinite(a).all() and np.allclose(a[3], [0, 0, 0, 1], rtol=0, atol=1.0e-6),
        "需要刚体世界矩阵",
    )
    rotation(a[:3, :3])
    return a


def knot(t, root, axis, before, after, point, extra=(0.0, 0.0, 0.0)):
    """Convert two local-to-world transforms in mm, keeping a chosen local pivot."""
    a, b = world(before), world(after)
    p = np.array(vec(point, 3, 2.0e5, "局部中心"))
    origin = a[:3, :3] @ p + a[:3, 3]
    end = b[:3, :3] @ p + b[:3, 3]
    return dict(
        时刻=float(t),
        锚点mm=vec(root, 3, 2.0e5, "锚点"),
        轴向=vec(axis, 3, 1.0e5, "轴向"),
        原中心mm=origin.tolist(),
        新中心mm=end.tolist(),
        转动=rotation(b[:3, :3] @ a[:3, :3].T).tolist(),
        附加mm=vec(extra, 3, 2.0e4, "附加mm"),
    )


def names(values, limit, title):
    check(
        type(values) is list
        and len(values) <= limit
        and all(name(k) == k for k in values)
        and len(set(values)) == len(values),
        title + "请给不重复的对象名列表",
    )
    return list(values)


def section(v):
    a, b = vec(v, 2, 2.0e5, "过渡区间")
    check(abs(b - a) >= 0.01, "过渡区间过窄")
    return a, b


def weight(d, interval):
    a, b = interval
    return ease((d - a) / (b - a))


class Plan:
    def __init__(self, spec):
        required = {"名称", "成员", "方式", "作用段mm", "轨迹", "时段", "限移mm", "主伸缩范围"}
        optional = {"远端段mm", "分量倍率", "邻件", "自查", "守点", "幅度", "单位帧限移mm"}
        check(
            type(spec) is dict and required <= set(spec) <= required | optional,
            "转移表需给出成员、轨迹、作用段、测量时段、限移与主伸缩范围",
        )
        self.name = label(spec["名称"])
        self.targets = names(spec["成员"], 24, "成员")
        self.neighbours = names(spec.get("邻件", []), 64, "邻件")
        self.self_test = names(spec.get("自查", self.targets), 24, "自查")
        check(
            self.targets
            and not set(self.targets).intersection(self.neighbours)
            and set(self.self_test) <= set(self.targets),
            "请核对转移组、自查及邻件",
        )
        self.mode = spec["方式"]
        check(self.mode in ("轴向", "径向", "球面"), "方式应为轴向、径向或球面")
        self.active = section(spec["作用段mm"])
        self.outer = section(spec["远端段mm"]) if "远端段mm" in spec else None
        self.gain = number(spec.get("幅度", 1.0), 0.0, 4.0, "幅度")
        self.scale = np.array(vec(spec.get("分量倍率", [1.0, 1.0, 1.0]), 3, 4.0, "分量倍率"))
        self.limit = number(spec["限移mm"], 1.0e-5, 2.0e4, "限移mm")
        self.step = number(spec.get("单位帧限移mm", 1.0e5), 1.0e-5, 1.0e5, "单位帧限移mm")
        self.lo, self.hi = vec(spec["主伸缩范围"], 2, 20.0, "主伸缩范围")
        check(0.02 <= self.lo < 1.0 < self.hi, "主伸缩范围要包含 1")
        self.times = clock(spec["时段"])
        rows = spec["轨迹"]
        check(type(rows) is list and 2 <= len(rows) <= 4096, "需要 2–4096 个轨迹节点")
        self.knots = []
        controls = []
        for row in rows:
            fields = {"时刻", "锚点mm", "轴向", "原中心mm", "新中心mm", "转动"}
            check(
                type(row) is dict and fields <= set(row) <= fields | {"附加mm"},
                "各轨迹节点需给锚点、轴向、原中心、新中心和相对转动",
            )
            t = number(row["时刻"], -1.0e6, 1.0e6, "时刻")
            check(
                t * 16 == round(t * 16) and (not self.knots or t > self.knots[-1]),
                "节点须递增并落在十六分之一帧格点上",
            )
            self.knots.append(t)
            anchor = vec(row["锚点mm"], 3, 2.0e5, "锚点mm")
            axis = np.array(vec(row["轴向"], 3, 1.0e5, "轴向"))
            check(np.linalg.norm(axis) > 1.0e-7, "方向向量不可为零")
            axis /= np.linalg.norm(axis)
            check(not controls or axis @ controls[-1][1] > -0.98, "相邻节点轴向发生反转，请补过渡")
            pivot = np.array(vec(row["原中心mm"], 3, 2.0e5, "原中心mm"))
            end = np.array(vec(row["新中心mm"], 3, 2.0e5, "新中心mm"))
            wave = np.array(vec(row.get("附加mm", [0.0, 0.0, 0.0]), 3, 2.0e4, "附加mm"))
            m = row["转动"]
            check(type(m) is list and len(m) == 3, "转动应为 3×3 矩阵")
            r = rotation([vec(v, 3, 1.001, "旋转行") for v in m])
            offset = (end - pivot) * self.scale + wave
            delta = self.scale[:, None] * (r - np.eye(3))
            controls.append(np.vstack([anchor, axis, pivot, self.gain * offset, self.gain * delta]))
        self.data = np.stack(controls)
        check(
            self.knots[0] == self.times[0]
            and self.knots[-1] == self.times[-1]
            and set(self.knots) <= set(self.times),
            "测量时段须包含所有节点，起止需与轨迹一致",
        )
        keep = spec.get("守点", {})
        check(type(keep) is dict and set(keep) <= set(self.targets), "保护点须按成员列出")
        self.protect = {}
        for key, ids in keep.items():
            check(
                type(ids) is list
                and ids
                and all(type(i) is int and 0 <= i < 2**31 for i in ids)
                and len(set(ids)) == len(ids),
                "保护点号应为不重复的非负整数",
            )
            self.protect[key] = np.asarray(ids, dtype=int)
        self.digest = stamp(spec)

    def sample(self, t):
        check(self.knots[0] <= t <= self.knots[-1], "时刻在转移轨迹之外")
        j = int(np.searchsorted(self.knots, t))
        if t == self.knots[j]:
            return self.data[j].copy()
        u = (t - self.knots[j - 1]) / (self.knots[j] - self.knots[j - 1])
        return self.data[j - 1] + u * (self.data[j] - self.data[j - 1])

    def shift(self, t, points):
        p = np.asarray(points, float)
        check(p.ndim == 2 and p.shape[1] == 3 and len(p) and np.isfinite(p).all(), "转移需要有限点列")
        v = self.sample(t)
        anchor, axis, pivot, offset = v[:4]
        axis = axis / np.linalg.norm(axis)
        diff = p - anchor
        if self.mode == "轴向":
            d = diff @ axis
        else:
            if self.mode == "径向":
                diff -= np.outer(diff @ axis, axis)
            d = np.linalg.norm(diff, axis=1)
        w = weight(d, self.active)
        turn = (p - pivot) @ v[4:].T
        if self.outer is not None:
            turn *= (1 - weight(d, self.outer))[:, None]
        return (offset + turn) * w[:, None], w == 0.0

    def validate(self, k, p, f, q, still):
        check(p.shape == q.shape and np.isfinite(q).all(), "转移后点序或坐标无效")
        pinned = self.protect.get(k)
        if pinned is not None:
            check(
                pinned.max() < len(p) and np.array_equal(q[pinned], p[pinned]),
                "指定保护点移动或超出点表 " + k,
            )
        check(np.array_equal(p[still], q[still]), "锚定区发生漂移 " + k)
        size = np.linalg.norm(q - p, axis=1)
        i = int(size.argmax())
        check(size[i] <= self.limit, f"{k} 点 {i} 位移 {size[i]:.5f} mm 超限")
        test = Window(p, f)
        lo, hi, area, n = test.values(q)
        c = (test.reference[3] * n).sum(1)
        check(c.min() > 0, f"{k} 三角面 {int(c.argmin())} 反转")
        check(
            lo.min() >= self.lo and hi.max() <= self.hi,
            f"{k} 三角面 {int(lo.argmin())}/{int(hi.argmax())} 主伸缩 {lo.min():.6f}–{hi.max():.6f} 超限",
        )
        return dict(
            峰点=i,
            峰移mm=float(size[i]),
            主伸缩下界=float(lo.min()),
            主伸缩上界=float(hi.max()),
            最小面积比=float(area.min()),
            最小法向余弦=float(c.min()),
            锚定点数=int(still.sum()),
        )
