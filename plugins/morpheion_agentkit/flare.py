# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Cut a wider, optionally scalloped mouth around a transported axis.
All distances are in mm. Angular sectors are measured on the starting cross-section.
"""

import numpy as np

from .bend_probe import Window
from .cloth import field
from .cohort import fit
from .contact_plan import clock, name
from .core import check
from .interpose import maximum
from .jet import ease
from .locks import count, label
from .pose import stamp
from .routes import number, vec


def sector(angles):
    a, b = vec(angles, 2, 180, "半角范围")
    check(0 <= a and a + 0.01 < b, "两个半角应递增并位于 0 到 180 度")
    return np.cos(np.deg2rad([b, a]))


def ramp(x, pair):
    return ease((x - pair[0]) / (pair[1] - pair[0]))


def direction(raw):
    a = np.array(vec(raw, 3, 1.0e5, "方向"))
    length = np.linalg.norm(a)
    check(length > 1.0e-8, "轴方向不可为零")
    return a / length


class Cut:
    def __init__(self, g):
        core = {"目标", "轴原点mm", "轴向", "正向", "扩口段mm", "扩径mm", "扩长mm"}
        optional = {"侧偏mm", "镜向", "留背度", "内收", "褶形", "让位", "屈曲"}
        check(
            type(g) is dict and core <= set(g) <= core | optional,
            "扩口组需要对象、坐标轴、轴向区间和扩长扩径",
        )
        self.target = name(g["目标"])
        self.origin = np.array(vec(g["轴原点mm"], 3, 2.0e5, "轴原点mm"))
        a, f = direction(g["轴向"]), direction(g["正向"])
        check(abs(a @ f) < 1.0e-5, "正向须与轴向垂直")
        f = direction((f - (a @ f) * a).tolist())
        s = count(g.get("镜向", 1), -1, 1, "镜向")
        check(s != 0, "镜向用 1 或 -1")
        self.frame = np.column_stack((f, s * np.cross(f, a), a))
        self.span = vec(g["扩口段mm"], 2, 1.0e5, "扩口段mm")
        check(self.span[1] - self.span[0] >= 0.001, "扩口段须沿轴递增")
        self.r = number(g["扩径mm"], 0, 1.0e4, "扩径mm")
        self.length = number(g["扩长mm"], 0, 1.0e4, "扩长mm")
        check(self.r + self.length > 0, "需要正的扩径或扩长")
        self.rise, self.bias = vec(g.get("侧偏mm", [0, 0]), 2, 1.0e4, "侧偏mm")
        check(abs(self.rise) <= self.length and abs(self.bias) <= self.r, "侧偏不能令扩口反向")
        self.back = sector(g["留背度"]) if "留背度" in g else None
        self.inner = None
        if "内收" in g:
            i, j, h = vec(g["内收"], 3, 180, "内收")
            self.inner = sector([i, j])
            self.reduce = number(h, 0, 1, "内收比例")
        self.wave = None
        if "褶形" in g:
            w = g["褶形"]
            check(
                type(w) is dict and set(w) == {"波数", "起相度", "偏转度", "振幅mm"},
                "褶形需要波数、起相、偏转与振幅",
            )
            self.wave = count(w["波数"], 1, 128, "波数")
            self.phase = np.deg2rad(number(w["起相度"], -3600, 3600, "起相度"))
            self.twist = np.deg2rad(number(w["偏转度"], -3600, 3600, "偏转度"))
            self.depth = number(w["振幅mm"], 0, self.r - abs(self.bias), "振幅mm")
        self.reserve = None
        if "让位" in g:
            w = g["让位"]
            check(
                type(w) is dict and set(w) == {"方向度", "半角度", "少放比例", "渐放段mm", "末端扩径比例"},
                "请检查让位区字段",
            )
            self.aim = np.deg2rad(number(w["方向度"], -360, 360, "方向度"))
            self.reserve = sector(w["半角度"])
            self.cut = number(w["少放比例"], 0, 1, "少放比例")
            self.free = number(w["末端扩径比例"], 0, 1, "末端扩径比例")
            self.release = vec(w["渐放段mm"], 2, 1.0e5, "渐放段mm")
            check(self.release[1] - self.release[0] >= 0.001, "渐放段须沿轴递增")
        self.tip = None
        if "屈曲" in g:
            w = g["屈曲"]
            check(
                type(w) is dict and set(w) == {"导向件", "转折mm", "屈角度", "半角度"},
                "屈曲需要导向件、转折位置、屈角和收口区",
            )
            self.tip = name(w["导向件"])
            self.hinge = number(w["转折mm"], -1.0e5, 1.0e5, "转折mm")
            self.angle = vec(w["屈角度"], 2, 180, "屈角度")
            check(0 < self.angle[0] < self.angle[1], "屈角段应为两档递增的正角度")
            self.fold = sector(w["半角度"])

    def project(self, local, arm):
        x, y, z = local.T
        r = np.hypot(x, y)
        u = ramp(z, self.span)
        check(not np.any((u > 0) & (r < 1.0e-5)), "轴穿过裁片，请调整轴线")
        co, si = x / r.clip(1.0e-5), y / r.clip(1.0e-5)
        theta = np.arctan2(y, x)
        fall = u.copy()
        if self.back is not None:
            fall *= 1.0 - ramp(-co, self.back)
        rate = 0.0
        angle = 0.0
        if self.tip:
            v = np.hypot(arm[0], arm[1])
            dz = arm[2] - self.hinge
            check(np.hypot(v, dz) > 1.0e-5, "导向件中心与转折点重合")
            angle = float(np.rad2deg(np.arctan2(v, dz)))
            gate = ramp(angle, self.angle)
            if gate > 0:
                check(v > 1.0e-5, "导向件位于反轴，不能确定弯曲平面")
                rate = gate * ramp((co * arm[0] + si * arm[1]) / v, self.fold)
        radial = self.r + self.bias * si
        if self.wave:
            radial += self.depth * np.sin(self.wave * theta + self.phase + self.twist * u)
        if self.inner is not None:
            radial *= 1.0 - self.reduce * ramp(-si, self.inner)
        width = height = rate
        if self.reserve is not None:
            w = ramp(np.cos(theta - self.aim), self.reserve)
            width = np.maximum(rate, w * (1 - self.free * ramp(z, self.release)))
            height = np.maximum(rate, w * self.cut)
        axial = fall * (self.length + self.rise * si) * (1 - height)
        radial *= fall * (1 - width)
        return np.column_stack((radial * co, radial * si, axial)), angle, fall == 0.0


class Plan:
    def __init__(self, spec):
        core = {"名称", "组", "限移mm", "主伸缩范围", "时段"}
        check(
            type(spec) is dict and core <= set(spec) <= core | {"留键容差mm", "邻件", "拟合容差mm"},
            "请检查扩口表字段",
        )
        self.name = label(spec["名称"])
        groups = spec["组"]
        check(type(groups) is list and 1 <= len(groups) <= 16, "扩口需要 1 至 16 组")
        self.cuts = [Cut(g) for g in groups]
        self.targets = [g.target for g in self.cuts]
        self.tips = {g.tip for g in self.cuts if g.tip}
        others = spec.get("邻件", [])
        check(
            type(others) is list and all(name(o) == o for o in others) and len(set(others)) == len(others),
            "邻件需为不同的对象名",
        )
        self.neighbours = sorted(self.tips | set(others))
        check(
            len(self.neighbours) <= 64
            and len(set(self.targets)) == len(groups)
            and not set(self.targets).intersection(self.neighbours),
            "目标不可重复或兼作导向件或邻件",
        )
        self.times = clock(spec["时段"])
        self.limit = number(spec["限移mm"], 0.001, 2.0e4, "限移mm")
        self.tol = number(spec.get("留键容差mm", 0.02), 0.0, min(2.0, self.limit / 2), "留键容差mm")
        self.residual = number(spec.get("拟合容差mm", 2.0), 1.0e-5, 1.0e4, "拟合容差mm")
        self.lo, self.hi = vec(spec["主伸缩范围"], 2, 20, "主伸缩范围")
        check(0.02 <= self.lo < 1 < self.hi, "主伸缩范围应包含 1")
        self.digest = stamp(spec)


class Shape:
    """Protect the same material points in every pose, including the back seam."""

    def __init__(self, plan, cut, cloth, rest):
        self.plan, self.cut, self.cloth = plan, cut, cloth
        check(len(cloth.idx) == 1 and rest.shape == cloth.skin.shape, "每件须为单张裁片，可以闭合两侧")
        self.rim = next(iter(cloth.idx.values()))[-1]
        self.ref = rest[: cloth.n].copy()
        local = (self.ref - cut.origin) @ cut.frame
        self.locked = local[:, 2] <= cut.span[0]
        if cut.back is not None:
            r = np.linalg.norm(local[:, :2], axis=1).clip(1.0e-5)
            self.locked |= -local[:, 0] / r >= cut.back[1]
        self.locked |= cloth.pin
        check(self.locked.any() and not self.locked[self.rim].all(), "需要受保护的根部与可扩的末行")
        self.mask = np.tile(self.locked, 2) if cloth.thickness else self.locked
        self.faces = cloth.q[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
        self.rim_width = self.perimeter(rest)
        check(self.rim_width > 1.0e-6, "末行退化")

    def perimeter(self, p):
        return float(np.linalg.norm(np.diff(p[self.rim], axis=0), axis=1).sum())

    def deform(self, p, tip):
        c, g = self.cloth, self.cut
        m = fit(self.ref, p[: c.n])
        frame = m[:3, :3] @ g.frame
        origin = m[:3, :3] @ g.origin + m[:3, 3]
        err = maximum(self.ref @ m[:3, :3].T + m[:3, 3] - p[: c.n])
        check(err <= self.plan.residual, f"主件轴拟合误差 {err:.5f} mm 超限")
        arm = (tip - origin) @ frame if g.tip else None
        step, angle, fixed = g.project((p[: c.n] - origin) @ frame, arm)
        fixed |= self.locked | np.all(step == 0.0, axis=1)
        step[fixed] = 0.0
        q = c.shell(p[: c.n] + step @ frame.T)
        if c.thickness:
            q[c.n :][fixed] = p[c.n :][fixed]
        return q - p, dict(轴误差mm=err, 屈角度=angle)

    def measure(self, p, q):
        c = self.cloth
        check(p.shape == q.shape == c.skin.shape and np.isfinite(q).all(), "扩口点数或坐标异常")
        check(np.array_equal(p[self.mask], q[self.mask]), "扩口保护区漂移")
        ref = field(p, c.q, "扩口原衣")
        normal = field(q, c.q, "扩口", ref)
        if c.thickness:
            field(q, c.q + c.n, "扩口外层", normal)
            field(q, c.faces[2 * len(c.q) :], "扩口包边")
        a = Window(p, self.faces)
        lo, hi, area, n = a.values(q)
        cos = (a.reference[3] * n).sum(1)
        dist = np.linalg.norm(q - p, axis=1)
        i = int(dist.argmax())
        check(float(dist[i]) <= self.plan.limit, f"点 {i} 位移 {dist[i]:.4f} mm 超限")
        check(
            lo.min() >= self.plan.lo and hi.max() <= self.plan.hi,
            f"主伸缩 {lo.min():.5f}–{hi.max():.5f} 超限",
        )
        check(cos.min() > 0.0, "三角面方向反转，请减小扩口或放宽过渡")
        length = self.perimeter(p)
        check(length > 1.0e-6, "原末行退化")
        return dict(
            峰移mm=float(dist[i]),
            峰点=i,
            主伸缩下界=float(lo.min()),
            主伸缩上界=float(hi.max()),
            最小法向余弦=float(cos.min()),
            最小面积比=float(area.min()),
            口沿倍数=self.perimeter(q) / length,
        )
