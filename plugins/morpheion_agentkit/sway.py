# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Damped displacement of a reference point measured on one rest-to-pose motion."""

import numpy as np

from .contact_plan import clock, name
from .core import check
from .jet import ease
from .response import spring
from .routes import number, vec
from .transfer import Plan, knot, world


class Motion:
    def __init__(self, raw):
        check(
            type(raw) is dict and "柔摆" in raw and "轨迹" not in raw and "时段" in raw,
            "柔摆需要驱动信息与时段，请移除手填轨迹",
        )
        s = raw["柔摆"]
        fixed = {
            "骨架",
            "骨名",
            "静锚mm",
            "静梢mm",
            "静轴",
            "信号时段",
            "频率Hz",
            "阻尼比",
            "响应倍数",
            "限幅mm",
            "收束帧",
        }
        check(
            type(s) is dict and fixed <= set(s) <= fixed | {"缓冲Hz", "缓冲阻尼比"},
            "请检查柔摆的骨架、参考梢、静轴、采样和阻尼参数",
        )
        self.arm = name(s["骨架"])
        self.bone = name(s["骨名"])
        self.anchor = np.array(vec(s["静锚mm"], 3, 2.0e5, "静锚mm"))
        self.tip = np.array(vec(s["静梢mm"], 3, 2.0e5, "静梢mm"))
        self.axis = np.array(vec(s["静轴"], 3, 1.0e5, "静轴"))
        check(
            np.linalg.norm(self.axis) > 1.0e-6 and np.linalg.norm(self.tip - self.anchor) > 0.001,
            "静轴不可为零，静锚和静梢需分开",
        )
        self.axis /= np.linalg.norm(self.axis)
        self.times = clock([s["信号时段"]])
        check(3 <= len(self.times) <= 4096, "柔摆信号须有 3–4096 个时刻")
        self.div = s["信号时段"][2]
        self.freq = number(s["频率Hz"], 0.01, 480.0, "频率Hz")
        self.loss = number(s["阻尼比"], 0.0, 8.0, "阻尼比")
        self.factor = number(s["响应倍数"], 0.001, 8.0, "响应倍数")
        self.limit = number(s["限幅mm"], 0.001, 20000.0, "限幅mm")
        self.end = number(s["收束帧"], 1.0 / self.div, (self.times[-1] - self.times[0]) * 0.5, "收束帧")
        self.smooth = number(s.get("缓冲Hz", 0.0), 0.0, 480.0, "缓冲Hz")
        self.damping = number(s.get("缓冲阻尼比", 0.8), 0.0, 8.0, "缓冲阻尼比")
        check(self.smooth > 0 or "缓冲阻尼比" not in s, "缓冲阻尼比需要正的缓冲频率")
        self.spec = {k: v for k, v in raw.items() if k != "柔摆"}
        # Validate the same envelope as a hand-authored transfer before accessing Blender.
        plan = Plan(
            dict(
                self.spec,
                轨迹=[
                    knot(t, [0] * 3, [0, 1, 0], np.eye(4), np.eye(4), [0] * 3)
                    for t in (self.times[0], self.times[-1])
                ],
            )
        )
        check(set(self.times) <= set(plan.times), "检查时段不能漏掉信号采样")
        self.primary = plan.targets
        self.neighbours = plan.neighbours
        self.samples = plan.times
        self.mask = plan.self_test
        self.gain = plan.gain

    def expand(self, transforms, fps):
        check(len(transforms) == len(self.times), "缺少柔摆骨矩阵")
        mats = np.stack([world(m) for m in transforms])
        r, pos = mats[:, :3, :3], mats[:, :3, 3]
        speed = number(fps, 0.1, 960.0, "帧率") * self.div
        p = r @ self.tip + pos
        lag = np.column_stack([spring(x, speed, self.freq, self.loss) for x in p.T]) - p
        v = lag * self.factor
        n = np.linalg.norm(v, axis=1)
        cap = self.limit * np.tanh(n / self.limit) / np.maximum(n, 1.0e-12)
        t = np.arange(len(p), dtype=float)
        fade = ease(np.minimum(t, t[::-1]) / (self.end * self.div))
        shift = v * (fade * cap)[:, None]
        direct = shift.copy()
        if self.smooth:
            shift = np.column_stack([spring(x, speed, self.smooth, self.damping) for x in shift.T])
            mag = np.linalg.norm(shift, axis=1)
            shift *= (fade * np.minimum(1.0, self.limit / mag.clip(1.0e-12)))[:, None]
        rows = []
        for time, root, axis, d in zip(
            self.times, r @ self.anchor + pos, r @ self.axis, shift, strict=True
        ):
            rows.append(
                knot(time, root.tolist(), axis.tolist(), np.eye(4), np.eye(4), root.tolist(), d.tolist())
            )

        def peak(a):
            return float(np.max(np.linalg.norm(a, axis=1)))

        report = dict(
            骨架=self.arm,
            骨名=self.bone,
            信号数=len(rows),
            采样Hz=speed,
            参考梢原始峰差mm=peak(lag),
            缓冲前帧峰差mm=peak(np.diff(direct, axis=0)) * self.div,
            缓冲后帧峰差mm=peak(np.diff(shift, axis=0)) * self.div,
            控制峰移mm=peak(shift),
            首尾回零=bool(not shift[[0, -1]].any()),
        )
        return dict(self.spec, 轨迹=rows), report
