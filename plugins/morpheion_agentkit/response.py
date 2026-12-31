# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Sampled scalar controls drive small, independent rigid motions in armature rest space."""

import numpy as np

from .core import check
from .locks import count, label
from .pose import stamp
from .routes import number, vec


def spring(target, fps, frequency, damping):
    """Exact damped oscillator at each knot of a linearly interpolated target.

    State is (position, velocity / omega). Subtract the ramp particular solution
    (u - 2*zeta*r, r), with r = du/dt / omega, then propagate the free response.
    """
    x = np.asarray(target, dtype=float)
    check(x.ndim == 1 and 2 <= len(x) <= 12000 and np.isfinite(x).all(), "信号序列无效")
    rate = number(fps, 1, 960, "帧率")
    freq = number(frequency, 0.01, rate * 0.5, "频率Hz")
    z = number(damping, 0, 8, "阻尼比")
    h = 2.0 * np.pi * freq / rate
    pole = np.sqrt(abs(z * z - 1.0))
    if z <= 1.0:
        decay = np.exp(-z * h)
        a = decay * np.cos(pole * h)
        b = decay * h * np.sinc(pole * h / np.pi)
    else:
        slow = np.exp(-h / (z + pole))
        fast = np.exp(-h * (z + pole))
        a = (slow + fast) * 0.5
        b = -slow * np.expm1(-2.0 * h * pole) / (2.0 * pole)
    m, n = a + z * b, a - z * b
    y = np.empty_like(x)
    y[0] = x[0]
    v = 0.0
    for i, r in enumerate(np.diff(x) / h):
        p = y[i] - x[i] + 2 * z * r
        q = v - r
        y[i + 1] = x[i + 1] - 2 * z * r + m * p + b * q
        v = r - b * p + n * q
    check(np.isfinite(y).all(), "弹簧数值失效")
    return y


def ramp(t):
    x = np.clip(t, 0, 1)
    return x * x * (3.0 - 2.0 * x)


def weights(x, fps, cfg):
    low, high = vec(cfg.get("门限"), 2, 1.0e7, "门限")
    check(abs(high - low) > 1.0e-7, "门限起止不能重合")
    delay = number(cfg.get("延迟帧", 0.0), 0.0, len(x) - 1.0, "延迟帧")
    frame = np.arange(len(x))
    signal = np.interp(frame - delay, frame, x)
    aim = ramp((signal - low) / (high - low))
    hz = cfg.get("频率Hz", 0)
    number(hz, 0, fps * 0.5, "频率Hz")
    if hz:
        raw = spring(aim, fps, hz, cfg.get("阻尼比", 1))
    else:
        check("阻尼比" not in cfg, "无弹簧时请去掉阻尼比")
        raw = aim
    value = np.clip(raw, 0.0, 1.0)
    tail = count(cfg.get("收尾帧", 0), 0, len(x) - 1, "收尾帧")
    if tail:
        check(aim[-1] == 0, "收尾要求延迟后的末端目标已归零")
        value *= ramp((len(x) - 1 - frame) / tail)
    value[value < 1e-9] = 0.0
    return value, dict(
        限幅帧数=int(np.sum((raw < -1e-9) | (raw > 1 + 1e-9))),
        目标峰值=float(aim.max()),
        原响应范围=[float(raw.min()), float(raw.max())],
    )


def rotation(axis, angle):
    axis = np.array(vec(axis, 3, 1.0e4, "轴"))
    norm = np.linalg.norm(axis)
    check(norm > 1e-8, "转轴无效")
    x, y, z = axis / norm
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    a = np.deg2rad(angle)[:, None, None]
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)


def build(cfg, w, start):
    center = np.array(vec(cfg.get("支点mm"), 3, 2.0e5, "支点mm"))
    drift = np.array(vec(cfg.get("平移mm", [0.0, 0.0, 0.0]), 3, 1.0e4, "平移mm"))
    turns = cfg.get("旋转", [])
    check(type(turns) is list and len(turns) <= 8, "最多八个依次右乘的转轴")
    motion = np.repeat(np.eye(4)[None], len(w), axis=0)
    r = motion[:, :3, :3]
    for row in turns:
        check(type(row) is list and len(row) == 2, "旋转需要 [轴,度]")
        r[:] = r @ rotation(row[0], number(row[1], -180, 180, "转角") * w)
    motion[:, :3, 3] = center - r @ center + w[:, None] * drift
    check(np.max(np.abs(motion - np.eye(4))) > 1.0e-8, "此骨没有有效联动，请核对门限和输入")
    # Sum of absolute increments bounds the angular path even for counter-rotations.
    total = np.abs(np.diff(w)) * sum(abs(row[1]) for row in turns)
    limit = number(cfg.get("单步角限度", 45), 1e-4, 90, "单步角限度")
    j = int(total.argmax())
    check(total[j] <= limit + 1e-8, f"第 {start + j} 至 {start + j + 1} 帧单步转角超限")
    moves = np.abs(np.diff(w)) * np.linalg.norm(drift)
    limit = number(cfg.get("单步移限mm", 100), 1e-4, 1.0e4, "单步移限mm")
    j = int(moves.argmax())
    check(moves[j] <= limit + 1e-8, f"第 {start + j} 至 {start + j + 1} 帧支点单步平移超限")
    return motion, dict(
        单步角上界度=float(total.max()),
        支点单步峰距mm=float(moves.max()),
        支点峰距mm=float(w.max() * np.linalg.norm(drift)),
    )


FIELDS = {
    "骨名",
    "支点mm",
    "平移mm",
    "旋转",
    "门限",
    "频率Hz",
    "阻尼比",
    "延迟帧",
    "收尾帧",
    "单步移限mm",
    "单步角限度",
}


class Response:
    def __init__(self, spec):
        check(
            type(spec) is dict and set(spec) == {"名称", "帧率", "起帧", "信号", "响应"},
            "联动需要名称、帧率、起帧、信号、响应",
        )
        self.name = label(spec["名称"])
        self.fps = number(spec["帧率"], 1, 960, "帧率")
        self.start = count(spec["起帧"], -1000000, 1000000, "起帧")
        signal = spec["信号"]
        rules = spec["响应"]
        check(type(signal) is list and 2 <= len(signal) <= 12000, "信号需要 2 至 12000 个等距帧值")
        check(
            type(rules) is list and 1 <= len(rules) <= 128 and len(rules) * len(signal) <= 400000,
            "响应骨或样本过多",
        )
        self.x = np.asarray(vec(signal, len(signal), 1.0e7, "信号"))
        self.frames = self.start + np.arange(len(signal))
        self.weights = {}
        self.delta = {}
        self.report = {}
        for cfg in rules:
            check(type(cfg) is dict and set(cfg) <= FIELDS, "联动字段无法识别")
            bone = label(cfg.get("骨名"))
            check(bone not in self.weights, "同一响应骨不可重复 " + bone)
            w, record = weights(self.x, self.fps, cfg)
            self.weights[bone] = w
            self.delta[bone], step = build(cfg, w, self.start)
            self.report[bone] = dict(
                **record,
                **step,
                生效帧数=int(np.count_nonzero(w)),
                峰值=float(w.max()),
                峰帧=int(self.frames[int(w.argmax())]),
            )
        self.digest = stamp(spec)

    def summary(self, detail=False):
        out = dict(
            名称=self.name,
            输入=self.digest,
            起帧=self.start,
            帧数=len(self.frames),
            帧率=self.fps,
            响应=self.report,
        )
        if detail:
            out["逐帧权重"] = {k: v.tolist() for k, v in self.weights.items()}
        return out


def tune(spec, gain=1.0, delay=0.0, speed=1.0):
    """Retune only response magnitude and timing. Keep the source signal identical."""
    from copy import deepcopy

    Response(spec)
    number(gain, 0.01, 3.0, "幅度")
    number(delay, 0.0, 60.0, "延迟增量")
    number(speed, 0.1, 3.0, "频率倍率")
    out = deepcopy(spec)
    for item in out["响应"]:
        if gain != 1.0:
            if "平移mm" in item:
                item["平移mm"] = [gain * u for u in item["平移mm"]]
            for rotation in item.get("旋转", []):
                rotation[1] *= gain
        if delay:
            item["延迟帧"] = item.get("延迟帧", 0.0) + delay
        if speed != 1.0 and item.get("频率Hz"):
            item["频率Hz"] *= speed
    Response(out)
    return out
