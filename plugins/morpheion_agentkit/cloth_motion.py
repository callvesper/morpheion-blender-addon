# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A pinned mass-spring sheet with stretch, shear and two-step bending constraints."""

import numpy as np

from .cloth_contact import Spheres
from .core import check
from .jet import ease
from .lock_motion import inputs
from .locks import count
from .routes import number


def long_edges(charts):
    slide = []
    for a in charts.values():
        for idx in (a, a.T):
            if len(idx) > 2:
                slide.append(np.column_stack((idx[:-2].ravel(), idx[2:].ravel())))
    if not slide:
        return np.empty((0, 2), int)
    b = np.vstack(slide)
    b = b[b[:, 0] != b[:, 1]]
    return np.unique(np.sort(b, axis=1), axis=0)


class Net:
    """Jacobi distance projection with inverse mass zero on attachments."""

    def __init__(self, cloth, shear=0.55, bend=0.14):
        diag = np.vstack([cloth.q[:, [0, 2]], cloth.q[:, [1, 3]]])
        flex = long_edges(cloth.idx)
        pair = np.vstack([cloth.edges, diag, flex])
        stiffness = np.repeat([1.0, shear, bend], [len(cloth.edges), len(diag), len(flex)])
        valid = (stiffness > 0) & ~cloth.pin[pair].all(1)
        self.i, self.j = pair[valid].T
        self.n = cloth.n
        weight = stiffness[valid]
        self.rest = np.linalg.norm(cloth.rest[self.i] - cloth.rest[self.j], axis=1)
        check(self.rest.min(initial=1.0) > 1e-6, "布料约束端点重合")
        total = np.bincount(np.r_[self.i, self.j], weights=np.tile(weight, 2), minlength=self.n)
        active = weight / ((~cloth.pin).astype(float)[pair[valid]].sum(1))
        self.w = active[:, None]
        self.mix = (~cloth.pin)[:, None] * 1.62 / np.maximum(1.0, total[:, None])

    def project(self, p):
        i, j = self.i, self.j
        delta = p[j] - p[i]
        length = np.linalg.norm(delta, axis=1)
        check(length.min(initial=1.0) > 1.0e-7, "动态约束退化，请加密时间步")
        shift = delta * ((length - self.rest) / length)[:, None] * self.w
        corr = np.column_stack(
            [
                np.bincount(i, weights=x, minlength=self.n) - np.bincount(j, weights=x, minlength=self.n)
                for x in shift.T
            ]
        )
        p += corr * self.mix


class Drape:
    """Step an explicit inner-surface target. The caller can supply nonrigid poses."""

    def __init__(self, cloth, steps=28, bend=0.12, shear=0.55, extra=0.15):
        self.cloth = cloth
        self.net = Net(cloth, shear, bend)
        self.sphere = Spheres(cloth, extra)
        self.steps = steps
        self.prev = None
        self.speed = np.zeros_like(cloth.rest)

    def step(self, goal, *, drag=0.6, follow=0.36, force=0.0, balls=(), settle=0.0):
        c = self.cloth
        check(goal.shape == c.rest.shape and np.isfinite(goal).all(), "随动目标须与内面逐点对应")
        restart = self.prev is None or settle == 1.0
        if restart:
            p = goal.copy()
        else:
            p = self.prev + self.speed * drag + (goal - self.prev) * follow + force
            p[c.pin] = goal[c.pin]
        active = not restart
        for _ in range(self.steps):
            if active:
                self.net.project(p)
            changed = self.sphere.push(p, balls)
            if not active and not changed:
                break
            active = True
        if settle and not restart:
            p += (goal - p) * settle
            p[c.pin] = goal[c.pin]
        if len(balls):
            for k in range(32):
                if not self.sphere.push(p, balls):
                    break
            self.sphere.push(p, balls, measure=True)
        self.speed = np.zeros_like(p) if restart else p - self.prev
        self.prev = p.copy()
        return p


def simulate(cloth, raw):
    check(type(raw) is dict, "布料动态应为对象")
    if "松弛" in raw:
        from .cloth_relax import sample

        return sample(cloth, raw)
    settings = dict(raw)
    steps = count(settings.pop("迭代", 28), 1, 160, "迭代")
    bend = number(settings.pop("抗弯", 0.12), 0.0, 1.0, "抗弯")
    shear = number(settings.pop("抗剪", 0.55), 0.0, 1.0, "抗剪")
    extra = number(settings.pop("保护间隙mm", 0.15), 0.0, 100.0, "保护间隙mm")
    settle = settings.pop("收尾帧", 0)
    cap = number(settings.pop("应变上限", 0.25), 0.00001, 2.0, "应变上限")
    rows = inputs(settings)
    count(settle, 0, len(rows) - 1, "收尾帧")
    check(cloth.pin.any() and not cloth.pin.all(), "动态需要固定区和自由区")
    check(
        len(rows) * len(cloth.skin) <= 12000000
        and (len(rows) + sum(len(row[3]) for row in rows)) * cloth.n * steps <= 180000000,
        "布料动态超预算，请拆件或减少迭代",
    )
    run = Drape(cloth, steps, bend, shear, extra)
    seq = []
    log = []
    for index, (rot, move, force, balls, drag, follow) in enumerate(rows, 1):
        goal = cloth.rest @ rot.T + move
        fade = float(ease((index - len(rows) + settle) / settle)) if settle else 0.0
        try:
            p = run.step(goal, drag=drag, follow=follow, force=force, balls=balls, settle=fade)
            skin = cloth.shell(p)
            delta = np.linalg.norm(p - goal, axis=1)
            strain = cloth.distortion(p) - 1.0
            peak = float(abs(strain).max())
            check(peak <= cap + 1.0e-8, f"边长应变 {peak:.6f} 超过上限 {cap}")
            check(np.all(delta[cloth.pin] == 0.0), "固定区有位移")
        except ValueError as exc:
            raise ValueError(f"第 {index} 帧 {exc}") from exc
        seq.append(skin)
        log.append(
            dict(
                帧=index,
                固定峰差mm=float(delta[cloth.pin].max()),
                滞后峰值mm=float(delta.max()),
                应变峰值=peak,
                峰值边=cloth.edges[int(abs(strain).argmax())].tolist(),
                余隙mm=run.sphere.minimum if len(balls) else None,
            )
        )
    gaps = [q["余隙mm"] for q in log if q["余隙mm"] is not None]
    return np.stack(seq), dict(
        帧数=len(log),
        固定峰差mm=max(q["固定峰差mm"] for q in log),
        滞后峰值mm=max(q["滞后峰值mm"] for q in log),
        应变峰值=max(q["应变峰值"] for q in log),
        最小包络余隙mm=min(gaps, default=None),
        首尾峰差mm=float(abs(seq[-1] - seq[0]).max()),
        分帧=log,
    )
