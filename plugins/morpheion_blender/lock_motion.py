# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Frame-wise guide dynamics. Pinned roots, length projection and swept section envelopes."""

import numpy as np

from .core import check
from .pose import matrices
from .routes import number, vec
from .sweep import advance, normalized, smooth_path


def gaps(centers, radii, ball):
    """Conservative sphere test on full intervals, including corners between sampled rings."""
    ab = np.diff(centers, axis=0)
    dot = np.einsum("ij,ij->i", ab, ab)
    check((dot > 1e-16).all(), "动态路径含零长度段")
    u = np.clip(np.einsum("ij,ij->i", ball[:3] - centers[:-1], ab) / dot, 0.0, 1.0)
    off = centers[:-1] + u[:, None] * ab - ball[:3]
    d = np.linalg.norm(off, axis=1)
    return d - (ball[3] + np.maximum(radii[:-1], radii[1:])), u, off


def project(p, lengths, pin):
    for i in range(pin, len(p)):
        d = p[i] - p[i - 1]
        h = np.linalg.norm(d)
        check(h > 1e-7, "动态相邻点重合，请减小帧间步长")
        p[i] = p[i - 1] + d * (lengths[i - 1] / h)


def separate(p, pin, radii, balls, center, basis):
    changed = False
    for sphere in balls:
        gap, u, off = gaps(center, radii, sphere)
        ids = np.flatnonzero(gap < 0.0)
        if len(ids):
            delta = normalized(off[ids], "障碍球心落在路径上，请移开球心") * (0.02 - gap[ids, None])
            # The closest point on a sampled interval is linear in the guide controls.
            # Project its correction through the same natural-cubic basis as the mesh.
            w = basis[ids, pin:] * (1.0 - u[ids, None]) + basis[ids + 1, pin:] * u[ids, None]
            weights = (w * w).sum(1)
            check((weights > 1e-5).all(), "固定段碰到障碍球")
            j = int(np.argmin(gap[ids]))
            p[pin:] += w[j, :, None] / weights[j] * delta[j]
            changed = True
    return changed


def bend(lock, keys, rot, base):
    """Rotate each rest section by the shortest arc, preserving the authored tilt."""
    moved = keys - base
    param = np.r_[0, np.linalg.norm(np.diff(lock.keys[:, :3], axis=0), axis=1).cumsum()]
    d, derivative = smooth_path(param, moved, lock.steps)
    stop = (lock.pin - 1) * lock.steps + 1
    d[:stop] = 0
    derivative[:stop] = 0
    center = lock.center @ rot.T + base[0] - lock.center[0] @ rot.T + d
    a = lock.tangent @ rot.T
    b = normalized(lock.velocity @ rot.T + derivative, "动态曲线切向退化")
    tangent = a + b
    scale = 1.0 + np.einsum("ij,ij->i", a, b)
    check((scale > 1e-5).all(), "动态截面反转")
    u = lock.u @ rot.T
    u -= tangent * (np.einsum("ij,ij->i", u, b) / scale)[:, None]
    rings = center[:, None] + lock.offset(u, np.cross(b, u))
    return center, rings, advance(rings, b)


class Chain:
    def __init__(self, lock):
        check("实测环" not in lock.spec, "实测环保留原格架，不支持重新模拟")
        self.lock = lock
        self.lengths = np.linalg.norm(np.diff(lock.keys[:, :3], axis=0), axis=1)
        self.radii = np.hypot(lock.side, lock.rise).max(1)
        self.velocity = np.zeros((len(lock.keys), 3))
        self.prev = None
        self.basis = None

    def step(self, rot, move, force, balls, drag, follow):
        lock = self.lock
        pin = lock.pin
        base = lock.keys[:, :3] @ rot.T + move
        p = base.copy()
        if self.prev is not None:
            old = self.prev[pin:]
            p[pin:] = old + self.velocity[pin:] * drag + (base[pin:] - old) * follow + force
            project(p, self.lengths, pin)
        if len(balls):
            if self.basis is None:
                param = np.r_[0.0, self.lengths.cumsum()]
                self.basis = smooth_path(param, np.eye(len(p)), lock.steps)[0]
                self.basis[: (pin - 1) * lock.steps + 1] = 0.0
            target = lock.center @ rot.T + move
            for _ in range(24):
                center = target + self.basis @ (p - base)
                if not separate(p, pin, self.radii, balls, center, self.basis):
                    break
                project(p, self.lengths, pin)
        if self.prev is not None:
            self.velocity = p - self.prev
        self.prev = p
        c, rings, safe = bend(lock, p, rot, base)
        clearance = min((float(gaps(c, self.radii, b)[0].min()) for b in balls), default=None)
        upper = (pin - 1) * lock.steps + 1
        exact = lock.rings[:upper] @ rot.T + move
        ref = np.linalg.norm(np.diff(p, axis=0), axis=1)
        stats = dict(
            固定段峰差mm=float(abs(rings[:upper] - exact).max()),
            控制段长峰差mm=float(abs(ref - self.lengths).max()),
            束尖滞后mm=float(np.linalg.norm(base[-1] - p[-1])),
            最小推进mm=safe,
            包络余隙mm=clearance,
        )
        return rings.reshape(-1, 3), stats


def inputs(raw):
    check(type(raw) is dict and set(raw) <= {"旋心mm", "保速", "跟随", "帧"}, "动态设置字段错误")
    center = np.array(vec(raw.get("旋心mm", [0, 0, 0]), 3, 1e5, "旋心mm"))
    drag = number(raw.get("保速", 0.56), 0.0, 0.96, "保速")
    follow = number(raw.get("跟随", 0.43), 0.01, 1.0, "跟随")
    keys = raw.get("帧")
    check(type(keys) is list and 2 <= len(keys) <= 480, "动态需要 2–480 帧")
    rows = []
    for key in keys:
        check(type(key) is dict and set(key) <= {"旋转度", "位移mm", "外力步移mm", "障碍球"}, "帧字段错误")

        def pull(name):
            return np.array(vec(key.get(name, [0, 0, 0]), 3, 1e5, name))

        rot = matrices(pull("旋转度"))
        move = pull("位移mm") + center - rot @ center
        balls = key.get("障碍球", [])
        check(type(balls) is list and len(balls) <= 32, "每帧最多 32 个障碍球")
        balls = np.array([vec(b, 4, 1e5, "障碍球") for b in balls]).reshape(-1, 4)
        check((balls[:, 3] > 0).all(), "球半径须为正")
        rows.append((rot, move, pull("外力步移mm"), balls, drag, follow))
    check(not np.any(rows[0][2]), "首帧为初始帧，请从第二帧给外力")
    return rows


def simulate(layers, raw):
    keys = inputs(raw)
    parts = [t for group in layers.values() for t in group]
    check(
        sum(len(t.points) for t in parts) * len(keys) <= 12_000_000,
        "动态超过 1200 万点帧，请简化引导或分层试验",
    )
    chains = {t.name: Chain(t) for t in parts}
    results = {k: [] for k in layers}
    table = []
    for i, args in enumerate(keys, 1):
        values = []
        for name, group in layers.items():
            frames = []
            for lock in group:
                try:
                    points, stats = chains[lock.name].step(*args)
                except ValueError as e:
                    raise ValueError(f"第 {i} 帧 {lock.name} · {e}") from e
                check(
                    stats["包络余隙mm"] is None or stats["包络余隙mm"] >= -1e-7,
                    f"第 {i} 帧 {lock.name} 与障碍球包络重叠 {stats['包络余隙mm']} mm",
                )
                frames.append(points)
                values.append(stats)
            results[name].append(np.vstack(frames))
        table.append(reduce_stats(values))
    return results, dict(帧数=len(keys), **reduce_stats(table), 逐帧=table)


def reduce_stats(entries):
    out = {}
    for name in entries[0]:
        vals = [s[name] for s in entries if s[name] is not None]
        method = min if name in ("最小推进mm", "包络余隙mm") else max
        out[name] = round(method(vals), 10) if vals else None
    return out
