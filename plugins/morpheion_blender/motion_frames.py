# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Native animation reference. XYZ channels use degrees, bone quaternions use the shorter arc."""

import numpy as np

from .core import check


def quaternion(angles):
    x, y, z = np.radians(angles) * 0.5
    a, b, c = np.cos([x, y, z])
    i, j, k = np.sin([x, y, z])
    return np.array(
        (a * b * c + i * j * k, i * b * c - a * j * k, a * j * c + i * b * k, a * b * k - i * j * c)
    )


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        )
    )


def between(a, b, t):
    u, v = quaternion(a), quaternion(b)
    if u @ v < 0:
        v = -v
    return rotation((1.0 - t) * u + t * v)


def at(binding, frame, gap):
    check(
        type(gap) is int
        and 1 <= gap <= 48
        and type(frame) is int
        and 1 <= frame <= len(binding.poses) * gap + 1,
        "动画帧号或帧距有误",
    )
    n, j = divmod(frame - 1, gap)
    poses = binding.poses
    _, r0, b0, _ = poses[n % len(poses)]
    _, r1, b1, _ = poses[(n + 1) % len(poses)]
    w0, t0 = binding.cases[r0]
    w1, t1 = binding.cases[r1]
    u = j / gap
    t = u * u * (3.0 - 2.0 * u)
    zero = np.zeros(3)
    values = {k: (1 - t) * w0.get(k, 0) + t * w1.get(k, 0) for k in sorted(set(w0) | set(w1))}
    turns = {
        k: (1 - t) * np.array(t0.get(k, zero)) + t * np.array(t1.get(k, zero))
        for k in sorted(set(t0) | set(t1))
    }
    bones = {k: between(b0.get(k, zero), b1.get(k, zero), t) for k in sorted(set(b0) | set(b1))}
    return values, turns, bones
