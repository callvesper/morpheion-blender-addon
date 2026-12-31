# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""正面局部坐标。D 从髋中心向下，X 距中线，所有长度同单位。"""

from .guide import require, number
from math import cos, sin, pi


class Bridge:
    def __init__(self, p):
        require(
            isinstance(p, dict)
            and set(p) == set("顶点 曲率 桥深 平底半宽 边缘落差 转角宽 转角高".split())
            and all(number(v) for v in p.values()),
            "桥面预制字段或数值无效",
        )
        self.h, self.k, self.d, self.w, self.s, self.r, self.t = (
            p[n] for n in "顶点 曲率 桥深 平底半宽 边缘落差 转角宽 转角高".split()
        )
        require(
            self.d > self.h
            and min(self.k, self.w, self.r, self.t) > 0
            and abs(self.s) < self.t,
            "桥面范围无效",
        )

    def crease(self, x):
        return self.h - self.k * x * x

    def corner(self, u):
        require(0 <= u <= 1, "转角参数须在 0 至 1")
        return self.w + self.r * sin(u * pi / 2), self.d + self.s + self.t * (
            1 - cos(u * pi / 2)
        )

    def base(self, x):
        require(0 <= abs(x) <= self.w, "超出平底")
        return self.d + self.s * (1 - cos(pi * x / self.w)) / 2

    def sample(self, width):
        require(number(width) and width > 0, "需要正数半幅")
        right = [[self.w * i / 32, self.base(self.w * i / 32)] for i in range(33)] + [
            list(self.corner(i / 32)) for i in range(1, 33)
        ]
        return dict(
            髋前=[
                [width * i / 64, self.crease(width * i / 64)] for i in range(-64, 65)
            ],
            桥面=[[-x, d] for x, d in right[:0:-1]] + right,
        )
