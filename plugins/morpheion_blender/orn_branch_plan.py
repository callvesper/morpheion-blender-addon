# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Validate a single moving material layer, its carrier and the common pivot."""

import numpy as np

from .core import check
from .locks import count, label
from .orn_motion import pendulum
from .orn_mount import hinge
from .ornament import Assembly
from .routes import number, vec


def options(raw, group):
    keys = {"摆动层", "支点mm", "摆长mm", "限摆度", "保速", "收尾帧"}
    check(type(raw) is dict and set(raw) == keys, "摆件需要层、支点、摆长、限角、保速和收尾帧")
    k = label(raw["摆动层"])
    check(k in group.layers and len(group.layers) > 1, "需要一个已有的摆动层和至少一个座层")
    return dict(
        摆动层=k,
        支点mm=vec(raw["支点mm"], 3, 1e5, "支点"),
        摆长mm=number(raw["摆长mm"], 0.01, 2e4, "摆长mm"),
        限摆度=number(raw["限摆度"], 0.0, 86.0, "限摆度"),
        保速=number(raw["保速"], 0.0, 1.0, "保速"),
        收尾帧=count(raw["收尾帧"], 0, 1199, "收尾帧"),
    )


def example():
    p = [68.0, 0.0, 43.0]
    return dict(
        饰组=dict(
            组名="随骨小灯",
            零件=[
                dict(
                    名="扣珠",
                    层="座",
                    形="珠",
                    中心=p,
                    横轴=[3.4, 0.0, 0.0],
                    纵轴=[0.0, 3.4, 0.0],
                    半厚=3.4,
                    材质="铜",
                ),
                dict(
                    名="光环",
                    层="座",
                    形="环",
                    中心=p,
                    横轴=[6.0, 0.0, 0.0],
                    纵轴=[0.0, 0.0, 6.0],
                    管半径=0.68,
                    材质="瓷",
                ),
                dict(
                    名="垂线",
                    层="提灯",
                    形="圆线",
                    路径=[[*p, 0.72], [68.0, 0.0, 9.0, 0.72]],
                    材质="铜",
                    保护点=1,
                ),
                dict(
                    名="灯芯",
                    层="提灯",
                    形="晶石",
                    中心=[68.0, 0.0, 9.0],
                    横轴=[3.1, 0.0, 0.0],
                    纵轴=[0.0, 0.0, 6.4],
                    半厚=2.4,
                    尖角=0.64,
                    材质="琉璃",
                ),
            ],
        ),
        随动=dict(支点mm=p, 摆长mm=34.0, 限摆度=26.0, 保速=0.67, 摆动层="提灯", 收尾帧=5),
        原骨=dict(
            中心mm=[0.0, 0.0, 43.0],
            转轴=[0.0, 0.0, 1.0],
            帧率=24,
            角度=[
                0.0,
                2.0,
                7.0,
                15.0,
                28.0,
                39.0,
                44.0,
                42.0,
                36.0,
                25.0,
                11.0,
                -4.0,
                -18.0,
                -27.0,
                -30.0,
                -28.0,
                -22.0,
                -14.0,
                -7.0,
                -2.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ),
        连接=[["扣珠", "垂线", 0.0], ["垂线", "灯芯", 0.0]],
    )


def parse(spec):
    check(
        type(spec) is dict and set(spec) == {"饰组", "随动", "原骨", "连接"}, "需要饰组、随动、原骨和连接"
    )
    group = Assembly(spec["饰组"])
    cfg = options(spec["随动"], group)
    data = spec["原骨"]
    check(
        type(data) is dict and set(data) == {"中心mm", "转轴", "帧率", "角度"},
        "原骨需要中心、转轴、帧率和逐帧角度",
    )
    fps = count(data["帧率"], 1, 240, "帧率")
    center = np.array(vec(data["中心mm"], 3, 1e5, "中心"))
    axis = np.array(vec(data["转轴"], 3, 1e4, "转轴"))
    check(np.linalg.norm(axis) > 1e-7, "原骨转轴为零")
    turns = data["角度"]
    check(
        type(turns) is list and 2 <= len(turns) <= 1200 and len(turns) * group.n <= 60_000_000,
        "请使用 2–1200 帧，逐帧点总量不超过六千万",
    )
    tracks = np.asarray([hinge(center, axis, number(a, -180.0, 180.0, "角度")) for a in turns])
    check(np.abs(np.diff(turns)).max() < 180.0, "相邻帧旋转应小于 180°")
    _, report = pendulum(
        tracks,
        cfg["支点mm"],
        cfg["摆长mm"],
        damping=cfg["保速"],
        angle=cfg["限摆度"],
        fps=fps,
        settle=cfg["收尾帧"],
    )
    links = spec["连接"]
    check(type(links) is list and len(links) <= 256, "连接需要零件对及公差")
    for row in links:
        check(
            type(row) is list
            and len(row) == 3
            and label(row[0]) in group.parts
            and label(row[1]) in group.parts
            and row[0] != row[1],
            "连接需要两个不同的零件名",
        )
        number(row[2], 0.0, 1e4, "连接半径")
    return group, tracks, cfg, report
