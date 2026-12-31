# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A small cross-material adjustment. The underlying palette uses the standard independent specimens."""

from .paint_case import example as base


def example():
    return dict(
        对象="柔光",
        配方=dict(
            名称="绒光",
            调整=[
                dict(
                    材质=["发丝"],
                    修改=dict(基色="#b97851", 丝光=dict(强度=0.34, 压纹=0.37), 光阶=dict(反光=0.22)),
                ),
                dict(
                    材质=["柔光"],
                    修改=dict(
                        暗色="#753863",
                        光阶=dict(分界=0.41, 描边=0.15),
                        色层={"雾点": dict(色号="#be483d", 浓度=0.78)},
                    ),
                ),
                dict(材质=["虹膜"], 修改=dict(眼球=dict(瞳色="#174555", 眼白="#edffff"))),
                dict(材质=["金属", "珠玉"], 修改=dict(纹色="#bfe7fb", 明度=1.18)),
            ],
        ),
    )


def accent():
    return dict(
        对象="虹膜",
        配方=dict(
            名称="星瓣与染梢",
            调整=[
                dict(
                    材质=["虹膜"],
                    修改=dict(
                        基色="#ac7ae8",
                        暗色="#40287c",
                        纹色="#f2a7ff",
                        虹彩=dict(瓣数=12, 上影=0.7, 瓣纹=0.93, 下光=1.05, 光弧=0.5),
                        眼球=dict(瞳色="#2f1841"),
                    ),
                ),
                dict(
                    材质=["发丝"],
                    修改=dict(
                        根梢=dict(
                            根色="#4c347a",
                            根长=0.43,
                            根染=0.89,
                            根透=0.18,
                            梢透=0.78,
                            边透=0.16,
                            散丝=0.68,
                            股数=11,
                        ),
                        基色="#dbbce2",
                        丝光=dict(强度=0.87),
                    ),
                ),
                dict(材质=["花瓣"], 修改=dict(基色="#e3c9ff", 纹色="#a588ff", 明度=1.06)),
            ],
        ),
    )


def sample():
    return base()
