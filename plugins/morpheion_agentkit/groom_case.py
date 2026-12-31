# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Ribbon, underlay and a thin satellite. The satellite follows the same field as its host."""

MAIN = "弧束"
FINE = "伴丝"
BACK = "衬片"


def example():
    group = dict(
        名称="中段提起",
        主束=["青弧"],
        随束=["金线"],
        测轴=[0, 0, 1],
        方向=[0, 1, 0],
        位移mm=[[-200, 0], [-169, 0], [-129, 14], [-102, 19], [-72, 14], [-31, 0], [0, 0]],
        收幅=[[-200, 0, 0.58], [-172, 0, 0.69], [-129, 0, 1.0], [-20, 0, 1.0]],
    )
    return dict(
        对象=[MAIN, FINE],
        配方=dict(
            名称="分开双层",
            组=[group],
            限移mm=21.0,
            主伸缩范围=[0.38, 1.86],
            层次=[
                dict(
                    名称="背向透出",
                    前束="青弧",
                    后层=[BACK],
                    方向=[0, 1, 0],
                    环段=[2, 38],
                    命中下限=36,
                    遮挡上限=0,
                )
            ],
        ),
    )


def along():
    doc = example()
    group = doc["配方"]["组"][0]
    doc["配方"]["名称"] = "弧长截面"
    doc["配方"]["层次"].append(
        dict(
            名称="同层相邻束",
            前束="青弧",
            后层=[MAIN],
            后束={MAIN: ["边线"]},
            方向=[0, 1, 0],
            遮挡上限=0,
            夹露上限=0,
        )
    )
    doc["配方"]["组"] = [
        dict(
            名称="转向与渐收",
            主束=group["主束"],
            随束=group["随束"],
            随束半径mm=7,
            对位={"金线": [[0, 0], [1, 1]]},
            沿束=[
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                [0.146, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                [0.35, 1.0, 14.0, 0.0, 1.0, 1.12, 4.0],
                [0.51, 1.6, 19.0, 0.8, 0.98, 0.96, 7.0],
                [0.66, 0.6, 14.0, 0.3, 0.96, 1.0, 4.0],
                [0.86, 0.0, 0.0, 0.0, 0.67, 0.83, -3.0],
                [1.0, -1.8, 0.0, -1.1, 0.58, 0.65, -5.0],
            ],
        )
    ]
    return doc


def paths():
    a = [0, 1, 4, 7, 2, -6, -7, 0, 5, 3, 0]
    b = [9, 9, 6, 1, -6, -9, -5, 1.5, 6, 8, 10]

    def path(k, l, offset, rise, width, depth):
        return dict(
            名称=k,
            层=l,
            固定点=2,
            分段=4,
            横点=16,
            宽向=[1.0, 0.0, 0.0],
            路径=[
                [x + offset, y + rise, -20 * i, width, depth, 0.0]
                for i, (x, y) in enumerate(zip(a, b, strict=True))
            ],
        )

    return {
        "束组": [
            path("青弧", MAIN, 0.0, 0.0, 25.0, 4.0),
            path("边线", MAIN, 48.0, 0.0, 6.0, 2.0),
            path("金线", FINE, 4.0, 2.5, 1.2, 0.6),
            dict(
                名称="底面",
                层=BACK,
                横点=8,
                宽向=[1, 0, 0],
                类型="片",
                路径=[[0, 0, 4, 74, 0.0, 0.0], [0, 0, -96, 74, 0.0, 0.0], [0, 0, -204, 74, 0.0, 0.0]],
            ),
        ]
    }


def build(c):
    from .lock_mesh import build as create
    from .locks import describe

    result = create(c, describe(paths()))
    for k, (o, g) in result.items():
        o.name = k
        o.color = {
            MAIN: (0.06, 0.6, 0.66, 1.0),
            FINE: (1.0, 0.51, 0.06, 1.0),
            BACK: (0.22, 0.18, 0.4, 1.0),
        }[k]
        o.select_set(k != BACK)
    c.view_layer.objects.active = result[MAIN][0]
    c.scene.frame_set(1)
    return [result[k][0] for k in (MAIN, FINE)]
