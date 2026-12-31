# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A moving thick curtain and a similarly controlled lining, tested in a paired photo stage."""


def example():
    return dict(
        对象="衣件 · 短帘",
        配方=dict(
            名称="柔衬",
            方式="内面",
            离面mm=1.78,
            材料=dict(样式="织物", 基色="#b67952", 暗色="#602b35"),
            时段=[[1, 17, 2], [8, 9, 4]],
        ),
    )


def cover():
    return dict(
        对象="衣件 · 短帘",
        配方=dict(
            名称="外纱",
            方式="外面",
            离面mm=2.72,
            材料=dict(
                样式="轻纱",
                基色="#bad4f0",
                暗色="#483960",
                不透明度=0.38,
                透光=dict(类型="纱", 镶边=0.68, 绣线=0.82),
            ),
            时段=[[1, 17, 1]],
        ),
    )


def install(c):
    from .hem_case import scene
    from .photo_recipe import example as stage
    from .photo_scene import create

    o = scene(c)
    create(c, stage(width=560.0))
    c.view_layer.objects.active = o
    c.scene.frame_set(3, subframe=0.25)
    return o
