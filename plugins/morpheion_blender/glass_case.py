# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A shared metal sphere, a folded sheet and a curved hollow leaf."""


def brushes():
    from . import band_case, paint_case

    samples = band_case.example()["试片"]
    return paint_case.programs(
        dict(
            试片={
                "金属": dict(样式="金属"),
                "褶布": dict(samples["下缘褶布"], 不透明度=1.0, 样式="织物"),
                "弯片": samples["沿轴弯片"],
            }
        )
    )


def example():
    return dict(
        对象="弯片",
        配方=dict(
            名称="透光对照",
            调整=[
                dict(
                    材质=["弯片"],
                    修改=dict(
                        不透明度=0.36,
                        透光=dict(类型="薄玻璃", 粗糙=0.25, 折射率=1.4, 梢透=0.18, 玻璃量=0.2, 雾面=0.16),
                    ),
                ),
                dict(
                    材质=["褶布"],
                    修改=dict(
                        不透明度=0.28,
                        透光=dict(
                            类型="纱",
                            加密轴="静止高度",
                            加密=[0.48, 0.78, 0.96],
                            丝量=0.41,
                            收边=[0.02, 0.165, 0.58],
                            镶边=0.82,
                            绣线=0.84,
                            起伏=0.175,
                        ),
                    ),
                ),
            ],
        ),
    )


def card(c):
    import bpy

    # A uniform unlit card is a transmission reference, independently of scene lights.
    mesh = bpy.data.meshes.new("透光底板")
    mesh.from_pydata(
        [(-0.8, 0.3, -0.45), (0.8, 0.3, -0.45), (0.8, 0.3, 0.45), (-0.8, 0.3, 0.45)], [], [(0, 1, 2, 3)]
    )
    mesh.update()
    obj = bpy.data.objects.new("透光底板", mesh)
    c.scene.collection.objects.link(obj)
    m = bpy.data.materials.new("可变灰底")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    light = t.nodes.new("ShaderNodeEmission")
    light.name = "校准"
    light.inputs["Strength"].default_value = 0.025
    t.links.new(light.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    obj.data.materials.append(m)
    return light.inputs["Strength"]
