# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Three pieces use one shared palette, deliberately in a different order."""

ORDER = {
    "左珠": ["翠釉", "铜环", "雾玉"],
    "中珠": ["雾玉", "翠釉", "铜环"],
    "右珠": ["铜环", "雾玉", "翠釉"],
}


def example():
    return dict(
        对象="中珠",
        配方=dict(
            名称="分色对照",
            调整=[
                dict(
                    材质=["翠釉"],
                    分槽=dict(另名="朱釉", 槽位=[["中珠", 1], ["右珠", 2]]),
                    修改=dict(基色="#da7168", 暗色="#632638", 纹色="#ffeca3"),
                ),
                dict(
                    材质=["铜环"],
                    分槽=dict(另名="银环", 槽位=[["右珠", 0]]),
                    修改=dict(基色="#b2c2ef", 暗色="#46517c", 纹色="#dfedff", 高光色="#f5fffe"),
                ),
            ],
        ),
    )


def brushes():
    from .paint_case import programs

    return programs(dict(试片={k: dict(样式="金属") for k in ORDER}))


def create(c):
    import bpy
    import numpy as np

    from . import paint_bind as paint
    from . import paint_case as mat

    ob = mat.build(c, brushes())
    table = dict(
        材质={
            "翠釉": dict(样式="珠玉"),
            "铜环": dict(样式="金属"),
            "雾玉": dict(样式="柔光", 基色="#cdd9ea", 暗色="#5a759b"),
        },
        指派=[],
    )
    for name, slots in ORDER.items():
        obj = c.scene.objects[name]
        mesh = obj.data
        for i, key in enumerate(slots):
            if i:
                mesh.materials.append(bpy.data.materials[mat.MASTER])
            table["指派"].append(dict(对象=name, 槽=i, 原材质=mat.MASTER, 使用=key))
        coords = np.empty(len(mesh.polygons) * 3, dtype="f")
        mesh.polygons.foreach_get("center", coords)
        z = coords.reshape(-1, 3)[:, 2] * c.scene.unit_settings.scale_length * 1000.0
        indices = np.where(
            z > 24, slots.index("翠釉"), np.where(z > -18, slots.index("铜环"), slots.index("雾玉"))
        )
        mesh.polygons.foreach_set("material_index", indices.astype("i"))
        mesh.update()
    c.view_layer.update()
    paint.apply(c, table)
    return ob
