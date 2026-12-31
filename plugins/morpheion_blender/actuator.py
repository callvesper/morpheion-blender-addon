# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Blender side of portable pose programs. Only numeric targets, no script drivers."""

import numpy as np
from .core import check
from .live import array


PREFIX = "控制_"


def install(group, program, centers, edits):
    from .workbench import fingerprint

    parent = group.parts[program["主件"]]
    local = {k: np.asarray(v, float) for k, v in program.get("局部原点", {}).items()}
    local.update(centers)
    for target in edits:
        key = PREFIX + target
        check(key not in parent, "控制项已存在")
        parent[key] = 0.0
        parent.id_properties_ui(key).update(min=0.0, max=1.0, default=0.0, description=target)
    terms = [(k, (k,), None, v) for k, v in edits.items()]
    terms.extend((f"弧线 · {i + 1}", *row) for i, row in enumerate(edits.curves))
    for name, ob in group.parts.items():
        check(
            not ob.data.shape_keys and not ob.modifiers and not ob.children,
            "只能在新建的无修饰直建件装入控制",
        )
        xyz = array(ob.data.vertices, "co", 3).astype(float)
        if name in local:
            pivot = local[name] / group.unit
            xyz -= pivot
            ob.data.vertices.foreach_set("co", xyz.astype("f").ravel())
            ob.location = tuple(pivot)
            ob.rotation_mode = "XYZ"
            ob.data.update()
        for target, inputs, poly, changes in terms:
            if name not in changes:
                continue
            if not ob.data.shape_keys:
                ob.shape_key_add(name="基础", from_mix=False)
            k = ob.shape_key_add(name=target, from_mix=False)
            ids, delta = changes[name]
            vector = xyz.copy()
            vector[ids] += delta / group.unit
            k.data.foreach_set("co", vector.astype("f").ravel())
            if poly:
                k.slider_min = -1.0
            curve = k.driver_add("value")
            driver = curve.driver
            driver.type = "AVERAGE"
            for j, source in enumerate(inputs):
                var = driver.variables.new()
                var.name = f"v{j}"
                var.type = "SINGLE_PROP"
                var.targets[0].id = parent
                var.targets[0].data_path = '["' + PREFIX + source + '"]'
            if poly:
                for previous in list(curve.modifiers):
                    curve.modifiers.remove(previous)
                modifier = curve.modifiers.new(type="GENERATOR")
                modifier.mode = "POLYNOMIAL"
                modifier.poly_order = len(poly) - 1
                modifier.coefficients = poly
        ob["控制样件"] = True
        ob["放样网格指纹"] = fingerprint(ob.data)
        ob.data.update()


def apply(c, parts, master, controls, angles, values, rotation):
    obj = parts[master]
    for key in controls:
        obj[PREFIX + key] = float(values.get(key, 0))
    for k in angles:
        parts[k].rotation_euler = np.deg2rad(rotation.get(k, [0, 0, 0])).tolist()
    obj.update_tag(refresh={"OBJECT"})
    c.view_layer.update()


def reset(c, parts, master, controls, angles):
    apply(c, parts, master, controls, angles, {}, {})
