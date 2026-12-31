# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Build a native, independently editable surface without changing the mesh."""

import bpy
import numpy as np

from .core import check
from .paint_graph import Graph
from .paint_layers import finish
from .pigment import recipe
from .routes import canonical, number
from .swatch import color

TAG = "造型台配色"
OWNER = "morpheion_agentkit.pigment.1"


def rest_bounds(obj, unit):
    mesh = obj.data
    check(mesh.texco_mesh is None, "自定义纹理参考网格请先转换为本体纹理空间")
    number(unit, 0.000001, 1.0e8, "毫米单位")
    center = np.array(mesh.texspace_location) * unit
    half = np.array(mesh.texspace_size) * unit
    check(np.isfinite(center).all() and np.isfinite(half).all() and np.all(half > 0.0), "纹理边界无效")
    return [(center - half).tolist(), (half * 2).tolist()]


def build(label, spec, bounds=None):
    cfg = recipe(spec)
    check(bool(bounds) == bool(cfg["色层"] or cfg["样式"] == "虹膜"), "随形配色需明确的静止纹理空间")
    mat = bpy.data.materials.new("配色 · " + label)
    try:
        mat.use_nodes = True
        mat.node_tree.nodes.clear()
        mat.diffuse_color = (*color(cfg["基色"]), cfg["不透明度"])
        mat.roughness = 0.33 if cfg["样式"] in ("金属", "晶片", "珠玉") else 0.55
        mat.metallic = 0.76 if cfg["样式"] == "金属" else 0.0
        blended = cfg["透明方式"] == "混合"
        mat.surface_render_method = "BLENDED" if blended else "DITHERED"
        if blended:
            mat.use_transparency_overlap = cfg.get("透光", {}).get("合成") == "叠显"
        if cfg["不透明度"] < 1.0 or any(cfg.get("根梢", {}).get(k, 0.0) for k in ("根透", "梢透", "边透")):
            mat.use_transparent_shadow = True
        graph = Graph(mat.node_tree)
        finish(graph, cfg, bounds)
        mat[TAG] = canonical(dict(生成器=OWNER, 名称=label, 材料=cfg, 边界=bounds))
        return mat
    except Exception:
        if not mat.users:
            bpy.data.materials.remove(mat)
        raise


def follow_lid(material, eye, controller, blink_path):
    """Animate a private final material, outside of reversible swatch sessions.
    The eye rotates about its own centre in XYZ. Lash and crease keys can share
    the same blink source, without modifying their existing drivers here.
    """
    tree = material.node_tree
    labels = ["转视" + key for key in "XYZ"] + ["睑影闭合"]
    check(
        eye.rotation_mode == "XYZ"
        and material.users <= 1
        and TAG in material
        and tree
        and not tree.animation_data
        and all(key in tree.nodes for key in labels),
        "需要独立的睑影材质、XYZ 眼球和未绑定的节点",
    )
    number(controller.path_resolve(blink_path), 0, 1, "闭合量")
    try:
        for i, key in enumerate(labels):
            driver = tree.nodes[key].outputs[0].driver_add("default_value").driver
            driver.type = "AVERAGE"
            target = driver.variables.new().targets[0]
            obj, path = (
                (eye, f"rotation_euler[{i}]") if i < 3 else (controller, blink_path)
            )
            target.id_type = obj.id_type
            target.id = obj
            target.data_path = path
    except Exception:
        tree.animation_data_clear()
        raise
