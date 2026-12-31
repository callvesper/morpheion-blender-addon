# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Create a native camera card with a calibrated gradient and optional atmospheric details."""

import bpy

from .core import check
from .paint_graph import Graph
from .paint_native import TAG
from .swatch import color


def star(g, uv, freq, density):
    node = g.new("TexVoronoi", uv, None, freq, voronoi_dimensions="2D", feature="F1")
    r = node.outputs["Distance"]
    seed = g.split(node.outputs["Color"])[0]
    s = g.smooth(seed, density, 1.0)
    core = g.smooth(r, 0.053, 0.006)
    halo = g.pow(g.smooth(r, 0.20, 0.006), 3.0)
    return g.mul(s, g.add(g.mul(2.6, core), g.mul(0.58, halo)))


def framing(g, u, v):
    # Repeated narrow window ribs and a reflected pool of light.
    slot = g.fn("FRACT", g.scale(u, 5.0, -0.01))
    x = g.ab(g.sub(slot, 0.5))
    y = g.sub(v, 0.50)
    outer = g.smooth(x, 0.29, 0.474)
    dist = g.fn("SQRT", g.add(g.sq(g.scale(x, 0.52, 0.102)), g.sq(g.fn("MAXIMUM", 0.0, y))))
    ring = g.smooth(g.ab(g.sub(dist, 0.32)), 0.027, 0.002)
    tracery = g.mul(g.smooth(x, 0.402, 0.443), g.smooth(x, 0.50, 0.438))
    pool = g.mul(g.smooth(v, 0.34, 0.02), g.scale(g.wave(g.mul(u, 11.7)), 0.14, 0.35))
    rays = g.mul(
        g.smooth(v, 0.05, 0.72), g.scale(g.wave(g.add(g.mul(u, 16.0), g.mul(v, 3.25))), 0.08, 0.16)
    )
    wire = g.add(g.mul(ring, 0.82), g.mul(tracery, 0.49))
    return g.add(g.mul(outer, 0.14), g.mul(wire, g.smooth(v, 0.10, 0.52)), pool, rays)


def sky(name):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
        mat[TAG] = "morpheion_agentkit.photo.1"
        tree = mat.node_tree
        tree.nodes.clear()
        g = Graph(tree)
        uv = g.new("TexCoord").outputs["UV"]
        u, v, _ = g.split(uv)
        aspect = g.value("画幅宽高比", 1.0)
        x = g.mul(g.sub(u, g.value("中心横", 0.5)), aspect)
        # The same radius in both axes, regardless of sensor fit or image shape.
        sky_uv = g.xyz(g.scale(g.sub(u, 0.5), aspect, 0.5), v, 0.0)
        y = g.sub(v, g.value("中心纵", 0.61))
        edge = g.smooth(g.fn("SQRT", g.add(g.sq(x), g.sq(y))), g.value("渐变", 0.63), 0.0)
        low = g.tone("底色", "#161329")
        mid = g.tone("亮色", "#63527e")
        base = g.mix(low, mid, edge)
        grain = g.noise(sky_uv, 4.72, 3.1, 0.58)
        haze = g.scale(grain, 0.50, 0.75)
        ribs = g.mul(g.value("框光", 0.18), haze, framing(g, u, v))
        base = g.light(base, mid, ribs)
        veil = g.mul(
            g.value("星点", 0.5),
            g.add(star(g, sky_uv, 19.0, 0.68), g.mul(0.39, star(g, sky_uv, 47.0, 0.75))),
        )
        col = g.vec("ADD", base, g.tint((1.0, 0.78, 1.0), veil))
        glow = g.new("Emission", col, 1.0).outputs[0]
        g.new("OutputMaterial", glow)
        g.layout()
        return mat
    except Exception:
        bpy.data.materials.remove(mat)
        raise


def set_sky(mat, spec, aspect):
    nodes = mat.node_tree.nodes
    nodes["画幅宽高比"].outputs[0].default_value = aspect
    for k in ("底色", "亮色"):
        nodes[k].outputs[0].default_value = (*color(spec[k]), 1.0)
    for k in ("星点", "渐变", "框光"):
        nodes[k].outputs[0].default_value = spec[k]
    for k, x in zip(("中心横", "中心纵"), spec["中心"], strict=True):
        nodes[k].outputs[0].default_value = x
    mat.diffuse_color = (*color(spec["底色"]), 1.0)


def compositor(scene, source, pane):
    scene.use_nodes = True
    tree = scene.node_tree
    check(tree is not None and tree != source.node_tree, "摄影场景需要独立合成器")
    tree.nodes.clear()
    raw = tree.nodes.new("CompositorNodeRLayers")
    raw.scene = scene
    raw.layer = pane
    raw.location = (-340, 80)
    glow = tree.nodes.new("CompositorNodeGlare")
    glow.glare_type = "FOG_GLOW"
    glow.quality = "HIGH"
    glow.name = "漫射辉光"
    glow.inputs["Threshold"].default_value = 0.79
    glow.inputs["Size"].default_value = 0.70
    glow.inputs["Smoothness"].default_value = 0.28
    glow.inputs["Strength"].default_value = 0.0
    glow.location = (-55, 80)
    dest = tree.nodes.new("CompositorNodeComposite")
    dest.location = (205, 80)
    tree.links.new(raw.outputs["Image"], glow.inputs["Image"])
    tree.links.new(glow.outputs["Image"], dest.inputs["Image"])
