# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""An on-screen target and scale bar for the measured, local overlay."""

import blf
import gpu
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector


def draw(c, state, palette):
    layer = c.window_manager.morpheion_agentkit_review.layer
    if layer == "原面" or min(c.region.width, c.region.height) < 160:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    def shape(points, color):
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, "TRI_FAN", {"pos": points}).draw(shader)

    def box(x, y, w, h, color):
        shape([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color)

    def text(x, y, s, size, col):
        blf.size(0, size)
        blf.color(0, *col)
        blf.position(0, round(x), round(y), 0)
        blf.draw(0, s)

    bg = (0.021, 0.029, 0.045, 0.94)
    white = (0.96, 0.97, 1.0, 1.0)
    old = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        mark = location_3d_to_region_2d(c.region, c.region_data, Vector(state["center"]))
        if mark is not None:
            # Fixed screen-space brackets identify the actual peak, even on grazing views.
            x, y = mark
            for a in (-1, 1):
                for b in (-1, 1):
                    for half, color in ((2, bg), (1, white)):
                        box(x + a * 13 - half, y + b * 13 - half, 2 * half, 2 * half - b * 7, color)
                        box(x + a * 13 - half, y + b * 13 - half, 2 * half - a * 7, 2 * half, color)
        margin = (
            next((r.width for r in c.area.regions if r.type == "UI"), 0) if c.space_data.show_region_ui else 0
        )
        left = (
            next((r.width for r in c.area.regions if r.type == "TOOLS"), 0)
            if c.space_data.show_region_toolbar
            else 0
        )
        available = c.region.width - left - margin - 40
        if available < 245:
            return
        x = left + 18
        y = 26
        w = min(286, available)
        data = state["raw"]
        title = data["档位"] + "  /  " + data["项目"] + "峰位"
        blf.size(0, 13)
        while title and blf.dimensions(0, title)[0] > w - 26:
            title = title[:-1]
        heat = layer in ("法向", "形差", "映射")
        box(x, y, w, 82 if heat else 56, bg)
        text(x + 13, y + (55 if heat else 32), title, 13, white)
        if not heat:
            tone = (1.0, 0.5, 0.16, 1) if layer == "原线" else (0.07, 0.86, 1.0, 1)
            text(x + 13, y + 11, layer + "   " + str(len(state["data"][layer][1])) + " 条边", 13, tone)
            return
        peak = data["窗内峰值"][layer]
        name = layer + "    0"
        label = f"{peak:.6g}" + ("°" if layer == "法向" else " mm")
        text(x + 13, y + 10, name, 12, white)
        text(x + w - 14 - blf.dimensions(0, label)[0], y + 10, label, 12, white)
        width = w - 26
        base = x + 13
        stops = np.linspace(0, 1, 4)
        colors = palette(stops if peak else np.zeros_like(stops))
        smooth = gpu.shader.from_builtin("SMOOTH_COLOR")
        pts = [(base + width * t, y + h) for t in stops for h in (32, 42)]
        smooth.bind()
        batch_for_shader(smooth, "TRI_STRIP", {"pos": pts, "color": np.repeat(colors, 2, axis=0)}).draw(
            smooth
        )
    finally:
        gpu.state.blend_set(old)
