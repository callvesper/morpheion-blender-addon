# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A compact, clickable in-view history, tool palette and world-size cursor."""

import math
import bpy
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from .micro import MODES

TOOLS = ("拖动",) + MODES
NUMBERS = ("ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE")
WHITE = (0.92, 0.95, 0.98, 1.0)
MUTED = (0.63, 0.7, 0.76, 1.0)
MINT = (0.27, 0.9, 0.75, 1.0)
DARK = (0.065, 0.084, 0.106, 0.95)
ACTIVE = (0.13, 0.35, 0.34, 1.0)
AMBER = (1.0, 0.72, 0.38, 1.0)
GHOST = (0.15, 0.18, 0.22, 0.98)


def name(entry):
    row = entry["row"]
    return "联解" if "联解笔" in entry["pen"] else row.get("精修", "推拉")


def layout(op):
    area = op.area
    space = area.spaces.active
    margin = next((r.width for r in area.regions if r.type == "UI"), 0) if space.show_region_ui else 0
    left = next((r.width for r in area.regions if r.type == "TOOLS"), 0) if space.show_region_toolbar else 0
    width = min(760, max(120, op.region.width - margin - left - 32))
    start = left + 16 + (op.region.width - margin - left - 32 - width) // 2
    steps = op.stack.past + op.stack.future[::-1]
    labels = ["原面"] + [name(item) for item in steps]
    scale = min(1.0, width / 560)
    cols = max(1, min(len(labels), int((width - 20) / max(36, 62 * scale))))
    rows = math.ceil(len(labels) / cols)
    size = (width - 20) / cols
    groups = []
    for i, label in enumerate(labels):
        x = start + 10 + (i % cols) * size
        y = 24 + 26 * (rows - 1 - i // cols)
        groups.append(("step", i, x, y, size - 3, 23, f"{i} {label}" if i else label))
    y = 26 + 26 * rows
    w = (width - 20) / len(TOOLS)
    for i, label in enumerate(TOOLS):
        groups.append(
            ("tool", i, start + 10 + i * w, y, w - 3, 26, f"{i + 1}  {label}" if w >= 68 else label)
        )
    return start, width, y + 30, groups


def hit(op, xy):
    x, y = xy
    left, width, top, groups = layout(op)
    for kind, i, a, b, w, h, _ in groups:
        if a <= x < a + w and b <= y < b + h:
            return kind, i
    if left <= x <= left + width and 14 <= y <= top + 35:
        return "panel", 0
    return None


def info(op):
    if op.notice:
        return op.notice
    if op.base_view:
        return "原面 · B 返回试形"
    if not op.stack.past:
        return "左拖塑形  ·  Shift 圈选  ·  Ctrl 保护  ·  F 放大"
    row = op.stack.past[-1]["row"]
    state = row.get("复查", {})
    flag = state.get("提示", [])
    if flag:
        return "复查  " + " / ".join(flag)
    return (
        f"峰移 {row['峰移mm']:.4f} mm   折角差 {row['折角差度']:.2f}°   "
        f"轮廓 {state['轮廓差mm']:.4f} mm   净扫量 {state['净扫量mm3']:+.4f} mm³"
    )


def draw(op):
    c = bpy.context
    if c.area != op.area or c.region != op.region:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    old = gpu.state.blend_get()

    def shape(points, style, col):
        shader.bind()
        shader.uniform_float("color", col)
        batch_for_shader(shader, style, {"pos": points}).draw(shader)

    def box(x, y, w, h, color):
        r = min(5.0, w / 3, h / 3)
        points = []
        for i, (cx, cy) in enumerate(
            ((x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r), (x + w - r, y + r))
        ):
            for j in range(5):
                t = (i + j / 4) * math.pi / 2
                points.append((cx + r * math.cos(t), cy + r * math.sin(t)))
        shape(points, "TRI_FAN", color)

    def text(x, y, s, col=WHITE, size=13, width=None, align=False):
        blf.size(0, size)
        if width is not None:
            while s and blf.dimensions(0, s)[0] > width:
                s = s[:-1]
        if align:
            x += (width - blf.dimensions(0, s)[0]) / 2
        blf.color(0, *col)
        blf.position(0, round(x), round(y), 0)
        blf.draw(0, s)

    try:
        gpu.state.blend_set("ALPHA")
        if op.cursor and not op.base_view:
            x, y, r = op.cursor
            ring_color = AMBER if op.mode == "pins" else MINT
            for radius, color in (
                (r + 1, (0.0, 0.0, 0.0, 0.6)),
                (r, ring_color),
                (r * op.strength, (1.0, 1.0, 1.0, 0.48)),
            ):
                if radius < 1 or (radius == r and color != ring_color):
                    continue
                pts = [
                    (x + radius * math.cos(i * math.pi / 64), y + radius * math.sin(i * math.pi / 64))
                    for i in range(129)
                ]
                shape(pts, "LINE_STRIP", color)
            shape([(x - 4, y), (x + 4, y), (x, y - 4), (x, y + 4)], "LINES", ring_color)
        left, width, top, groups = layout(op)
        box(left, 14, width, top + 21, DARK)
        for kind, i, x, y, w, h, label in groups:
            active = i == (op.tool if kind == "tool" else len(op.stack.past))
            future = kind == "step" and i > len(op.stack.past)
            if active or kind == "tool":
                box(x, y, w, h, ACTIVE if active else GHOST)
            text(x, y + 7, label, MINT if active else MUTED if future else WHITE, 12, w, True)
        text(left + 12, top + 11, f"{op.radius:.2f} mm   {op.strength:.0%}", MINT, 14)
        text(left + 155, top + 11, info(op), AMBER if op.notice else WHITE, 13, max(0, width - 174))
    finally:
        gpu.state.blend_set(old)
