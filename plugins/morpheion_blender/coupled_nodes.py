# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Emit the native arithmetic for a calibrated Pair with explicit radian inputs.

All scene and field ownership stays with the caller. No scene discovery,
Python expressions, object names or character-specific rig conventions.
"""
from math import radians
from . import json_io as json
import numpy as np
from .core import check
from .coupled import activation


def build(name, channels, *, axis=None, unit=.001, signs=(1., 1.)):
    """Create a pure Geometry Nodes group. Inputs are angles, original weights and point fields."""
    import bpy

    activation(channels, [0., 0.])
    check(len(signs) == 2 and all(v in (-1., 1.) for v in signs), "两轴弧度方向应为 ±1")
    check(type(unit) in (int, float) and 0. < unit <= 1000., "需要每毫米场景单位数")
    if axis is not None:
        axis = np.asarray(axis, float)
        check(axis.shape == (3,) and abs(np.linalg.norm(axis)-1.) < 1.e-6, "需单位滑移方向")
    check(type(name) is str and 0 < len(name.encode()) <= 63 and name not in bpy.data.node_groups,
          "节点组名称无效或已存在")
    group = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    nodes = group.nodes
    try:
        def socket(name, kind, side):
            return group.interface.new_socket(name=name, in_out=side, socket_type='NodeSocket' + kind)

        for key in ('Angle A', 'Angle B', 'Weight A', 'Weight B'):
            socket(key, 'Float', 'INPUT')
        for i in range(len(channels)):
            socket(f'Pair {i+1}', 'Vector', 'INPUT')
        for key in ('Weight A', 'Weight B'):
            socket(key, 'Float', 'OUTPUT')
        socket('Slide', 'Vector', 'OUTPUT')
        layers = {}
        levels = {}

        def connect(s, value):
            if isinstance(value, bpy.types.NodeSocket):
                group.links.new(value, s)
            else:
                s.default_value = value

        def place(n, inputs):
            level = max([levels[v.node.name] + 1 for v in inputs.values()
                         if isinstance(v, bpy.types.NodeSocket)] or [0])
            levels[n.name] = level
            pos = layers.get(level, 0)
            n.location = (level * 232., -pos)
            layers[level] = pos + (378 if n.bl_idname == 'ShaderNodeMapRange' else 256)
            for k, v in inputs.items():
                connect(n.inputs[k], v)
            return n

        def math(op, a, b):
            n = nodes.new('ShaderNodeMath')
            n.operation = op
            return place(n, {0: a, 1: b}).outputs[0]

        def vector(op, a, b):
            n = nodes.new('ShaderNodeVectorMath')
            n.operation = op
            return place(n, {0: a, 'Scale' if op == 'SCALE' else 1: b}).outputs[0]

        src = place(nodes.new('NodeGroupInput'), {}).outputs
        ramps = {}
        angles = {}

        def gate(i, interval):
            a, b = interval
            key = (i, float(a), float(b))
            if key not in ramps:
                sign = signs[i] if b > a else -signs[i]
                if (i, sign) not in angles:
                    angles[i, sign] = src[i] if sign > 0 else math('MULTIPLY', src[i], -1.)
                n = nodes.new('ShaderNodeMapRange')
                n.interpolation_type = 'SMOOTHSTEP'
                n.clamp = True
                n.label = f"{'AB'[i]}   {a:g}° → {b:g}°"
                ramps[key] = place(n, {0: angles[i, sign], 1: radians(abs(a)), 2: radians(abs(b)),
                                       3: 0., 4: 1.}).outputs[0]
            return ramps[key]

        remainder = 1.
        total = None
        for i, channel in enumerate(channels):
            strength = None
            for x, y in channel:
                g = math('MULTIPLY', gate(0, x), gate(1, y))
                if strength is None:
                    strength = g
                else:
                    strength = math('ADD', strength, math('MULTIPLY', math('SUBTRACT', 1., strength), g))
            frac = strength if not i else math('MULTIPLY', remainder, strength)
            if i + 1 < len(channels):
                remainder = math('SUBTRACT', remainder, frac)
            change = vector('SCALE', src[i + 4], frac)
            total = change if total is None else vector('ADD', total, change)
        components = place(nodes.new('ShaderNodeSeparateXYZ'), {0: total}).outputs
        inputs = {j: math('ADD', src[2+j], components[j]) for j in (0, 1)}
        if axis is not None:
            inputs[2] = vector('SCALE', tuple(axis * unit), components[2])
        else:
            inputs[2] = (0., 0., 0.)
        place(nodes.new('NodeGroupOutput'), inputs)
        group['coupled_spec'] = json.dumps(dict(ramps=channels, unit=unit, signs=signs,
                                              axis=None if axis is None else axis.tolist()), separators=(',', ':'))
        return group
    except BaseException:
        bpy.data.node_groups.remove(group)
        raise
