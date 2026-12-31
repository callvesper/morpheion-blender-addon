# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A small, socket-checked builder for directly editable native Blender materials."""

import math

import numpy as np

from .core import check
from .swatch import color


class Graph:
    def __init__(self, tree):
        self.tree = tree
        self.depth = {}
        self.columns = {}
        self.named = {}
        self.connect = tree.links.new

    def put(self, socket, x):
        if hasattr(x, "node"):
            self.connect(x, socket)
        elif x is not None:
            if socket.type == "RGBA":
                if np.isscalar(x):
                    x = (x, x, x)
                socket.default_value = (*x[:3], 1.0)
            elif socket.type == "VECTOR" and np.isscalar(x):
                socket.default_value = (x, x, x)
            else:
                socket.default_value = x

    def new(self, kind, *args, label="", **attrs):
        n = self.tree.nodes.new("ShaderNode" + kind)
        for k, v in attrs.items():
            setattr(n, k, v)
        n.label = label
        n.select = False
        check(len(args) <= len(n.inputs), "节点输入数量错误 " + kind)
        for socket, value in zip(n.inputs, args):
            self.put(socket, value)
        d = max((self.depth[x.node.as_pointer()] + 1 for x in args if hasattr(x, "node")), default=0)
        self.depth[n.as_pointer()] = d
        if (
            kind in ("Math", "VectorMath", "CombineXYZ", "SeparateXYZ", "MixRGB", "MapRange", "RGBToBW")
            and not label
        ):
            n.hide = True
        self.columns.setdefault(d, []).append(n)
        return n

    def layout(self):
        for d, nodes in self.columns.items():
            y = 0
            for n in nodes:
                n.location = (d * 248, -y)
                y += 104 if n.hide else (280 if n.type == "RGB" else 160 if n.type == "VALUE" else 470)
        check(0 < len(self.depth) <= 1600, "材质节点数量过大")

    def tone(self, key, code):
        if key not in self.named:
            n = self.new("RGB", label=key)
            n.name = key
            n.outputs[0].default_value = (*color(code), 1.0)
            self.named[key] = n.outputs[0]
        return self.named[key]

    def value(self, key, v):
        if key not in self.named:
            n = self.new("Value", label=key)
            n.name = key
            n.outputs[0].default_value = v
            self.named[key] = n.outputs[0]
        return self.named[key]

    def fn(self, op, *args, clamp=False):
        return self.new("Math", *args, operation=op, use_clamp=clamp).outputs[0]

    def add(self, *args):
        result = args[0]
        for k in args[1:]:
            result = self.fn("ADD", result, k)
        return result

    def mul(self, *args):
        result = args[0]
        for k in args[1:]:
            result = self.fn("MULTIPLY", result, k)
        return result

    def scale(self, a, x, b=0):
        return self.fn("MULTIPLY_ADD", a, x, b)

    def sub(self, a, b):
        return self.fn("SUBTRACT", a, b)

    def inv(self, a):
        return self.sub(1.0, a)

    def ab(self, a):
        return self.fn("ABSOLUTE", a)

    def sq(self, a):
        return self.mul(a, a)

    def clamp(self, a):
        return self.fn("ADD", 0, a, clamp=True)

    def pow(self, a, b):
        return self.fn("POWER", a, b)

    def smooth(self, a, lo, hi):
        return self.new(
            "MapRange", a, lo, hi, 0.0, 1.0, interpolation_type="SMOOTHSTEP", clamp=True
        ).outputs[0]

    def band(self, a, c, w, tip=0.0):
        return self.smooth(self.ab(self.sub(a, c)), w, tip)

    def wave(self, n):
        return self.fn("SINE", self.mul(math.tau, n))

    def vec(self, op, *args):
        return self.new("VectorMath", *args, operation=op).outputs[
            1 if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else 0
        ]

    def xyz(self, x, y, z):
        return self.new("CombineXYZ", x, y, z).outputs[0]

    def split(self, arg):
        return tuple(self.new("SeparateXYZ", arg).outputs)

    def mix(self, x, y, fac):
        return self.new("MixRGB", fac, x, y, blend_type="MIX").outputs[0]

    def light(self, x, y, fac):
        return self.new("MixRGB", fac, x, y, blend_type="ADD").outputs[0]

    def tint(self, x, weight):
        return self.vec("SCALE", x, None, None, weight)

    def noise(self, position, freq=1.0, detail=2.0, rough=0.53):
        return self.new("TexNoise", position, None, freq, detail, rough, noise_dimensions="3D").outputs[
            "Fac"
        ]

    def begin(self, cfg, bounds):
        self.cfg = cfg
        self.kind = cfg["样式"]
        self.base, self.dark, self.bright, self.decor = [
            self.tone(k, cfg[k]) for k in ("基色", "暗色", "高光色", "纹色")
        ]
        self.gloss, self.edge, self.art, self.opacity, self.energy = [
            self.value(k, cfg[k]) for k in ("光泽", "轮廓", "纹样", "不透明度", "明度")
        ]
        self.freq = cfg["频率"]
        g = self.new("NewGeometry")
        self.n, self.eye = g.outputs["Normal"], g.outputs["Incoming"]
        self.face = self.clamp(self.ab(self.vec("DOT_PRODUCT", self.n, self.eye)))
        self.graze = self.inv(self.face)
        self.rim = self.pow(self.graze, 2.1)
        if cfg["UV"]:
            self.uv = self.new("UVMap", uv_map=cfg["UV"]).outputs[0]
            self.u, self.v, _ = self.split(self.uv)
        if bounds is not None:
            start, size = bounds
            coord = self.new("TexCoord").outputs["Generated"]
            self.local = self.vec("MULTIPLY_ADD", coord, size, start)
        cfg_axis = np.asarray(cfg["光源轴"])
        half = self.vec("NORMALIZE", self.vec("ADD", self.eye, cfg_axis / np.linalg.norm(cfg_axis)))
        self.half = self.clamp(self.vec("DOT_PRODUCT", self.n, half))
        diffuse = self.new("BsdfDiffuse", (0.94, 0.94, 0.94), 0.4).outputs[0]
        c = self.new("ShaderToRGB", diffuse, label="EEVEE 受光").outputs[0]
        y = self.new("RGBToBW", c).outputs[0]
        direction = cfg_axis / np.linalg.norm(cfg_axis)
        key = self.smooth(self.vec("DOT_PRODUCT", self.n, direction), -0.38, 0.96)
        direct = self.smooth(y, 0.07, 1.05)
        self.shade = self.mul(self.scale(key, 0.77, 0.23), self.scale(direct, 0.64, 0.36))
        floor = cfg["暗部下限"]
        self.power = self.scale(self.shade, 1.0 - floor, floor)
        self.ao = 1.0
        if cfg["遮蔽"] > 0:
            ao = self.new("AmbientOcclusion", None, 0.024, samples=6).outputs["AO"]
            self.ao = self.scale(ao, cfg["遮蔽"], 1 - cfg["遮蔽"])

    def end(self, col, alpha=None):
        color = self.tint(col, self.ao) if self.cfg["遮蔽"] else col
        bs = self.new("Emission", color, self.energy, label="柔光输出").outputs[0]
        if self.cfg["不透明度"] < 1.0 or ("根梢" in self.cfg and alpha is not None):
            tr = self.new("BsdfTransparent").outputs[0]
            bs = self.new(
                "MixShader", self.opacity if alpha is None else self.clamp(alpha), tr, bs
            ).outputs[0]
        self.new("OutputMaterial", bs)
        self.layout()
