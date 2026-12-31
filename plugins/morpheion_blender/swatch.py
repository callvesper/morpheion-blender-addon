# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read explicit colour stations. This module neither opens files nor creates images."""

import re

import numpy as np

from .core import check
from .locks import count, label
from .routes import number


def channels(value, top=1.0):
    x = np.asarray(value)
    check(
        x.dtype.kind in "iuf"
        and x.shape[-1:] == (3,)
        and x.size
        and np.isfinite(x).all()
        and x.min() >= 0
        and x.max() <= top,
        "颜色需要三个有界的有限数",
    )
    return x.astype(float, copy=False)


def linear(display):
    x = channels(display)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(rgb):
    c = channels(rgb)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def color(code):
    check(type(code) is str and re.fullmatch("#[0-9a-fA-F]{6}", code), "颜色例 #7c5dc4")
    return linear(np.asarray(list(bytes.fromhex(code[1:]))) / 255.0)


def hexcode(rgb):
    return "#" + bytes(np.floor(srgb(rgb) * 255.0 + 0.5).astype("u1")).hex()


def zones(rows, width, height):
    check(type(rows) is list and 0 < len(rows) <= 1024, "取色需给出 1 至 1024 处色站")
    count(width, 1, 32768, "图宽")
    count(height, 1, 32768, "图高")
    check(width * height <= 36_000_000, "色站需要不超过 3600 万像素的图像")
    unique = set()
    normalized = []
    budget = 0
    for request in rows:
        check(
            type(request) is dict
            and {"名称", "中心px"}
            <= request.keys()
            <= {"名称", "中心px", "半径px", "分位", "最低覆盖", "不透明度下限"},
            "给出色站名称、中心、可选半径与分位",
        )
        name = label(request["名称"])
        check(name not in unique, "色站名称重复")
        unique.add(name)
        xy = request["中心px"]
        check(type(xy) is list and len(xy) == 2, "色站需要左上起的两个整数坐标")
        x = count(xy[0], 0, width - 1, "色站 X")
        y = count(xy[1], 0, height - 1, "色站 Y")
        r = count(request.get("半径px", 0), 0, 512, "半径px")
        check(r <= x < width - r and r <= y < height - r, "采样圆越过图边 " + name)
        budget += (2 * r + 1) ** 2
        check(budget <= 16_000_000, "请减小色站总范围")
        normalized.append(
            dict(
                名称=name,
                中心px=[x, y],
                半径px=r,
                分位=number(request.get("分位", 0.50), 0.0, 1.0, "分位"),
                最低覆盖=number(request.get("最低覆盖", 0.5), 0.0, 1.0, "最低覆盖"),
                不透明度下限=number(request.get("不透明度下限", 0.95), 0.001, 1.0, "不透明度下限"),
            )
        )
    return normalized


def palette(pixels, stations, *, encoded=False, pairs=None):
    """Top-left-first, straight-alpha. Quantiles preserve a real measured RGB triple."""
    image = np.asarray(pixels)
    check(image.ndim == 3 and image.shape[2] == 4 and image.dtype.kind == "f", "需要浮点 RGBA 像素")
    height, width = image.shape[:2]
    found = {}
    medians = {}
    requested = set()
    if pairs is not None:
        check(type(pairs) is list and 1 <= len(pairs) <= 1024, "对照需要 1 至 1024 对色站")
        for pair in pairs:
            check(type(pair) is list and len(pair) == 2, "每组对照需要两个色站名")
            check(label(pair[0]) != label(pair[1]), "对照需使用不同色站")
            requested.update(pair)
    for zone in zones(stations, width, height):
        x, y = zone["中心px"]
        r = zone["半径px"]
        area = image[y - r : y + r + 1, x - r : x + r + 1]
        v = np.arange(-r, r + 1)
        i, j = np.nonzero(v[:, None] ** 2 + v[None, :] ** 2 <= r**2)
        sample = area[i, j]
        check(
            np.isfinite(sample).all() and sample.min() >= 0.0 and sample.max() <= 1.00001,
            "取色区域含非标准或 HDR 数值",
        )
        mask = sample[:, 3] >= zone["不透明度下限"]
        valid = np.count_nonzero(mask)
        name = zone["名称"]
        check(valid > 0 and valid >= len(sample) * zone["最低覆盖"], name + " 有效不透明像素不足")
        p = sample[mask, :3].astype(float).clip(0, 1)
        if name in requested:
            # Display-space medians describe a region independently of its selected swatch.
            display = np.rint(p * 255.0) if encoded else srgb(p) * 255.0
            medians[name] = np.median(display, axis=0)
        if encoded:
            # Blender Image.pixels on byte-backed sRGB files carries normalized channel bytes.
            p = linear(np.rint(p * 255.0) / 255.0)
        luminance = p @ np.array([0.2126, 0.7152, 0.0722])
        # Rank by luminance. Break ties by proximity to the explicit centre, then scanline order.
        target = np.sort(luminance)[int(np.floor(zone["分位"] * (valid - 1) + 0.5))]
        distances = v[i[mask]] ** 2 + v[j[mask]] ** 2
        chosen = int(np.lexsort((distances, abs(luminance - target)))[0])
        q = p[chosen]
        found[name] = dict(
            色站=zone,
            有效像素=int(valid),
            圆内像素=len(sample),
            有效比例=float(valid / len(sample)),
            实取px=[x + int(v[j[mask][chosen]]), y + int(v[i[mask][chosen]])],
            色号=hexcode(q),
            线性RGB=q.tolist(),
            亮度区间=np.quantile(luminance, [0.1, 0.5, 0.9]).tolist(),
        )
    report = dict(
        坐标系="左上起点，零基像素中心，圆形窗口",
        尺寸=[width, height],
        色站=found,
        色表={k: v["色号"] for k, v in found.items()},
    )
    if pairs is not None:
        report["明暗对照"] = []
        for a, b in pairs:
            check(a in medians and b in medians, "对照引用了未定义的色站")
            delta = medians[a] - medians[b]
            report["明暗对照"].append(
                {
                    "色站": [a, b],
                    "通道差8bit": np.round(delta, 3).tolist(),
                    "明暗差8bit": round(float(delta @ [0.2126, 0.7152, 0.0722]), 3),
                }
            )
    return report
