# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Sample an explicit local sRGB PNG or JPEG without saving it or installing texture datablocks."""

import hashlib
from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np

from .core import check
from .swatch import palette, zones


def signature(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def image(path, expected):
    src = Path(path)
    check(
        src.is_file()
        and not src.is_symlink()
        and src.suffix.lower() in (".png", ".jpg", ".jpeg")
        and 0 < src.stat().st_size <= 96 * 1024**2,
        "需要明确的本地 PNG 或 JPEG，不超过 96 MiB",
    )
    digest = signature(src)
    check(expected is None or expected == digest, "参考图已变化")
    before = {k.as_pointer() for k in bpy.data.images}
    pic = bpy.data.images.load(str(src.absolute()), check_existing=False)
    try:
        check(
            pic.as_pointer() not in before
            and pic.source == "FILE"
            and pic.type == "IMAGE"
            and not pic.is_float
            and pic.file_format in ("JPEG", "PNG")
            and pic.colorspace_settings.name == "sRGB"
            and pic.channels == 4
            and pic.alpha_mode in ("STRAIGHT", "NONE"),
            "只读取标准 sRGB、直通透明度的常规 PNG 或 JPEG",
        )
        w, h = pic.size
        check(0 < w <= 32768 and 0 < h <= 32768 and w * h <= 36_000_000, "参考图过大或为空")
        yield pic, digest
        check(signature(src) == digest, "读取时参考图发生变化")
    finally:
        if pic.as_pointer() not in before:
            bpy.data.images.remove(pic)


def pixels(pic):
    w, h = pic.size
    buffer = np.empty(h * w * 4, dtype="f")
    pic.pixels.foreach_get(buffer)
    return buffer.reshape(h, w, 4)[::-1]


def read(path, stations, expected=None, *, pairs=None):
    with image(path, expected) as (pic, digest):
        zones(stations, *pic.size)
        measured = palette(pixels(pic), stations, encoded=True, pairs=pairs)
        return dict(
            measured, 输入sha256=digest, 格式=pic.file_format, 输入空间=pic.colorspace_settings.name
        )


def trace(spec):
    from .silhouette import mask_edges

    with image(spec["图片"], spec.get("sha256")) as (pic, _):
        channel = spec.get("通道", "A")
        check(pic.file_format == "PNG" and channel in ("A", "R"), "用 PNG 透明度 A 或黑底白形 R")
        return mask_edges(pixels(pic)[:, :, 3 if channel == "A" else 0], spec["行"])
