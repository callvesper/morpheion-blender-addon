# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Capture a verified studio frame and reject blank, stale or incomplete renders."""

import tempfile
import time
from hashlib import sha256
from pathlib import Path

import bpy
import numpy as np

from .core import check
from .photo_scene import _project, verify
from .pose import stamp
from .routes import canonical
from .swatch_image import signature


def pixels(buffer):
    raw = np.asarray(buffer)
    check(
        raw.ndim == 3
        and raw.shape[2] == 4
        and raw.shape[0] >= 32
        and raw.shape[1] >= 32
        and raw.dtype.kind == "f",
        "需要完整图像",
    )
    test = raw[:: max(1, raw.shape[0] // 384), :: max(1, raw.shape[1] // 384)]
    check(
        np.isfinite(test).all() and test.min() >= 0 and test.max() < 1.001 and test[:, :, 3].min() > 0.99,
        "画幅缺失、不透明度或空间不符",
    )
    rgb = np.rint(test[:, :, :3] * 255.0)
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    spread = float(np.std(y))
    check(
        float(np.max(rgb.std(axis=(0, 1)))) >= 1.5 and np.max(rgb) > 5, "画面接近单色，请检查镜头和合成输入"
    )
    return dict(
        亮度分位=np.quantile(y, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
        亮度标准差=spread,
        纯黑占比=float(np.mean(np.max(rgb, axis=2) == 0)),
        纯白占比=float(np.mean(np.min(rgb, axis=2) == 255)),
        抽样数=int(y.size),
        抽样摘要=sha256(np.ascontiguousarray(rgb.astype("u1"))).hexdigest(),
    )


def check_image(path, size):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        check(
            list(image.size) == size
            and not image.is_float
            and image.file_format == "PNG"
            and image.channels == 4,
            "图片尺寸或格式变化",
        )
        data = np.empty(size[0] * size[1] * 4, dtype="f")
        image.pixels.foreach_get(data)
        return pixels(data.reshape(size[1], size[0], 4))
    finally:
        bpy.data.images.remove(image)


def shoot(c, path, source=None):
    st = c.scene
    entry = verify(c)
    i, j = entry["当前"]
    spec = entry["配方"]["机位"][i]
    lights = entry["配方"]["灯组"][j]
    frame = [st.frame_current, st.frame_subframe]
    dest = Path(path).absolute()
    note = dest.with_suffix(".json")
    check(
        dest.suffix == ".png"
        and dest.parent.is_dir()
        and not dest.parent.is_symlink()
        and all(not q.is_symlink() and not q.exists() for q in (dest, note)),
        "请在现有目录指定新的 PNG",
    )
    old = st.render.filepath
    project = _project(st, spec)
    t = time.monotonic()
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp) / "output.png"
        try:
            st.render.filepath = str(tmp)
            check(
                "FINISHED" in bpy.ops.render.render(write_still=True, scene=st.name) and tmp.is_file(),
                "EEVEE 未完成成图",
            )
        finally:
            st.render.filepath = old
        check(
            [st.frame_current, st.frame_subframe] == frame and entry == verify(c),
            "出图时摄影状态或帧号变化",
        )
        record = dict(
            pixel_provenance="FITTED",
            sha256=signature(tmp),
            来源=source,
            时刻=frame,
            尺寸=spec["尺寸"],
            引擎=st.render.engine,
            机位=spec,
            灯光=lights["名称"],
            摄影=stamp(entry["配方"]),
            设备=entry["校验"],
            投影峰差px=project,
            画面=check_image(tmp, spec["尺寸"]),
            出图秒=time.monotonic() - t,
        )
        status = tmp.with_suffix(".json")
        status.write_text(canonical(record) + "\n")
        import os

        os.link(tmp, dest)
        try:
            os.link(status, note)
        except Exception:
            if dest.samefile(tmp):
                dest.unlink()
            raise
    return record
