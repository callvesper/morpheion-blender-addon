# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Sweep a secondary guide along the face of an existing lock using its moving frame."""

import numpy as np

from .core import check
from .locks import count, label
from .routes import number


def trace(parent, name, layer, stations, *, face=1, steps=3, cols=8, limit=0.08):
    """Station rows: arc fraction, width fraction, surface rise mm, width mm, thickness mm, tilt."""
    values = np.asarray(stations, dtype=float)
    check(
        values.ndim == 2
        and values.shape[1] == 6
        and 2 <= len(values) <= 96
        and np.isfinite(values).all()
        and values[0, 0] >= 0
        and values[-1, 0] <= 1
        and (np.diff(values[:, 0]) > 1.0e-8).all()
        and np.max(abs(values[:, 1])) <= 1.0
        and (values[:, 3:5] >= 0.002).all()
        and abs(face) == 1,
        "分丝测站无效",
    )
    s, x, gap, w, d, twist = values.T
    sector = parent.side.max(1)
    rise = parent.rise[:, parent.cols // 2] if parent.ribbon else parent.rise[:, parent.cols // 4]
    offset = gap.copy()
    z = np.interp(s, parent.distance / parent.distance[-1], rise)
    if parent.ribbon:
        offset += z * (1 - x * x)
    else:
        offset += (
            face
            * z
            * np.sqrt(np.maximum(0.0, 1.0 - x * x))
            * (1.0 - parent.spec.get("槽深", 0.0) * np.sin(2 * np.pi * x) ** 2)
        )
    width = np.interp(s, parent.distance / parent.distance[-1], sector) * x
    data = np.column_stack([parent.center, parent.u, parent.v])
    coords = np.column_stack([np.interp(s, parent.distance / parent.distance[-1], v) for v in data.T])
    p, u, v = np.split(coords, 3, axis=1)
    pos = p + u * width[:, None] + v * offset[:, None]
    keys = np.column_stack([pos, w, d, twist])
    return dict(
        名称=label(name),
        层=label(layer),
        路径=keys.round(7).tolist(),
        引导=u.round(8).tolist(),
        横点=count(cols, 4, 64, "横点"),
        分段=count(steps, 1, 16, "分段"),
        收窄下限=number(limit, 0.01, 1.0, "下限"),
        固定点=1,
    )
