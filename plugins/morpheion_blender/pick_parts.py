# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Get names and ring numbers without remeshing an evaluated scene."""

from functools import lru_cache

import numpy as np

from . import locks, ornament
from .core import check
from .groom import layout
from .locks import count, label


@lru_cache(maxsize=48)
def lock_index(rows, cols, ribbon):
    index, sizes, _ = locks.index_grid(rows, cols, ribbon, np.arange(rows, dtype=float))
    return index, sizes


def shape(item):
    kind = item["形"]
    check(type(kind) is str and kind in ornament.TYPES, "无法识别饰组造型")
    cols = count(item.get("环分", 8 if kind == "圆线" else 12), 6, 128, "环分")
    check(cols % 2 == 0, "零件环分应为偶数")
    if kind == "珠":
        rows = count(item.get("纬分", 8), 3, 128, "纬分") + 1
    elif kind == "环":
        rows = count(item.get("周分", 48), 8, 1024, "周分")
    elif kind == "晶石":
        rows = 6
    else:
        n = count(len(item["路径"]), 2, 1024, "路径点数")
        rows = (n - 1) * count(item.get("分段", 3), 1, 32, "分段") + 1
    check(rows * cols <= 140000, "单件过密")
    return rows, cols


def describe(doc, hair, n, ids, sizes):
    rows = doc["束组" if hair else "零件"]
    check(type(rows) is list and 0 < len(rows) <= 4096, "分段数无效")
    spans = layout(doc)[0] if hair else {}
    out = []
    a = b = k = 0
    for entry in rows:
        if hair:
            name = label(entry["名称"])
            ribbon = entry.get("类型") == "片"
            cols = count(entry.get("横点", 5 if ribbon else 12), 3, 64, "横点")
            start, end, _ = spans[name]
            check(start == k and end <= n, "发束分段溢出")
            m = (end - start) // cols
            x, z = lock_index(m, cols, ribbon)
        else:
            name = label(entry["名"])
            m, cols = shape(entry)
            check(k + m * cols <= n, "饰组分段溢出")
            z, x, *_ = ornament.layout(m, cols, entry["形"] == "环")
        check(
            np.array_equal(x + k, ids[a : a + len(x)]) and np.array_equal(z, sizes[b : b + len(z)]),
            "实际环序、三角面来源与分段不符 " + name,
        )
        a += len(x)
        b += len(z)
        k += m * cols
        out.append(dict(名称=name, 点数=m * cols, 横点=cols))
    check((a, b, k) == (len(ids), len(sizes), n), "分段未覆盖所有网格")
    return out
