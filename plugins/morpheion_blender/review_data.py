# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Passive, content-checked overlays bound to an exact evaluated surface."""

from hashlib import sha256
from pathlib import Path
from . import json_io as json
import re

import numpy as np

from .core import check
from .packet import surface_id, ticket
from .routes import canonical, number
from .topology import distinct

MAX_BYTES = 24 * 1024 * 1024
PIN_LIMIT = 1e-8


def edge_stamp(edges):
    """A re-triangulated quad can retain the same rendered triangles."""
    pairs = np.asarray(edges, dtype=np.int64)
    check(
        pairs.ndim == 2
        and pairs.shape[1] == 2
        and len(pairs) > 0
        and pairs.min() >= 0
        and pairs.max() < 250000,
        "连边索引无效",
    )
    keys = pairs.min(1) * 250000 + pairs.max(1)
    return sha256(np.sort(keys).astype("<i8").tobytes()).hexdigest()


def seal(payload):
    return dict(payload, 校验=sha256(canonical(payload).encode()).hexdigest())


def checked(record):
    check(type(record) is dict and type(record.get("校验")) is str, "需要迁移复查数据")
    raw = record.copy()
    sig = raw.pop("校验")
    check(sig == sha256(canonical(raw).encode()).hexdigest(), "复查内容校验不符")
    check(
        type(raw.get("版本")) is int
        and raw["版本"] == 1
        and raw.get("类型") in ("回传", "峰值", "补点", "截面"),
        "复查格式无效",
    )
    if raw["类型"] != "截面" or raw.get("拓扑码") is not None:
        check(
            type(raw.get("拓扑码")) is str and re.fullmatch(r"T[a-f0-9]{20}", raw["拓扑码"]),
            "拓扑码格式错误",
        )
    check(
        type(raw.get("部件")) is str and raw["部件"].isprintable() and 0 < len(raw["部件"]) <= 42,
        "部件名无效",
    )
    return raw


def read_file(filename):
    path = Path(filename)
    check(
        path.suffix.lower() == ".json" and path.is_file() and not path.is_symlink(),
        "请明确选择本地复查 JSON",
    )
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    check(0 < len(raw) <= MAX_BYTES, "复查文件过大")
    return json.loads(raw)


def ranked(trace, tolerance):
    gaps = trace["gap"]
    pins = np.asarray(trace["pins"], int)
    lost = pins[gaps[pins] > PIN_LIMIT]
    overflow = np.flatnonzero(gaps > tolerance)
    overflow = overflow[np.argsort(-gaps[overflow], kind="stable")]
    return dict(
        回传峰点=[int(gaps.argmax())],
        回传超差=overflow.tolist(),
        回传保护=pins.tolist(),
        保护失准=lost.tolist(),
    )


def tickets(groups, side, address):
    return [
        ticket(k, f"{side} · {k}", address, v[:1024], max(0, len(v) - 1024))
        for k, v in groups.items()
        if v
    ]


def back_layer(raw, mesh):
    check(raw.get("类型") == "回传" and type(raw.get("指纹")) is dict, "需要回传定位文件")
    key = surface_id(mesh["v"], mesh["f"])
    side = next((label for label in ("密网带笔", "密网原面") if raw["指纹"].get(label) == key), None)
    check(side is not None, "回传标记已过期，请选本次密网并恢复对应姿势")
    groups = raw.get("点组")
    check(
        type(groups) is dict and set(groups) == {"回传峰点", "回传超差", "回传保护", "保护失准"},
        "回传点组不完整",
    )
    n = len(mesh["v"])
    ids = {k: distinct(v, n, k) for k, v in groups.items()}
    check(
        len(ids["回传峰点"]) == 1 and set(groups["保护失准"]) <= set(groups["回传保护"]),
        "峰点或保护点组无效",
    )
    gap = number(raw.get("峰差mm"), 0, 1e6, "峰差")
    tol = number(raw.get("限差mm"), 0, 80, "限差")
    check(
        (gap > tol) == bool(len(ids["回传超差"]))
        and (gap <= tol or ids["回传超差"][0] == ids["回传峰点"][0]),
        "超差与限差矛盾",
    )
    return dict(side=side, ids=ids, peak=ids["回传峰点"][0], gap=gap, tol=tol)


def retention_layer(raw, mesh):
    """The same material samples have different vertex IDs on the two grids."""
    check(
        raw.get("类型") == "补点" and all(type(raw.get(k)) is dict for k in ("指纹", "连边摘要", "点组")),
        "需要补点定位文件",
    )
    key = surface_id(mesh["v"], mesh["f"])
    edge = edge_stamp(mesh["e"])
    side = next(
        (
            s
            for s in ("补点网", "密网带笔", "密网原面")
            if raw["指纹"].get(s) == key and raw["连边摘要"].get(s) == edge
        ),
        None,
    )
    check(side is not None, "补点标记已过期，请恢复静止并选中对应网格")
    groups = raw["点组"]["补点网" if side == "补点网" else "密网"]
    check(type(groups) is dict and set(groups) == {"必留中点", "过渡中点"}, "补点组无效")
    ids = {k: distinct(v, len(mesh["v"]), k) for k, v in groups.items()}
    levels = raw.get("加密层数", 1)
    check(type(levels) is int and 1 <= levels <= 16, "加密层数不符")
    check(
        (len(ids["必留中点"]) > 0 or (levels > 1 and len(ids["过渡中点"]) > 0))
        and not set(groups["必留中点"]).intersection(groups["过渡中点"]),
        "缺少必留点或与过渡点重复",
    )
    mask = np.zeros(len(mesh["v"]), bool)
    mask[np.concatenate(list(ids.values()))] = True
    lines = mesh["e"][mask[mesh["e"]].any(axis=1)]
    return dict(
        side=side,
        ids=ids,
        lines=lines,
        peak=int((groups["必留中点"] or groups["过渡中点"])[0]),
        gap=number(raw["回投峰差mm"], 0, 1e6, "回投峰差"),
        tol=number(raw["限差mm"], 0, 80, "限差"),
        angle=number(raw["最小角度"], 0, 180, "最小角度"),
    )
