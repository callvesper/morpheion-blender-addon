# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""One corrective shape sampled at an explicit anchor and propagated to an interval."""

import numpy as np

from .bend_pack import Layer, lengths
from .core import check
from .jet import ease
from .locks import count
from .routes import number
from .stretch_relay import Relay, options


def timing(raw, frames):
    allowed = {"起止", "校准帧", "分段", "曲线", "回传", "过渡", "过渡帧"}
    check(type(raw) is dict and {"起止", "校准帧"} <= raw.keys() <= allowed, "请指定一段起止范围和校准帧")
    ends = raw["起止"]
    peak = raw["校准帧"]
    check(
        isinstance(frames, range)
        and frames.step == 1
        and len(frames) <= 1201
        and type(ends) is list
        and len(ends) == 2
        and all(type(x) is int and x in frames for x in [*ends, peak])
        and ends[0] < peak < ends[1],
        "校准帧需在两个端帧之间，范围须在场景内",
    )
    a, b = ends
    steps = count(raw.get("分段", 2), 1, 4, "分段")
    check(steps in (1, 2, 4) and (b - a) * steps <= 1200, "每帧 1、2 或 4 段，区间至多 1201 个时刻")
    if "曲线" in raw:
        v = raw["曲线"]
        check(type(v) is list and len(v) == b - a + 1, "曲线须逐整数帧给出，含起止两端")
        weights = np.asarray([number(x, 0.0, 1.0, "强度") for x in v])
        check(
            weights[0] == weights[-1] == 0.0 and weights[peak - a] == 1.0, "输入曲线在两端为零，校准帧为一"
        )
    else:
        time = np.arange(a, b + 1)
        weights = ease(np.minimum((time - a) / (peak - a), (b - time) / (b - peak)))
    cfg = options(raw.get("回传"))
    transition = options(raw.get("过渡", dict(下限=0.523, 限移mm=0.06, 守住半长边界=True)))
    stages = raw.get("过渡帧", [peak - 1] if peak - 1 > a and weights[peak - a - 1] > 0.0 else [])
    check(
        type(stages) is list
        and len(stages) <= 12
        and all(type(x) is int and a < x < b and x != peak and weights[x - a] > 0 for x in stages)
        and len(set(stages)) == len(stages),
        "过渡帧不可重复，须是区间内已激活的整数帧",
    )
    return dict(
        起止=[a, b],
        校准帧=peak,
        分段=steps,
        曲线=weights.tolist(),
        回传=cfg,
        过渡=transition,
        过渡帧=list(stages),
    )


def coefficients(config):
    a, b = config["起止"]
    steps = config["分段"]
    ts = np.arange(a * steps, b * steps + 1) / steps
    return dict(zip(ts.tolist(), np.interp(ts, np.arange(a, b + 1), config["曲线"]).tolist(), strict=True))


def summary(row):
    return dict(
        超限边数=row["超限边数"],
        峰角度=row["最大折角"]["折角度"],
        超额平方和=row["超额平方和"],
        最短伸缩=row["应变"]["最短主伸缩"][0],
        半长受压mm2=row["应变"]["压至半长以下原面积mm2"],
        半面积受压mm2=row["应变"]["压至半面积以下原面积mm2"],
    )


def solve(hinge, skin, frames, samples, settings, *, detail=False):
    cfg = timing(settings, frames)
    weights = coefficients(cfg)
    anchor = cfg["校准帧"]
    check(set(samples) == set(weights) and type(detail) is bool, "姿势时刻不完整")
    center, m = samples[anchor]
    relay = Relay(hinge)
    maps = {i: relay.transport(skin, m, samples[i][1], w) for i, w in weights.items()}
    series = [(i, samples[i][0], maps[i]) for i in weights]
    guess, _ = hinge.solve(center)
    rejected = []
    # A seed that works at the peak may still introduce a crease on the way in.
    for strength in (1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0625, 0.0):
        seed = guess * strength
        try:
            old = relay.assess(seed, series)
        except ValueError as err:
            rejected.append(dict(比例=strength, 原因=str(err)))
            if strength == 0.0:
                raise
            continue
        break
    bound = hinge.cfg["限移mm"]
    full = relay.propose(seed, center, maps[anchor], cfg["回传"], bound=bound)
    for i in cfg["过渡帧"]:
        full = relay.propose(full, samples[i][0], maps[i], cfg["过渡"], bound=bound)
    result, proof = relay.select(seed, full, series)
    delta = {i: relay.move(result, maps[i]) for i in weights}
    for i, d in delta.items():
        check(lengths(d).max() <= bound + 1.0e-6, f"第 {i} 帧超过世界限移，请缩短区间或减小限移")
    block = None
    if np.any(result):
        local = skin.project(m, result, 12.0 * bound)
        curve = np.asarray([weights.get(i, 0.0) for i in frames])
        block = Layer(
            "受压回传", relay.ids, local[None, :, :], curve[:, None], [anchor - frames.start], 0.0
        )
    j = list(weights).index(anchor)
    trial = center.copy()
    trial[relay.ids] += full
    rows = proof["分帧"]
    info = dict(
        校准帧=anchor,
        起止=cfg["起止"],
        帧数=len(frames),
        采样数=len(weights),
        作用点数=len(relay.ids),
        原姿=summary(old[j]["原姿"]),
        折角候选=summary(old[j]["修正"]),
        完整回传=summary(hinge.read(trial)),
        采用=summary(rows[j]["修正"]),
        折角比例=strength,
        折角拦截=rejected,
        回传比例=proof["比例"],
        试算次数=proof["试算次数"],
        拦截=proof["拦截"],
        形态数=int(block is not None),
        最大移动mm=max(x["最大移动mm"] for x in rows),
        帧强度=cfg["曲线"],
        保护点数=hinge.n - len(relay.ids),
    )
    if detail:
        info.update(分帧=rows)
    return block, delta, info
