# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit continuous captures. Time belongs to the Blender scene, including subframes."""

from fractions import Fraction

from .core import check
from .locks import count, label
from .routes import number


def name(text, limit=128):
    check(
        type(text) is str and text.strip() == text and 0 < len(text) <= limit and text.isprintable(),
        "名称或文字长度不符",
    )
    return text


def interval(raw):
    check(type(raw) is list and len(raw) == 3, "时段需要首帧、末帧、每帧等分数")
    first, last, delta = raw
    count(first, -1048574, 1048574, "首帧")
    count(last, first, 1048574, "末帧")
    check(type(delta) is int and delta in (1, 2, 4, 8), "等分数只支持 1、2、4、8")
    count((last - first) * delta + 1, 2, 32768, "取景数")
    return list(raw)


def recipe(doc):
    must = {"名称", "时段", "机灯", "对象"}
    check(
        type(doc) is dict and must <= set(doc) <= must | {"观察点", "标记"},
        "请给出名称、时段、机灯与对象，可选观察点和标记",
    )
    first, last, factor = interval(doc["时段"])
    objects = doc["对象"]
    check(
        type(objects) is list
        and 1 <= len(objects) <= 256
        and len(set(name(n) for n in objects)) == len(objects),
        "需要 1 至 256 个不同的网格名",
    )
    clips = doc["机灯"]
    check(type(clips) is list and 1 <= len(clips) <= 512, "请列出各段首帧、机位和灯组")
    prev = first - 1
    rows = []
    for r in clips:
        check(type(r) is list and len(r) == 3, "每段给出首帧、机位和灯组")
        start = count(r[0], prev + 1, last, "换镜帧")
        rows.append([start, label(r[1]), label(r[2])])
        prev = start
    check(rows[0][0] == first, "第一段从首帧开始")
    markers = doc.get("标记", [])
    check(type(markers) is list and len(markers) <= 512, "标记需要时刻和文字")
    marks = []
    for r in markers:
        check(type(r) is list and len(r) == 2, "标记需要时刻和文字")
        t = number(r[0], first, last, "标记时刻")
        check(
            (t * factor).is_integer() and (not marks or t > marks[-1][0]), "标记要按时间排序并落在采样时刻"
        )
        marks.append([t, name(r[1], 72)])
    probes = doc.get("观察点", [])
    check(type(probes) is list and len(probes) <= 64, "观察点最多 64 个")
    points = []
    for r in probes:
        check(type(r) is list and len(r) == 3 and r[1] in objects, "观察点须给出简称、已选对象、点号")
        points.append([name(r[0], 48), r[1], count(r[2], 0, 2**31 - 1, "顶点号")])
    check(
        len(set(r[0] for r in points)) == len(points)
        and len(set((r[1], r[2]) for r in points)) == len(points),
        "观察点重复",
    )
    return dict(
        名称=name(doc["名称"], 72),
        时段=list(doc["时段"]),
        机灯=rows,
        对象=list(objects),
        观察点=points,
        标记=marks,
    )


def schedule(doc):
    first, last, factor = doc["时段"]
    seq = doc["机灯"]
    j = 0
    for k in range((last - first) * factor + 1):
        when = first + k // factor
        if j + 1 < len(seq) and when >= seq[j + 1][0]:
            j += 1
        yield dict(序号=k + 1, 时刻=[when, (k % factor) / factor], 镜次=j)


def parameters(doc, stage, bounds, rate, base):
    from .photo_recipe import recipe as photo

    check(recipe(doc) == doc and stage == photo(stage), "请用核对过的摄影与连拍表")
    first, last, factor = doc["时段"]
    check(
        type(bounds) is list
        and len(bounds) == 2
        and all(type(n) is int for n in bounds)
        and bounds[0] <= first <= last <= bounds[1],
        "超出当前工程帧段",
    )
    # A common Blender base of 1.001 is stored in a float32. Recover its rational value.
    raw = number(base, 0.01, 1000, "帧率基准")
    q = Fraction(raw).limit_denominator(10000)
    fps = Fraction(count(rate, 1, 32767, "工程帧率") * factor, 1) / q
    check(
        abs(float(q) - raw) <= max(1.0e-7 * raw, 1.0e-9) and 1 <= fps <= 960 and fps.numerator < 2**31,
        "无法按工程时间精确编码",
    )
    views = [r["名称"] for r in stage["机位"]]
    lights = [r["名称"] for r in stage["灯组"]]
    pairs = []
    sizes = []
    for _, v, l in doc["机灯"]:
        check(v in views and l in lights, "工程中缺少机位或灯组 " + v + " / " + l)
        pairs.append([views.index(v), lights.index(l)])
        sizes.append(stage["机位"][views.index(v)]["尺寸"])
    check(
        all(x == sizes[0] for x in sizes) and all(n % 2 == 0 for n in sizes[0]),
        "全段须同尺寸，宽高均为偶数",
    )
    return dict(
        机灯序号=pairs,
        尺寸=sizes[0],
        帧率=[fps.numerator, fps.denominator],
        取景数=(last - first) * factor + 1,
    )


def motion(doc, samples):
    """Finite differences on declared vertices, in mm per original scene frame."""
    import numpy as np

    factor = doc["时段"][2]
    clock = list(schedule(doc))
    check(len(samples) == len(clock), "缺少观察点时序")
    result = []
    for j, (n, obj, idx) in enumerate(doc["观察点"]):
        arr = np.array([s[j] for s in samples], float)
        check(arr.shape == (len(clock), 3) and np.isfinite(arr).all(), "观察点帧段或坐标有误")
        step = np.diff(arr, axis=0) * factor
        speed = np.linalg.norm(step, axis=1)
        pos = int(speed.argmax())
        item = dict(
            名称=n,
            对象=obj,
            点号=idx,
            每帧峰移mm=float(speed[pos]),
            移动区间=[sum(clock[i]["时刻"]) for i in (pos, pos + 1)],
            首尾差mm=float(np.linalg.norm(arr[-1] - arr[0])),
        )
        if len(step) > 1:
            dv = np.linalg.norm(np.diff(step, axis=0) * factor, axis=1)
            peak = int(dv.argmax())
            item.update(二阶峰差mm=float(dv[peak]), 发生时刻=sum(clock[peak + 1]["时刻"]))
        result.append(item)
    return result
