# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Compare explicitly timed observations with distinct reference traces.

Retain event order. Interpolate each external record only at the test grid's
relative times. Do not stretch individual subsegments to hide mistiming.
"""

import numpy as np

from .core import check
from .locks import label
from .pose import stamp
from .routes import number

METRICS = ("屈伸度", "轴旋度", "离面度", "外弧滑移mm", "横滑mm", "中心偏离mm")
MAX_CELLS = 1_000_000


def _time(values, *, regular):
    check(type(values) is list and 3 <= len(values) <= 8193, "需给出 3–8193 个时刻")
    t = np.array([number(v, -1.0e7, 1.0e7, "时刻") for v in values])
    gaps = np.diff(t)
    check(np.all(gaps > 1e-7) or np.all(gaps < -1e-7), "时刻应严格单调且分辨率足够")
    if regular:
        check(np.allclose(gaps, gaps[0], rtol=1.0e-7, atol=1.0e-9), "被测时钟需等间距，缺测先补采")
    return (t - t[0]) / (t[-1] - t[0])


def _column(entry):
    check(type(entry) is dict and set(entry) == {"名称", "单位", "读法"}, "每列请给出名称、单位和读法")
    name = label(entry["名称"])
    unit, mode = entry["单位"], entry["读法"]
    check(
        unit in ("度", "mm", "比例") and mode in ("原值", "增量", "归一"),
        "单位为度、mm 或比例，读法为原值、增量或归一",
    )
    check(unit != "比例" or mode == "原值", "已经归一的比例请直接使用原值")
    return name, unit, mode


def _array(raw, times, cols):
    check(
        type(raw) is dict
        and set(raw) == {a[0] for a in cols}
        and all(type(r) is list and len(r) == len(times) for r in raw.values()),
        "各条读数应逐列具名，与列名、时刻数一致",
    )
    a = np.asarray([[number(v, -1e7, 1e7, name) for v in raw[name]] for name, _, _ in cols]).T
    for j, (name, unit, mode) in enumerate(cols):
        v = a[:, j]
        if unit == "比例":
            check(np.max(np.abs(v)) <= 10, name + " 比例按 1 表示 100%")
            v *= 100.0
            continue
        if unit == "度":
            check(np.max(np.abs(np.diff(v))) < 180.0, name + " 相邻角度跨越 180°，请先解缠或加密")
        if mode != "原值":
            v -= v[0]
        if mode == "归一":
            span = np.max(np.abs(v))
            check(span > 1e-6, name + " 幅度过小，不能归一")
            v *= 100.0 / span
    return a


def _references(raw, phase, cols):
    people = raw["参照"]
    known = raw.get("校准", [])
    check(type(known) is list and len(known) <= 1024, "校准编号应为列表")
    keys = {label(k) for k in known}
    check(len(keys) == len(known), "校准编号重复")
    check(type(people) is list and 1 <= len(people) <= 128, "需要 1–128 份按编号区分的独立参照")
    check(len(people) * len(phase) * len(cols) <= MAX_CELLS, "相位对照超过一百万个读数，请分组")
    total = 0
    aligned = {}
    for item in people:
        check(
            type(item) is dict and set(item) == {"编号", "来源", "时刻", "数据"},
            "参照应含编号、来源、时刻和数据",
        )
        name = label(item["编号"])
        check(name not in keys and name not in aligned, "校准与参照的编号必须分开，每个参照编号只限一份")
        s = item["来源"]
        check(
            type(s) is str and 1 <= len(s) <= 512 and s.isprintable() and s.strip(), "请注明每份参照的来源"
        )
        u = _time(item["时刻"], regular=False)
        total += len(u) * len(cols)
        check(total <= MAX_CELLS, "原始参照长度超限")
        data = _array(item["数据"], u, cols)
        aligned[name] = np.array([np.interp(phase, u, column) for column in data.T]).T
    return aligned


def _score(x, ref, times, detail):
    diff = x[None, :, :] - ref
    rms = np.sqrt(np.mean(np.square(diff), axis=1))
    mae = np.mean(np.abs(diff), axis=1)
    order = np.median(np.abs(diff), axis=0)
    info = []
    for j, values in enumerate(order.T):
        k = int(np.argmax(values))
        row = dict(
            均方根差中位=float(np.median(rms[:, j])),
            平均绝对差中位=float(np.median(mae[:, j])),
            峰差时刻=times[k],
            峰差=float(values[k]),
            首尾=[float(x[0, j]), float(x[-1, j])],
        )
        if detail:
            row.update(逐条均方根差=rms[:, j].tolist(), 逐条平均绝对差=mae[:, j].tolist())
        info.append(row)
    return info, rms, mae


def compare(raw, detail=False):
    need = {"名称", "列", "时刻", "当前", "参照"}
    check(
        type(raw) is dict and need <= set(raw) <= need | {"原轨", "校准"},
        "相位表需要名称、列、时刻、当前和参照",
    )
    name = label(raw["名称"])
    ticks = raw["时刻"]
    phase = _time(ticks, regular=True)
    check(type(raw["列"]) is list and 1 <= len(raw["列"]) <= 32, "需要 1–32 列")
    cols = [_column(v) for v in raw["列"]]
    check(len({v[0] for v in cols}) == len(cols), "测量名重复")
    data = {"当前": _array(raw["当前"], phase, cols)}
    if "原轨" in raw:
        data["原轨"] = _array(raw["原轨"], phase, cols)
    refs = _references(raw, phase, cols)
    reference = np.stack(list(refs.values()))
    scores = {k: _score(v, reference, ticks, detail) for k, v in data.items()}
    output = {}
    for j, (key, unit, mode) in enumerate(cols):
        out = dict(单位="百分点" if unit == "比例" or mode == "归一" else unit, 读法=mode)
        for group, result in scores.items():
            out[group] = result[0][j]
        if "原轨" in scores:
            for i, k in enumerate(("均方根差下降数", "平均绝对差下降数"), 1):
                out[k] = int(np.count_nonzero(scores["当前"][i][:, j] < scores["原轨"][i][:, j] - 1e-9))
        output[key] = out
    result = dict(
        名称=name,
        输入=stamp(raw),
        采样数=len(ticks),
        参照数=len(refs),
        参照编号=list(refs),
        列序=[v[0] for v in cols],
        校准数=len(raw.get("校准", [])),
        校准已声明="校准" in raw,
        比较时段=[ticks[0], ticks[-1]],
        汇总=output,
    )
    if detail:
        result.update(
            时刻=ticks,
            进度=phase.tolist(),
            参照中位=np.median(reference, axis=0).tolist(),
            下界=reference.min(0).tolist(),
            上界=reference.max(0).tolist(),
            **{k: v.tolist() for k, v in data.items()},
        )
    return result


def chain_plan(raw):
    from .flex_motion import parse

    check(
        type(raw) is dict
        and set(raw) == {"对象", "配方", "相位"}
        and type(raw["对象"]) is str
        and raw["对象"],
        "请提供对象、量链配方与相位",
    )
    points, _ = parse(raw["配方"])
    q = raw["相位"]
    need = {"名称", "列", "时段", "参照"}
    check(type(q) is dict and need <= set(q) <= need | {"校准"}, "量链相位需要名称、列、时段和参照")
    t = q["时段"]
    check(
        type(t) is list
        and len(t) == 2
        and all(type(x) is int and abs(x) <= 1.0e6 for x in t)
        and 2 <= abs(t[1] - t[0]) <= 8192,
        "量链时段须为首尾帧，含 3–8193 个整数帧",
    )
    step = 1 if t[1] > t[0] else -1
    result = {k: v for k, v in q.items() if k not in ("列", "时段")}
    result["时刻"] = list(range(t[0], t[1] + step, step))
    check(type(q["列"]) is list and 1 <= len(q["列"]) <= 32, "每次可比较 1–32 列")
    cols = []
    for col in q["列"]:
        check(
            type(col) is dict
            and set(col) == {"名称", "关节", "量", "读法"}
            and label(col["关节"]) in points
            and col["量"] in METRICS,
            "请按量链表指定名称、关节、量和读法",
        )
        cols.append(
            dict(名称=col["名称"], 单位="度" if col["量"].endswith("度") else "mm", 读法=col["读法"])
        )
    check(len({label(x["名称"]) for x in cols}) == len(cols), "量链列名重复")
    result["列"] = cols
    _references(result, _time(result["时刻"], regular=True), [_column(x) for x in cols])
    return result


def tracked(raw, current, older=None, *, detail=False):
    doc = chain_plan(raw)
    receipts = {}
    for key, r in (("当前", current), ("原轨", older)):
        if key == "原轨" and r is None:
            continue
        check(
            type(r) is dict
            and r.get("写入") is False
            and r.get("输入") == stamp(raw["配方"])
            and r.get("逐帧")
            and stamp(r["逐帧"]) == r.get("轨迹"),
            "量链配方、逐帧记录不一致或有写入",
        )
        table = dict(r["逐帧"])
        check(
            len(table) == r["采样数"] == len(r["逐帧"]) and set(doc["时刻"]) <= table.keys(),
            "缺少指定事件前后整帧",
        )
        doc[key] = {
            field["名称"]: [table[t][field["关节"]][field["量"]] for t in doc["时刻"]]
            for field in raw["相位"]["列"]
        }
        receipts[key] = {k: r[k] for k in ("来源", "原轨迹", "轨迹", "每秒帧数") if k in r}
    if older is not None:
        check(older["每秒帧数"] == current["每秒帧数"], "对比的两个工程应为同帧率")
    return dict(**compare(doc, detail), 量链=receipts, 清单=stamp(raw), 写入=False)
