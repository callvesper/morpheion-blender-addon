# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Passive, versioned figure references shared by the optional panel and CLI."""

import hashlib, math
from . import json_io as json
from pathlib import Path

DEFAULT = Path(__file__).with_name("catalog.json")
AXES = ("风格", "性别", "类型")
ALL = "全部"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def obj(pairs):
    out = dict(pairs)
    require(len(pairs) == len(out), "JSON 键重复")
    return out


def number(v):
    return type(v) in (int, float) and abs(v) <= 1e9 and math.isfinite(v)


def name(v):
    return (
        isinstance(v, str)
        and 0 < len(v) <= 100
        and v.strip() == v
        and v.isprintable()
        and v != ALL
    )


def names(v):
    return (
        type(v) == list
        and 0 < len(v) <= 256
        and all(map(name, v))
        and len(set(v)) == len(v)
    )


def validate(d):
    require(
        isinstance(d, dict)
        and set(d) == set("版本 名称 风格 类型 部位 定义 数据".split()),
        "建议库顶层字段错误",
    )
    require(
        type(d["版本"]) == int and d["版本"] == 1 and name(d["名称"]),
        "需要 1 版建议库及名称",
    )
    require(names(d["风格"]) and names(d["部位"]), "风格或部位为空、重复或不合法")
    types = d["类型"]
    require(
        isinstance(types, dict)
        and names(list(types))
        and all(names(v) for v in types.values()),
        "性别或类型错误",
    )
    defs = d["定义"]
    require(isinstance(defs, dict) and names(list(defs)), "需要指标定义")
    for k, p in defs.items():
        require(
            isinstance(p, dict)
            and set(p) == set("部位 目标 基准 来源 口径".split())
            and all(map(name, p.values()))
            and p["部位"] in d["部位"]
            and p["目标"] != p["基准"],
            f"指标定义不合法 {k}",
        )
    require(isinstance(d["数据"], list), "数据须为数组")
    seen = set()
    for r in d["数据"]:
        require(
            isinstance(r, dict)
            and set(r) == set((*AXES, "比例"))
            and isinstance(r["比例"], dict),
            "分类字段错误",
        )
        key = tuple(r[x] for x in AXES)
        require(
            all(map(name, key))
            and key[0] in d["风格"]
            and key[2] in types.get(key[1], [])
            and key not in seen,
            "分类重复或不存在",
        )
        seen.add(key)
        for k, a in r["比例"].items():
            require(
                k in defs and type(a) == list and len(a) == 4, f"未知指标或非四元组 {k}"
            )
            lo, mid, hi, n = a
            require(
                type(n) == int
                and n >= 1
                and number(mid)
                and (
                    (n == 1 and lo is hi is None)
                    or (n > 1 and number(lo) and number(hi) and lo <= mid <= hi)
                ),
                f"比例区间或组数不合法 {k}",
            )
    return d


def decode(raw):
    require(len(raw) <= 2_000_000, "建议库超过 2 MB")
    return validate(json.loads(raw, object_pairs_hook=obj))


def read(path):
    path = Path(path)
    require(path.stat().st_size <= 2_000_000, "参数文件过大")
    return json.loads(path.read_bytes(), object_pairs_hook=obj)


def load(path=DEFAULT):
    with Path(path).open("rb") as f:
        return decode(f.read(2_000_001))


def digest(d):
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def select(d, style, sex, kind, part=ALL):
    key = (style, sex, kind)
    require(
        style in d["风格"] and kind in d["类型"].get(sex, []), "未知风格、性别或类型"
    )
    require(part == ALL or part in d["部位"], "未知部位")
    ratios = next(
        (r["比例"] for r in d["数据"] if tuple(r[t] for t in AXES) == key), {}
    )
    return {
        k: (p, ratios.get(k)) for k, p in d["定义"].items() if part in (ALL, p["部位"])
    }


def allowed(items):
    return sorted({r[f] for r, _ in items.values() for f in ("基准", "目标")})


def calculate(d, style, sex, kind, part=ALL, inputs=None, unit="mm"):
    items = select(d, style, sex, kind, part)
    inputs = {} if inputs is None else inputs
    require(unit in ("mm", "cm", "m"), "单位仅支持 mm、cm、m")
    require(
        type(inputs) == dict
        and all(k in allowed(items) and number(x) and x > 0 for k, x in inputs.items()),
        "请使用所选部位已定义的正数尺寸",
    )
    res = []
    missing = []
    for k, (p, stats) in items.items():
        a, b = p["目标"], p["基准"]
        if inputs and not inputs.keys() & {a, b}:
            continue
        if not stats:
            missing.append(k)
            continue
        lo, mid, hi, n = stats
        row = dict(
            指标=k,
            **p,
            组数=n,
            比例中位=mid,
            比例区间=[lo, hi] if n > 1 else None,
            依据="单样本" if n == 1 else "两组描述" if n == 2 else "组间四分位",
        )
        if inputs:
            forward = b in inputs
            base, target = (b, a) if forward else (a, b)
            if not forward and (mid <= 0 or n > 1 and lo <= 0):
                missing.append(k + "（非正比例不反推）")
                continue

            def convert(x):
                return inputs[base] * x if forward else inputs[base] / x

            bounds = sorted(map(convert, [lo, hi])) if n > 1 else None
            value = convert(mid)
            require(all(math.isfinite(x) for x in [value, *(bounds or [])]), "换算溢出")
            row.update(已知=base, 换算项=target, 参考值=value, 建议区间=bounds)
            if a in inputs and b in inputs:
                row.update(实测比例=inputs[a] / inputs[b], 与中位差=inputs[a] - value)
        res.append(row)
    return dict(
        库=d["名称"],
        摘要=digest(d),
        风格=style,
        性别=sex,
        类型=kind,
        部位=part,
        输入=inputs,
        单位=unit,
        结果=res,
        缺测=missing,
        状态="有数据" if res else "待补",
        用途="造型参考，缺测不跨分类回填，不自动改模",
    )


def export_scan(result):
    rows = [
        r
        for r in result["结果"]
        if r["部位"] == "躯干"
        and r["组数"] >= 3
        and r["指标"]
        in (
            "腰宽/臀宽",
            "腰厚/臀厚",
            "胸厚/臀厚",
            "臀厚/臀宽",
            "胸腰高差/胸臀高差",
            "腰厚/臀宽",
            "胸臀高差/臀宽",
        )
    ]
    require(rows, "该分类没有可导出的量形区间")
    return dict(
        名称=" · ".join(result[k] for k in AXES),
        配方摘要=result["摘要"],
        比例={r["指标"]: r["比例中位"] for r in rows},
        分布={
            r["指标"]: dict(
                下四分位=r["比例区间"][0],
                上四分位=r["比例区间"][1],
                中位=r["比例中位"],
                组数=r["组数"],
            )
            for r in rows
        },
    )
