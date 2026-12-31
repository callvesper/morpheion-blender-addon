# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit time windows, pair policy and reproducible event reduction. No bpy import."""

from collections import Counter
from itertools import combinations

from .core import check
from .locks import count, label
from .pose import stamp
from .routes import number, vec


def clock(windows):
    check(type(windows) is list and 1 <= len(windows) <= 512, "需要 1–512 个 [起帧,终帧,每帧采样数] 时段")
    times = set()
    for row in windows:
        check(type(row) is list and len(row) == 3, "每个时段为 [起帧,终帧,每帧采样数]")
        first = count(row[0], -1000000, 1000000, "起帧")
        last = count(row[1], first, 1000000, "终帧")
        n = count(row[2], 1, 16, "细分")
        check(
            n in (1, 2, 4, 8, 16) and (last - first) * n <= 8192,
            "帧间细分须为 1/2/4/8/16，每段最多 8193 个时刻",
        )
        times.update(range(first * 16, last * 16 + 1, 16 // n))
        check(len(times) <= 8193, "合计超出 8193 个时刻，请分段")
    return [k / 16 for k in sorted(times)]


def split(t):
    f = int(t // 1)
    return f, t - f


def name(k):
    check(
        type(k) is str and 1 <= len(k.encode()) <= 128 and k.isprintable() and k == k.strip(),
        "需要可读的对象名",
    )
    return k


def pair(row, keys):
    check(
        type(row) is list and len(row) == 2 and all(name(k) in keys for k in row) and row[0] != row[1],
        "配对需要有效且不同的两个对象名",
    )
    return tuple(sorted(row))


def endpoint(x, parts):
    if isinstance(x, str):
        check(name(x) in parts, "接触件名未知")
        return x, None
    check(
        type(x) is list and len(x) == 2 and name(x[0]) in parts and name(x[1]) in parts[x[0]],
        "接触零件名未知",
    )
    return tuple(x)


class Plan:
    def __init__(self, names, spec, *, sections=None, vertex_groups=None):
        check(
            type(spec) is dict and "时段" in spec and set(spec) <= {"时段", "关注", "跳过", "装配", "分区"},
            "请检查碰撞表字段",
        )
        keys = sorted(name(k) for k in names)
        check(2 <= len(keys) <= 128 and len(set(keys)) == len(keys), "需要 2–128 个不同的对象")
        sections = sections or {}
        check(set(sections) <= set(keys), "多余的零件表")
        configured = spec.get("分区", {})
        check(type(configured) is dict and set(configured) <= set(keys), "分区对象名未知")
        check(all(type(d) is dict and d for d in configured.values()), "需要非空分区表")
        self.parts = {k: set(sections.get(k, ())) | set(configured.get(k, ())) for k in keys}
        check(all(name(i) for s in self.parts.values() for i in s), "零件名无效")
        self.times = clock(spec["时段"])
        a = spec.get("关注", keys)
        check(
            type(a) is list and a and all(name(k) in keys for k in a) and len(set(a)) == len(a),
            "关注清单需非空、不可重复且只含给定物件",
        )
        choices = {(x, y) for x, y in combinations(keys, 2) if x in a or y in a}
        exclusions = spec.get("跳过", [])
        check(type(exclusions) is list and len(exclusions) <= len(choices), "跳过清单超出范围")
        omitted = {pair(row, keys) for row in exclusions}
        check(len(omitted) == len(exclusions) and omitted <= choices, "跳过清单重复或不在复查范围")
        active = choices - omitted
        check(active and len(active) * len(self.times) <= 4000000, "检查组合为空或超过 400 万，请分区")
        self.pairs = sorted(active)
        self.nodes = sorted({s for row in active for s in row})
        check(configured.keys() <= set(self.nodes), "分区对象未进入检查范围")
        self.keys = keys
        self.links = {}
        self.required = set()
        self.policy = {}
        self.bands = {}
        rules = spec.get("装配", [])
        check(type(rules) is list and len(rules) <= 1024, "每张表至多 1024 个装配点")
        n = 0
        for rule in rules:
            check(
                type(rule) is dict
                and rule.get("要求") in ("必接", "可接", "近接")
                and set(rule)
                == ({"名称", "要求", "配对"} | ({"范围mm"} if rule["要求"] == "近接" else set())),
                "装配需要名称、要求和配对。只有近接需要范围mm",
            )
            key = label(rule["名称"])
            check(key not in self.links, "装配点重名")
            self.links[key] = rule["要求"]
            if rule["要求"] != "可接":
                self.required.add(key)
            clauses = rule["配对"]
            check(type(clauses) is list and len(clauses) > 0, "每个装配点应有至少一种配对")
            if rule["要求"] == "近接":
                band = rule["范围mm"]
                if isinstance(band, (list, tuple)) and len(band) == 2 and band[1] is None:
                    # A far alternative must never mask a clearance violation.
                    check(len(clauses) == 1, "只限最小间距时每对单列一条规则")
                    lo, hi = number(band[0], 0, 1.0e6, "最小间距"), None
                else:
                    lo, hi = vec(band, 2, 1.0e6, "近接范围mm")
                check(lo > 0 and (hi is None or lo <= hi), "近接需要正间距，下限不能大于上限")
                self.bands[key] = (lo, hi)
            n += len(clauses)
            check(n <= 32768, "装配配对超出上限")
            for clause in clauses:
                check(type(clause) is list and len(clause) == 2, "装配配对需要两个端点")
                if vertex_groups:
                    for end in clause:
                        if type(end) is list and len(end) == 2:
                            obj, region = map(name, end)
                            if obj in vertex_groups and obj not in configured and obj not in sections:
                                if region in vertex_groups[obj]:
                                    self.parts[obj].add(region)
                l, r = (endpoint(x, self.parts) for x in clause)
                if l[0] > r[0]:
                    l, r = r, l
                group = l[0], r[0]
                check(group in active, "装配配对在选定范围之外")
                p, q = l[1], r[1]
                group_rules = self.policy.setdefault(group, {})
                # A wildcard matches every named part on its side. Never hide ambiguities.
                check(
                    (p, q) not in group_rules
                    and (None, q) not in group_rules
                    and (p, None) not in group_rules
                    and (None, None) not in group_rules,
                    "重复或冲突的装配条件",
                )
                if p is None or q is None:
                    check(
                        not any(
                            (p is None or i is None or i == p) and (q is None or j is None or j == q)
                            for i, j in group_rules
                        ),
                        "装配条件会遮住另一装配点",
                    )
                group_rules[p, q] = key
        self.probes = {
            group: [(p, q, key) for (p, q), key in rules.items() if key in self.bands]
            for group, rules in self.policy.items()
            if any(key in self.bands for key in rules.values())
        }
        check(sum(map(len, self.probes.values())) * len(self.times) <= 4000000, "近接取样超过 400 万，请分段")
        self.digest = stamp([spec, [[k, sorted(self.parts[k])] for k in keys]])
        self.spec = spec

    def match(self, group, p, q):
        rules = self.policy.get(group)
        if rules is not None:
            return (
                rules.get((p, q)) or rules.get((p, None)) or rules.get((None, q)) or rules.get((None, None))
            )
        return None


def whole_links(spec):
    """Identify coarse requirements without changing the recorded matching rules."""
    return [
        rule["名称"]
        for rule in spec.get("装配", [])
        if rule["要求"] == "必接" and any(all(isinstance(p, str) for p in pair) for pair in rule["配对"])
    ]


def severity(row):
    return [row["异常对数"] + len(row["失联"]), row["严格相穿对"], row["异常组合数"]]


def summarize(plan, rows):
    check([r["时刻"] for r in rows] == plan.times, "采样缺测、乱序或重复")
    issues = [r for r in rows if severity(r)[0]]
    peak = max(issues, key=severity, default=None)
    marks = Counter(k for r in rows for k in r["装配"])
    return dict(
        时刻数=len(rows),
        对象数=len(plan.nodes),
        每时刻配对=len(plan.pairs),
        检查总数=len(rows) * len(plan.pairs),
        窄相检查数=sum(r["窄相检查数"] for r in rows),
        异常时刻数=len(issues),
        严格相穿对=sum(r["严格相穿对"] for r in rows),
        异常对数=sum(r["异常对数"] for r in rows),
        失联累计=sum(len(r["失联"]) for r in rows),
        接触时刻数={k: marks[k] for k in plan.links},
        异常时刻=[r["时刻"] for r in issues],
        首发=issues[0]["时刻"] if issues else None,
        峰帧=peak["时刻"] if peak else None,
        取样摘要=stamp(rows),
        通过=not issues,
    )


def expand(plan, row, issues, member=None):
    """Recount every offending part combination in a fresh sample, optionally restrict to one object."""
    check(member is None or member in plan.nodes, "请使用本次检查范围内的物体代号")
    check(len(issues) == row["异常组合数"] and issues[:16] == row["位置"], "详列不完整或顺序与摘要不同")
    totals = ("候选对", "严格相穿对", "未细分对")
    check(
        all(
            row[key] == sum(hit[name] for hit in issues)
            for name, key in zip(totals, ("异常对数", *totals[1:]), strict=True)
        ),
        "复查总数与摘要不同",
    )
    groups = {}
    selected = []
    for h in issues:
        a, b = h["对象"]
        if member is not None and member not in (a, b):
            continue
        selected.append(h)
        g = groups.setdefault((a, b), dict(对象=[a, b], 组合数=0, 候选对=0, 严格相穿对=0, 未细分对=0))
        g["组合数"] += 1
        for k in totals:
            g[k] += h[k]
    return dict(
        对象筛选=member,
        原记录省略=len(issues) - len(row["位置"]),
        组合数=len(selected),
        分对=list(groups.values()),
        位置=selected,
        **{k: sum(h[k] for h in selected) for k in totals},
    )


def require(report):
    snap = report["统计"]
    check(snap["通过"], f"异常 {snap['异常时刻数']} 个时刻，首发 {snap['首发']}，峰帧 {snap['峰帧']}")
    return snap
