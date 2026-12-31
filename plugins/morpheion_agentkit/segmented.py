# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Distribute measurements among changing segments, with a separate proximity hint."""

from math import ceil, sqrt

from .core import check
from .peak import METRICS, score
from .pursuit import Schedule


def contact_hint(left, right):
    """An approach or side change suggests a sample. It does not prove a collision."""
    best = None
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        g, h = a["间距mm"], b["间距mm"]
        u, v = a["相对中心mm"], b["相对中心mm"]
        distance = sqrt(sum((x - y) ** 2 for x, y in zip(u, v)))
        crossing = sum(x * y for x, y in zip(u, v)) < 0 and distance > g + h
        # Suppress sub-micron jitter and constant near-contact. Proximity
        # alone is not a reason to spend the whole budget on a static pair.
        closing = max(g, h) - min(g, h)
        if crossing or (closing > 0.001 and closing >= 0.75 * max(g, h)):
            item = (int(crossing), closing / max(g, h, 1e-9), key)
            if best is None or item > best[0]:
                best = item, dict(邻件=key, 两端间距mm=[g, h], 中心换侧=crossing)
    return best[1] if best else None


class Segmented(Schedule):
    def __init__(self, grid, steps):
        super().__init__(grid, steps)
        self.contacts = {}

    def elevated(self, rows):
        """Detect a sustained high reading before dividing a later refinement budget."""
        if self.steps <= 4:
            return ()
        channels = []
        for m in METRICS:
            values = {i: score(rows[i], m) for i in self.base}
            peak = max(values.values())
            if peak <= 1.0e-5 or peak - min(values.values()) <= 0.05 * peak:
                continue
            # Require both endpoints and the midpoint. A near-constant
            # channel must not divert every slot into the same band.
            if any(
                min(values[self.resolve(j)] for j in self.segment(k)[:: self.steps // 2]) >= 0.90 * peak
                for k in range(self.count)
            ):
                channels.append(m)
        return tuple(channels)

    def choose(self, rows, budget, round_no, violations=()):
        check(set(self.base) <= rows.keys() <= set(self.all), "首轮或已测档位不全")
        if not budget:
            return []
        scales = {m: max(1e-5, max(score(r, m) for r in rows.values())) for m in METRICS}
        channels = self.elevated(rows)
        dynamic = (
            {
                m
                for m in METRICS
                if max(score(r, m) for r in rows.values()) - min(score(r, m) for r in rows.values())
                > 0.05 * scales[m]
            }
            if channels
            else set()
        )
        options = []
        for k in range(self.count):
            known = [i for i in self.segment(k) if self.resolve(i) in rows]
            values = {m: [score(rows[self.resolve(i)], m) for i in known] for m in METRICS}
            active = any(max(seq) > min(seq) for seq in values.values())
            group = []
            for j, (l, r) in enumerate(zip(known, known[1:])):
                if r - l <= 1:
                    continue
                item = self.interval(known, j, rows, scales, violations)
                if channels:
                    item["区间原分"] = item["优先值"]
                    item["高位相邻"] = [
                        m for m in METRICS if m in dynamic and min(values[m][j : j + 2]) > 0.90 * scales[m]
                    ]
                # A strong endpoint can hide a peak just inside the key pose.
                # Reserve a refinement if no measured interior sample is close.
                if round_no:
                    for m, seq in values.items():
                        high = max(seq)
                        inner = max(seq[1:-1])
                        if high > 1e-5 and inner < 0.95 * high and max(seq[j : j + 2]) == high:
                            rank = round(1.35 + (high - inner) / high, 10)
                            if rank > item["优先值"]:
                                a, b = seq[j : j + 2]
                                item.update(
                                    优先值=rank,
                                    依据=m,
                                    两端=[a, b],
                                    端点复查=True,
                                    升向="右" if b > a else "左",
                                    内峰提示=False,
                                )
                near = contact_hint(
                    self.contacts.get(self.titles[l], {}), self.contacts.get(self.titles[r], {})
                )
                if near:
                    item["接触提示"] = near
                item["段内读数变化"] = active
                group.append(item)
            group.sort(key=self.priority)
            for number, item in enumerate(group):
                item["段内加测序"] = len(known) - 2 + number
                options.append(item)
        depth = max(1, self.steps.bit_length() - 2 - round_no)
        if channels:
            # In a broad peak, repeatedly forcing an equal number of
            # additions per segment can leave the upper interval untested.
            # Keep a soft cost for revisits. Contact and measured failures
            # still take precedence. No predicted value is reported as a peak.
            for item in options:
                item["高位依据"] = list(channels)
                item["分配分"] = round(item["区间原分"] - 0.125 * item["段内加测序"], 10)
            return sorted(
                options,
                key=lambda item: (
                    *self.priority(item)[:3],
                    not item["高位相邻"],
                    not item["段内读数变化"],
                    -item["分配分"],
                    item["序号"],
                ),
            )[: ceil(budget / depth)]
        return sorted(options, key=self.priority)[: ceil(budget / depth)]

    @staticmethod
    def priority(item):
        return (
            not item["邻档异常"],
            not item.get("接触提示", {}).get("中心换侧", False),
            "接触提示" not in item,
            not item["段内读数变化"],
            item.get("段内加测序", 0),
            -item["优先值"],
            item["序号"],
        )
