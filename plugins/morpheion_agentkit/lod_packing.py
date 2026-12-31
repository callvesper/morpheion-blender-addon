# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Pack disjoint source-face edits while preserving every original tolerance."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from .patch_lod import chords_for, legal, select


def key(row):
    cost, v, a, _ = row
    return round(cost, 8), v, a < 0, abs(a)


def candidate_map(data, proposals):
    """Deduplicate equivalent diagonals (e.g. opposite anchors of a quad)."""
    result = {}
    seen = set()
    for item in sorted(proposals, key=key):
        _, v, a, _ = item
        signature = v, frozenset(chords_for(legal(data, v, a), a))
        if signature not in seen:
            result[v, a] = item
            seen.add(signature)
    return result


def exact(graph, component, cost):
    """Maximum independent set for small connected components, with error tie-break."""
    names = sorted(component)
    bits = {v: 1 << i for i, v in enumerate(names)}
    adjacent = [sum(bits[n] for n in graph[v]) for v in names]

    @lru_cache(None)
    def solve(opened):
        if not opened:
            return 0, 0.0, 0
        i = max(
            (j for j in range(len(names)) if opened & (1 << j)),
            key=lambda j: (opened & adjacent[j]).bit_count(),
        )
        bit = 1 << i
        rest = opened ^ bit
        n, e, mask = solve(rest & ~adjacent[i])
        included = n + 1, e - cost[names[i]], mask | bit
        if not (rest & adjacent[i]):
            return included
        return max(included, solve(rest))

    best = solve((1 << len(names)) - 1)[2]
    solve.cache_clear()
    return {v for v in names if bits[v] & best}


def approximate(graph, component, cost):
    """Min-degree packing and strictly improving one-to-two swaps."""
    import heapq

    left = set(component)
    todo = [(len(graph[v]), cost[v], v) for v in component]
    heapq.heapify(todo)
    chosen = set()
    while left:
        _, _, v = heapq.heappop(todo)
        if v not in left:
            continue
        chosen.add(v)
        gone = left & ({v} | graph[v])
        left -= gone
        for u in gone:
            for x in graph[u] & left:
                heapq.heappush(todo, (len(graph[x] & left), cost[x], x))
    while True:
        private = defaultdict(list)
        for v in sorted(component - chosen, key=lambda x: (cost[x], x)):
            touched = graph[v] & chosen
            if len(touched) == 1:
                private[next(iter(touched))].append(v)
        count = len(chosen)
        for v in sorted(private):
            for i, j in combinations(private[v], 2):
                if j not in graph[i] and (graph[i] | graph[j]) & chosen == {v}:
                    chosen.remove(v)
                    chosen.update((i, j))
                    break
        if len(chosen) == count:
            return chosen


def pack(data, choices):
    """Use the cheapest surviving route at each centre, then fill with alternatives."""
    if not choices:
        return []
    primary = {}
    for item in sorted(choices.values(), key=key):
        primary.setdefault(item[1], item)
    vertices = set(primary)
    graph = {}
    by_chord = defaultdict(list)
    for v, (_, _, a, _) in primary.items():
        ring = data.stars[v][0]
        graph[v] = vertices.intersection(ring)
        row = legal(data, v, a)
        keys = chords_for(row, a) if len(ring) > 3 else {tuple(sorted(ring))}
        for edge in keys:
            by_chord[edge].append(v)
    for owners in by_chord.values():
        for v, w in combinations(owners, 2):
            graph[v].add(w)
            graph[w].add(v)
    costs = {v: round(r[0], 8) for v, r in primary.items()}
    chosen = set()
    pending = vertices.copy()
    for first in sorted(vertices):
        if first not in pending:
            continue
        component = set()
        stack = [first]
        while stack:
            v = stack.pop()
            if v in pending:
                pending.remove(v)
                component.add(v)
                stack.extend(graph[v] & pending)
        solve = exact if len(component) <= 26 else approximate
        chosen.update(solve(graph, component, costs))
    preferred = {(v, primary[v][2]) for v in chosen}
    # Reuse the same legality checks as legacy selection, including the
    # duplicate-chord and degree-three cap checks. The priority is not an error score.
    ranked = [(item[0] - (2.0 if pair in preferred else 0.0), *item[1:]) for pair, item in choices.items()]
    packed = select(data, ranked)
    greedy = select(data, choices.values())

    def quality(rows):
        errors = [choices[pair][0] for pair in rows]
        return len(rows), -max(errors, default=0), -sum(errors)

    return max((packed, greedy), key=quality)
