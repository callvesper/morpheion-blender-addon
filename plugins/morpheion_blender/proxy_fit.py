# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Graph coarsening and displacement transfer without changing material IDs."""

import math

import numpy as np

from .activity import measured
from .core import check
from .local_guard import indices, xyz


def contract(p, edges, pinned):
    """Match only true neighbours. Never weld nearby sheets or merge constraints."""
    a, b = edges.T
    ok = ~(pinned[a] | pinned[b])
    a, b = a[ok], b[ok]
    cost = np.sum((p[a] - p[b]) ** 2, axis=1)
    parent = np.arange(len(p))
    used = np.zeros(len(p), bool)
    for i in np.argsort(cost, kind="stable"):
        j, k = a[i], b[i]
        if not (used[j] or used[k]):
            parent[k] = j
            used[j] = used[k] = True
    roots, index = np.unique(parent, return_inverse=True)
    index = index.ravel()
    reduced = (
        np.column_stack([np.bincount(index, weights=col) for col in p.T]) / np.bincount(index)[:, None]
    )
    pairs = np.sort(index[edges], axis=1)
    return reduced, np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0), pinned[roots], index, roots


def diffuse(p, edges, fixed, field, iterations):
    a, b = edges.T
    row, col = np.r_[a, b], np.r_[b, a]
    length = np.linalg.norm(p[row] - p[col], axis=1)
    check(len(row) and length.min() > 1e-10, "代理有零长边")
    w = 1.0 / length
    w /= np.bincount(row, weights=w)[row]
    active = ~fixed
    for _ in range(iterations):
        avg = np.column_stack([np.bincount(row, weights=w * x[col], minlength=len(p)) for x in field.T])
        field[active] += 0.75 * (avg[active] - field[active])
    return field


DEFAULT_BUDGET_MM = 0.01


def settings(levels, budget_mm):
    check(levels == "auto" or type(levels) is int and 0 <= levels <= 8, "粗化应为 auto 或 0 至 8")
    if budget_mm is None:
        return DEFAULT_BUDGET_MM if levels == "auto" else None
    check(
        type(budget_mm) in (int, float) and math.isfinite(budget_mm) and budget_mm > 0,
        "误差预算mm 应为有限正数",
    )
    return budget_mm


def refine(p, edges, fixed, field, budget, strength, chain):
    """Correct the proxy on original edges with multilevel preconditioned CG.

    For scalar error e vanishing at constraints, e^T L e <= max|e| * ||r||_1.
    Along any simple path to a constraint, |e_i|² <= sum(lengths) * e^T L e.
    Thus total edge length * ||r||_1 bounds max|e|. Unconstrained components
    without a moving anchor start and stay identically zero.
    """
    a, b = edges.T
    length = np.linalg.norm(p[a] - p[b], axis=1)
    check(len(length) and length.min() > 1e-10 and np.isfinite(length).all(), "原网有无效边")
    row, col = np.r_[a, b], np.r_[b, a]
    w = np.tile(1.0 / length, 2)
    diag = np.bincount(row, w, minlength=len(p))
    inv = 1.0 / diag
    inv[fixed] = 0
    scale = float(length.sum()) * strength
    axes = np.flatnonzero(field[fixed].any(axis=0))
    # Leave half of the requested budget for storage in Blender's float coordinates.
    threshold = 0.5 * budget / math.sqrt(len(axes))
    steps = []
    bounds = []

    # Sum positive diagonal corrections from each proxy. Restriction sums
    # original residuals. Its transpose sends corrections to the same points.
    levels = []
    weight = inv
    for _, _, _, index in chain:
        weight = np.bincount(index, weight) / np.bincount(index)
        levels.append((index, weight))

    def precondition(r):
        corrections = [r * inv]
        for index, weight in levels:
            r = np.bincount(index, r)
            corrections.append(weight * r)
        x = corrections.pop()
        for index, _ in reversed(levels):
            x = corrections.pop() + x[index]
        return x

    def apply(x):
        result = diag * x - np.bincount(row, w * x[col], minlength=len(p))
        result[fixed] = 0
        return result

    for axis in axes:
        x = field[:, axis].copy()
        r = -apply(x)
        d = precondition(r)
        rr = r @ d
        count = 0
        while True:
            if scale * np.abs(r).sum() <= threshold:
                # Test the actual field, not a recursively updated residual.
                r = np.bincount(row, w * (x[col] - x[row]), minlength=len(p))
                r[fixed] = 0
                bound = scale * float(np.abs(r).sum())
                if bound <= threshold:
                    break
                d = precondition(r)
                rr = r @ d
            check(count < min(4096, 2 * len(p) + 16), "原网求解未达到误差预算，请核对网格和预算")
            ad = apply(d)
            denom = d @ ad
            check(denom > 0 and np.isfinite(denom), "原网求解退化，无法核实误差预算")
            step = rr / denom
            x += step * d
            r -= step * ad
            z = precondition(r)
            old, rr = rr, r @ z
            d = z + (rr / old) * d
            count += 1
        field[:, axis] = x
        steps.append(count)
        bounds.append(bound)
    return {
        "误差预算mm": budget,
        "最大强度": strength,
        "原网误差上界mm": math.hypot(*bounds),
        "原网校正步数": max(steps, default=0),
    }


@measured
def solve(rest, guard, anchors, levels="auto", *, budget_mm=None, max_strength=1.0):
    """Solve on original edges with proxy corrections, or replay an explicit legacy level."""
    rest = xyz(rest, guard.n)
    budget = settings(levels, budget_mm)
    check(
        type(max_strength) in (int, float) and math.isfinite(max_strength) and max_strength > 0,
        "最大强度应为有限正数",
    )
    check(
        type(anchors) is list
        and anchors
        and all(
            type(a) is list
            and len(a) == 4
            and type(a[0]) is int
            and all(type(v) in (int, float) for v in a[1:])
            for a in anchors
        ),
        "锚点给出点号及三轴局部毫米位移",
    )
    ids = indices([a[0] for a in anchors], len(rest))
    check(np.isin(ids, guard.target).all(), "锚点须在目标内")
    values = xyz([a[1:] for a in anchors], len(ids))
    check(np.any(values), "需要至少一个非零锚点")
    inside = np.zeros(len(rest), bool)
    inside[guard.target] = True
    edges = guard.edges[inside[guard.edges].any(axis=1)]
    active, edges = np.unique(edges, return_inverse=True)
    edges = edges.reshape(-1, 2)
    p = rest[active]
    fixed = ~inside[active]
    dst = np.searchsorted(active, ids)
    fixed[dst] = True
    field = np.zeros_like(p)
    field[dst] = values
    original = (p, edges, fixed, field)
    auto = levels == "auto"
    report = {"模式": "自动" if auto else "指定"}
    if auto:
        # Only free local vertices participate in matching. A tighter relative
        # tolerance keeps a denser proxy. Accuracy is verified on the fine graph.
        peak = float(np.linalg.norm(values, axis=1).max()) * max_strength
        free = int((~fixed).sum())
        target = math.ceil(min(free, max(64, math.sqrt(free * peak / budget))))
        report.update(目标自由点=target, 原自由点=free)
    chain = []
    for _ in range(8 if auto else levels):
        if auto and (~fixed).sum() <= target:
            break
        q, f, lock, index, roots = contract(p, edges, fixed)
        if len(q) == len(p):
            break
        chain.append((p, edges, fixed, index))
        p, edges, fixed, field = q, f, lock, field[roots]
    if budget is None:
        # Reproduce legacy recipes that explicitly pin the layer count.
        field = diffuse(p, edges, fixed, field, 96)
        for prior, e, mask, index in reversed(chain):
            field = diffuse(prior, e, mask, field[index], 6)
    else:
        field = original[3]
        report.update(refine(*original, budget, max_strength, chain))
    result = np.zeros_like(rest)
    result[active] = field
    check(np.array_equal(result[ids], values) and not np.any(result[~inside]), "锚点或固定边界变化")
    return result, {
        **report,
        "原局部点": len(active),
        "代理点": len(p),
        "粗化层数": len(chain),
        "锚点数": len(ids),
        "原网格点": len(rest),
        "最大局部位移mm": float(np.linalg.norm(field, axis=1).max()),
    }
