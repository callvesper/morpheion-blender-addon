# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""One- and two-control corrective shapes using only native F-curve generators.

The independent end shapes stay editable. Each additional shape is driven by a
fixed polynomial of the mean of one or two controls, with repeated inputs for
rational weights. No driver expression or external script travels with a model.
"""

import numpy as np
from .core import check


def basis(keys, degree):
    check(type(degree) is int and 2 <= degree <= 4, "补形使用二至四次曲线")
    check(
        type(keys) is list
        and 1 <= len(keys) <= 2
        and all(type(x) is str for x in keys)
        and len(set(keys)) == len(keys),
        "弧线补形用一个控制或一对控制",
    )
    terms = []
    for order in range(2, degree + 1):
        # Homogeneous terms of order d in two variables span d+1 dimensions.
        for j in range(order + 1) if len(keys) == 2 else [order]:
            inputs = (keys[0],) * j + (keys[-1],) * (order - j)
            ratio = j / order
            # Vanish at rest and at the full isolated endpoint of either control.
            roots = [0, ratio or 1]
            if 0 < j < order and order > 2:
                roots.append(1 - ratio)
            roots.extend([0.5] * (order - len(roots)))
            c = np.polynomial.polynomial.polyfromroots(roots)
            terms.append((inputs, tuple(map(float, c))))
    return terms


def value(inputs, poly, weights):
    mean = sum(weights.get(key, 0.0) for key in inputs) / len(inputs)
    return float(np.polynomial.polynomial.polyval(mean, poly))


def nodes(keys, d):
    for k in keys:
        for i in range(1, d):
            yield {k: i / d}
    if len(keys) == 2:
        for i in range(d - 1):
            for j in range(d - 1 - i):
                yield {keys[0]: 1 - i / (d - 1), keys[1]: 1 - j / (d - 1)}


def fit(part, keys, p, morphs, sample, degree=4):
    """Fit only displacement residuals relative to the given primary shape keys.

    sample receives one scalar per control and returns the posed coordinates
    in the original vertex order. Keep non-overlapping regions independent.
    """
    from .pose import expansion, sparse

    terms = basis(keys, degree)
    p = np.asarray(p, float)
    primary = {}
    used = {}
    for key in keys:
        ids, delta = expansion(morphs[key][part], len(p))
        primary[key] = np.zeros_like(p)
        primary[key][ids] = delta
        used[key] = np.zeros(len(p), bool)
        used[key][ids] = True
    active = np.flatnonzero(np.logical_or.reduce(list(used.values())))

    def target(weights):
        q = np.asarray(sample(*(weights.get(k, 0.0) for k in keys)), float)
        check(q.shape == p.shape and np.isfinite(q).all(), "无效的旋转采样")
        residual = q - p
        for k, v in weights.items():
            residual -= primary[k] * v
        return residual

    for w in [{}, *[{key: 1.0} for key in keys]]:
        check(np.abs(target(w)).max() < 0.0002, "补形的静态或单端采样与原形态不符")
    positions = list(nodes(keys, degree))
    a = np.asarray([[value(*term, w) for term in terms] for w in positions])
    rhs = []
    for w in positions:
        diff = target(w)
        motion = np.logical_or.reduce([used[k] for k in w])
        check(np.max(np.abs(diff[~motion]), initial=0.0) < 1e-5, "补形采样越出控制点集")
        rhs.append(diff[active].ravel())
    coeff = np.linalg.solve(a, np.array(rhs)).reshape(len(terms), len(active), 3)
    rows = []
    for (inputs, _), delta in zip(terms, coeff):
        mask = np.logical_and.reduce([used[k][active] for k in set(inputs)])
        q = p.copy()
        q[active[mask]] += delta[mask]
        rows.append(sparse(p, q) if np.linalg.norm(delta[mask], axis=1).max(initial=0) > 1e-6 else None)
    return dict(版本=1, 部件=part, 控制=keys, 阶数=degree, 系数=rows)


def decode(sets, edits, counts):
    from .pose import expansion

    check(type(sets) is list and len(sets) <= 12, "弧线补形最多12组")
    out = []
    seen = set()
    for row in sets:
        check(
            type(row) is dict
            and set(row) == {"版本", "部件", "控制", "阶数", "系数"}
            and type(row["版本"]) is int
            and row["版本"] == 1,
            "补形需要版本1、部件、控制、阶数和系数",
        )
        part, keys, rows = row["部件"], row["控制"], row["系数"]
        terms = basis(keys, row["阶数"])
        check(
            type(part) is str and all(k in edits and part in edits[k] for k in keys),
            "补形引用未知形态或部件",
        )
        check(type(rows) is list and len(rows) == len(terms) and any(rows), "补形项数不符或无有效项")
        for k in keys:
            check((k, part) not in seen, "同一部件的控制不能重复补形")
            seen.add((k, part))
        for term, payload in zip(terms, rows):
            if payload is None:
                continue
            ids, delta = expansion(payload, counts[part])
            check(
                all(np.isin(ids, edits[k][part][0], assume_unique=True).all() for k in set(term[0])),
                "补形越出控制点集或联动交集",
            )
            out.append((*term, {part: (ids, delta)}))
            check(len(out) <= 48, "补形项过多")
    return out
