# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Local constrained repair of a linear morph, with no changes to the rest mesh."""

import numpy as np

from .core import check
from .quad_audit import angle_field, dot


def cross_field(p):
    return np.cross(np.roll(p, -1, 1) - p, np.roll(p, 1, 1) - p)


def bernstein(p, q):
    """Quartic sign of each corner against its moving area normal, in Bernstein form."""
    a, c = cross_field(p), cross_field(q)
    b = 2 * cross_field((p + q) / 2) - (a + c) / 2
    x, y, z = (r.sum(1, keepdims=True) for r in (a, b, c))
    return np.stack(
        (
            dot(a, x),
            (dot(a, y) + dot(b, x)) / 2,
            (dot(a, z) + 4 * dot(b, y) + dot(c, x)) / 6,
            (dot(b, z) + dot(c, y)) / 2,
            dot(c, z),
        ),
        axis=2,
    )


def unresolved(p, q, quads, depth=12):
    """Return suspect cells and a witness time. Never infer a pass from sparse samples."""
    flagged = {}

    def split(b, ids, start, length, remaining, eps):
        # Inherit the original tolerance even when a subinterval nearly
        # collapses. Its coefficients already contain rounding from the parent.
        possible = b.min(axis=(1, 2)) <= eps
        if not possible.any():
            return
        ids, b, eps = ids[possible], b[possible], eps[possible]
        end = b[:, :, -1].min(axis=1) <= eps
        for i in ids[end]:
            flagged[i] = start + length
        if not remaining:
            for i in ids[~end]:
                flagged[i] = start + length * 0.5
            return
        b, ids, eps = b[~end], ids[~end], eps[~end]
        if not len(b):
            return
        left, right = [b[:, :, 0]], [b[:, :, -1]]
        for _ in range(4):
            b = (b[:, :, 1:] + b[:, :, :-1]) * 0.5
            left.append(b[:, :, 0])
            right.append(b[:, :, -1])
        half = length * 0.5
        split(np.stack(left, axis=2), ids, start, half, remaining - 1, eps)
        pending = np.array([i not in flagged for i in ids])
        if pending.any():
            split(
                np.stack(right[::-1], axis=2)[pending],
                ids[pending],
                start + half,
                half,
                remaining - 1,
                eps[pending],
            )

    for i in range(0, len(quads), 8192):
        f = quads[i : i + 8192]
        b = bernstein(p[f], q[f])
        check(np.isfinite(b).all(), "非有限面角")
        eps = np.maximum(abs(b).max(axis=(1, 2)) * 1.0e-11, 1.0e-24)
        split(b, np.arange(i, i + len(f)), 0.0, 1.0, depth, eps)
    return flagged


def gradient(x, corner):
    """Differentiate normalized signed area, including the changing quad normal."""
    k = np.arange(len(x))
    a = x[k, corner]
    u = x[k, (corner + 1) % 4] - a
    v = x[k, (corner - 1) % 4] - a
    du = x[:, 2] - x[:, 0]
    dv = x[:, 3] - x[:, 1]
    normal = np.cross(du, dv)

    def norm(v):
        return np.maximum(1e-15, np.linalg.norm(v, axis=1, keepdims=True))

    h = normal / norm(normal)
    cross = np.cross(u, v)
    den = norm(u) * norm(v)
    value = (cross * h).sum(1, keepdims=True) / den
    gu = np.cross(v, h) / den - value * u / (norm(u) ** 2)
    gv = np.cross(h, u) / den - value * v / (norm(v) ** 2)
    gn = (cross / den - value * h) / norm(normal)
    gt, gw = np.cross(dv, gn), np.cross(gn, du)
    d = np.stack([-gt, -gw, gt, gw], axis=1)
    d[k, corner] -= gu + gv
    d[k, (corner + 1) % 4] += gu
    d[k, (corner - 1) % 4] += gv
    return value[:, 0], d


def compliance(active, size, strength):
    """Damp second differences in the correction only. Fixed neighbours contribute zero."""
    lap = np.zeros((size + 1, size + 1))
    x, y = active.ravel(), np.roll(active, -1, axis=1).ravel()
    for a, b in ((x, y), (y, x)):
        np.add.at(lap, (a, a), 1)
        np.add.at(lap, (a, b), -1)
    lap = lap[:-1, :-1] / 8.0
    return np.linalg.inv(np.eye(size) + strength * (lap.T @ lap))


def relax(p, q, quads, allow, mask, goal, limit, rings, smooth):
    """Take bounded projected steps. Return a new target or fail without editing the input."""
    initial = unresolved(p, q, quads)
    check(initial, "未发现沿单形态路径的面角风险")
    support = np.zeros(len(p), bool)
    support[quads[list(initial)]] = True
    for _ in range(rings):
        support[quads[support[quads].any(1)]] = True
    select = support & allow
    movable = np.flatnonzero(select)
    check(0 < len(movable) <= 1024, "没有可调整点或邻区超过 1024 点")
    impact = select[quads].any(1)
    check(impact[list(initial)].all(), "问题面全部受保护")
    faces = quads[impact]
    rev = np.full(len(p), -1, int)
    rev[movable] = np.arange(len(movable))
    local = rev[faces]
    response = compliance(local, len(movable), smooth)
    start = p[faces]
    end = q[faces]
    rest = angle_field(start)[0]
    check(rest.min() > 0, "原始四边面已有非凸角")
    target = np.minimum(goal, rest * 0.5)
    # Include the extremal pose and any interior interval not certified positive.
    times = np.unique(list(initial.values()) + [1.0])
    check(len(times) <= 32, "需同时处理的风险时刻过多")
    shift = np.zeros((len(movable) + 1, 3))

    def points(t, delta):
        return start + t * (end + delta[local] - start)

    def deficit(delta):
        return sum(
            float((np.maximum(target - angle_field(points(t, delta))[0], 0) ** 2).sum()) for t in times
        )

    for step in range(48):
        violations = []
        for t in times:
            xyz = points(t, shift)
            i, j = np.where(angle_field(xyz)[0] < target - 1.0e-6)
            if len(i):
                value, grad = gradient(xyz[i], j)
                violations.append((i, (1.02 * target[i, j] - value), t * grad * mask))
        if not violations:
            candidate = q.copy()
            candidate[movable] += shift[:-1]
            hidden = unresolved(p, candidate, faces)
            if not hidden:
                break
            # An endpoint edit can push trouble into the middle. Include
            # each witness and repeat the same bounded local solve.
            more = np.union1d(times, list(hidden.values()))
            check(len(times) < len(more) <= 32, "未能分离区间内的风险时刻")
            times = more
            continue
        ids, error, grad = map(np.concatenate, zip(*violations))
        check(len(ids) <= 384, "同时受限面角超过 384 个")
        matrix = np.zeros((len(ids), len(movable) + 1, 3))
        matrix[np.arange(len(ids))[:, None], local[ids]] = grad
        matrix = matrix[:, :-1]
        direction = response @ matrix
        gram = direction.reshape(len(ids), -1) @ matrix.reshape(len(ids), -1).T
        check(gram.diagonal().min() > 1.0e-15, "目标面角在允许方向上不可调")
        coeff = np.zeros(len(ids))
        for _ in range(16):
            for i in range(len(ids)):
                coeff[i] = max(0.0, coeff[i] + (error[i] - gram[i] @ coeff) / gram[i, i])
        move = np.einsum("ijk,i->jk", direction, coeff)
        old = deficit(shift)
        for trial in range(12):
            changed = shift.copy()
            changed[:-1] += move * (0.5**trial)
            if np.linalg.norm(changed, axis=1).max() <= limit and deficit(changed) < old:
                shift = changed
                break
        else:
            raise ValueError("在位移、保护与余量限制内无法继续改善")
    else:
        raise ValueError("顺角未收敛，保留输入形态")
    result = q.copy()
    result[movable] += shift[:-1]
    check(not unresolved(p, result, quads), "沿单形态路径仍有未排除的非凸角")
    return result, dict(
        原风险面数=len(initial),
        迭代=step,
        局部可调点数=len(movable),
        实际峰移mm=float(np.linalg.norm(shift, axis=1).max()),
        末档局部最小有向正弦=float(angle_field(result[faces])[0].min()),
        约束时刻=times.tolist(),
    )


def adjust(doc, program, requests):
    """Edit only explicitly named targets, preserving the packed original for undo."""
    from copy import deepcopy
    from .function_mesh import unpack
    from .pose import plan, sparse, expansion
    from .routes import number
    from .topology import distinct

    check(type(requests) is list and 1 <= len(requests) <= 8, "顺角需要 1–8 个形态请求")
    _, edits, cases = plan(doc, program)
    parts = {p["名称"]: p for p in doc["部件"]}
    updated = deepcopy(program)
    done = set()
    reports = []
    for raw in requests:
        check(
            type(raw) is dict
            and {"形态", "部件", "限移mm"}
            <= set(raw)
            <= {"形态", "部件", "限移mm", "保护", "余量", "缓冲圈", "固定轴", "平顺"},
            "顺角需给形态、部件、限移mm，可选保护、余量、缓冲圈、固定轴、平顺",
        )
        key, part = raw["形态"], raw["部件"]
        check(
            type(key) is str and type(part) is str and key in edits and part in edits[key],
            "未找到指定形态和部件",
        )
        check((part, key) not in done, "部件和形态不能重复")
        done.add((part, key))
        check(
            not any(key in names and part in terms for names, _, terms in edits.curves),
            "该形态另有弧线补形，不能按线性路径处理",
        )
        check(
            any(
                values.get(key) == 1
                and all(not value or k == key or part not in edits[k] for k, value in values.items())
                for _, values, _ in cases
            ),
            "需在复测中包含该形态单独取 1 的姿势",
        )
        fix = raw.get("固定轴", "")
        check(
            type(fix) is str and len(fix) == len(set(fix)) and set(fix) < set("XYZ"), "固定轴可选一或两轴"
        )
        limit = number(raw["限移mm"], 1.0e-5, 10, "限移mm")
        margin = number(raw.get("余量", 0.025), 0.001, 0.35, "余量")
        smooth = number(raw.get("平顺", 0.7), 0, 100.0, "平顺")
        rings = raw.get("缓冲圈", 2)
        check(type(rings) is int and 0 <= rings <= 6, "缓冲圈取 0–6")
        _, p, table = unpack(parts[part]["形体"]["函数面"])
        mask = np.asarray([k not in fix for k in "XYZ"])
        ids, delta = edits[key][part]
        allowed = np.zeros(len(p), bool)
        allowed[ids] = True
        pins = distinct(raw.get("保护", []), len(p), "保护点")
        changed = table[table[:, 0] == 4, 1:]
        changed = changed[allowed[changed].any(1)]
        check(len(changed), "没有受影响的四边面")
        allowed[pins] = False
        q = p.copy()
        q[ids] += delta
        result, info = relax(p, q, changed, allowed, mask, margin, limit, rings, smooth)
        encoded = sparse(p, result)
        new_ids, shift = expansion(encoded, len(p))
        actual = p.copy()
        actual[new_ids] += shift
        diff = actual - q
        length = np.linalg.norm(diff, axis=1)
        check(not diff[~allowed].any() and not diff[:, ~mask].any(), "保存精度影响保护点或固定轴")
        check(length.max() <= limit, "保存后超过限移")
        check(not unresolved(p, actual, changed), "保存后的形态仍有区间风险")
        updated["形态"][key][part] = encoded
        reports.append(
            dict(
                形态=key,
                部件=part,
                检查四边面数=len(changed),
                保护点数=len(pins),
                固定轴=fix,
                保护峰移mm=float(length[pins].max(initial=0.0)),
                修正点数=int((length > 0).sum()),
                存储峰移mm=float(length.max()),
                峰点=int(length.argmax()),
                **info,
            )
        )
    plan(doc, updated)
    return updated, reports
