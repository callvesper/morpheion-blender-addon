# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Indexed, normalized skin weights and a parent-relative linear blend skinning reference."""

import numpy as np
from .core import check, corner_order, face_loops
from .pose import matrices, morph, plan, stamp
from .routes import number, vec


def label(key):
    check(
        type(key) is str
        and key.isprintable()
        and key.strip() == key
        and 0 < len(key.encode()) <= 48
        and not any(c in key for c in '"\\/'),
        "骨骼或档名无效",
    )
    return key


def unpack(rows, count):
    """Ranges are half open. Enforce a single assignment per bone and vertex."""
    check(type(rows) is list and 0 < len(rows) <= count, "非余量骨需要非空权重数组")
    column = np.zeros(count, float)
    last = 0
    for item in rows:
        check(type(item) is list and len(item) in (2, 3), "骨权重按点或半开区间给出")
        start = item[0]
        check(type(start) is int, "点号须为整数")
        stop = start + 1 if len(item) == 2 else item[1]
        check(type(stop) is int and last <= start < stop <= count, "权重点号须递增、互斥且不越界")
        value = number(item[-1], 0.0, 1.0, "骨权重")
        check(value > 0 and np.float32(value) > 0, "零权重无需记录")
        column[start:stop] = value
        last = stop
    return column


def pack(column):
    """Run-length encoding, preserving single-vertex entries verbatim."""
    col = np.asarray(column, float)
    check(
        col.ndim == 1 and len(col) and np.isfinite(col).all() and col.min() >= 0.0 and col.max() <= 1.0,
        "权重越界",
    )
    edges = np.r_[0, np.flatnonzero(np.diff(col) != 0) + 1, len(col)]
    return [
        [int(i), float(col[i])] if j - i == 1 else [int(i), int(j), float(col[i])]
        for i, j in zip(edges[:-1], edges[1:])
        if col[i] > 0.0
    ]


def structure(bones):
    check(type(bones) is list and 0 < len(bones) <= 128, "需要 1–128 根骨骼")
    data = {}
    for spec in bones:
        check(
            type(spec) is dict and {"名称", "头mm", "尾mm"} <= set(spec) <= {"名称", "头mm", "尾mm", "父"},
            "骨骼需名称、头尾位置和可选父级",
        )
        name = label(spec["名称"])
        parent = spec.get("父")
        check(
            name not in data and (parent is None or label(parent) in data),
            "骨名重复或父骨未定义，按父先子后排列",
        )
        a, b = [np.array(vec(spec[k], 3, 1.0e5, "骨骼端点"), float) for k in ("头mm", "尾mm")]
        check(np.linalg.norm(a - b) >= 0.05, "骨骼过短")
        data[name] = (a, b, parent)
    return data


class Binding:
    def __init__(self, doc, program, raw):
        check(
            type(raw) is dict
            and {"来源", "部件", "骨骼", "余量骨", "权重", "试姿"}
            <= set(raw)
            <= {"来源", "部件", "骨骼", "余量骨", "权重", "试姿", "每点上限", "保护", "随骨"}
            and raw["来源"] == stamp(doc),
            "权重与直建配方不一致或字段有误",
        )
        centers, self.morphs, cases = plan(doc, program)
        self.name = label(raw["部件"])
        self.raw = raw
        part = next((it for it in doc["部件"] if it["名称"] == self.name), None)
        check(part is not None and self.name not in centers, "骨重需要不带独立转轴的直建件")
        self.count = n = part["形体"]["函数面"]["点数"]
        self.bones = structure(raw["骨骼"])
        self.keys = list(self.bones)
        self.joined = raw.get("随骨", {})
        roster = {item["名称"] for item in doc["部件"]}
        check(
            type(self.joined) is dict
            and set(self.joined) <= roster - {self.name}
            and all(type(b) is str and b in self.bones for b in self.joined.values()),
            "随骨需给其他部件名及所依附的骨骼名",
        )
        for obj in doc["部件"]:
            if obj["名称"] in {self.name, *self.joined}:
                check(
                    not set(self.keys).intersection(g for _, _, g, _ in obj.get("面组", [])),
                    "骨名与表面分区重名",
                )
        remainder = label(raw["余量骨"])
        check(remainder in self.bones, "找不到余量骨")
        self.base = self.keys.index(remainder)
        weights = raw["权重"]
        check(
            type(weights) is dict and set(weights) <= set(self.keys) - {remainder},
            "未知骨骼或重复指定余量骨",
        )
        self.limit = raw.get("每点上限", 4)
        check(type(self.limit) is int and 1 <= self.limit <= 8, "每点上限为 1–8")
        self.w = np.zeros((n, len(self.keys)))
        for name, rows in weights.items():
            self.w[:, self.keys.index(name)] = unpack(rows, n)
        residual = 1.0 - self.w.sum(1)
        check(residual.min() >= -1.0e-12, "顶点骨权重总和超过 1")
        self.w[:, self.base] = np.where(residual > 1.0e-12, residual, 0.0)
        check((self.w > 0).sum(1).max() <= self.limit, "骨权重影响数超限")
        check(np.abs(self.w.sum(1) - 1.0).max() < 2.0e-12, "骨权重未归一")
        pins = raw.get("保护", [])
        check(
            type(pins) is list
            and all(type(i) is int and 0 <= i < n for i in pins)
            and len(pins) == len(set(pins)),
            "权重保护点无效",
        )
        self.pins = np.array(pins, int)
        cases = {key: (cw, rotation) for key, cw, rotation in cases}
        self.poses = [("静止", "静止", {}, False)]
        self.cases = cases
        data = raw["试姿"]
        check(type(data) is list and 1 <= len(data) <= 48, "骨架试姿需要 1–48 档")
        for item in data:
            check(
                type(item) is dict
                and {"名称", "旋转度"} <= set(item) <= {"名称", "旋转度", "动作", "校准", "回位"},
                "每档需名称与骨旋转度",
            )
            title = label(item["名称"])
            reference = label(item.get("动作", "静止"))
            check(reference in cases and title not in {k[0] for k in self.poses}, "引用动作无效或试姿重名")
            rotations = item["旋转度"]
            check(type(rotations) is dict and set(rotations) <= set(self.keys), "旋转引用未知骨骼")
            rot = {k: vec(a, 3, 180, "骨骼旋转角度") for k, a in rotations.items()}
            training = item.get("校准", False)
            neutral = item.get("回位", False)
            changed = reference != "静止" or any(any(v) for v in rot.values())
            check(
                type(training) is bool
                and type(neutral) is bool
                and neutral != changed
                and (not neutral or not training),
                "静止停顿请单设回位为真，不能同时旋转、做动作或校准",
            )
            self.poses.append((title, reference, rot, training))

    def encode(self, doc, weights):
        check(
            weights.ndim == 2
            and weights.shape[1] == len(self.bones)
            and np.isfinite(weights).all()
            and weights.min() >= -1.0e-12
            and weights.max() <= 1.0 + 1.0e-12
            and np.max(abs(weights.sum(1) - 1)) < 1.0e-9,
            "迁移权重越界或未归一",
        )
        data = {}
        for j, name in enumerate(self.keys):
            if j != self.base and np.any(weights[:, j] > 1.0e-12):
                data[name] = pack(np.where(weights[:, j] > 1.0e-12, np.minimum(weights[:, j], 1.0), 0.0))
        return dict(self.raw, 来源=stamp(doc), 权重=data)

    def transforms(self, rot):
        """Rest-world axes, with each rotation inherited by its descendants."""
        chain = {}
        for name, (head, tail, parent) in self.bones.items():
            M = np.eye(4)
            v = rot.get(name, [0.0, 0.0, 0.0])
            M[:3, :3] = v if isinstance(v, np.ndarray) and v.shape == (3, 3) else matrices(v)
            M[:3, 3] = head - M[:3, :3] @ head
            chain[name] = chain[parent] @ M if parent else M
        return np.stack(list(chain.values()))

    def deform(self, p, rot):
        check(p.shape == (self.count, 3), "蒙皮源点数不同")
        # Accumulate displacements rather than large absolute coordinates.
        # Rest is an exact no-op even if normalized weights round in binary.
        q = np.array(p, dtype=float, copy=True)
        for j, A in enumerate(self.transforms(rot)):
            ix = np.flatnonzero(self.w[:, j] > 0)
            if len(ix):
                q[ix] += self.w[ix, j, None] * (p[ix] @ (A[:3, :3] - np.eye(3)).T + A[:3, 3])
        return q

    def assembly(self, parts, rot):
        """Morph and turn each part before skeletal deformation, in the same order as Blender."""
        result = dict(parts)
        result[self.name] = self.deform(parts[self.name], rot)
        if self.joined:
            matrices = self.transforms(rot)
            for name, bone in self.joined.items():
                mat = matrices[self.keys.index(bone)]
                result[name] = parts[name] @ mat[:3, :3].T + mat[:3, 3]
        return result

    def positions(self, p, reference):
        controls = self.cases[reference][0]
        return morph({self.name: p}, self.morphs, controls)[self.name]


def simplex(A, b, prior):
    """Least squares with a simplex constraint. Resolve ties toward the source weights."""
    k = len(prior)
    check(k > 0 and k <= 8, "局部骨数越界")
    scale = 1.0e-5
    basis = A - A[:, :1]
    rhs = b - A[:, 0]
    basis = np.vstack([basis, np.eye(k) * scale])
    rhs = np.r_[rhs, scale * prior]
    best = (float(np.linalg.norm(basis @ prior - rhs)), prior.copy())
    # A feasible optimum on the full support is already globally optimal.
    # Otherwise enumerate its boundary faces, each at most eight columns.
    for bits in range((1 << k) - 1, 0, -1):
        ids = [j for j in range(k) if (bits >> j) & 1]
        pin = ids[-1]
        v = np.zeros(k)
        if len(ids) > 1:
            q = basis[:, ids[:-1]] - basis[:, pin : pin + 1]
            v[ids[:-1]] = np.linalg.lstsq(q, rhs - basis[:, pin], rcond=None)[0]
        v[pin] = 1.0 - v.sum()
        if v.min() < -1.0e-10:
            continue
        v = np.maximum(v, 0.0)
        v /= v.sum()
        residual = float(np.linalg.norm(basis @ v - rhs))
        if residual < best[0]:
            best = (residual, v)
        if len(ids) == k:
            break
    return best[1]


def migrate(d, binding, fit=False):
    check(
        d.program is not None
        and d.name == binding.name
        and d.original.n == binding.count
        and stamp(d.source) == binding.raw["来源"],
        "拓扑与权重来源不同",
    )
    check(type(fit) is bool, "拟合请用布尔值")
    # Never silently drop a small weight to meet a target influence count.
    current = d.transfer.apply(binding.w)
    check((current > 1.0e-12).sum(1).max() <= binding.limit, "迁移后每点骨数超限，保留原权重")
    check(np.array_equal(current[binding.pins], binding.w[binding.pins]), "保护点权重变化")
    raw = binding.encode(d.after, current)
    naive = Binding(d.after, d.control, raw)
    change = np.flatnonzero((current[: binding.count] != binding.w).any(1))
    trial = current.copy()
    candidates = np.flatnonzero((current > 1.0e-12).sum(1) > 1)
    candidates = candidates[candidates >= binding.count]
    training = [case for case in binding.poses if case[-1]]
    held = [case for case in binding.poses[1:] if not case[-1]]
    note = dict(
        原点数=binding.count,
        新点数=d.transfer.count,
        新增点数=d.transfer.count - binding.count,
        旧点权重变化数=len(change),
        保护点数=len(binding.pins),
        保护权重峰差=0.0,
        新点混合数=len(candidates),
        参与拟合档=[case[0] for case in training] if fit else [],
        不参与拟合档=[case[0] for case in (held if fit else binding.poses[1:])],
    )
    if fit:
        check(
            training and held and each_moves(training) and each_moves(held),
            "拟合需分别指定校准与额外验证的骨动作",
        )
        check(len(candidates) > 0 and len(candidates) <= 16384, "拟合需要 1–16384 个多骨新增点")
        targets = []
        posed = []
        frames = []
        for _, reference, rot, _ in training:
            xyz = binding.positions(d.coarse, reference)
            targets.append(d.transfer.apply(binding.deform(xyz, rot))[candidates])
            posed.append(naive.positions(d.fine, reference)[candidates])
            frames.append(binding.transforms(rot))
        targets = np.array(targets)
        posed = np.array(posed)
        frames = np.array(frames)
        for ix, k in enumerate(candidates):
            ids = np.flatnonzero(current[k] > 1.0e-12)
            matrices = frames[:, ids, :3, :]
            moved = np.einsum("tbij,tj->tib", matrices[:, :, :, :3], posed[:, ix]) + matrices[
                :, :, :, 3
            ].transpose(0, 2, 1)
            trial[k] = 0.0
            trial[k, ids] = simplex(moved.reshape(-1, len(ids)), targets[:, ix].ravel(), current[k, ids])
        raw = binding.encode(d.after, trial)
    candidate = Binding(d.after, d.control, raw)
    check(np.array_equal(candidate.w[binding.pins], binding.w[binding.pins]), "重编码后保护权重改变")
    check(not ((candidate.w > 0) & (naive.w == 0)).any(), "拟合引入了新骨骼")
    delta = np.abs(naive.w - candidate.w)
    note.update(
        新点拟合数=int(np.sum((delta > 1.0e-10).any(1))),
        最大权重调整=float(delta.max()),
        每点最多骨数=int(np.count_nonzero(candidate.w, axis=1).max()),
        归一峰差=float(np.abs(candidate.w.sum(1) - 1.0).max()),
    )
    return naive, candidate, note


def each_moves(cases):
    return any(any(any(v) for v in row[2].values()) for row in cases)


def solve_original(
    w, ids, bones, points, frames, delta, train, edges, *, limit, deviation, jump, tolerance, stage=None
):
    """Fit selected columns with fixed mass. Held poses participate solely in rejection.

    points and delta are pose × selected vertex × XYZ in world mm, before skinning and
    relative to the current skinned result respectively. frames contains only adjustable
    bone transforms, in bones order. Edges and ids index the complete weight matrix.
    """
    train = np.asarray(train, bool)
    check(train.any() and not train.all(), "反求需要校准和留出姿势")
    # In a staged comparison an intermediate binding can have a residual. It must
    # still meet all weight restrictions and respond on real held-out poses.
    fit = train if stage is None else np.asarray(stage, bool)
    check(fit.shape == train.shape and fit.any() and not (fit & ~train).any(), "调权档只能选校准姿势")
    prior = w[np.ix_(ids, bones)]
    check(
        points.shape == delta.shape == (len(train), len(ids), 3)
        and frames.shape == (len(train), len(bones), 4, 4)
        and 2 <= len(bones) <= 8
        and len(ids)
        and len(edges)
        and all(np.isfinite(a).all() for a in (points, frames, delta, w[ids]))
        and (w[ids] >= 0).all()
        and np.max(np.abs(w[ids].sum(1) - 1)) < 2e-12,
        "反求输入维度不符",
    )
    moved = np.einsum("tbij,tnj->tnib", frames[:, :, :3, :3], points)
    moved += frames[:, None, :, :3, 3].swapaxes(2, 3)
    # Center on the first bone. The adjustable mass is fixed even at multi-bone seams.
    moved -= moved[:, :, :, :1].copy()
    # A second name for the same motion supplies no independent evidence.
    novel = [
        i
        for i in np.flatnonzero(~train)
        if not any(np.array_equal(moved[i], moved[j]) for j in np.flatnonzero(train))
    ]
    trial = prior.copy()
    blocked = []
    for i, row in enumerate(prior):
        A = moved[fit, i].reshape(-1, len(bones))
        mass = row.sum()
        singular = np.linalg.svd(A[:, 1:], compute_uv=False)
        if (
            mass == 0
            or len(singular) < len(row) - 1
            or singular[-1] * mass <= max(tolerance, singular[0] * mass * 1e-7)
        ):
            blocked.append(int(ids[i]))
            continue
        goal = delta[fit, i].ravel()
        if np.linalg.norm(goal.reshape(-1, 3), axis=1).max() > 1e-6:
            trial[i] = mass * simplex(A, (A @ row + goal) / mass, row / mass)
    if stage is not None:
        # Do not adjust weights whose predicted contribution is below the resolution
        # of every calibration sample. The residual still enters the common score.
        effect = np.einsum("tnib,nb->tni", moved[train], trial - prior)
        tiny = np.linalg.norm(effect, axis=2).max(0) <= tolerance
        trial[tiny] = prior[tiny]
    change = trial - prior
    shifts = np.zeros((len(w), len(bones)))
    shifts[ids] = change
    a, b = edges.T
    gap = float(np.abs(shifts[a] - shifts[b]).max())
    peak = float(np.abs(change).max())
    support = (w[ids] > 0).sum(1) - (prior > 0).sum(1) + (trial > 1e-12).sum(1)
    prediction = np.einsum("tnib,nb->tni", moved, change)
    errors = np.linalg.norm(prediction - delta, axis=2)
    original = np.linalg.norm(delta, axis=2)
    altered = np.max(np.abs(change), axis=1) > 1e-12
    blind = altered & (np.linalg.norm(prediction[novel], axis=2).max(0, initial=0.0) <= tolerance)
    failed = [
        why
        for bad, why in (
            (blocked, "可调骨无法区分或无可分配权重"),
            (not altered.any(), "校准未产生调整"),
            (blind.any(), "留出动作无法验证调整"),
            (support.max() > limit, "影响骨数超限"),
            (peak > deviation + 1e-12, "权重偏差超限"),
            (gap > jump + 1e-12, "邻点调整差超限"),
            (stage is None and errors[train].max() > tolerance, "校准超差"),
            (stage is None and errors[~train].max() > tolerance, "留出超差"),
        )
        if bad
    ]
    note = dict(
        选点数=len(ids),
        试调点数=int(altered.sum()),
        无法区分点=blocked,
        留出无响应点=ids[blind].tolist(),
        最大权重调整=peak,
        最大邻点调整差=gap,
        每点最多骨数=int(support.max()),
        归一峰差=float(np.abs(w[ids].sum(1) + change.sum(1) - 1).max()),
        原峰差mm=original.max(1).tolist(),
        试调峰差mm=errors.max(1).tolist(),
        未过=failed,
    )
    return (prior if failed else trial), note


def weight_inputs(doc, ctrl, raw, spec):
    from .pose_correct import surface_rows
    from .topology import distinct

    required = {"来源", "控制", "绑定", "可调骨", "点号", "偏差上限", "邻差上限", "容差mm", "目标面"}
    check(
        type(spec) is dict
        and set(spec) == required
        and [spec[k] for k in ("来源", "控制", "绑定")] == [stamp(v) for v in (doc, ctrl, raw)],
        "反求参数不全或与组合、控制、绑定不匹配",
    )
    rig = Binding(doc, ctrl, raw)
    names = spec["可调骨"]
    check(
        type(names) is list
        and 2 <= len(names) <= 8
        and all(k in rig.keys for k in names)
        and len(set(names)) == len(names),
        "需要 2–8 根不重复的可调骨",
    )
    bones = [rig.keys.index(k) for k in names]
    ids = distinct(spec["点号"], rig.count, "反求点号")
    check(
        0 < len(ids) <= 16384 and not len(np.intersect1d(ids, rig.pins)),
        "选 1–16384 个非保护点",
    )
    target = spec["目标面"]
    check(
        type(target) is dict and target.get("阶段") == "蒙皮后",
        "权重反求只接受隔离的蒙皮后目标",
    )
    poses = rig.poses[1:]
    primary = poses[0][0]
    _, rows, info, rest, f = surface_rows(doc, rig, primary, target, selection=ids)
    check(len(rows) == len(poses), "反求需要全部校准和留出档的目标")
    delta = np.stack([rows[name] for name, *_ in poses])
    return rig, ids, rest, f, delta, info, bones


def refit(doc, ctrl, raw, spec):
    return fit_binding(doc, ctrl, spec, weight_inputs(doc, ctrl, raw, spec))


def fit_binding(doc, ctrl, spec, inputs, *, stage=None, edges=None):
    rig, ids, rest, f, delta, info, bones = inputs
    raw, poses = rig.raw, rig.poses[1:]
    if edges is None:
        loops = face_loops(f)
        edges = np.column_stack((loops, loops[corner_order(f[:, 0])[1]]))
    points = np.stack([rig.positions(rest, ref)[ids] for _, ref, _, _ in poses])
    frames = np.stack([rig.transforms(rot)[bones] for _, _, rot, _ in poses])
    trial, note = solve_original(
        rig.w,
        ids,
        bones,
        points,
        frames,
        delta,
        [p[-1] for p in poses],
        edges,
        stage=stage,
        limit=rig.limit,
        deviation=number(spec["偏差上限"], 0, 1, "偏差上限"),
        jump=number(spec["邻差上限"], 0, 1, "邻差上限"),
        tolerance=number(spec["容差mm"], 1e-6, 100, "容差mm"),
    )
    note.update(
        可调骨=spec["可调骨"],
        目标面转换=info,
        档序=[p[0] for p in poses],
        校准档=[p[0] for p in poses if p[-1]],
        留出档=[p[0] for p in poses if not p[-1]],
    )
    if note["未过"]:
        return raw, note
    data = raw["权重"].copy()
    for j, b in enumerate(bones):
        if b == rig.base:
            continue
        col = rig.w[:, b].copy()
        col[ids] = np.where(trial[:, j] > 1e-12, trial[:, j], 0.0)
        if col.any():
            data[rig.keys[b]] = pack(col)
        else:
            data.pop(rig.keys[b], None)
    result = dict(raw, 权重=data)
    check_w = Binding(doc, ctrl, result).w
    expected = rig.w.copy()
    expected[np.ix_(ids, bones)] = trial
    check(
        np.max(np.abs(check_w - expected)) < 2e-12 and np.array_equal(check_w[rig.pins], rig.w[rig.pins]),
        "反求重编码改变权重",
    )
    return result, note
