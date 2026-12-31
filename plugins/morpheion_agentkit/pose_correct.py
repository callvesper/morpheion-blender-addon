# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Inverse skinning for a sculpt performed on a named posed mesh.

Keep the underlying material, weights, existing expressions and binding unchanged.
A correction is a separate shape key with explicit per-pose strengths.
"""

from copy import deepcopy

import numpy as np

from .core import check
from .pose import expansion, sparse, stamp
from .routes import number, vec
from .skinfield import Binding


def curve_gain(interval, value):
    """Bounded cubic activation with zero slopes at both ends."""
    start, end = interval
    t = min(1.0, max(0.0, (value - start) / (end - start)))
    if t < 1e-12 or t > 1 - 1e-12:
        return float(round(t))
    return t * t * (3 - 2 * t)


def _fit_curve(driver, gains, primary):
    # Invert smoothstep only on its interior. Saturated samples do not identify endpoints.
    points = [(driver[k], v) for k, v in gains.items() if 1e-6 < v < 1 - 1e-6]
    check(len(points) >= 2, "拟合强度曲线需要至少两个未饱和的自动目标")
    x, y = np.asarray(points).T
    t = 0.5 + np.sin(np.arcsin(2 * y - 1) / 3)
    check(np.ptp(t) > 1e-5 and np.ptp(x) > 1e-7, "驱动值或强度过于接近，无法确定曲线")
    # Fit x = start*(1-t) + end*t. Constrain the primary to the full-strength plateau.
    start, end = np.linalg.lstsq(np.column_stack((1 - t, t)), x, rcond=None)[0]
    check(abs(end - start) > 1e-7, "强度曲线无明确方向")
    if (driver[primary] - end) * (end - start) < 0:
        end = driver[primary]
        start = (1 - t) @ (x - end * t) / ((1 - t) @ (1 - t))
    check(abs(end - start) > 1e-7 and (end - start) * (driver[primary] - x.mean()) > 0, "主姿须在满强度一侧")
    return [float(start), float(end)]


def solve(
    binding, rotation, ids, desired, bound, *, targets=None, tolerance=0.0005, primary="主姿", driver=None
):
    """Fit a single material-space key to one or more posed world-space offsets.

    targets maps additional poses to (rotation, activation or "自动", desired offset).
    An optional scalar driver fits a shared smoothstep curve to automatic gains.
    Each observation is measured at the specified activation, without dividing
    noisy offsets by small activations. No changes to rest geometry or weights.
    """
    limit = number(bound, 1.0e-6, 1.0e4, "补形限移mm")
    indices = np.asarray(ids)
    delta = np.asarray(desired, float)
    check(
        indices.ndim == 1
        and 0 < len(indices) <= binding.count
        and indices.dtype.kind in "ui"
        and indices.min() >= 0
        and indices.max() < binding.count
        and np.all(indices[1:] > indices[:-1]),
        "补形点号须递增、互斥且不越界",
    )
    check(delta.shape == (len(indices), 3) and np.isfinite(delta).all(), "补形位移无效")
    check(not np.isin(indices, binding.pins).any(), "补形点包含保护点")
    tolerance = number(tolerance, 0, 1e4, "补形容差mm")
    samples = {primary: (rotation, 1.0, delta)}
    if targets is not None:
        check(
            type(targets) is dict and 0 < len(targets) < 48 and primary not in targets,
            "联合目标需要 1 至 47 个其他姿势",
        )
        samples.update(targets)

    auto = {name for name, (_, gain, _) in samples.items() if gain == "自动"}
    gains = {}
    for name, (_, activation, _) in samples.items():
        if name not in auto:
            gains[name] = number(activation, 0, 1, "补形强度")
            check(gains[name] > 0, "补形强度须大于零")
    if driver is not None:
        check(
            type(driver) is dict
            and auto
            and auto | {primary} <= set(driver)
            and not (set(driver) & (set(samples) - auto - {primary})),
            "驱动值须包含主姿和自动目标",
        )
        driver = {k: number(v, -1e6, 1e6, "驱动值") for k, v in driver.items()}

    def observations():
        for name, (rot, _, offsets) in samples.items():
            d = np.asarray(offsets, float)
            check(d.shape == delta.shape and np.isfinite(d).all(), f"{name} 的目标位移无效")
            lin = binding.transforms(rot)[:, :3, :3].reshape(len(binding.keys), 9)
            jac = (binding.w[indices] @ lin).reshape(-1, 3, 3)
            yield name, jac, d

    # Keep the existing conditioning check before estimating activations.
    least = float("inf")
    for name, jac, d in observations():
        sigma = float(np.linalg.svd(jac, compute_uv=False).min())
        least = min(least, sigma)
        check(sigma >= 0.05 and (np.linalg.det(jac) > 0).all(), f"{name} 局部蒙皮接近压扁或反向，请先调权重")
        if name == primary:
            reference = np.linalg.solve(jac, delta[..., None])[..., 0]

    def fit_key(estimate=None):
        normal = np.zeros((len(indices), 3, 3))
        rhs = np.zeros_like(delta)
        for name, jac, d in observations():
            if estimate is not None and name in auto:
                moved = (jac @ estimate[..., None])[..., 0]
                energy = float(np.sum(moved**2))
                check(energy > 1e-16, "主姿位移不足，无法辨识强度")
                gains[name] = float(np.clip(np.sum(moved * d) / energy, 0, 1))
            gain = gains[name]
            trans = jac.transpose(0, 2, 1)
            normal += gain**2 * (trans @ jac)
            rhs += gain * (trans @ d[..., None])[..., 0]
        return np.linalg.solve(normal, rhs[..., None])[..., 0]

    shift = reference
    extra = {}
    if targets:
        # Fix primary gain at 1 to remove scale ambiguity. Alternate bounded
        # per-pose projections and one shared 3x3 least-squares solve per point.
        for step in range(128):
            updated = fit_key(shift)
            change = np.max(abs(updated - shift))
            shift = updated
            if not auto or change <= 1e-8 * max(1, np.max(abs(shift))):
                break
        else:
            raise ValueError("自动强度未收敛，请增加已知强度或调整主姿")
    if auto:
        inferred = {k: gains[k] for k in samples if k in auto}
        extra.update(自动强度=inferred, 迭代=step + 1)
        if driver is not None:
            interval = _fit_curve(driver, inferred, primary)
            extra["强度区间"] = interval
            extra["自动强度"] = {k: curve_gain(interval, v) for k, v in driver.items() if k != primary}
            gains.update(extra["自动强度"])
            shift = fit_key()
    peak = float(np.linalg.norm(shift, axis=1).max())
    check(peak <= limit and (np.linalg.norm(shift, axis=1) > 1.0e-6).all(), "反解位移超限或小于保存精度")
    q = np.zeros((binding.count, 3))
    q[indices] = shift
    key = sparse(np.zeros_like(q), q)
    index, rest = expansion(key, binding.count)
    check(np.array_equal(indices, index), "保存补形时点序变化")
    stored = float(np.linalg.norm(rest, axis=1).max())
    check(stored <= limit, "存储补形超限")
    diff = 0.0
    rows = {}
    baseline = total = 0.0
    for name, jac, d in observations():
        gain = gains[name]
        error = np.linalg.norm(gain * (jac @ rest[..., None])[..., 0] - d, axis=1)
        worst = int(error.argmax())
        value = float(error[worst])
        diff = max(diff, value)
        check(
            value <= tolerance,
            f"{name} 点 {indices[worst]} 回投误差 {value:.8g} mm 超过容差 {tolerance:g} mm",
        )
        if targets:
            before = np.linalg.norm(gain * (jac @ reference[..., None])[..., 0] - d, axis=1)
            baseline += float(np.mean(before**2))
            total += float(np.mean(error**2))
            rows[name] = dict(
                强度=gain,
                峰差mm=value,
                峰差点=int(indices[worst]),
                均方根mm=float(np.sqrt(np.mean(error**2))),
            )
    detail = {}
    if targets:
        detail = dict(
            逐姿=rows,
            容差mm=tolerance,
            单姿外推均方根mm=(baseline / len(rows)) ** 0.5,
            联合均方根mm=(total / len(rows)) ** 0.5,
        )
    return key, dict(
        **extra,
        **detail,
        点数=len(indices),
        静止域峰移mm=stored,
        目标峰移mm=float(np.linalg.norm(delta, axis=1).max()),
        最小奇异值=least,
        回投峰差mm=diff,
        区外峰移mm=0.0,
    )


def decode(payload, count):
    if type(payload) is dict:
        return expansion(payload, count)
    check(
        type(payload) is list
        and 0 < len(payload) <= count
        and all(type(r) is list and len(r) == 4 and type(r[0]) is int for r in payload),
        "点移mm 用稀疏数据或 [点号, dx, dy, dz] 数组",
    )
    return [v[0] for v in payload], [vec(v[1:], 3, 1.0e4, "点移mm") for v in payload]


def surface_targets(doc, rig, primary, spec, *, selection=None):
    ids, rows, report, _, _ = surface_rows(doc, rig, primary, spec, selection=selection)
    payload = {name: [[int(i), *v] for i, v in zip(ids, delta.tolist())] for name, delta in rows.items()}
    fields = dict(点移mm=payload.pop(primary))
    if payload:
        fields["联合目标mm"] = payload
    return fields, report


def surface_rows(doc, rig, primary, spec, *, selection=None):
    """Validate targets once and align world deltas (mm) to the requested material IDs."""
    from .bend import matrix
    from .function_mesh import unpack

    check(
        type(spec) is dict and set(spec) == {"阶段", "坐标系", "逐姿"}, "目标面需给阶段、坐标系和逐姿数据"
    )
    stage, space, cases = spec["阶段"], spec["坐标系"], spec["逐姿"]
    check(stage in ("蒙皮前", "蒙皮后") and space in ("世界mm", "局部mm"), "目标面阶段或坐标系无效")
    poses = {k: (ref, rot) for k, ref, rot, _ in rig.poses[1:]}
    check(
        type(cases) is dict and primary in cases and cases.keys() <= poses.keys(),
        "目标面缺主姿或档位未知",
    )
    part = next(p for p in doc["部件"] if p["名称"] == rig.name)
    _, rest, faces = unpack(part["形体"]["函数面"])
    observations, report = {}, {}
    active = np.zeros(rig.count, bool)
    pinned = np.zeros(rig.count, bool)
    pinned[rig.pins] = True

    def mesh(data):
        meta, v, f = unpack(data)
        check(
            meta["类型"] == "直建" and len(v) == rig.count and np.array_equal(f, faces),
            "目标面缺测，点数、面序或点号与原网格不符",
        )
        return v

    for name, sample in cases.items():
        check(
            type(sample) is dict and ("局部到世界" in sample) == (space == "局部mm"),
            f"{name} 局部坐标须提供局部到世界矩阵，世界坐标不可重复变换",
        )
        fields = sample.keys() - {"局部到世界"}
        if fields == {"点对mm"}:
            pairs = sample["点对mm"]
            check(
                type(pairs) is list
                and 0 < len(pairs) <= rig.count
                and all(
                    type(r) is list and len(r) == 7 and type(r[0]) is int and 0 <= r[0] < rig.count
                    for r in pairs
                ),
                f"{name} 点对需要原点号、基面和目标各三列毫米坐标",
            )
            ids = np.array([r[0] for r in pairs])
            check(len(np.unique(ids)) == len(ids), f"{name} 原点号重复")
            points = np.array([vec(r[1:], 6, 1e5, "点对mm") for r in pairs])
            source, goal = points[:, :3], points[:, 3:]
        else:
            check(fields in ({"目标"}, {"目标", "基面"}), "逐姿需给目标直建面或同号点对")
            ids = np.arange(rig.count)
            source = mesh(sample["基面"]) if "基面" in sample else None
            goal = mesh(sample["目标"])
        if space == "局部mm":
            m = matrix(sample["局部到世界"])
            goal = goal @ m[:3, :3].T + m[:3, 3]
            if source is not None:
                source = source @ m[:3, :3].T + m[:3, 3]

        ref, rot = poses[name]
        base = rig.positions(rest, ref)
        posed = rig.deform(base, rot)
        expected = (base if stage == "蒙皮前" else posed)[ids]
        error = None
        if source is None:
            source = expected
        else:
            # Keep measured differences independent of the base morph's float32 storage.
            error = float(np.linalg.norm(source - expected, axis=1).max())
            check(error <= 0.0005, f"{name} 基面峰差 {error:g} mm，请核对点号、阶段和坐标系")
        delta = goal - source
        lengths = np.linalg.norm(delta, axis=1)
        moved = lengths > 1e-6
        check(not (lengths[pinned[ids]] > 1e-9).any(), f"{name} 目标面改变保护点")
        active[ids[moved]] = True
        if stage == "蒙皮前":
            trial = base.copy()
            trial[ids] += delta
            delta = rig.deform(trial, rot)[ids] - posed[ids]
        order = np.argsort(ids)
        observations[name] = ids[order], delta[order]
        report[name] = dict(
            实测点数=len(ids), 缺测点数=rig.count - len(ids), 变化点数=int(moved.sum()), 基面峰差mm=error
        )

    union = np.flatnonzero(active)
    if selection is not None:
        check(not len(np.setdiff1d(union, selection)), "目标面改变反求选区外的点")
        union = selection
    check(len(union), "目标面没有超过保存精度的变化")
    payload = {}
    for name, (ids, delta) in observations.items():
        missing = np.setdiff1d(union, ids, assume_unique=True)
        check(not len(missing), f"{name} 联合目标缺测 {len(missing)} 点 {missing[:8].tolist()}")
        # Keep zero targets in individual poses. Sparse encoding drops those constraints.
        payload[name] = delta[np.searchsorted(ids, union)]
    info = dict(阶段=stage, 坐标系=space, 逐姿=report, 原点数=rig.count, 目标点数=len(union))
    return union, payload, info, rest, faces


def apply(doc, ctrl, raw, spec, *, include_targets=False):
    check(
        type(spec) is dict
        and set(spec) == {"来源", "控制", "绑定", "补形"}
        and [spec[k] for k in ("来源", "控制", "绑定")] == [stamp(v) for v in (doc, ctrl, raw)],
        "补形与组合、控制、绑定不匹配",
    )
    items = spec["补形"]
    check(type(items) is list and 0 < len(items) <= 24, "需要 1 至 24 个补形")
    rig = Binding(doc, ctrl, raw)
    out = deepcopy(ctrl)
    result = dict(raw, 试姿=deepcopy(raw["试姿"]))
    states = {k: r for k, _, r, _ in rig.poses[1:]}
    enabled = {k: {} for k in states}
    records = {}
    occupied = {k: set() for k in states}
    converted = []
    for row in items:
        source_info = None
        if type(row) is dict and "目标面" in row:
            check(type(row.get("姿势")) is str and row["姿势"] in states, "目标面需要已知主姿")
            check("点移mm" not in row and "联合目标mm" not in row, "目标面与手填点移互斥")
            row = row.copy()
            fields, source_info = surface_targets(doc, rig, row["姿势"], row.pop("目标面"))
            row.update(fields)
        converted.append(row)
        check(
            type(row) is dict
            and {"名称", "姿势", "点移mm", "限移mm"}
            <= set(row)
            <= {"名称", "姿势", "点移mm", "限移mm", "同用", "作用域", "联合目标mm", "容差mm", "驱动值"},
            "补形需要名称、姿势、点移mm、限移mm",
        )
        key, pose = row["名称"], row["姿势"]
        check(
            type(key) is str and key not in out["形态"] and type(pose) is str and pose in states,
            "补形重名或找不到指定姿势",
        )
        shared = row.get("同用", {})
        check(
            type(shared) is dict and pose not in shared and set(shared) <= set(states), "同用姿势未知或重复"
        )
        idx, d = decode(row["点移mm"], rig.count)
        targets = None
        if "联合目标mm" in row:
            requested = row["联合目标mm"]
            check(
                type(requested) is dict and requested and set(requested) <= set(shared),
                "联合目标须为同用中一个或多个已知姿势",
            )
            targets = {}
            for name, payload in requested.items():
                ids, offsets = decode(payload, rig.count)
                check(np.array_equal(idx, ids), f"{name} 联合目标须与主姿点号和顺序一致")
                targets[name] = (states[name], shared[name], offsets)
        else:
            check("容差mm" not in row, "只有联合目标可指定容差")
        auto = {k for k, v in shared.items() if v == "自动"}
        driver = row.get("驱动值")
        if "驱动值" in row:
            check(
                type(driver) is dict and auto and set(driver) == auto | {pose}, "驱动值只填主姿与全部自动姿势"
            )
        check(
            not auto or (targets and (driver is not None or auto <= set(targets))),
            "自动姿势须有联合目标，或提供驱动值曲线",
        )
        edit, note = solve(
            rig,
            states[pose],
            idx,
            d,
            row["限移mm"],
            targets=targets,
            tolerance=row.get("容差mm", 0.0005),
            primary=pose,
            driver=driver,
        )
        out["形态"][key] = {rig.name: edit}
        if "作用域" in row:
            out.setdefault("作用域", {})[key] = {rig.name: deepcopy(row["作用域"])}
        shared = {**shared, **note.get("自动强度", {})}
        for k, v in {pose: 1.0, **shared}.items():
            if k in auto and v == 0:
                continue
            weight = number(v, 0.0, 1.0, "补形强度")
            check(weight > 0 and not occupied[k].intersection(idx), "同一试姿内请合写重叠点，强度须大于零")
            occupied[k].update(idx)
            enabled[k][key] = weight
        records[key] = dict(**note, 姿势=pose, 同用=shared)
        if source_info is not None:
            records[key]["目标面转换"] = source_info
    # Keep user controls intact and use dedicated new entries for the corrected keys.
    seen = set(rig.cases)
    for i, entry in enumerate(result["试姿"]):
        additions = enabled[entry["名称"]]
        if not additions:
            continue
        check(not entry.get("回位"), "回位档不能启用补形")
        weights, turn = rig.cases[entry.get("动作", "静止")]
        name = "关节补形" + str(i + 1)
        while name in seen:
            name += "_"
        seen.add(name)
        entry["动作"] = name
        out["复测"].append(dict(名称=name, 形态={**weights, **additions}, 旋转度=turn))
    if len(out["复测"]) > 48:
        used = {k["动作"] for k in result["试姿"] if "动作" in k}
        out["复测"] = [k for k in out["复测"] if k["名称"] in used]
    Binding(doc, out, result)
    if include_targets:
        return out, result, records, dict(spec, 补形=converted)
    return out, result, records


def contact_rows(closed, field, closure, *, pins=(), limit):
    """Convert a final seam fit to existing sparse target rows at one activation."""
    from .aperture import contact_field

    amount = number(closure, 0, 1, "闭合量")
    check(isinstance(field, dict), "需要合缝参数")
    delta = contact_field(closed, **field)
    active = np.flatnonzero(np.any(delta != 0, axis=1))
    check(
        len(active) > 0 and not np.isin(active, pins).any(),
        "合缝未覆盖测点或触及保护点",
    )
    check(
        np.max(abs(delta)) <= number(limit, 1e-6, 1e4, "补形限移mm"), "满幅合缝超出限移"
    )
    return [[int(i), 0.0, 0.0, float(delta[i, 2] * amount**3)] for i in active]
