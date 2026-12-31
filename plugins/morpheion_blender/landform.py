# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Physical scale-space inspection on one connected sheet, in world mm.

A feature is a geometric candidate, not a decision about a crease's artistic
intent. Compare identical material samples, even if the strongest point moves.
"""

import numpy as np

from collections import Counter
from .adaptive import local_mesh
from .core import check, quadratic
from .inspect_surface import graph
from .routes import number

MIN_SAMPLES, MAX_SAMPLES = 22, 4096
NORMAL_MIN = 0.25
ANGLES = np.arange(12) * np.pi / 12
AXES = np.stack((np.cos(ANGLES), np.sin(ANGLES)))


class Patch:
    """Trim the support before building adjacency. Keep the full fans at its rim."""

    def __init__(self, mesh, k, radius):
        check(type(k) is int and 0 <= k < len(mesh["v"]), "中心点号越界")
        radius = number(radius, 0.05, 80, "半径")
        self.radius = radius
        self.ix, rev, self.p, self.f, _, self.d = local_mesh(mesh, [k], radius)
        self.k = int(rev[k])
        self.edges, self.nbr, self.n, self.bad, self.stats = graph(self.p, self.f, cap=32)
        check(
            not any(v for key, v in self.stats.items() if key not in ("开口边", "孤点")),
            "局部拓扑异常，先复查非流形、绕序与退化面",
        )
        check(not self.bad[self.k], "中心点位于开口边、孤点或非常规网格")
        a, b, c = self.p[self.f].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
        self.mass = np.bincount(self.f.ravel(), weights=np.repeat(area, 3), minlength=len(self.p))
        self.sheet = self.connected(self.k, self.d < 2 * radius)
        self.distance = np.where(self.sheet, self.d, np.inf)

    def connected(self, k, possible):
        # Never jump over an opening or use another layer touching this one.
        possible = possible & (self.n @ self.n[k] > NORMAL_MIN)
        return self.component(k, possible)

    def component(self, k, possible):
        """Connectivity only. Fitting support must additionally pass the normal gate."""
        seen = np.zeros(len(self.p) + 1, bool)
        seen[-1] = True
        seen[k] = True
        front = [k]
        while len(front):
            ids = self.nbr[front].ravel()
            ids = np.unique(ids[~seen[ids]])
            seen[ids] = True
            front = ids[possible[ids] & ~self.bad[ids]]
        return seen[:-1] & possible

    def stations(self, cap, fixed=None):
        points = np.flatnonzero(self.distance <= self.radius)
        if fixed is not None:
            check(type(fixed) is list and 1 <= len(fixed) <= 512 and
                  all(type(i) is int for i in fixed) and len(set(fixed)) == len(fixed),
                  "固定测点须为 1–512 个不重复的整数点号")
            local = {int(self.ix[i]): i for i in points}
            check(all(i in local for i in fixed), "固定测点须在半径内且属于中心的同侧连通面")
            use = [local[i] for i in fixed]
            check(use[0] == self.k, "固定测点首项须为中心")
        elif len(points) <= cap:
            return points, 0.0
        else:
            use = [self.k]
        # Farthest-point sampling on the initial surface. Include the user's
        # point, and report the largest distance to a station.
        p = self.p[points]
        gaps = np.full(len(p), np.inf)
        for i in range(cap if fixed is None else len(use)):
            d = p - self.p[use[i]]
            gaps = np.minimum(gaps, np.einsum("ij,ij->i", d, d))
            if fixed is None and i + 1 < cap:
                use.append(int(points[gaps.argmax()]))
        return np.asarray(use), float(np.sqrt(gaps.max()))

    def scales(self, cap, stations=None):
        # A lower bound on a usable physical window. A station must still pass
        # the topology, angular coverage and condition checks at every level.
        if stations is None:
            stations, _ = self.stations(cap)
        points = self.p[self.sheet]
        far = 0.0
        if len(points) >= MIN_SAMPLES:
            for k in stations:
                delta = points - self.p[k]
                squared = np.einsum("ij,ij->i", delta, delta)
                far = max(far, float(np.partition(squared, MIN_SAMPLES - 1)[MIN_SAMPLES - 1]))
        r = self.radius
        low = min(0.8 * r, max(0.35 * r, 1.02 * np.sqrt(far)))
        high = min(r, max(0.8 * r, low + 0.35 * r))
        if low <= 0.35 * r:
            return [0.35 * r, 0.55 * r, 0.8 * r]
        return [float(low), float((low + high) * 0.5), float(high)]

    def support(self, i, r, *, strict=False):
        d = self.p - self.p[i]
        nearby = (np.einsum("ij,ij->i", d, d) < r * r) & self.sheet
        ids = np.flatnonzero(self.connected(i, nearby))
        reason = None
        if self.bad[ids].any():
            reason = "触及开口或异常点"
        elif len(ids) < MIN_SAMPLES:
            reason = "样本不足22点"
        elif len(ids) > MAX_SAMPLES:
            reason = "样本超过4096点"
        if reason:
            check(not strict, reason)
            return None
        return ids


def frame(p, w):
    origin = w @ p
    x = p - origin
    values, vectors = np.linalg.eigh((x.T * w) @ x)
    check(values[-1] > 1e-14 and values[1] > 0.05 * values[-1], "截面退化或近共线")
    return vectors[:, 0]


def directions(p, ids, k, n, w):
    normal = frame(p[ids], w)
    if normal @ n < 0:
        normal = -normal
    delta = p[ids] - p[k]
    # The same material edge is used as azimuth zero under rigid rotation.
    x = delta[0 if ids[0] != k else 1]
    y = np.cross(normal, x)
    check(np.linalg.norm(y) > 1e-10 and normal @ n > 0.45, "局部法线折返")
    y /= np.linalg.norm(y)
    return np.stack((np.cross(y, normal), y, normal))


def detail(x, y, z, root):
    """Fit a quadratic, removing the exact normal-square term on round supports."""
    design = quadratic(x, y) * root[:, None]
    coef, _, rank, s = np.linalg.lstsq(design, np.column_stack((z, z * z)) * root[:, None], rcond=None)
    check(rank == 6 and s[-1] > 0.003 * s[0], "邻域采样退化")
    h, b = (np.column_stack((z, z * z)) * root[:, None] - design @ coef).T
    alpha = h @ b / max(b @ b, 1e-20)
    c = coef[:, 0] - alpha * coef[:, 1]
    trace = c[3] + c[5]
    strong = 0.5 * (trace + np.copysign(np.hypot(c[3] - c[5], c[4]), trace))
    if alpha * strong > 0 and abs(alpha) <= 2.2 * abs(strong) and abs(alpha) * max(abs(z)) < 0.85:
        h = h - alpha * b
    return h, design


def recognize(x, y, h, root, design):
    """Match trend-free transverse profiles. Discard broad cubic variation."""
    u = x[:, None] * AXES[0] + y[:, None] * AXES[1]
    rows = [
        ("脊沟", np.exp(-0.5 * (u / 0.15) ** 2)),
        ("脊沟", np.exp(-0.5 * (u / 0.235) ** 2)),
        ("台阶", np.tanh(u / 0.115)),
        ("台阶", np.tanh(u / 0.22)),
        ("短折", abs(u)),
    ]
    for period in (0.45, 0.65, 0.9):
        phase = 2 * np.pi * u / period
        rows.extend([("波纹", np.sin(phase)), ("波纹", np.cos(phase))])
    # Do not call an ordinary changing smooth curvature a step.
    rows.append(("缓变", u**3))
    patterns = np.hstack([r for _, r in rows]) * root[:, None]
    basis = np.linalg.qr(design, mode="reduced")[0]
    patterns -= basis @ (basis.T @ patterns)
    norm = np.sqrt(np.einsum("ij,ij->j", patterns, patterns))
    fit = (h @ patterns) / np.maximum(norm, 1e-12)
    fit[norm < 0.015] = 0
    j = int(np.argmax(abs(fit)))
    i, angle = divmod(j, len(ANGLES))
    ratio = float(fit[j] ** 2 / max(h @ h, 1e-20))
    kind = rows[i][0]
    if kind == "脊沟":
        kind = "凸脊" if fit[j] > 0 else "凹沟"
    if ratio < 0.55:
        kind = "混合"
    return kind, angle, ratio


def window(p, ids, k, n, mass, radius):
    """Return the exact tangent coordinates and outer azimuths used by the fit."""
    delta = p[ids] - p[k]
    distance = np.linalg.norm(delta, axis=1) / radius
    w = mass[ids] * np.maximum(0, 1 - distance**2)
    check(w.sum() > 0, "无样本")
    w /= w.sum()
    axes = directions(p, ids, k, n, w)
    x, y, z = ((delta / radius) @ axes.T).T
    outer = (x * x + y * y > 0.18) & (distance < 1.05)
    angles = np.sort(np.arctan2(y[outer], x[outer]))
    return w, axes, x, y, z, angles


def measure(p, ids, k, n, mass, radius, threshold):
    w, axes, x, y, z, angles = window(p, ids, k, n, mass, radius)
    check(len(angles) >= 8 and np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() < 1.4, "邻域方向缺口过大")
    root = np.sqrt(w)
    h, design = detail(x, y, z, root)
    rms = float(np.linalg.norm(h) * radius)
    result = dict(残差mm=round(rms, 8), 样本数=len(ids), 类型="平顺")
    if rms >= threshold:
        kind, angle, ratio = recognize(x, y, h, root, design)
        result.update(类型=kind, 解释比=round(ratio, 5), 横向=(AXES[:, angle] @ axes[:2]).round(6).tolist())
    return result


def extended(p, ids, k, n, mass, radius, reading):
    """Resolve off-axis shoulders of a trough by fitting BOTH flanks around the peak."""
    delta = p[ids] - p[k]
    distance = np.linalg.norm(delta, axis=1) / radius
    w = mass[ids] * np.maximum(0, 1 - distance**2)
    w /= w.sum()
    axes = directions(p, ids, k, n, w)
    x, y, z = ((delta / radius) @ axes.T).T
    root = np.sqrt(w)
    h, design = detail(x, y, z, root)
    basis = np.linalg.qr(design, mode="reduced")[0]
    first = np.array(reading["横向"]) @ axes[:2].T
    angle = np.arctan2(first[1], first[0])
    best = None
    # Near an isolated groove, looking at just one side makes a tanh
    # appear to fit very well. Compare shifted troughs, folds and steps.
    for theta in angle + np.radians(np.arange(-12, 13, 3)):
        axis = np.array([np.cos(theta), np.sin(theta)])
        u = x * axis[0] + y * axis[1]
        transverse = -x * axis[1] + y * axis[0]
        offsets = np.arange(-8, 9) * 0.055
        t = u[:, None] - offsets
        templates = []
        for width in (0.12, 0.17, 0.23, 0.31, 0.4):
            templates.append(("脊沟", np.exp(-0.5 * (t / width) ** 2)))
        for width in (0.07, 0.15, 0.24):
            templates.append(("台阶", np.tanh(t / width)))
        templates.append(("短折", abs(t)))
        templates.append(("短折", abs(t) * np.exp(-0.5 * (transverse[:, None] / 0.7) ** 2)))
        templates.append(("缓变", t**3))
        periods = np.linspace(0.32, 1.15, len(offsets))
        for fun in (np.sin, np.cos):
            templates.append(("波纹", fun((2 * np.pi * u[:, None]) / periods)))
        patterns = np.hstack([v for _, v in templates]) * root[:, None]
        patterns -= basis @ (basis.T @ patterns)
        norm = np.sqrt(np.einsum("ij,ij->j", patterns, patterns))
        fit = (h @ patterns) / np.maximum(norm, 1e-12)
        fit[norm < 0.01] = 0
        idx = int(np.argmax(abs(fit)))
        i, j = divmod(idx, len(offsets))
        if best is None or abs(fit[idx]) > best[0]:
            kind = templates[i][0]
            if kind == "脊沟":
                kind = "凸脊" if fit[idx] > 0 else "凹沟"
            shift = 0.0 if kind in ("波纹", "缓变") else offsets[j]
            best = abs(fit[idx]), kind, axis @ axes[:2], shift
    value, kind, direction, shift = best
    ratio = value**2 / max(h @ h, 1e-20)
    where = delta @ direction - shift * radius
    target = int(ids[np.argmin((where * 2) ** 2 + np.sum(delta * delta, axis=1) * 0.2)])
    reading.update(
        类型=kind if ratio >= 0.6 else "混合",
        解释比=round(float(ratio), 5),
        横向=direction.round(6).tolist(),
        形状中心=target,
    )


def sample(patch, scales, threshold, after=None, cap=181, *, selection=None):
    ids, gap = patch.stations(cap) if selection is None else selection
    side = [patch.p]
    if after is not None:
        check(after.shape == patch.p.shape and np.isfinite(after).all(), "点号数量不一致或坐标无效")
        side.append(after)
    rows = []
    for k in ids:
        trials = []
        missing = []
        for level, scale in enumerate(scales):
            readings = []
            reasons = []
            try:
                hood = patch.support(int(k), scale, strict=True)
            except ValueError as exc:
                reasons.append(str(exc))
                readings = [None] * len(side)
            else:
                for p in side:
                    try:
                        readings.append(measure(p, hood, k, patch.n[k], patch.mass, scale, threshold))
                    except ValueError as exc:
                        reasons.append(str(exc))
                        readings.append(None)
            if reasons:
                missing.append([level, *dict.fromkeys(reasons)])
            trials.append(readings)
        row = dict(点=int(patch.ix[k]), 距离mm=round(float(patch.d[k]), 6), 分档=trials)
        if missing:
            row["缺测项"] = missing
        rows.append(row)
    for level, scale in enumerate(scales):
        for index, p in enumerate(side):
            strongest = sorted(
                zip(ids, rows), key=lambda item: -(item[1]["分档"][level][index] or {}).get("残差mm", 0)
            )
            for k, row in strongest:
                if k != strongest[0][0] and k != patch.k:
                    continue
                reading = row["分档"][level][index]
                if reading and "横向" in reading:
                    hood = patch.support(int(k), scale)
                    extended(p, hood, k, patch.n[k], patch.mass, scale, reading)
                    reading["形状中心"] = int(patch.ix[reading["形状中心"]])
    return rows, gap


def summarize(rows, level, side, threshold=None):
    samples = [(row["点"], row["分档"][level][side]) for row in rows]
    valid = [(k, r) for k, r in samples if r]
    stats = {}
    if threshold is not None:
        values = [r["残差mm"] for _, r in valid]
        stats = dict(中位数mm=float(np.median(values)) if values else None,
                     达阈点=sum(v >= threshold for v in values))
    if not valid:
        return dict(已测=0, 缺测=len(rows), 峰值mm=None, **stats)
    k, r = max(valid, key=lambda pair: pair[1]["残差mm"])
    return dict(
        已测=len(valid),
        缺测=len(samples) - len(valid),
        峰值mm=r["残差mm"],
        峰点=k,
        峰型=r["类型"],
        形状中心=r.get("形状中心"),
        均方根mm=round(float(np.sqrt(np.mean([a["残差mm"] ** 2 for _, a in valid]))), 8),
        **stats,
    )


def compare(rows, level, p, threshold, span, *, fixed=False):
    paired = [(row["点"], *row["分档"][level]) for row in rows if all(row["分档"][level])]
    if not paired:
        return dict(可比点=0, 疑似转移=None)
    ids = np.asarray([k for k, _, _ in paired])
    a, b = np.array([[x["残差mm"], y["残差mm"]] for _, x, y in paired]).T
    i, j = int(a.argmax()), int(b.argmax())
    growth = b - a
    crossed = (a < threshold) & (b >= threshold)
    new = (b >= threshold) & (growth > threshold * 0.4)
    # A broad ridge may have nearly equal peaks far apart. Crossing the
    # old maximum's location alone is not evidence of a transferred defect.
    far = np.linalg.norm(p[ids] - p[ids[i]], axis=1) > span * 0.35
    transfer = new & far & (b >= 0.5 * a[i]) & (a[i] >= threshold) & (b[i] < a[i] - 0.4 * threshold)
    worst = int(growth.argmax())

    def pair(index):
        return dict(点=int(ids[index]), 前后mm=[float(a[index]), float(b[index])])

    stats = {}
    if fixed:
        stats = dict(前后中位数mm=[float(np.median(a)), float(np.median(b))],
                     前后达阈点=[int((a >= threshold).sum()), int((b >= threshold).sum())],
                     降至阈下点=int(((a >= threshold) & (b < threshold)).sum()),
                     持续达阈点=int(((a >= threshold) & (b >= threshold)).sum()))
    return dict(
        可比点=len(paired),
        原峰=pair(i),
        现峰=pair(j),
        最大增量=pair(worst),
        新增超限点=int(crossed.sum()),
        新增点号=ids[crossed][:64].tolist(),
        升高点=int(new.sum()),
        疑似转移=bool(transfer.any()),
        转移点数=int(transfer.sum()),
        转移点号=ids[transfer][:64].tolist(),
        **stats,
    )


def inspect(mesh, k, radius, *, scales=None, threshold=0.01, other=None, cap=181, verbose=False, adapt=False):
    check(other is None or other.shape == mesh["v"].shape, "前后材料点数不符")
    fixed = k if type(k) is list else None
    if fixed is not None:
        check(bool(fixed), "固定测点不能为空")
        k = fixed[0]
    patch = Patch(mesh, k, radius)
    r = patch.radius
    check(type(cap) is int and 8 <= cap <= 512, "测点上限为 8–512")
    check(type(adapt) is bool and not (adapt and scales is not None), "适配与指定尺度二选一")
    selection = patch.stations(cap, fixed)
    if adapt:
        scales = patch.scales(cap, selection[0])
    scales = scales if scales is not None else [0.35 * r, 0.55 * r, 0.8 * r]
    check(type(scales) is list and 2 <= len(scales) <= 5, "需要 2–5 个尺度")
    scales = [number(x, 0.01, r, "尺度") for x in scales]
    check(scales == sorted(set(scales)), "尺度需从小到大且不重复")
    threshold = number(threshold, 1e-6, 5, "阈值")
    rows, gap = sample(patch, scales, threshold, None if other is None else other[patch.ix], selection=selection)
    center = next(r for r in rows if r["点"] == k)
    report = dict(
        中心=k,
        半径mm=r,
        阈值mm=threshold,
        抽样点=len(rows),
        最远采样间距mm=round(gap, 6),
        尺度=[],
        中心分档=center["分档"],
    )
    if adapt:
        report["尺度适配"] = "按原面测站第22点距离选窗。仅改变检测尺度，依旧逐档检查覆盖。"
    side = int(other is not None)
    limit = threshold if fixed is not None else None
    if fixed is not None:
        report["固定测点"] = True
    for i, s in enumerate(scales):
        entry = dict(半径mm=s, 现状=summarize(rows, i, side, limit))
        if other is not None:
            entry.update(原面=summarize(rows, i, 0, limit),
                         同点=compare(rows, i, mesh["v"], threshold, s, fixed=fixed is not None))
        reasons = Counter(
            text for row in rows for idx, *info in row.get("缺测项", []) if idx == i for text in info
        )
        if reasons:
            entry["缺测原因"] = dict(reasons)
        report["尺度"].append(entry)
    if side:
        report["新增超限项"] = sum(s["同点"].get("新增超限点", 0) for s in report["尺度"])
    report["新增缺测"] = sum(1 for row in rows for pair in row["分档"] if side and pair[0] and not pair[1])
    report["疑似转移"] = any(e.get("同点", {}).get("疑似转移") for e in report["尺度"])
    report["缺测"] = sum(1 for row in rows for pair in row["分档"] if not all(pair))
    labels = Counter(e["现状"]["峰型"] for e in report["尺度"] if e["现状"].get("峰型"))
    report["主特征"] = next((name for name, count in labels.items() if count > len(scales) // 2), "分档待判")
    report["范围"] = "同侧连通的材料点，按几何残差判断。自然褶和修形意图需目检。"

    if verbose:
        report["逐点"] = rows
    return report
