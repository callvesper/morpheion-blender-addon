# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Section charts in world millimetres. Each path frame has minimal rotation between samples."""

import numpy as np

from .core import check
from .routes import number, vec


def interpolate(stations, steps, at=None, *, slopes=None, flat_ends=False):
    """Nonuniform cubic Hermite, monotone by default. Optional derivatives per axial mm."""
    z = stations[:, 0]
    y = stations[:, 1:]
    h = np.diff(z)
    check((h > 1e-4).all(), "截面高度须严格递增，不能重叠")
    slope = np.diff(y, axis=0) / h[:, None]
    tangent = np.zeros_like(y)
    tangent[0], tangent[-1] = slope[0], slope[-1]
    a, b = slope[:-1], slope[1:]
    same = (a * b) > 0
    wa, wb = (2 * h[1:] + h[:-1])[:, None], (h[1:] + 2 * h[:-1])[:, None]
    tangent[1:-1] = np.divide((wa + wb) * a * b, wa * b + wb * a, out=np.zeros_like(a), where=same)
    if slopes is not None:
        tangent = np.asarray(slopes, float)
        check(tangent.shape == y.shape and np.isfinite(tangent).all(), "切线与截面不匹配")
    elif flat_ends:
        tangent[[0, -1]] = 0
    if at is not None:
        i = np.clip(np.searchsorted(z, at, side="right") - 1, 0, len(z) - 2)
        t = ((at - z[i]) / h[i])[:, None]
        v = y[i] + (y[i + 1] - y[i]) * t**2 * (3 - 2 * t)
        v += h[i, None] * t * (1 - t) * ((1 - t) * tangent[i] - t * tangent[i + 1])
        return np.column_stack([at, v])
    t = np.arange(steps)[:, None] / steps
    rows = []
    for i, span in enumerate(h):
        v = y[i] + (y[i + 1] - y[i]) * t**2 * (3 - 2 * t)
        v += span * t * (1 - t) * ((1 - t) * tangent[i] - t * tangent[i + 1])
        rows.append(np.column_stack((z[i] + t * span, v)))
    return np.vstack([*rows, stations[-1]])


def normalized(v, error):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    check(np.all(size > 1e-9), error)
    return v / size


def transport(axis, first):
    """Rotation-minimizing frame. No Frenet flips on inflections or straight spans."""
    u = np.empty_like(axis)
    if first is None:
        first = np.eye(3)[int(abs(axis[0, 0]) > 0.95)]
    first = np.array(first)
    u[0] = normalized(first - axis[0] * (axis[0] @ first), "宽向不能与路径首段平行或为零")
    for i in range(1, len(axis)):
        a, b = axis[i - 1 : i + 1]
        denom = 1 + a @ b
        check(denom > 1e-8, "相邻截面反向，请在转弯处加截面")
        x = u[i - 1] - (u[i - 1] @ b) * (a + b) / denom
        u[i] = normalized(x, "宽向退化")
    return u, np.cross(axis, u)


def curve(xyz, steps):
    """Chord-length Hermite with bisecting tangents. Pass through every supplied centre."""
    spans = np.diff(xyz, axis=0)
    h = np.linalg.norm(spans, axis=1)
    check((h > 1e-4).all(), "路径相邻中心重合")
    slopes = spans / h[:, None]
    interior = normalized(slopes[:-1] + slopes[1:], "路径原地折返，请拆成两段或移开中间截面")
    tangent = np.vstack([slopes[0], interior, slopes[-1]])
    center, axis = [], []
    t = np.arange(steps)[:, None] / steps
    for i, length in enumerate(h):
        m, n = tangent[i : i + 2] * length
        a = 3 * spans[i] - 2 * m - n
        b = m + n - 2 * spans[i]
        center.append(xyz[i] + t * (m + t * (a + t * b)))
        axis.append(m + t * (2 * a + t * 3 * b))
    return (
        np.r_[0, h.cumsum()],
        np.vstack([*center, xyz[-1]]),
        normalized(np.vstack([*axis, slopes[-1]]), "路径切线退化"),
    )


def smooth_path(param, values, steps):
    """Natural cubic in physical arc parameter, including analytic first derivatives."""
    h = np.diff(param)
    check((h > 1e-4).all(), "相邻中心重合或截面未递增")
    delta = np.diff(values, axis=0) / h[:, None]
    second = np.zeros_like(values, dtype=float)
    if len(h) > 1:
        off = np.diag(h[1:-1], 1)
        system = np.diag(2 * (h[:-1] + h[1:])) + off + off.T
        second[1:-1] = np.linalg.solve(system, 6 * np.diff(delta, axis=0))
    a = second[:-1]
    b = second[1:]
    slope = delta - h[:, None] * (2 * a + b) / 6
    cubic = (b - a) / h[:, None] / 6
    t = (h[:, None] * np.arange(steps) / steps)[:, :, None]
    pos = values[:-1, None] + t * (slope[:, None] + t * (a[:, None] / 2 + t * cubic[:, None]))
    vel = slope[:, None] + t * (a[:, None] + 3 * t * cubic[:, None])
    last = delta[-1] + h[-1] * (a[-1] + 2 * b[-1]) / 6
    return (
        np.vstack([pos.reshape(-1, values.shape[1]), values[-1]]),
        np.vstack([vel.reshape(-1, values.shape[1]), last]),
    )


def profiles(raw, steps):
    """Independent ortho curves, evaluated at the union of supplied levels, never re-fitted."""
    check(
        not set(raw) & {"路径", "截面", "宽向", "转角", "过渡"},
        "正侧轮廓沿 Z 轴起形，不能并用路径、截面、宽向、转角或过渡",
    )
    data = raw["轮廓"]
    check(type(data) is dict and set(data) == {"正", "侧"}, "轮廓需要正、侧两组 [高度,最小,最大]")
    outlines = []
    for label in ("正", "侧"):
        rows = data[label]
        check(type(rows) is list and 2 <= len(rows) <= 64, label + "轮廓需 2–64 个高度")
        a = np.array([vec(row, 3, 1e5, label + "轮廓") for row in rows])
        check(
            (np.diff(a[:, 0]) > 1e-4).all() and (a[:, 2] - a[:, 1] >= 0.01 - 1e-9).all(),
            label + "轮廓高度须递增且边界间距至少 0.01 mm",
        )
        outlines.append(a)
    front, side = outlines
    check(np.array_equal(front[[0, -1], 0], side[[0, -1], 0]), "正侧轮廓的首尾高度要一致")
    knots = np.union1d(front[:, 0], side[:, 0])
    check(
        len(knots) <= 64 and (np.diff(knots) > 1e-4).all(),
        "合并后最多 64 个高度，过近的高度请写成同一个值",
    )
    z = interpolate(np.column_stack((knots, knots)), steps)[:, 0]
    x = interpolate(front, steps, at=z)[:, 1:]
    y = interpolate(side, steps, at=z)[:, 1:]
    center = np.column_stack((x.mean(1), y.mean(1), z))
    span = np.column_stack((x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]))
    check((span >= 0.01 - 1e-9).all(), "两边轮廓插值后相交或过窄，请在狭窄处加高度")
    return knots, center, span


def profile_readings(p, faces, chart):
    """Intersect triangles at design heights, including edges shifted vertically by a brush."""
    levels = chart["中心"][:: chart["步数"]]
    span = chart["标称"][:: chart["步数"]]
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    a, b = (p[i] for i in edges.T)
    lo = np.minimum(a[:, 2], b[:, 2])
    hi = np.maximum(a[:, 2], b[:, 2])
    rows = []
    worst = 0.0
    for (x, y, z), (w, d) in zip(levels, span):
        target = np.array([x - w / 2, x + w / 2, y - d / 2, y + d / 2])
        on = p[abs(p[:, 2] - z) < 1e-8, :2]
        use = (lo < z) & (hi > z)
        left, right = a[use], b[use]
        t = (z - left[:, 2]) / (right[:, 2] - left[:, 2])
        cut = np.vstack((on, left[:, :2] + t[:, None] * (right[:, :2] - left[:, :2])))
        if not len(cut):
            rows.append(None)
            continue
        actual = np.array([cut[:, 0].min(), cut[:, 0].max(), cut[:, 1].min(), cut[:, 1].max()])
        worst = max(worst, float(abs(actual - target).max()))
        rows.append(actual.round(5).tolist())
    return dict(
        高度mm=levels[:, 2].round(6).tolist(),
        左右前后mm=rows,
        最大偏差mm=None if None in rows else round(worst, 6),
        缺失截面=[i for i, r in enumerate(rows) if r is None],
    )


def frames(raw, steps):
    path = "路径" in raw
    mode = raw.get("过渡", "保形")
    check(mode in ("保形", "柔顺"), "过渡可选保形或柔顺")
    check(len(set(raw) & {"截面", "路径", "轮廓"}) == 1, "截面、路径、轮廓三选一")
    if "轮廓" not in raw:
        rows = raw["路径" if path else "截面"]
        check(type(rows) is list and 2 <= len(rows) <= 64, "需要 2–64 道截面")
    if "轮廓" in raw:
        param, center, span = profiles(raw, steps)
        rows = param
        u, v, axis = [np.tile(e, (len(center), 1)) for e in np.eye(3)]
    elif path:
        stations = np.array([vec(r, 5, 1e5, "路径每行 [X,Y,Z,宽,深]") for r in rows])
        check((stations[:, 3:] >= 0.01).all(), "宽深至少 0.01 mm")
        param, center, axis = curve(stations[:, :3], steps)
        if mode == "柔顺":
            data, derivative = smooth_path(param, stations, steps)
            center, span = data[:, :3], data[:, 3:]
            axis = normalized(derivative[:, :3], "柔顺路径切线退化")
        else:
            span = interpolate(np.column_stack([param, stations[:, 3:]]), steps)[:, 1:]
        first = vec(raw["宽向"], 3, 1e5, "宽向") if "宽向" in raw else None
        u, v = transport(axis, first)
    else:
        check("宽向" not in raw, "水平截面用转角控制朝向。沿空间弯曲请改用路径")
        stations = []
        for row in rows:
            check(type(row) is list and len(row) in (3, 5), "每道截面给 [高度,宽,深]，可追加中心 X、Y")
            stations.append(
                [number(x, 0.01 if i in (1, 2) else -1e5, 1e5, "截面") for i, x in enumerate(row)]
                + ([0.0, 0.0] if len(row) == 3 else [])
            )
        stations = np.asarray(stations)
        param = stations[:, 0]
        out = interpolate(stations, steps)
        if mode == "柔顺":
            out, _ = smooth_path(param, stations, steps)
        center = out[:, [3, 4, 0]]
        span = out[:, 1:3]
        u, v, axis = [np.tile(e, (len(center), 1)) for e in np.eye(3)]

    check((span >= 0.01 - 1e-9).all(), "柔顺插值使宽深过小，请增加截面或改用保形")

    def channel(x, limit, name):
        values = x if type(x) is list else [x] * len(rows)
        check(len(values) == len(rows), name + " 需给单值或每道截面一个值")
        a = np.array([number(k, -limit, limit, name) for k in values])
        if mode == "柔顺" and name == "转角":
            return smooth_path(param, a[:, None], steps)[0]
        return interpolate(np.column_stack([param, a]), steps)[:, 1, None]

    if "转角" in raw:
        angle = np.radians(channel(raw["转角"], 3600, "转角"))
        check(abs(np.diff(angle[:, 0])).max() < np.pi / 2, "相邻环扭转过大，请加分段")
        c, s = np.cos(angle), np.sin(angle)
        u, v = c * u + s * v, c * v - s * u
    return center, axis, u, v, span, channel


def widths(rings, u, v):
    return np.stack([np.ptp(np.einsum("ijk,ik->ij", rings, d), axis=1) for d in (u, v)], axis=1)


def sweep(raw, count, steps):
    center, axis, u, v, span, channel = frames(raw, steps)
    check(len(center) * count <= 65536, "请降低环点或分段，局部试样最多 65536 个环点")
    angle = np.arange(count) * (2 * np.pi / count)
    c, s = np.cos(angle), np.sin(angle)
    radii = 0.5 * (
        span[:, 0, None, None] * c[:, None] * u[:, None]
        + span[:, 1, None, None] * s[:, None] * v[:, None]
    )
    chart = dict(轴=axis, 宽向=u, 深向=v, 中心=center, 标称=span, 步数=steps, 环点=count)
    # Report inter-station overshoot separately from the fit at the specified stations.
    lo = np.repeat(np.minimum(span[::steps][:-1], span[::steps][1:]), steps, axis=0)
    hi = np.repeat(np.maximum(span[::steps][:-1], span[::steps][1:]), steps, axis=0)
    chart["越界"] = np.maximum(np.maximum(lo - span[:-1], span[:-1] - hi), 0).max(0)
    chart["基环误差"] = float(abs(widths(radii, u, v) - span).max())
    check(chart["基环误差"] < 1e-6, "旋转截面尺寸异常")
    waves = raw.get("起伏", [])
    check(type(waves) is list and len(waves) <= 12, "最多 12 组起伏")
    lift = np.zeros((len(center), count))
    radial = np.zeros_like(lift)
    for wave in waves:
        check(
            type(wave) is dict
            and set(wave) <= {"波数", "径向", "轴向", "相位"}
            and set(wave) & {"径向", "轴向"},
            "起伏字段为波数、径向、轴向、相位",
        )
        k = wave.get("波数", 1)
        check(type(k) is int and 1 <= k <= count // 4, "起伏每波至少 4 个环点")
        factor = np.cos(k * (angle - np.radians(channel(wave.get("相位", 0), 3600, "相位"))))
        radial += factor * channel(wave.get("径向", 0), 1e4, "径向")
        lift += factor * channel(wave.get("轴向", 0), 1e4, "轴向")
    length = np.linalg.norm(radii, axis=2)
    check((length + radial > 1e-4).all(), "起伏越过环心，请减小径向幅度")
    rings = center[:, None] + radii * (1 + radial / length)[:, :, None] + lift[:, :, None] * axis[:, None]
    return rings, chart


def advance(rings, axis):
    normal = normalized(axis[1:] + axis[:-1], "截面方向折返")
    step = np.einsum("ijk,ik->ij", np.diff(rings, axis=0), normal)
    i, j = np.unravel_index(step.argmin(), step.shape)
    check(
        step[i, j] > 1e-6,
        f"第 {i} 至 {i + 1} 环在周向点 {j} 倒折 {step[i, j]:.4f} mm，请减小转弯、宽深或起伏",
    )
    return float(step[i, j])


def chart_distances(rings, point_count):
    """Approximate intrinsic distance from continuous meridian and circumferential arc lengths.

    Use the mean of the two possible L-paths per direction, then combine orthogonal
    components quadratically. This is a local chart, not a shortest-path guarantee.
    """
    rows, cols = rings.shape[:2]
    longitudinal = np.vstack((np.zeros(cols), np.linalg.norm(np.diff(rings, axis=0), axis=2).cumsum(0)))
    lengths = np.linalg.norm(np.roll(rings, -1, axis=1) - rings, axis=2)
    arc = np.column_stack((np.zeros(rows), lengths.cumsum(1)))
    circumference = arc[:, -1, None]

    def field(i, radius):
        y, x = divmod(i, cols)
        check(y < rows, "封口中心不在环面，使用网格距离")
        meridian = longitudinal - longitudinal[y]
        around = arc[:, :-1] - arc[:, x, None]
        around -= np.round(around / circumference) * circumference
        # Magnitudes avoid cancellation when the antipodal sample changes side.
        across = (abs(around) + abs(around[y])) * 0.5
        along = (meridian + meridian[:, x, None]) * 0.5
        d = np.hypot(across, along)
        result = np.full(point_count, np.inf)
        result[: rows * cols] = np.where(d < radius, d, np.inf).ravel()
        check(np.isfinite(result).sum() >= 4, "影响点不足，请扩大半径")
        return result

    return field


def bridge(head, tail, steps=12, *, shift=None, fractions=None):
    """Join two ordered closed-ring strips (mm). Return full rings, arc V and seam mapping.

    Both inputs run root to tip. Re-sample by material column, preserving U=0
    before circular phase alignment. Call index_grid for the per-corner UV seam.
    """
    a, b = (np.asarray(x, float) for x in (head, tail))
    check(
        type(steps) is int
        and 2 <= steps <= 512
        and all(
            r.ndim == 3
            and 2 <= len(r) <= 4096
            and 4 <= r.shape[1] <= 256
            and r.shape[2] == 3
            and np.isfinite(r).all()
            for r in (a, b)
        ),
        "两端各需至少两环及有效分段",
    )
    cols = max(a.shape[1], b.shape[1])
    mapping = dict(原横点=[a.shape[1], b.shape[1]], 接环=[len(a) - 1, len(a) - 1 + steps])

    def resample(r):
        n = r.shape[1]
        if n == cols:
            return r
        i, frac = np.divmod(np.arange(cols) * n, cols)
        return r[:, i] + (r[:, (i + 1) % n] - r[:, i]) * (frac / cols)[:, None]

    a, b = resample(a), resample(b)
    # Hermite centreline with the two measured end directions.
    x = np.vstack((a[-2:].mean(1), b[:2].mean(1)))
    edges = np.diff(x, axis=0)
    length = np.linalg.norm(edges, axis=1)
    axes = normalized(edges, "接环中心重合")
    check(np.all(axes[[0, 2]] @ axes[1] > 0), "接环朝向折返，请增加中间引导")
    t = np.linspace(0.0, 1.0, steps + 1) if fractions is None else np.asarray(fractions, float)
    check(
        t.shape == (steps + 1,) and t[0] == 0 and t[-1] == 1 and np.all(np.diff(t) > 1e-6),
        "续接采样须从 0 递增至 1",
    )
    at = t * length[1]
    stations = np.column_stack(([0.0, length[1]], x[1:3]))
    center = interpolate(stations, steps, at, slopes=axes[[0, 2]])[:, 1:]
    tangent = normalized(np.gradient(center, at, axis=0), "接段切线退化")
    tangent[[0, -1]] = axes[[0, 2]]
    u, v = transport(tangent, a[-1, 0] - x[1])
    basis = np.stack((u, v, tangent), axis=2)
    left = (a[-2:] - x[:2, None]) @ basis[0]
    right = (b[:2] - x[2:, None]) @ basis[-1]
    if shift is None:
        score = [np.sum(left[-1, :, :2] * np.roll(right[0, :, :2], i, 0)) for i in range(cols)]
        shift = int(np.argmax(score))
    check(type(shift) is int and 0 <= shift < cols, "接缝移列越界")
    right = np.roll(right, shift, 1)
    b = np.roll(b, shift, 1)
    mapping["尾移列"] = shift
    # Interpolate in the transported frames; monotone slopes limit width overshoot.
    offsets = np.vstack((left, right)).reshape(4, -1)
    t = np.array([-length[0], 0.0, length[1], length[1] + length[2]])
    local = interpolate(np.column_stack((t, offsets)), steps, at)[:, 1:].reshape(steps + 1, cols, 3)
    xy = local[:, :, :2]
    cross = xy[:, :, 0] * np.roll(xy[:, :, 1], -1, 1) - xy[:, :, 1] * np.roll(xy[:, :, 0], -1, 1)
    check(np.all(cross > 1e-10), "需同向且绕中心正序的星形闭环")
    mid = center[:, None] + local @ basis.transpose(0, 2, 1)
    mid[[0, -1]] = a[-1], b[0]
    advance(mid, tangent)
    rings = np.concatenate((a, mid[1:-1], b))
    d = np.linalg.norm(np.diff(rings.mean(1), axis=0), axis=1)
    check(np.all(d > 1e-6), "续接出现重复环")
    arc = np.r_[0.0, d.cumsum()]
    return rings, arc / arc[-1], mapping
