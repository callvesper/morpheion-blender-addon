# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Contract two rims along meridians of a rounded support without sliding sideways."""

import numpy as np
from .core import check
from .routes import number


def ramp(t):
    x = np.clip(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def close_meridians(y, z, seam, edge, falloff, *, closure, margin, fade, allowance):
    """Return depth and height around the local axis and the coverage report.

    Rows extend outside-in. The row at 'edge' is a full boundary loop, not
    just its endpoints. The opening faces -Y in this local coordinate frame.
    Any secondary masks must preserve the entire rim.
    """
    data = [np.asarray(a, float) for a in (y, z, seam, falloff)]
    y, z, seam, falloff = data
    check(
        y.ndim == 2 and y.size > 0 and all(a.shape == y.shape and np.isfinite(a).all() for a in data),
        "闭合面需要相同排布的有限深度、高度、目标线与影响权重",
    )
    check(
        type(edge) is int
        and 0 <= edge < len(y)
        and np.all((falloff >= 0) & (falloff <= 1))
        and np.allclose(falloff[edge], 1, rtol=0, atol=1e-8),
        "闭合边界没有全部参与，请检查遮罩",
    )
    closure = number(closure, 0, 1, "闭合量")
    margin = number(margin, 0, 1e3, "全幅余量")
    fade = number(fade, 1e-6, 1e3, "过渡宽度")
    allowance = number(allowance, 0, 0.5, "弦向补偿")
    angle = np.arctan2(z, -y)
    rho = np.hypot(y, z)
    check(
        (rho > 1.0e-8).all() and (y[edge] < 0).all() and (abs(seam[edge]) < rho[edge]).all(),
        "目标线超出闭合边界的支撑范围",
    )
    a0 = np.arcsin(np.clip(seam / rho, -1.0, 1.0))
    band = np.abs(angle - a0) * rho
    max_travel = float(band[edge].max())
    full = np.ceil(max_travel * 20.0) / 20.0 + margin
    strength = closure * (1 - ramp((band - full) / fade)) * falloff
    # Compensate the chord of a linearly interpolated shape key. Re-aim
    # with the expanded radius so unequal arcs reach the same seam.
    r = rho * (1 + allowance * ((a0 - angle) * strength) ** 2)
    aim = np.arcsin(np.clip(seam / r, -1.0, 1.0))
    target = angle + (aim - angle) * strength
    qy, qz = -r * np.cos(target), r * np.sin(target)
    fixed = strength == 0
    qy[fixed] = y[fixed]
    qz[fixed] = z[fixed]
    return (
        qy,
        qz,
        dict(
            边界行程mm=max_travel,
            全幅范围mm=float(full),
            边界最大高度差mm=float(abs(qz[edge] - seam[edge]).max()),
        ),
    )


def contact_field(
    closed,
    *,
    span,
    depth,
    height,
    radius,
    softness,
    travel,
    accents=(),
    fade=None,
    pivot=0,
    edge=None,
):
    """Full-closure shear on a local XYZ strip in mm. X along seam, front at -Y.
    Each fitted quadratic is [abscissa, value, linear, quadratic]. No point lookup.
    """
    from .routes import vec

    p = np.asarray(closed, float)
    check(
        p.ndim == 2 and p.shape[1] == 3 and len(p) and np.isfinite(p).all(),
        "需要闭合姿态点阵",
    )
    x, y, z = p.T
    a, b, c, d = vec(span, 4, 1e6, "边界")
    check(a < b <= c < d, "边界应按外、内、内、外递增")
    ry, rz = vec(radius, 2, 1e5, "深高半径")
    check(min(ry, rz) > 0, "作用半径须为正")
    softness = number(softness, 1e-6, 1e5, "深度过渡")
    scale = number(travel, -1e4, 1e4, "合缝位移")

    def line(params):
        q, u, v, w = vec(params, 4, 1e6, "截线")
        return u + (x - q) * (v + (x - q) * w)

    dy = y - line(depth)
    dz = z - line(height)
    mask = ramp((x - a) / (b - a)) * ramp((d - x) / (d - c))
    fy, fz = (ry / 2, rz / 2) if fade is None else vec(fade, 2, 1e5, "边缘羽化")
    check(0 < fy <= ry and 0 < fz <= rz, "羽化须落在作用半径内")
    mask *= ramp((ry - abs(dy)) / fy) * ramp((rz - abs(dz)) / fz)
    dy -= number(pivot, -ry, ry, "深度支点")
    if edge is not None:
        left, right, gain = vec(edge, 3, 1e5, "末端渐变")
        check(a <= left < right <= d, "末端渐变需落在边界内")
        scale += gain * ramp((x - left) / (right - left))
    check(isinstance(accents, (tuple, list)) and len(accents) <= 32, "局部修正过多")
    for item in accents:
        center, width, extra = vec(item, 3, 1e5, "局部修正")
        check(width > 0, "宽度须为正")
        scale = scale + extra * np.exp(-(((x - center) / width) ** 2))
    shift = np.zeros_like(p)
    shift[:, 2] = mask * scale * np.tanh(dy / softness)
    return shift


def rim_strip(upper, lower, count):
    """Rims run in the same direction. Shared corner IDs are allowed."""
    from .routes import ids

    u, l = ids(upper), ids(lower)
    check(
        len(u) == len(l) and max(u + l) < count and len(set(u + l)) >= 3,
        "睑缘点数或范围有误",
    )
    ends = {x for x, y in ((u[0], l[0]), (u[-1], l[-1])) if x == y}
    check(set(u) & set(l) == ends, "开口边界仅可共用对应端点")
    a, b = np.array([u, l])
    f = np.concatenate(
        [np.stack((a[:-1], b[:-1], a[1:]), 1), np.stack((b[:-1], b[1:], a[1:]), 1)]
    )
    return f[(np.diff(np.sort(f, axis=1), axis=1) > 0).all(1)]


def edge_strip(upper, lower, count, faces, paths):
    """Connect paired landmarks along two fixed material paths, including their turns.

    Pairing within each span depends on integer step counts, never the pose.
    No nearest-point search or automatic widening of the aperture is performed.
    """
    from .core import edge_key
    from .routes import ids

    rim_strip(upper, lower, count)
    check(type(paths) is dict and paths.keys() == {"upper", "lower"}, "沿边检查需要上下两条材料路径")
    u, l = ids(paths["upper"]), ids(paths["lower"])
    ends = set(upper) & set(lower)
    check(max(u + l) < count and set(u) & set(l) == ends, "材料路径越界或在端点以外交叉")
    f = np.asarray(faces)
    check(f.ndim == 2 and f.shape[1] == 3 and f.dtype.kind in "iu" and f.size, "需要外层三角网格")
    keys = edge_key(f, f[:, [1, 2, 0]], count)

    def spans(row, marks):
        wanted = np.array(row)
        check(np.isin(edge_key(wanted[:-1], wanted[1:], count), keys).all(), "材料路径存在跨边跳点")
        anchors = set(marks)
        cuts = [i for i, x in enumerate(row) if x in anchors]
        check(
            [row[i] for i in cuts] == marks and cuts[0] == 0 and cuts[-1] == len(row) - 1,
            "材料路径需按原顺序经过所有配对点并在首尾点起止",
        )
        return [row[a : b + 1] for a, b in zip(cuts, cuts[1:])]

    result = []
    for a, b in zip(spans(u, upper), spans(l, lower)):
        i = j = 0
        m, n = len(a) - 1, len(b) - 1
        if a[0] == b[0]:
            result.append((a[0], b[1], a[1]))
            i = j = 1
        while i < m or j < n:
            if j == n or (i < m and (i + 1) * n <= (j + 1) * m):
                face = (a[i], b[j], a[i + 1])
                i += 1
            else:
                face = (b[j], b[j + 1], a[i])
                j += 1
            if len(set(face)) == 3:
                result.append(face)
    return np.asarray(result, dtype=np.int64)


def visibility(shell, inside, strip, *, center, views, grid, closed, tolerance=0.12):
    """Orthographic first hits. A shut seam never gets aperture or depth tolerance."""
    from .continuity import project
    from .routes import vec

    center = vec(center, 3, 1e6, "取景中心")
    check(
        type(closed) is bool and isinstance(views, list) and 1 <= len(views) <= 64,
        "需要视角和明确闭合状态",
    )
    check(isinstance(grid, list) and len(grid) == 3, "采样需宽高与毫米间距")
    w, h, step = grid
    check(
        all(type(k) is int and 2 <= k <= 4096 for k in [w, h]) and w * h <= 2000000,
        "采样范围无效",
    )
    step = number(step, 1e-5, 1e4, "间距")
    tolerance = number(tolerance, 0, 1e3, "深度容差")
    x, y = [(np.arange(k) - (k - 1) / 2) * step for k in (w, h)]
    v, f = shell
    e, g = inside
    strip = np.asarray(strip)
    check(
        strip.ndim == 2
        and strip.shape[1] == 3
        and strip.size
        and strip.dtype.kind in "iu"
        and strip.min() >= 0
        and strip.max() < len(v),
        "开口跨接面无效",
    )
    rows = []
    for view in views:
        a, b = np.radians(vec(view, 2, 180, "方位与仰角"))
        c, s = np.cos(a), np.sin(a)
        t, u = np.cos(b), np.sin(b)
        basis = np.array([[c, -s * u, -s * t], [s, c * u, c * t], [0, t, -u]])
        q = (v - center) @ basis
        skin, _ = project(q, f, x, y)
        core, _ = project((e - center) @ basis, g, x, y)
        cap, _ = project(q, strip, x, y)
        check(
            np.isfinite(core).any()
            and np.isfinite(skin).any()
            and np.max(abs(q[strip, 0])) <= x[-1]
            and np.max(abs(q[strip, 1])) <= y[-1],
            "开口超出取景或内外表面缺测",
        )
        seen = np.isfinite(core) & (~np.isfinite(skin) | (core < skin))
        bad = seen if closed else seen & (~np.isfinite(cap) | (core + tolerance < cap))
        pos = np.argwhere(bad)
        hit = None
        if len(pos):
            j, i = pos[0]
            hit = (np.array([x[i], y[j], core[j, i]]) @ basis.T + center).tolist()
        rows.append(
            dict(view=view, visible=int(seen.sum()), leaks=len(pos), first_mm=hit)
        )
    return rows
