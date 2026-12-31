# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Elliptic patches on a passive material grid. All lengths are millimetres."""

import numpy as np

from . import function_mesh as fm
from .core import check, quadratic
from .routes import number, vec


def lattice(info):
    check(info and info["类型"] != "直建", "区域工具需要有连续 UV 的函数面")
    rows, cols = info["行数"], info["列数"]
    return np.arange(rows * cols).reshape(rows, cols)


def guards(info, zones):
    """Explicit design intent, never inferred from geometric smoothness."""
    ids = lattice(info)
    j, i = np.indices(ids.shape)
    nu, nv = info["格数"]
    uv = np.stack([i / nu, (j + (info["类型"] == "球面")) / nv], -1)
    check(type(zones) is list and len(zones) <= 32, "保护区用至多 32 个 UV 矩形")
    result = {}
    for zone in zones:
        check(type(zone) is list and len(zone) == 5, "保护区为 [名称,U,V,半U,半V]")
        label = zone[0]
        check(type(label) is str and label.strip() and label not in result, "保护区需独立名称")
        u, v, w, h = vec(zone[1:], 4, 1, "保护区")
        check(min(u, v) >= 0 and min(w, h) > 0, "保护区中心不能为负，半宽需为正")
        delta = np.abs(uv - [u, v])
        for axis, key in enumerate(("闭合U", "闭合V")):
            if info[key]:
                delta[..., axis] = np.minimum(delta[..., axis], 1 - delta[..., axis])
        result[label] = (delta <= [w, h]).all(-1).ravel()
    return result


def directions(p, info, index):
    """Local right-handed axes. Symmetric neighbours across periodic seams only."""
    ids = lattice(info)
    r, c = divmod(index, ids.shape[1])
    for k, size, wrap in zip((r, c), ids.shape, (info["闭合V"], info["闭合U"])):
        check(k < size and (wrap or 0 < k < size - 1), "中心在极点或边界，请移动中心")
    du = p[ids[r, (c + 1) % ids.shape[1]]] - p[ids[r, c - 1]]
    dv = p[ids[(r + 1) % ids.shape[0], c]] - p[ids[r - 1, c]]
    n = np.cross(du, dv)
    check(np.linalg.norm(n) > 1e-10, "材料标架退化，请移动中心")
    n /= np.linalg.norm(n)
    du /= np.linalg.norm(du)
    return np.array([du, np.cross(n, du), n])


def stencil(wu, wv):
    """Coefficients of (-Laplacian)^3 with local U,V spacing frozen at the site."""
    from collections import defaultdict

    lap = {(0, 0): 2 * (wu + wv), (0, 1): -wu, (0, -1): -wu, (1, 0): -wv, (-1, 0): -wv}
    result = {(0, 0): 1.0}
    for _ in range(3):
        new = defaultdict(float)
        for (a, b), value in result.items():
            for (c, d), weight in lap.items():
                new[a + c, b + d] += value * weight
        result = new
    return result


def neighbourhood(p, info, index, frame, axes):
    """Connected patch; never bridge a gap, wrap across a cut, or fit the reverse side."""
    grid = lattice(info)
    rows, cols = grid.shape
    xyz = (p[: grid.size] - p[index]) @ frame.T
    r = np.linalg.norm(xyz[:, :2] / axes, axis=1)
    use = (r < 1.4) & (abs(xyz[:, 2]) < 1.4 * max(axes))
    seen = {index}
    stack = [index]
    while stack:
        j = stack.pop()
        y, x = divmod(j, cols)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (not info["闭合V"] and not 0 <= y + dy < rows) or (
                not info["闭合U"] and not 0 <= x + dx < cols
            ):
                continue
            k = ((y + dy) % rows) * cols + (x + dx) % cols
            if use[k] and k not in seen:
                seen.add(k)
                stack.append(k)
    ids = np.asarray(sorted(seen))
    ring = ids[(r[ids] >= 1) & (r[ids] < 1.4)]
    theta = np.arctan2(xyz[ring, 1] / axes[1], xyz[ring, 0] / axes[0])
    check(
        len(ring) >= 18 and np.histogram(theta, 12, (-np.pi, np.pi))[0].min() > 0,
        "健康环带缺扇区，请加密或移动中心并避开边界",
    )
    active = ids[r[ids] < 1]
    check(12 <= len(active) <= 1800, f"区域含 {len(active)} 点，需要 12–1800 点，请调整半轴或采样")
    y, x = divmod(active, cols)
    for values, size, closed in [(x, cols, info["闭合U"]), (y, rows, info["闭合V"])]:
        check(
            closed or (values.min() >= 3 and values.max() < size - 3),
            "重建需要三圈完整邻面，请缩小范围或避开边界和极点",
        )
    du = p[grid[y, (x + 1) % cols]] - p[grid[y, x - 1]]
    dv = p[grid[(y + 1) % rows, x]] - p[grid[y - 1, x]]
    normals = np.cross(du, dv)
    check(
        np.all(normals @ frame[2] > 0.5 * np.linalg.norm(normals, axis=1)),
        "区域转面或折返，缩小范围并复核层次",
    )
    h = np.median(np.linalg.norm([du, dv], axis=2), axis=1) / 2
    check(h.min() > 1e-7 and h.max() / h.min() < 8, "材料格过扁，请调整两轴采样")
    return xyz, r, active, ring, h


def system_matrix(info, ids, h, z):
    """Only solve for displacements inside; three full stationary rows supply boundary jets."""
    rows, cols = lattice(info).shape
    m = len(ids)
    where = np.full(rows * cols, -1)
    where[ids] = np.arange(m)
    y, x = divmod(ids, cols)
    matrix = np.zeros((m, m))
    rhs = np.zeros(m)
    for (dy, dx), factor in stencil(*((h.min() / h) ** 2)).items():
        other = ((y + dy) % rows) * cols + (x + dx) % cols
        j = where[other]
        use = j >= 0
        matrix[use, j[use]] += factor
        rhs -= factor * z[other]
    return matrix, rhs


def patch(p, info, pen):
    from .curvature import jet, shape
    from .forms import rounded

    check(
        set(pen) <= {"定位", "半轴", "方向", "横向", "区域重建", "保护区", "限移", "容差"},
        "区域重建用定位、半轴、方向或横向、保护区、限移和容差",
    )
    lattice(info)
    uv = pen.get("定位")
    index = fm.address(info, uv)
    axes = vec(pen.get("半轴"), 2, 100, "半轴")
    check(min(axes) > 0, "给出两个正半轴，单位 mm")
    limit = number(pen.get("限移", 1.5), 0.001, 3, "限移")
    target = pen["区域重建"]
    if target == "对侧":
        from .counterpart import patch as paired

        return paired(p,info,pen)
    if target != "邻域":
        kx, ky = vec(target, 2, 10, "区域重建曲率")
    frame = directions(p, info, index)
    angle = np.radians(number(pen.get("方向", 0), -360, 360, "方向"))
    across = np.cos(angle) * frame[0] + np.sin(angle) * frame[1]
    if "横向" in pen:
        check("方向" not in pen, "方向角与横向向量二选一")
        a = np.array(vec(pen["横向"], 3, 1e6, "横向"))
        across = a - (a @ frame[2]) * frame[2]
        check(np.linalg.norm(across) > max(1e-8, 0.1 * np.linalg.norm(a)), "横向接近法线，请换方向")
        across /= np.linalg.norm(across)
    frame[:2] = [across, np.cross(frame[2], across)]
    xyz, r, active, ring, h = neighbourhood(p, info, index, frame, axes)
    # Remove tilt from a potentially defective central vertex using a complete outer annulus.
    x, y, z = xyz[ring].T
    design = quadratic(x, y, dtype=float)
    fit = np.linalg.lstsq(design, z, rcond=None)[0]
    n = frame[2] - fit[1:3] @ frame[:2]
    n /= np.linalg.norm(n)
    check(n @ frame[2] > 0.9, "中心与外环转向过大，请缩小范围")
    across -= (across @ n) * n
    across /= np.linalg.norm(across)
    frame = np.array([across, np.cross(n, across), n])
    xyz, r, active, ring, h = neighbourhood(p, info, index, frame, axes)
    for label, mask in guards(info, pen.get("保护区", [])).items():
        check(not mask[active].any(), "区域覆盖保护区 " + label + "，请缩小半轴或调整方向")
    out = dict(半轴mm=axes, 材料步距mm=rounded(h), 外环点数=len(ring))
    if target == "邻域":
        dz = profile(p, info, active, r, n)
    else:
        # Preserve the actual central point. The requested quadratic is imposed on
        # an inner disc, with the same three-row boundary as the estimated mode.
        matrix, rhs = system_matrix(info, active, h, xyz[:, 2])
        core_radius = min(axes) * 0.42
        core = np.linalg.norm(xyz[active, :2], axis=1) <= core_radius
        check(core.sum() >= 12, "目标核心采样不足，请加密或扩大短轴")
        x, y, z = xyz[active[core]].T
        dz = np.empty(len(active))
        dz[core] = -0.5 * (kx * x * x + ky * y * y) - z
        dz[~core] = np.linalg.solve(
            matrix[~core][:, ~core], rhs[~core] - matrix[~core][:, core] @ dz[core]
        )
        trial = xyz[active[core]].copy()
        trial[:, 2] = -(z + dz[core])
        observed = jet(trial, core_radius)
        check(observed is not None, "核心方向覆盖不全，请加密")
        actual = shape(observed[0])
        check(np.max(abs(actual - np.diag(target))) < 1e-5, "双曲率不可达，请调小曲率或检查网格")
        out.update(指定曲率每mm=target, 核心拟合每mm=rounded(actual), 核心半径mm=core_radius)
    peak = float(abs(dz).max())
    check(peak <= limit, f"所需位移 {peak:.5f} mm 超出限移 {limit}，请检查范围、目标曲率和保护项")
    out.update(横纵法轴=frame.round(10).tolist())
    result = p.copy()
    result[active] += dz[:, None] * n
    out.update(影响点=int((abs(dz) > 1e-7).sum()), 峰值mm=round(peak, 7))
    return out, result, active, r[active]


def profile(p, info, active, r, n):
    """Predict missing U profiles from healthy rows above and below the patch.

    For each damaged row learn linear prediction weights on fully observed rows
    (all three coordinate channels). Remove a quadratic trend before fitting;
    include it again as reproduction constraints. Move only along the fitted
    normal. A quintic falloff gives zero first and second derivatives at the rim.
    """
    grid = lattice(info)
    rows, cols = grid.shape
    mark = np.zeros(grid.size, bool)
    mark[active] = True
    for axis, closed in enumerate((info["闭合V"], info["闭合U"])):
        if closed:
            start = divmod(active[0], cols)[axis]
            grid = np.roll(grid, grid.shape[axis] // 2 - start, axis)
    a, b = np.nonzero(mark[grid])
    lo, hi = b.min(), b.max()
    top, bot = a.min(), a.max()
    check(
        lo >= 8 and hi + 8 < cols and top >= 10 and bot + 10 < rows,
        "健康截面不足，需要两侧各 8 列、上下各 10 排，请加密或缩小范围",
    )
    check(hi - lo <= 160 and bot - top <= 160, "单次跨度超过 160 格，请缩小半轴")
    x = np.arange(lo - 8, hi + 9)
    rr = np.r_[top - 10 : top, bot + 1 : bot + 11]
    ref = p[grid[rr][:, x]].transpose(0, 2, 1).reshape(-1, len(x))
    poly = np.vander(np.linspace(-1, 1, len(x)), 3).T
    ref = ref - (ref @ np.linalg.pinv(poly)) @ poly
    d = np.vstack([ref, poly * 50])
    delta = np.zeros(len(p))
    for row in grid[top : bot + 1, x]:
        good = ~mark[row]
        missing = row[~good]
        if not len(missing):
            continue
        known = d[:, good]
        weights = np.linalg.solve(known.T @ known + np.eye(good.sum()) * 1.0e-5, known.T @ d[:, ~good])
        # Work relative to the local origin to keep the estimate translation invariant.
        origin = p[row[0]]
        pred = weights.T @ (p[row[good]] - origin)
        delta[missing] = (pred - (p[missing] - origin)) @ n
    fade = np.clip((1 - r[active]) / 0.27, 0, 1)
    return delta[active] * (fade**3 * (10 - 15 * fade + 6 * fade**2))


def silhouette(p, q):
    """64 support lines in each of the three axis projections (convex silhouettes only)."""
    angle = np.arange(64) * np.pi / 32
    axes = np.stack([np.cos(angle), np.sin(angle), np.zeros(64)], axis=0)
    moving = np.any(p != q, axis=1)
    peak = 0.0
    if not moving.any():
        return peak
    for axis in range(3):
        frame = np.roll(axes, axis, axis=0)
        base = np.max(p @ frame, axis=0)
        trial = np.max(q @ frame, axis=0)
        peak = max(peak, float(np.max(abs(trial - base))))
    return peak


def volume_change(p, q, tri):
    """Signed volume swept by this patch, whose outer contour stays fixed."""
    from .core import normals

    changed = np.any(p != q, axis=1)
    f = tri[changed[tri].any(axis=1)]
    if not len(f):
        return 0.0, 0.0
    origin = p[f[0, 0]]

    def volume(x):
        return np.einsum("ij,ij->", x[f[:, 0]] - origin, normals(x, f)) / 6

    area = 0.5 * np.linalg.norm(normals(p, f), axis=1).sum()
    dv = float(volume(q) - volume(p))
    return dv, float(dv / area)


def rebuild(mesh, brush):
    """One portable stroke. Check both the affected triangles and the surrounding ring."""
    from .forms import edited, rounded
    from .surface import hinges

    info = mesh.get("函数网格")
    p = mesh["v"]
    stats, q, active, radius = patch(p, info, brush)
    k = fm.address(info, brush["定位"])
    snap = fm.snap(mesh, brush["定位"])
    tolerance = number(brush.get("容差", 3), 0, 8, "容差")
    check(snap["吸附距离mm"] <= tolerance, "中心吸附超出容差，请加密")
    fm.check_quads(q, mesh["四边形"])
    stats.update(edited(mesh, q))
    check(not stats.get("翻面或垂直"), "区域试算翻面，请调小目标或扩大过渡")
    rho = np.full(len(p), np.inf)
    rho[active] = radius
    edges = hinges(p, q, mesh["f"], rho, 0.73, 1.0)
    dv, thickness = volume_change(p, q, mesh["f"])
    outline = silhouette(p, q)
    check(abs(thickness) <= 0.3, f"每单位面积体量变化 {thickness:.4f} mm，调整范围或目标")
    check(outline <= 0.6, f"轮廓变化 {outline:.4f} mm，缩小作用范围或目标")
    for name, item in edges.items():
        rise = item["现峰"]["前后角度"][1] - item["原峰"]["前后角度"][0]
        check(
            rise <= 2 and (name != "邻区" or item["最大增角度"] <= 2),
            f"{name}有新增折角，调整半轴、方向或目标",
        )
    stats.update(
        距离="连通球窗" if brush["区域重建"]=="对侧" else "切平面椭圆",
        区域重建=brush["区域重建"],
        同边复核=edges,
        保护点=[],
        保护落点=[],
        体量变化mm3=rounded(dv),
        等效厚度mm=rounded(thickness),
        轮廓支持差mm=rounded(outline),
        控点=[
            dict(
                点=k, 原坐标mm=rounded(p[k]), 现坐标mm=rounded(q[k]), 实移mm=rounded(q[k] - p[k]), **snap
            )
        ],
    )
    return stats, q
