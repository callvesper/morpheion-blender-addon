# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Sample projected triangles at cell centres. Each group contributes its nearest opaque depth."""

import numpy as np

from .core import check
from .locks import count
from .photo_recipe import lens, matrix
from .pose import stamp
from .routes import number

# One large triangle may cover the full frame. Keep candidate arrays bounded individually.
WORK = 192_000
EPS = 1.0e-9


def _project(points, view, calibration, w, h, clip_mm):
    local = (points - calibration[:3, 3]) @ calibration[:3, :3]
    d = -local[:, 2]
    dist = view["视距mm"]
    near, top = clip_mm
    check(d.min() > near and d.max() < top, "几何触及前后裁切平面，调整机位或缩小选区")
    # Coordinates on the two axes are in cell units, with the origin at the
    # top left corner of the first cell. Rows go down, as in the stored image.
    px, py = view["尺寸"]
    factor = dist / d if view["镜头"] == "透视" else 1.0
    sx, sy = view.get("镜移", (0, 0))
    x = (0.5 - sx + factor * local[:, 0] / view["画宽mm"]) * w
    y = (0.5 + sy * (px / py) - factor * local[:, 1] * (px / py) / view["画宽mm"]) * h
    return np.column_stack((x, y, d))


def _chunks(size, limit=WORK):
    """Yield inclusive work ranges, even for a single triangle larger than one batch."""
    stop = np.cumsum(size, dtype=np.int64)
    start = stop - size
    for begin in range(0, int(stop[-1]), limit):
        n = min(begin + limit, int(stop[-1]))
        indices = np.arange(begin, n)
        owner = stop.searchsorted(indices, side="right")
        yield owner, indices - start[owner]


def _splat(z, xyz, triangles, w, h, perspective, remaining):
    for start in range(0, len(triangles), 80000):
        pts = xyz[triangles[start : start + 80000]]
        a, b, c = pts.transpose(1, 0, 2)
        low = np.minimum(a[:, :2], np.minimum(b[:, :2], c[:, :2]))
        high = np.maximum(a[:, :2], np.maximum(b[:, :2], c[:, :2]))
        lower = np.ceil((low - 0.5 - EPS).clip(0, [w, h])).astype("i")
        upper = np.floor((high - 0.5 + EPS).clip(-1, [w - 1, h - 1])).astype("i")
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
        valid = (upper >= lower).all(1) & (np.abs(det) > 1.0e-12)
        if not valid.any():
            continue
        a, u, v, det, lo, hi = [q[valid] for q in (a, u, v, det, lower, upper)]
        stride, height = (hi - lo + 1).T
        size = stride.astype("int64") * height
        remaining -= int(size.sum())
        check(remaining >= 0, "投影叠层过密，请缩小采样长边或分组检查")
        if perspective:
            depths = 1.0 / pts[valid, :, 2]
            a[:, 2] = depths[:, 0]
            u[:, 2] = depths[:, 1] - depths[:, 0]
            v[:, 2] = depths[:, 2] - depths[:, 0]
        for idx, local in _chunks(size):
            x = lo[idx, 0] + local % stride[idx]
            y = lo[idx, 1] + local // stride[idx]
            dx = x + 0.5 - a[idx, 0]
            dy = y + 0.5 - a[idx, 1]
            beta = (dx * v[idx, 1] - dy * v[idx, 0]) / det[idx]
            gamma = (dy * u[idx, 0] - dx * u[idx, 1]) / det[idx]
            inside = (beta >= -1.0e-10) & (gamma >= -1.0e-10) & (beta + gamma <= 1.0 + 1.0e-10)
            j = idx[inside]
            depth = a[j, 2] + beta[inside] * u[j, 2] + gamma[inside] * v[j, 2]
            if perspective:
                depth = 1.0 / depth
            dest = y[inside] * w + x[inside]
            np.minimum.at(z, dest, depth)
    return remaining


def _mesh(item):
    check(type(item) in (tuple, list) and len(item) == 2, "需要毫米点表与三角面")
    points = np.asarray(item[0])
    tri = np.asarray(item[1])
    check(
        points.ndim == 2
        and points.shape[1] == 3
        and len(points) > 0
        and points.dtype.kind in "fiu"
        and np.isfinite(points).all()
        and np.abs(points.astype(float)).max() <= 1.0e8,
        "毫米坐标无效",
    )
    check(
        tri.ndim == 2
        and tri.shape[1] == 3
        and len(tri) > 0
        and tri.dtype.kind in "iu"
        and tri.min() >= 0
        and tri.max() < len(points),
        "三角面索引无效",
    )
    return points.astype(float, copy=False), tri


def _sample_box(mask, w):
    cells = np.flatnonzero(mask)
    if not len(cells):
        return None
    x, y = cells % w, cells // w
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max())]


def _label(name):
    check(
        isinstance(name, str)
        and name.strip() == name
        and name
        and name.isprintable()
        and len(name.encode()) <= 128,
        "投影分组名称不正确",
    )
    return name


def measure(groups, camera, *, long_side=640, tolerance=0.001, clip_mm=None):
    """Each named group holds a nonempty list of (world millimetres, triangles) pairs."""
    view = lens(camera)
    check(type(groups) is dict and 2 <= len(groups) <= 64, "指定 2 至 64 组几何")
    names = sorted(_label(k) for k in groups)
    number_px = count(long_side, 16, 2048, "采样长边")
    tol = number(tolerance, 0.0, 1000.0, "并列容差mm")
    size = view["尺寸"]
    w, h = [max(1, round(x * number_px / max(size))) for x in size]
    check(len(names) * w * h <= 32000000, "机位采样内存过大，请减小长边")
    clip_mm = clip_limits(view, clip_mm)
    calibration = matrix(view, 1.0)
    z = np.full((len(names), w * h), np.inf)
    remain = 192000000
    projected = []
    for i, name in enumerate(names):
        stack = groups[name]
        check(type(stack) in (list, tuple) and stack, "每组至少给一个网格")
        off = False
        tri_count = 0
        for raw in stack:
            p, f = _mesh(raw)
            xyz = _project(p, view, calibration, w, h, clip_mm)
            span = xyz[:, :2]
            off |= bool((span < 0).any() or (span > [w, h]).any())
            remain = _splat(z[i], xyz, f, w, h, view["镜头"] == "透视", remain)
            tri_count += len(f)
        projected.append((off, tri_count))
    nearest = z.min(0)
    valid = np.isfinite(z)
    cover = valid.sum(0)
    front = valid & (z <= nearest + tol)
    ties = front.sum(0) > 1
    opaque = front & ~ties
    results = {}
    for i, key in enumerate(names):
        footprint = valid[i]
        qty = int(footprint.sum())
        clean = footprint & (cover == 1)
        seen = opaque[i]
        stacked = ties & front[i]
        behind = footprint & ~front[i]
        blocked = {}
        both = {}
        for j, other in enumerate(names):
            if j == i:
                continue
            count_joint = int(np.count_nonzero(footprint & valid[j]))
            if count_joint:
                both[other] = count_joint
            oc = int(np.count_nonzero(behind & opaque[j]))
            if oc:
                blocked[other] = oc
        a, b, c, d = [int(i.sum()) for i in (seen, stacked, behind, clean)]
        blocked_tie = int(np.count_nonzero(behind & ties))
        check(a + b + c == qty and sum(blocked.values()) + blocked_tie == c and d <= a, "遮挡计数无法闭合")
        off, tri_count = projected[i]
        results[key] = dict(
            投影格=qty,
            独占前景格=a,
            前排并列格=b,
            被挡格=c,
            未重叠格=d,
            首遮者=blocked,
            多组并挡格=blocked_tie,
            同屏重叠格=both,
            独占前景率=a / qty if qty else None,
            出框顶点=off,
            三角面=tri_count,
            投影框=_sample_box(footprint, w),
            前景框=_sample_box(seen, w),
        )
    return dict(
        机位=view["名称"],
        机位摘要=stamp(view),
        裁切mm=list(clip_mm),
        网格=[w, h],
        并列容差mm=tol,
        分组=results,
        总覆盖格=int(np.count_nonzero(cover)),
        并列格=int(ties.sum()),
        三角面=sum(r[1] for r in projected),
        范围="画内格心，视为不透明双面，按各组最近面比较。不计透明混合、材质、灯光、实例和像素抗锯齿。",
    )


def evaluated(c, objects):
    """Read only the specified mesh objects in the current evaluated depsgraph."""
    from .live import array

    dg = c.evaluated_depsgraph_get()
    unit = 1000.0 * c.scene.unit_settings.scale_length
    seen = set()
    result = {}
    for name, items in objects.items():
        stack = []
        for o in items:
            check(
                o.type == "MESH"
                and not o.hide_render
                and o.name in c.view_layer.objects
                and c.view_layer.objects[o.name] == o
                and o not in seen,
                "请选择各组独立的当前网格，去除重复或隐藏渲染对象",
            )
            seen.add(o)
            ob = o.evaluated_get(dg)
            mat = np.array(ob.matrix_world)
            p = array(ob.data.vertices, "co", 3).astype(float)
            f = array(ob.data.loop_triangles, "vertices", 3, "i")
            stack.append(((p @ mat[:3, :3].T + mat[:3, 3]) * unit, f))
        result[name] = stack
    return result


def stage(c, objects, *, long_side=640, tolerance=0.001):
    from .photo_scene import _project, verify

    reel = verify(c)
    view = reel["配方"]["机位"][reel["当前"][0]]
    check(all(o.name != reel["幕布"] for items in objects.values() for o in items), "请排除摄影幕布")
    cam = c.scene.camera.data
    unit = c.scene.unit_settings.scale_length * 1000.0
    data = evaluated(c, objects)
    result = measure(
        data,
        view,
        long_side=long_side,
        tolerance=tolerance,
        clip_mm=(cam.clip_start * unit, cam.clip_end * unit),
    )
    result.update(
        时刻=[c.scene.frame_current, c.scene.frame_subframe],
        投影峰差px=_project(c.scene, view),
        场景=c.scene.name,
        来源={k: [o.name for o in items] for k, items in objects.items()},
    )
    return result


def clip_limits(view, clip_mm):
    if clip_mm is None:
        d = view["视距mm"]
        clip_mm = (d * 0.002, (d + max(2.0 * view["画宽mm"], 3200.0)) * 1.8)
    check(type(clip_mm) in (list, tuple) and len(clip_mm) == 2, "裁切平面需要近远距离")
    clip_mm = tuple(number(x, 1.0e-8, 1.0e9, "裁切距离") for x in clip_mm)
    check(clip_mm[1] > clip_mm[0], "近远裁切距离顺序不对")
    return clip_mm
