# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Bidirectional depth fairing of a single visible patch, in millimetres.

All operators act on first intersections. The unknowns live on the original
vertices via smooth radial basis functions. No remesh or voxel reconstruction.
"""

from .activity import measured
import numpy as np

from .chord import frame
from .continuity import project
from .core import bend, check, component_labels, normals, smootherstep
from .projection import visible
from .relief_field import kernel
from .routes import number, vec


def fade(x, box):
    a, b, c, d = box
    return smootherstep((x - a) / (b - a)) * smootherstep((d - x) / (d - c))


def chart(p, f, x, y, window, *, depth_only=False):
    z, face = project(p, f, x, y)
    if depth_only:
        return z, face
    good = np.isfinite(z) & (z >= window[0]) & (z <= window[-1])
    bad = ~good
    for axis in [0, 1]:
        # Never run a stencil across a depth discontinuity or a grazing edge.
        jumps = np.abs(np.diff(z, axis=axis)) > 1.6 * (x[1] - x[0])
        bad.swapaxes(0, axis)[:-1] |= jumps.swapaxes(0, axis)
        bad.swapaxes(0, axis)[1:] |= jumps.swapaxes(0, axis)
    return np.where(bad, np.nan, z), face


def raster_basis(p, f, x, y, face, basis, ids):
    """Exact linear response of each ray while its visible triangle is unchanged."""
    row, col = np.where(face >= 0)
    tri = f[face[row, col]]
    a, b, c = p[tri, :2].transpose(1, 0, 2)
    u, v = b - a, c - a
    dx, dy = (np.column_stack([x[col], y[row]]) - a).T
    det = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
    s = (dx * v[:, 1] - dy * v[:, 0]) / det
    t = (dy * u[:, 0] - dx * u[:, 1]) / det
    index = np.full(len(p), -1, dtype=int)
    index[ids] = np.arange(len(ids))
    table = np.vstack([basis, np.zeros(basis.shape[1])])
    out = np.zeros((*face.shape, basis.shape[1]))
    for i, w in enumerate([1 - s - t, s, t]):
        out[row, col] += w[:, None] * table[index[tri[:, i]]]
    return out


def hinge_penalty(p, f, ids, basis):
    """Change in projected gradient across shared edges including the fixed ring."""
    index = np.full(len(p), -1, dtype=int)
    index[ids] = np.arange(len(ids))
    use = (index[f] >= 0).any(1)
    near = np.zeros(len(p), bool)
    near[f[use]] = True
    tri = f[near[f].sum(1) >= 2]
    xy = p[tri, :2]
    J = xy[:, 1:] - xy[:, :1]
    good = abs(np.linalg.det(J)) > 1e-9
    tri = tri[good]
    z = np.vstack((basis, np.zeros(basis.shape[1])))[index[tri]]
    grad = np.linalg.inv(J[good]) @ (z[:, 1:] - z[:, :1])
    edges = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    order = np.lexsort(edges.T)
    pairs = (edges[order[1:]] == edges[order[:-1]]).all(1)
    a, b = order[1:][pairs] // 3, order[:-1][pairs] // 3
    m = (grad[a] - grad[b]).reshape(-1, basis.shape[1])
    return m.T @ m


def diff(a, axis, n):
    b = a.swapaxes(0, axis)
    return (b[n:] - b[:-n]).swapaxes(0, axis)


def blur(a):
    # The reference may be coarser. Compare its broad turns only.
    for axis in (0, 1, 0, 1):
        v = a.swapaxes(0, axis)
        a = ((v[:-2] + 2 * v[1:-1] + v[2:]) * 0.25).swapaxes(0, axis)
    return a


def terms(a, order, step):
    """Pure and mixed derivatives, keeping every intermediate site valid."""
    for i in range(order + 1):
        b = a
        for j in range(order):
            b = diff(b, int(j >= i), step)
        # Higher-order differences with gaps between taps may cross holes.
        if step > 1:
            valid = np.isfinite(a[..., 0])
            for axis, k in [(0, i * step), (1, (order - i) * step)]:
                if k:
                    valid = np.lib.stride_tricks.sliding_window_view(
                        valid, k + 1, axis=axis
                    ).all(-1)
            b = np.where(valid[..., None], b, np.nan)
        yield b * (1 if i in (0, order) else np.sqrt(order))


def rows(a, order, k):
    stack = np.concatenate([d.reshape(-1, a.shape[-1]) for d in terms(a, order, k)])
    keep = np.isfinite(stack[:, 0])
    return stack[keep]


def errors(z, ref, k):
    q = rows(z[..., None], 3, k)
    r = rows(blur((z - ref)[..., None]), 2, k)
    check(len(q) and len(r), "缺少完整差分窗")
    return np.array([np.mean(q * q) ** 0.5, np.mean(r * r) ** 0.5])


@measured
def fair(v, f, ref, rf, cfg):
    axes = frame(cfg.get("视向", "正"))
    p = v @ axes.T
    box = np.array([vec(cfg[k], 4, 1e5, k) for k in ("横窗", "纵窗", "深度窗")], float)
    for a, b, c, d in box:
        check(a < b <= c < d, "需给出两端和中间全权范围")
    pitch = number(cfg.get("步距mm", 1), 0.02, 100, "步距mm")
    span = number(cfg.get("控点距mm", 4), pitch, 500, "控点距mm")
    cap = number(cfg["限移mm"], 0.0001, 100, "限移mm")
    reg = number(cfg.get("保形", 0.12), 0.0001, 100, "保形")
    ratio = number(cfg.get("参照权重", 0.9), 0, 20, "参照权重")
    k = cfg.get("差分步数", 2)
    check(type(k) is int and 1 <= k <= 6, "差分步数须为 1 至 6")
    pins = cfg.get("保护点", [])
    check(
        type(pins) is list and all(type(i) is int and 0 <= i < len(v) for i in pins),
        "保护点越界",
    )
    size = box[:2, 3] - box[:2, 0]
    shape = np.floor(size / pitch + 1.0e-8).astype(int) + 1
    nodes = np.ceil(size / span).astype(int) + 1
    check(
        shape.min() >= max(2 * k + 5, 3 * k + 2)
        and shape.max() <= 512
        and nodes.prod() <= 360
        and nodes.prod() * shape.prod() < 1600000,
        "采样太密或窗口不足",
    )
    x, y = [a + pitch * np.arange(n) for a, n in zip(box[:, 0], shape)]
    z, face = chart(p, f, x, y, box[2])
    target, _ = chart(ref @ axes.T, rf, x, y, box[2])
    before = errors(z, target, k)
    weight = np.prod([fade(x, b) for x, b in zip(p.T, box)], axis=0)
    weight[pins] = 0.0
    mask = weight > 0
    mask[np.setdiff1d(np.flatnonzero(mask), np.unique(f))] = False
    ids = np.flatnonzero(mask)
    check(len(ids) > 0 and len(ids) * nodes.prod() < 6000000, "无可用点或控制域过大")
    links = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    labels = component_labels(mask, links)
    check(np.all(labels[ids] == labels[ids[0]]), "窗口跨越不相连的表面")
    check(visible(p * [1, 1, -1], f, ids).all(), "窗口触及后层或遮挡点")
    centers = np.stack(
        np.meshgrid(*[np.linspace(b[0], b[-1], n) for n, b in zip(nodes, box)]), axis=-1
    ).reshape(-1, 2)
    basis = kernel(p[ids, :2], centers, 3.5 * span) * weight[ids, None]
    basis = basis[:, basis.max(axis=0) > 1.0e-5]
    check(basis.shape[1] > 0, "选区过窄，没有可用的支撑")
    B = raster_basis(p, f, x, y, face, basis, ids)
    # Fit changes in curvature and broad reference curvature jointly.
    K = basis.shape[1]
    H = 0.002 * np.eye(K) + 10.0 * pitch * pitch * hinge_penalty(p, f, ids, basis)
    rhs = np.zeros(K)
    X, Y = np.meshgrid(x, y)
    confidence = fade(X, box[0]) * fade(Y, box[1]) * fade(z, box[2])

    def weighted(a, order, confidence):
        out = []
        for j, m in enumerate(terms(a, order, k)):
            ny, nx = m.shape[:2]
            score = confidence[
                (j * k) // 2 : (j * k) // 2 + ny,
                ((order - j) * k) // 2 : ((order - j) * k) // 2 + nx,
            ]
            out.append((m * np.sqrt(0.04 + score[:, :, None] ** 2)).reshape(-1, K + 1))
        stack = np.concatenate(out)
        return stack[np.isfinite(stack[:, 0])]

    def add(a, w):
        d = a[:, 1:]
        H[:] += w * w * (d.T @ d)
        rhs[:] -= w * w * (d.T @ a[:, 0])

    add(weighted(np.dstack((z, B)), 3, confidence), 1.0)
    residual = blur(np.dstack((z - target, B)))
    interior = confidence[2:-2, 2:-2]
    add(weighted(residual, 2, interior), ratio)
    add(weighted(residual, 1, interior), ratio * 0.23)
    # A fixed surrounding strip cannot be counted as a free boundary.
    padded = np.pad(B, ((k, k), (k, k), (0, 0)))
    for d in terms(padded, 2, k):
        r = d.reshape(-1, K)
        H += 0.13 * (r.T @ r)
    valid = B[np.isfinite(z)]
    H += reg**2 * (valid.T @ valid)
    coeff = np.linalg.solve(H, rhs)
    dy = basis @ coeff
    check(np.isfinite(dy).all(), "位移求解异常")
    scale = min(1.0, cap / max(np.max(abs(dy)), 1.0e-12))
    moved = mask[f].any(axis=1)
    na = normals(p, f[moved])
    for _ in range(10):
        w = p.copy()
        w[ids, 2] += scale * dy
        if np.all((normals(w, f[moved]) * na).sum(1) > 0):
            turns = bend(p, w, f, ~mask)
            if max((t["最大增角度"] for t in turns.values()), default=0) <= 3:
                zz, _ = chart(w, f, x, y, box[2], depth_only=True)
                zz[~np.isfinite(z)] = np.nan
                # On a shared edge either incident triangle may win a tie.
                # Require the original material depth at every usable ray.
                actual = zz[np.isfinite(z)] - z[np.isfinite(z)]
                if (
                    np.allclose(actual, valid @ (scale * coeff), rtol=0, atol=1e-7)
                    and visible(w * [1, 1, -1], f, ids).all()
                ):
                    after = errors(zz, target, k)
                    if after[0] <= before[0] + 1e-8:
                        break
        scale *= 0.5
    else:
        raise ValueError("试形无法保持可见域、三角面或曲面平顺度")
    q = w @ axes
    stats = {
        "原面": before.tolist(),
        "试形": after.tolist(),
        "系数": float(scale),
        "作用点": len(ids),
        "最大位移mm": float(abs(scale * dy).max()),
        "采样点": int(np.isfinite(z).sum()),
        "共同点": int(np.isfinite(z + target).sum()),
        "折角": turns,
    }
    return q, stats
