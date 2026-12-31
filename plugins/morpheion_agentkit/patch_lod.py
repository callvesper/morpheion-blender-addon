# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""One pass of non-overlapping fan replacements, shared by all pose samples.

All faces and removal pairs refer to the *original* vertex IDs.  No position
optimisation, welding, averaging of weights or accumulating collapse errors.
"""

from collections import defaultdict

import numpy as np

from .core import check
from .lod_guard import Guard, options
from .lod_patterns import assign, decode, overlay, pattern, patterns


def length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def limit(x):
    check(type(x) in (float, int) and np.isfinite(x) and x > 0, "限差必须是正有限数")
    return float(x)


def indices(value, size, name):
    check(
        isinstance(value, (list, tuple))
        and all(type(i) is int and 0 <= i < size for i in value)
        and len(set(value)) == len(value),
        name + "须为不重复的有效整数索引",
    )
    return np.asarray(value, np.int64)


def topology(f, size):
    """Each link must be one directed cycle (interior) or one path (border)."""
    check(
        f.ndim == 2
        and f.shape[1] == 3
        and f.dtype.kind in "iu"
        and len(f)
        and f.min() >= 0
        and f.max() < size,
        "需要有效的三角面索引",
    )
    check(
        (np.diff(np.sort(f, axis=1), axis=1) > 0).all()
        and len(np.unique(np.sort(f, axis=1), axis=0)) == len(f),
        "面内重复点或重复面",
    )
    links = [{} for _ in range(size)]
    for i, (a, b, c) in enumerate(f.tolist()):
        for v, u, w in ((a, b, c), (b, c, a), (c, a, b)):
            check(u not in links[v], "存在同向共边或非流形边")
            links[v][u] = (w, i)
    stars = {}
    border = []
    for v, link in enumerate(links):
        if not link:
            continue
        ends = {row[0] for row in link.values()}
        start = link.keys() - ends
        check(len(start) <= 1 and len(ends) == len(link), "顶点连接分叉")
        first = next(iter(start)) if start else min(link)
        now = first
        ring, faces = [], []
        while now in link:
            ring.append(now)
            now, ix = link[now]
            faces.append(ix)
            if now == first:
                break
        check(len(ring) == len(link), "存在只共顶点的多组面")
        if not start:
            stars[v] = (ring, faces)
        else:
            border.append((v, first))
    return stars, links, border


class Samples:
    def __init__(self, data, spec):
        check(
            {"positions", "triangles"}
            <= set(data)
            <= {
                "positions",
                "triangles",
                "attributes",
                "normals",
                "materials",
                "corner_uv",
                "times",
                "clips",
            },
            "三角网输入字段错误",
        )
        required = {"positions", "motion", "strain", "face_angle"} | (
            {"normals", "attributes", "corner_uv"} & data.keys()
        )
        check(
            required <= spec.keys() <= required | {"protect", "fit", "velocity", "max_gap", "guard"},
            "三角网需给位置、运动、应变、面角及每种输入场的限差",
        )
        p = data["positions"]
        check(p.ndim == 3 and p.shape[-1] == 3 and len(p) >= 2, "positions 至少需要两组同序三维点")
        self.count, self.size = p.shape[:2]
        self.times = data.get("times")
        self.clips = data.get("clips")
        self.references = np.zeros(self.count, dtype=int)
        self.tracks = []
        if "times" in data:
            from .lod_motion import timelines

            check("velocity" in spec, "提供 times 时必须给出 velocity 限差")
            self.velocity = limit(spec["velocity"])
            gap = limit(spec["max_gap"]) if "max_gap" in spec else None
            self.tracks = timelines(self.times, self.count, gap, self.clips)
            for _, (_, order) in self.tracks:
                self.references[order] = order.min()
        else:
            check(
                self.clips is None and "velocity" not in spec and "max_gap" not in spec,
                "运动区间检查需要 times",
            )
        self.fit = indices(spec.get("fit", list(range(self.count))), self.count, "拟合姿势")
        check(len(self.fit) >= 1 and self.fit[0] == 0, "首个拟合样本须为参考姿势 0")
        self.limits = {k: limit(spec[k]) for k in required if k != "attributes"}
        check(
            self.limits["strain"] < 1 and self.limits["face_angle"] < 90, "应变限差须小于 1，面角须小于 90 度"
        )
        self.stars, self.links, self.boundary = topology(data["triangles"], self.size)
        self.f = data["triangles"].astype(np.int64)
        self.protect = indices(spec.get("protect", []), self.size, "保护点")
        check(len(self.stars) + len(self.boundary) == self.size, "有未使用的顶点")
        self.fixed = np.zeros(self.size, bool)
        self.fixed[self.protect] = True
        self.fields = {}
        for key in ("positions", "normals", "attributes"):
            if key not in data:
                continue
            v = data[key]
            if key == "attributes" and v.ndim == 2:
                v = np.broadcast_to(v, (self.count, *v.shape))
            check(
                v.ndim == 3
                and v.shape[:2] == p.shape[:2]
                and v.shape[2] > 0
                and v.dtype.kind in "fiu"
                and np.isfinite(v).all(),
                key + " 尺寸或数值异常",
            )
            if key == "attributes":
                a = spec[key]
                a = [a] * v.shape[-1] if type(a) in (int, float) else a
                check(isinstance(a, list) and len(a) == v.shape[2], "逐点属性限差维数错误")
                self.limits[key] = np.array([limit(x) for x in a])
            else:
                check(v.shape == p.shape, "法线尺寸错误")
            if key == "normals":
                check(np.allclose(length(v.astype(float)), 1, atol=1e-5), "需要逐点单位法线")
            self.fields[key] = v
        self.has_materials = "materials" in data
        self.mat = data.get("materials", np.zeros(len(self.f), np.int32))
        check(
            self.mat.shape == (len(self.f),) and self.mat.dtype.kind in "iu" and self.mat.min() >= 0,
            "材质索引错误",
        )
        m = np.empty(self.size, self.mat.dtype)
        m[self.f] = self.mat[:, None]
        self.fixed[self.f[m[self.f] != self.mat[:, None]]] = True
        self.uv = data.get("corner_uv")
        if self.uv is not None:
            check(
                self.uv.ndim in (3, 4)
                and self.uv.shape[:2] == self.f.shape
                and self.uv.shape[-1] == 2
                and self.uv.size > 0
                and self.uv.dtype.kind in "fiu"
                and np.isfinite(self.uv).all(),
                "逐角 UV 尺寸或数值异常",
            )
            flat = self.uv.reshape(*self.f.shape, -1)
            uv = np.empty((self.size, flat.shape[-1]), self.uv.dtype)
            uv[self.f] = flat
            seams = np.any(uv[self.f] != flat, axis=-1)
            self.fixed[self.f[seams]] = True
            self.fields["corner_uv"] = np.broadcast_to(uv, (self.count, *uv.shape))
        # Lock entire faces adjacent to protected points and discontinuities.
        self.lock = self.fixed.copy()
        self.lock[self.f[self.fixed[self.f].any(1)]] = True
        for pose in p:
            a, b, c = pose.astype(float)[self.f].transpose(1, 0, 2)
            # Dimensionless test local to each face. One large component should
            # not decide whether a small neighbouring component is degenerate.
            ab, ac = b - a, c - a
            scale2 = np.maximum.reduce([(v * v).sum(1) for v in (ab, ac, b - c)])
            area = length(np.cross(ab, ac))
            check(
                (np.isfinite(area) & (area > 64 * np.finfo(float).eps * scale2)).all(),
                "输入姿势存在退化三角面",
            )

        policy = options(spec.get("guard", False))
        self.guard = Guard(p, self.f, policy) if policy else None

    @property
    def clock(self):
        check(len(self.tracks) <= 1, "多个动作请逐个读取 tracks，不能拼接时间轴")
        return self.tracks[0][1] if self.tracks else None


def ring_triangles(k):
    # 0 is the removed vertex and 1 anchors the replacement.
    r = np.arange(1, k + 1)
    old = np.column_stack((np.zeros(k, int), r, np.roll(r, -1)))
    new = np.column_stack((np.ones(k - 2, int), r[1:-1], r[2:]))
    return old, new


def flatten(p, tri):
    q = p[:, tri]
    return (q[:, :, 1:] - q[:, :, :1]).swapaxes(-1, -2)


def chart(p, old, new):
    """Map the original fan and its replacement to one simple oriented disk."""
    x = p - p[:, :1]
    ns = np.cross(x[:, old[:, 1]], x[:, old[:, 2]])
    n = ns.sum(1)
    n /= np.maximum(length(n)[:, None], np.finfo(float).tiny)
    u = x[:, 1] / np.maximum(length(x[:, 1])[:, None], np.finfo(float).tiny)
    v = np.cross(n, u)
    u = np.cross(v, n)
    xy = x @ np.stack((u, v), -1)
    a, b = xy[:, old[:, 1]], xy[:, old[:, 2]]
    angle = np.arctan2(cross(a, b), (a * b).sum(2)).sum(1)
    valid = abs(angle - 2 * np.pi) < 1e-6
    for tri in (old, new):
        flat = flatten(xy, tri)
        det = cross(flat[:, :, :, 0], flat[:, :, :, 1])
        valid &= (det > 1e-6 * (flat**2).sum((2, 3))).all(1)
    return xy, valid


def probes(xy, replacement=None):
    """All overlay vertices other than shared corners. Each pair of rows
    interpolates the same point in the two triangulations of the reference disk.
    """
    if replacement is not None:
        return overlay(xy, replacement, cross)
    n, m = xy.shape[:2]
    a = xy[:, 1:2]
    b, c = xy[:, 2:-1], xy[:, 3:]
    w = np.stack((cross(b, c), cross(c, a), cross(a, b)), -1)
    w /= w.sum(-1, keepdims=True)
    i = np.arange(n)
    j = w.min(-1).argmax(-1)
    center = w[i, j]
    check((center >= -1e-8).all(), "重划网格未覆盖原中心")
    # Interior radial edges versus interior diagonals from the anchor.
    r = xy[:, 2:, None]
    h = xy[:, None, 3:-1] - a[:, None]
    den = cross(r, h)
    t = np.divide(cross(a[:, None], h), den, where=den != 0, out=np.zeros_like(den))
    s = np.divide(cross(a[:, None], r), den, where=den != 0, out=np.zeros_like(den))
    hit = (t > 0) & (t < 1) & (s > 0) & (s < 1)
    ix, l, d = np.nonzero(hit)
    row = np.arange(n, n + len(ix))
    src = np.zeros((len(row) + n, m))
    dst = np.zeros_like(src)
    src[i, 0] = 1
    dst[i, 1], dst[i, j + 2], dst[i, j + 3] = center.T
    src[row, 0] = 1 - t[hit]
    src[row, l + 2] = t[hit]
    dst[row, 1] = 1 - s[hit]
    dst[row, d + 3] = s[hit]
    return np.r_[i, ix], src, dst


def pairs(xy, old, new):
    # A separating edge excludes triangle pairs without a common interior.
    def separated(a, b):
        edge = np.roll(a, -1, axis=2) - a
        behind = cross(edge[:, :, None, :, None, :], b[:, None, :, None, :, :] - a[:, :, None, :, None, :])
        return (behind.max(-1) <= 0).any(-1)

    a, b = xy[:, old], xy[:, new]
    overlap = ~(separated(a, b) | separated(b, a).swapaxes(1, 2))
    check(overlap.any(1).all() and overlap.any(2).all(), "新旧三角面域没有完整覆盖")
    return np.nonzero(overlap)


def geometry(v, tri, inverse):
    jac = flatten(v, tri) @ inverse
    # Store the two-dimensional metric (squared lengths and inner product).
    u, w = jac[:, :, :, 0], jac[:, :, :, 1]
    normal = np.cross(u, w)
    area = length(normal)
    g = np.stack(((u * u).sum(2), (w * w).sum(2), (u * w).sum(2)), -1)
    return normal / np.maximum(area[:, :, None], 1e-30), g, area**2


def deformation(before, after, shared):
    """Relative stretch in the two extremal tangent directions, plus face angle."""
    i, a, b = shared
    n, g, d = before
    z, h, e = after
    x, y, r = g[i, a].T
    u, v, s = h[i, b].T
    det = np.maximum(d[i, a], 1e-30)
    trace = (x * v + y * u - 2 * r * s) / det
    product = e[i, b] / det
    hi = (trace + np.sqrt(np.maximum(0, trace**2 - 4 * product))) * 0.5
    lo = product / np.maximum(hi, 1e-30)
    strain = np.maximum(np.sqrt(hi) - 1, 1 - np.sqrt(lo))
    dot = (n[i, a] * z[i, b]).sum(1)
    return strain, np.degrees(np.arccos(np.clip(dot, -1, 1)))


def batch(data, idx, poses, prune, observed=None, failures=None, replacement=None, meter=None):
    """Evaluate proposals. A failure in *any* sample eliminates that fan."""
    old, new = ring_triangles(idx.shape[1] - 1)
    if replacement is not None:
        new = replacement
    xy, ok = chart(data.fields["positions"][0, idx].astype(float), old, new)
    order = np.flatnonzero(ok)
    if not len(order):
        return order, {}
    idx = idx[order]
    xy = xy[order]
    score = {}
    if data.uv is not None:
        uv = data.fields["corner_uv"][0, idx].astype(float).reshape(*idx.shape, -1, 2)
        # Reject mirrored or degenerate new UV triangles within a continuous chart.
        signs = []
        for tri in (old, new):
            a, b, c = uv[:, tri].transpose(2, 0, 1, 3, 4)
            signs.append(cross(b - a, c - a))
        signs = np.column_stack(signs)
        # An entire map may be mirrored independently of the other maps.
        uniform = ((signs > 0).all(1) | (signs < 0).all(1) | (signs == 0).all(1)).all(1)
        idx, order, xy = idx[uniform], order[uniform], xy[uniform]
    if not len(order):
        return order, {}
    reference_id = None
    compact = True
    for step, t in enumerate(poses):
        if compact:
            owner, src, dst = probes(xy, replacement)
            delta = src - dst
            group = pairs(xy, old, new)
            left, right = [np.linalg.inv(flatten(xy, tri)) for tri in (old, new)]
        if compact or reference_id != data.references[t]:
            reference_id = data.references[t]
            reference = np.einsum(
                "ij,ijk->ik", delta, data.fields["positions"][reference_id, idx[owner]].astype(float)
            )

        def update(name, which, errors):
            if meter is not None:
                meter.add(name, t, which, errors, order)
            if name not in score:
                score[name] = np.zeros(len(idx))
            np.maximum.at(score[name], which, errors)

        for name, val in data.fields.items():
            if step and val.strides[0] == 0 and name in ("attributes", "corner_uv"):
                continue
            v = val[t, idx[owner]].astype(float)
            diff = np.einsum("ij,ijk->ik", delta, v)
            if name == "normals" and observed is not None:
                lookup, actual = observed
                got = actual[t, lookup[idx[owner, 1:]]].astype(float)
                diff += np.einsum("ij,ijk->ik", dst[:, 1:], v[:, 1:] - got)
            if name == "positions":
                update("motion", owner, length(diff - reference))
                if meter is not None and t in meter.previous:
                    prev, dt = meter.previous[t]
                    earlier = np.einsum("ij,ijk->ik", delta, val[prev, idx[owner]].astype(float))
                    meter.add("velocity", t, owner, length(diff - earlier) / dt, order)
            if name == "attributes":
                update(name, owner, (abs(diff) / data.limits[name]).max(1))
            elif name == "corner_uv":
                update(name, owner, length(diff.reshape(len(diff), -1, 2)).max(1))
            else:
                update(name, owner, length(diff))
        pos = data.fields["positions"][t, idx].astype(float)
        strain, angle = deformation(geometry(pos, old, left), geometry(pos, new, right), group)
        update("face_angle", group[0], angle)
        update("strain", group[0], strain)
        cost = np.maximum.reduce([v if k == "attributes" else v / data.limits[k] for k, v in score.items()])
        good = np.isfinite(cost) & (cost <= 1)
        if not prune or failures is not None:
            for j in np.flatnonzero(~good):
                vertex = int(idx[j, 0])
                if prune and vertex in failures:
                    continue
                key = max(
                    score, key=lambda k: score[k][j] if k == "attributes" else score[k][j] / data.limits[k]
                )
                time = float(data.times[t]) if data.times is not None else None
                if not prune:
                    stamp = f"时间 {time}" if time is not None else f"样本 {t}"
                    if data.clips is not None:
                        stamp = f"动作 {data.clips[t]}，" + stamp
                    raise ValueError(f"{stamp}，原点 {vertex}，{key} 超差 {score[key][j]:.8g}")
                failures[vertex] = dict(
                    原点=vertex, 样本=int(t), 时间=time, 原因=key, 实测=float(score[key][j])
                )
                if data.clips is not None:
                    failures[vertex]["动作"] = int(data.clips[t])
        compact = prune and good.sum() < len(idx) * 0.75
        if compact:
            if not good.any():
                return order[:0], {}
            idx, order, xy = idx[good], order[good], xy[good]
            score = {k: v[good] for k, v in score.items()}
    return order, score


def legal(data, v, anchor):
    check(v in data.stars and not data.lock[v], "不能删除保护点、接缝或开边")
    ring = data.stars[v][0]
    if anchor < 0:
        _, offset, edges = pattern(len(ring), anchor)
        r = ring[offset:] + ring[:offset]
        if any(r[i - 1] in data.links[r[j - 1]] or r[j - 1] in data.links[r[i - 1]] for i, j in edges):
            return None
        return [v, *r]
    check(anchor in ring and 3 <= len(ring) <= 10, "非法的局部替换")
    at = ring.index(anchor)
    r = ring[at:] + ring[:at]
    # A degree-three disk has no new diagonal. A tetrahedral component
    # may already contain the proposed face on its opposite side.
    if len(r) == 3 and any(
        data.links[anchor].get(u, (None,))[0] == w for u, w in ((r[1], r[2]), (r[2], r[1]))
    ):
        return None
    if any(u in data.links[anchor] or anchor in data.links[u] for u in r[2:-1]):
        return None
    return [v, *r]


def patches(data, removals=None, expand=False):
    """Group by the actual connectivity, not just the number of neighbours."""
    buckets = defaultdict(list)

    def choices():
        for v, (ring, _) in data.stars.items():
            if data.lock[v] or (data.guard is not None and data.guard.blocked[v]) or not 3 <= len(ring) <= 10:
                continue
            for a in ring:
                yield v, a
            if expand:
                for i in range(len(patterns(len(ring)))):
                    yield v, -1 - i

    for v, a in choices() if removals is None else removals:
        row = legal(data, v, a)
        if row is None:
            check(removals is None, "拟新增边或面已存在")
            continue
        template = None if a >= 0 else pattern(len(row) - 1, a)[0]
        bucket = buckets[(len(row), template)]
        bucket.append([a, *row])
        if len(bucket) == 512:
            chunk = np.asarray(bucket, np.int64)
            yield chunk[:, 1:], chunk[:, 0], None if template is None else np.asarray(template, int)
            bucket.clear()
    for (_, template), bucket in buckets.items():
        if bucket:
            chunk = np.asarray(bucket, np.int64)
            yield chunk[:, 1:], chunk[:, 0], None if template is None else np.asarray(template, int)


def groups(data, removals=None):
    for rows, _, template in patches(data, removals):
        check(template is None, "多方向重划请使用 patches 逐种复查")
        yield rows


def proposals(data, poses, removals=None, failures=None, expand=False):
    out = []
    for idx, codes, replacement in patches(data, removals, expand):
        order, score = batch(data, idx, poses, True, failures=failures, replacement=replacement)
        if not len(order):
            continue
        cost = np.maximum.reduce([v if k == "attributes" else v / data.limits[k] for k, v in score.items()])
        for j in np.flatnonzero(np.isfinite(cost) & (cost <= 1)):
            v, a = idx[order[j], 0], codes[order[j]]
            out.append((float(cost[j]), int(v), int(a), {k: float(x[j]) for k, x in score.items()}))
    return out


def chords_for(row, code):
    if code >= 0:
        return {tuple(sorted((code, b))) for b in row[3:-1]}
    return {tuple(sorted((row[i], row[j]))) for i, j in pattern(len(row) - 1, code)[2]}


def select(data, options):
    blocked = set()
    chords = set()
    caps = set()
    keep = []
    # Quantise only the sorting key. BLAS roundoff must not choose a
    # different anchor when two proposals have the same worst error.
    for _, v, a, _ in sorted(options, key=lambda r: (round(r[0], 8), r[1], r[2])):
        if v in blocked:
            continue
        row = legal(data, v, a)
        if len(row) == 4:
            cap = tuple(sorted(row[1:]))
            if cap in caps:
                continue
            caps.add(cap)
        edges = chords_for(row, a)
        if edges & chords:
            continue
        blocked.update(row)
        chords.update(edges)
        keep.append((v, a))
    return sorted(keep)


def rebuild(data, removals):
    """Return original IDs. No new vertex values or face-boundary changes."""
    faces = data.f.copy()
    use = np.ones(len(faces), bool)
    changed = np.zeros(len(faces), bool)
    wire = []
    codes = []
    for v, a in removals:
        row = legal(data, v, a)
        check(row is not None, "新增边或面已存在")
        loc = data.stars[v][1]
        check(not changed[loc].any(), "替换区域共用原三角面")
        changed[loc] = True
        wire.append((v, row[1]))
        codes.append(max(0, -a))
        ids = np.asarray(loc)
        if a >= 0:
            use[ids[(data.f[ids] == a).any(1)]] = False
            faces[ids] = np.where(data.f[ids] == v, a, data.f[ids])
        else:
            template, offset, _ = pattern(len(row) - 1, a)
            old = ring_triangles(len(row) - 1)[0]
            new = np.asarray(template, int)
            xy, ok = chart(data.fields["positions"][0, np.asarray(row)[None]].astype(float), old, new)
            check(ok[0], "重划区域无法展开")
            match = assign(old, new, pairs(xy, old, new)[1:])
            slots = np.roll(ids, -offset)[match]
            use[ids] = False
            use[slots] = True
            faces[slots] = np.asarray(row)[new]
    f = faces[use]
    _, _, boundary = topology(f, data.size)
    ids = np.unique(f)
    check(
        boundary == data.boundary
        and len(ids) + len(removals) == data.size
        and len(f) + 2 * len(removals) == len(data.f),
        "拓扑或边界改变",
    )
    mesh = dict(
        ids=ids,
        triangles=f,
        source_faces=np.flatnonzero(use),
        removals=np.asarray(wire, np.int64).reshape(-1, 2),
    )
    if any(codes):
        mesh["patch_codes"] = np.asarray(codes, np.int64)
    if data.guard is not None:
        mesh["guard_config"] = data.guard.config()
    if data.uv is not None:
        uv = data.uv.copy()
        uv[changed] = data.fields["corner_uv"][0, faces[changed]].reshape(uv[changed].shape)
        mesh["corner_uv"] = uv[use]
    return mesh


def observed_fields(data, mesh, actual, normal_failures=None):
    """Strict verification after compaction. Retained animated points must be exact."""
    ids = mesh["ids"]
    required = set(data.fields) | {"triangles"}
    if data.times is not None:
        check("times" in actual and np.array_equal(data.times, actual["times"]), "回装时间与来源不一致")
        required.add("times")
    if data.clips is not None:
        check("clips" in actual and np.array_equal(data.clips, actual["clips"]), "回装动作与来源不一致")
        required.add("clips")
    if data.has_materials:
        check(
            "materials" in actual and np.array_equal(data.mat[mesh["source_faces"]], actual["materials"]),
            "回装材质号改变",
        )
        required.add("materials")
    check(required == set(actual), "回装需要相同的场和压缩后的三角索引")
    check(
        actual["triangles"].dtype.kind in "iu"
        and np.array_equal(np.searchsorted(ids, mesh["triangles"]), actual["triangles"]),
        "回装三角面改变",
    )
    observed = None
    peak = 0.0
    for name, values in data.fields.items():
        got = actual[name]
        if name == "corner_uv":
            check(np.array_equal(got, mesh["corner_uv"]), "回装 UV 改变")
            continue
        if got.ndim == 2 and name == "attributes":
            got = np.broadcast_to(got, (data.count, *got.shape))
        check(
            got.shape == (data.count, len(ids), values.shape[2])
            and got.dtype.kind in "fiu"
            and np.isfinite(got).all(),
            "回装场无效 " + name,
        )
        if name == "normals":
            lookup = np.full(data.size, -1, int)
            lookup[ids] = np.arange(len(ids))
            observed = (lookup, got)
        for t, pose in enumerate(got):
            if name == "normals":
                check(np.allclose(length(pose.astype(float)), 1, atol=1e-5), "回装法线须为单位向量")
                error = length(pose.astype(float) - values[t, ids])
                d = float(error.max())
                if normal_failures is None:
                    check(d <= data.limits[name], f"样本 {t}，回装保留点法线超差 {d:.8g}")
                else:
                    for i in np.flatnonzero(error > data.limits[name]):
                        v = int(ids[i])
                        event = dict(保留点=v, 样本=t, 原因="normals", 实测=float(error[i]))
                        if data.times is not None:
                            event["时间"] = float(data.times[t])
                        if data.clips is not None:
                            event["动作"] = int(data.clips[t])
                        normal_failures.setdefault(v, event)
                peak = max(peak, d)
            else:
                check(np.array_equal(values[t, ids], pose), f"样本 {t}，回装保留点 {name} 改变")
    return observed, peak


def restore_shading(data, mesh, actual):
    """For an already certified plan, withdraw fans failing after normal recomputation.

    Neighbouring fans may share a retained vertex. All fans incident on an
    out-of-tolerance retained normal must be reconsidered. A rebuilt plan
    always requires another independent evaluation and a strict final audit.
    """
    changes = replay(data, mesh)
    bad = {}
    observed, _ = observed_fields(data, mesh, actual, bad)
    failures = {}
    remaining = set(bad)
    for v, _ in changes:
        affected = bad.keys() & set(data.stars[v][0])
        if affected:
            failures[v] = dict(bad[min(affected)], 原点=v)
            remaining.difference_update(affected)
    check(not remaining, "回装法线在改线区外超差，无法局部撤回")
    for rows, _, replacement in patches(data, changes):
        batch(data, rows, range(data.count), True, observed, failures, replacement)
    if not failures:
        return mesh, []
    result = [(v, a) for v, a in changes if v not in failures]
    check(len(result) + len(failures) == len(changes), "回装撤回列表与原改线不符")
    return rebuild(data, result), [failures[k] for k in sorted(failures)]


def replay(data, mesh):
    """Validate every original face and reference, before allowing a local rollback."""
    check("removals" in mesh, "缺少删点记录")
    changes = decode(mesh)
    expected = rebuild(data, changes)
    # Unguarded legacy plans can be checked and upgraded with the new policy.
    if "guard_config" not in mesh:
        expected.pop("guard_config", None)
    check(
        set(mesh) == set(expected)
        and all(np.array_equal(v, mesh[k]) and v.dtype == mesh[k].dtype for k, v in expected.items()),
        "提交的点号、三角面或映射无法从原网复现",
    )
    return changes


def audit(data, mesh, actual=None, details=None):
    """Replay the submitted selection on every sample, without trusting its report."""
    changes = replay(data, mesh)
    if data.guard is not None:
        data.guard.verify(data.f, mesh)
        if details is not None:
            details["动态保护"] = data.guard.report()
    observed, peak = (None, 0.0) if actual is None else observed_fields(data, mesh, actual)
    worst = {k: 0.0 for k in sorted(data.limits)}
    if observed is not None:
        worst["normals"] = peak
    for idx, _, replacement in patches(data, changes):
        order, score = batch(data, idx, range(data.count), False, observed, replacement=replacement)
        check(len(order) == len(idx), "参考姿势或 UV 上的重划无效")
        for k, v in score.items():
            worst[k] = max(worst[k], float(v.max()))
    if data.times is not None:
        from .lod_motion import sweep

        blocked, report = sweep(data, changes)
        if blocked:
            event = next(iter(blocked.values()))
            raise ValueError(f"时间区间复验未过 {event}")
        if details is not None:
            details["线性区间"] = report
    return worst


def filter_changes(data, first, details=None):
    """Take a subset of the original choices. Never redirect or add an edit."""
    failures = {}
    # Check the submitted connectivity before removing edits that have
    # entered a newly detected guard region. Never substitute an anchor.
    eligible = first
    if data.guard is not None:
        failures = {v: dict(原点=v, 原因="动态保护") for v, _ in first if data.guard.blocked[v]}
        eligible = [(v, a) for v, a in first if v not in failures]
    checked = proposals(data, range(data.count), eligible, failures=failures)
    result = sorted((v, a) for _, v, a, _ in checked)
    accepted = {v for v, _ in result}
    for v, _ in first:
        if v not in accepted:
            failures.setdefault(v, dict(原点=v, 原因="参考展开或 UV 无效"))
    if data.times is not None:
        from .lod_motion import sweep

        blocked, _ = sweep(data, result)
        failures.update(blocked)
        result = [(v, a) for v, a in result if v not in blocked]
    check(len(first) == len(result) + len(failures), "撤回清单不完整")
    if details is not None:
        details["撤回"] = [failures[k] for k in sorted(failures)]
    return rebuild(data, result), len(failures)


def repair(data, mesh, details=None):
    return filter_changes(data, replay(data, mesh), details)


def simplify(data, details=None):
    first = select(data, proposals(data, data.fit))
    return filter_changes(data, first, details)
