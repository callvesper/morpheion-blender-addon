# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Small manifold cage builder for joined lofts and recessed apertures, in mm.

Output is a bounded passive indexed recipe. Construction code is never sent to
Blender. The normal workbench still validates vertices, fans and orientation.
"""

import hashlib
import numpy as np
from .core import check, edge_key
from .function_mesh import pack


def unit(a):
    a = np.asarray(a, float)
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    check((length > 1.0e-10).all(), "不能归一化零向量")
    return a / length


def cubic(path, t, periodic=False):
    """Cardinal interpolation of ordered controls, parametrized by row number."""
    p = np.asarray(path, float)
    t = np.asarray(t, float).reshape(-1, 1)
    n = len(p)
    q = np.floor(t).astype(int).ravel()
    f = t - q[:, None]
    ids = q[:, None] + np.arange(-1, 3)
    a, b, c, d = p[ids % n if periodic else np.clip(ids, 0, n - 1)].transpose(1, 0, 2)
    return b + 0.5 * f * ((c - a) + f * ((2 * a - 5 * b + 4 * c - d) + f * (3 * (b - c) + d - a)))


def align(points, loop, target):
    p = np.asarray(points)
    a, b = p[loop], p[target]
    n = len(loop)
    k = np.arange(n)
    # Minimize squared correspondence length over phase and direction.
    tests = np.concatenate([(k[:, None] + k) % n, (k[:, None] - k) % n])
    j = (k * len(b) / n).round().astype(int) % len(b)
    cost = np.square(a[tests] - b[j]).sum(axis=(1, 2))
    return np.asarray(loop)[tests[cost.argmin()]]


def stitch(a, b):
    """Zipper two consistently ordered closed loops. Equal samples produce quads."""
    a, b = list(map(int, a)), list(map(int, b))
    n, m = len(a), len(b)
    i = j = 0
    while i < n or j < m:
        u, v = (i + 1) * m, (j + 1) * n
        if u == v:
            yield [a[i % n], a[(i + 1) % n], b[(j + 1) % m], b[j % m]]
        elif u < v:
            yield [a[i % n], a[(i + 1) % n], b[j % m]]
        else:
            yield [a[i % n], b[(j + 1) % m], b[j % m]]
        i += int(u <= v)
        j += int(v <= u)


def boundary(faces):
    edges = set()
    for q in faces:
        for a, b in zip(q, q[1:] + q[:1]):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
    follow = dict(edges)
    check(len(follow) == len(edges) and set(follow) == set(follow.values()), "边界扇区有分叉或朝向不一致")
    loops = []
    while follow:
        a = min(follow)
        loop = []
        k = a
        while k in follow:
            loop.append(k)
            k = follow.pop(k)
        check(k == a, "边界未闭合")
        loops.append(np.array(loop, dtype=int))
    return loops


def orient(p, faces, closed):
    """Give every shared edge opposite winding, then check the signed volume."""
    edges = {}
    links = [[] for _ in faces]
    for i, q in enumerate(faces):
        check(len(q) in (3, 4) and len(set(q)) == len(q), "面内点号重复或非三四边形")
        for a, b in zip(q, q[1:] + q[:1]):
            k = (min(a, b), max(a, b))
            if k not in edges:
                edges[k] = (i, a)
            else:
                pair = edges[k]
                check(pair is not None, f"多于两面共享边 {k}")
                j, c = pair
                links[i].append((j, a == c))
                links[j].append((i, a == c))
                edges[k] = None
    if closed:
        open_edges = [k for k, e in edges.items() if e is not None]
        check(not open_edges, f"尚有 {len(open_edges)} 条开口边 {open_edges[:3]}")
    flip = {0: False}
    todo = [0]
    while todo:
        i = todo.pop()
        for j, b in links[i]:
            wanted = flip[i] ^ b
            if j in flip:
                check(flip[j] == wanted, "存在不可定向的环")
            else:
                flip[j] = wanted
                todo.append(j)
    check(len(flip) == len(faces), "同一件含不相连的面岛，请拆件")
    out = [q[:1] + q[:0:-1] if flip[i] else q for i, q in enumerate(faces)]
    if closed:
        tri = np.array([q[:3] for q in out] + [[q[0], q[2], q[3]] for q in out if len(q) == 4])
        a, b, c = (p[tri] - p.mean(0)).transpose(1, 0, 2)
        if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
            out = [q[:1] + q[:0:-1] for q in out]
    return out


def split_bent(p, faces, labels):
    """Triangulate only nonconvex projected quads, choosing a coherent diagonal."""
    quad = [i for i, f in enumerate(faces) if len(f) == 4]
    if not quad:
        return faces, labels, 0
    corners = p[np.asarray([faces[i] for i in quad])]
    edges = np.roll(corners, -1, axis=1) - corners
    normals = np.cross(edges, np.roll(edges, -1, axis=1))
    scores = np.einsum("ijk,ik->ij", normals, normals.sum(1))
    bad = np.flatnonzero((scores <= 0).any(1))
    if not len(bad):
        return faces, labels, 0
    replace = {}
    for i in bad:
        q = faces[quad[i]]
        rate = scores[i].reshape(2, 2).min(0)
        check(rate.max() > 0, f"面扭转过大，无法选取有效对角线 {q}")
        if rate[1] > rate[0]:
            q = q[1:] + q[:1]
        replace[quad[i]] = (q[:3], [q[0], q[2], q[3]])
    out = []
    tags = []
    for i, q in enumerate(faces):
        for v in replace.get(i, [q]):
            out.append(v)
            tags.append(labels[i])
    return out, tags, len(bad)


def direct(points, faces, source=None, *, uv=None):
    p = np.ascontiguousarray(points, dtype="<f8")
    check(p.ndim == 2 and p.shape[1] == 3 and len(p) <= 250000, "直建上限25万点")
    check(0 < len(faces) <= 500000 and np.isfinite(p).all(), "直建需要有效面和有限坐标")
    table = np.asarray([[len(f), *f, *([0] * (4 - len(f)))] for f in faces], dtype="<u4")
    data = p.tobytes() + table.tobytes()
    extra = {}
    if uv is not None:
        uv = np.asarray(uv, dtype="<f4")
        check(uv.shape == (int(table[:, 0].sum()), 2) and np.isfinite(uv).all() and np.max(abs(uv)) <= 1e5,
              "直建 UV 需按面角依次给两维有限坐标")
        extra["角点数"] = len(uv)
        data += uv.tobytes()
    if source is None:
        source = hashlib.sha256(data).hexdigest()
    return pack(
        dict(
            类型="直建",
            格数=[0, 0],
            起始格数=[0, 0],
            封口=False,
            点数=len(p),
            直建面数=len(faces),
            源摘要=source,
            参数={},
            测量=[[0, 0, 0]] * 6,
            **extra,
        ),
        data,
    )


class Cage:
    def __init__(self, name, material="灰模"):
        self.name = name
        self.material = material
        self.points = []
        self.faces = []
        self.labels = []
        self.label(name)

    def label(self, name, material=None):
        self.tag = (name, material or self.material)
        return self

    def add(self, points):
        a = np.asarray(points, float).reshape(-1, 3)
        start = len(self.points)
        self.points.extend(a.tolist())
        return np.arange(start, start + len(a), dtype=int)

    def face(self, q):
        self.faces.append(list(map(int, q)))
        self.labels.append(self.tag)

    def bridge(self, a, b, auto=False):
        if auto:
            a = align(self.points, a, b)
        for q in stitch(a, b):
            self.face(q)
        return b

    def extend(self, loop, points):
        return self.bridge(loop, self.add(points))

    def cap(self, loop, center=None):
        if center is None:
            center = np.asarray(self.points)[loop].mean(0)
        k = int(self.add(center)[0])
        for a, b in zip(loop, np.roll(loop, -1)):
            self.face([a, b, k])
        return k

    def mesh(self, closed=True):
        p = np.asarray(self.points)
        check(self.faces and len(self.faces) == len(self.labels), "空控制笼或面组数不符")
        check(p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all(), "控制点坐标无效")
        ids = np.unique(np.fromiter((i for f in self.faces for i in f), int))
        check(len(ids) and ids[0] >= 0 and ids[-1] < len(p), "控制笼面索引越界")
        remap = np.full(len(p), -1, dtype=int)
        remap[ids] = np.arange(len(ids))
        faces = [[int(remap[i]) for i in q] for q in self.faces]
        p = p[ids]
        faces = orient(p, faces, closed)
        f, labels, splits = split_bent(p, faces, self.labels)
        return p, f, labels, remap, splits

    def recipe(self, closed=True):
        p, f, labels, remap, splits = self.mesh(closed)
        groups = []
        for i, (tag, mat) in enumerate(labels):
            if not groups or groups[-1][2:] != [tag, mat]:
                groups.append([i, i + 1, tag, mat])
            else:
                groups[-1][1] += 1
        spec = dict(
            名称=self.name, 材质=self.material, 光滑=True, 面组=groups, 形体=dict(函数面=direct(p, f))
        )
        return spec, dict(
            点数=len(p), 面数=len(f), 三角面=sum(len(q) == 3 for q in f), 弯面分割=splits, 分区=len(groups)
        )


def branch_rows(cage, rows, windows=()):
    """Bridge periodic rows except for rectangular openings. Return their rims."""
    rows = np.asarray(rows, int)
    n = len(rows[0])
    keep = np.ones((len(rows) - 1, n), bool)
    rims = []
    for low, high, start, stop in windows:
        check(0 <= low < high < len(rows) and 0 < stop - start < n, "分支窗超出控制格")
        cols = np.arange(start, stop) % n
        check(keep[low:high, cols].all(), "分支窗重叠")
        keep[low:high, cols] = False
        sub = rows[low : high + 1, np.arange(start, stop + 1) % n]
        rims.append(np.r_[sub[0, :-1], sub[:-1, -1], sub[-1, :0:-1], sub[:0:-1, 0]])
    for i, j in zip(*np.where(keep)):
        k = (j + 1) % n
        cage.face((rows[i, j], rows[i, k], rows[i + 1, k], rows[i + 1, j]))
    return rims


def branches(cage, front, back, mids):
    """Split a flattened loft into parallel prongs. Each web is shared by two prongs."""
    n = (len(front) - 1) // 2
    check(len(front) == len(back) == n * 2 + 1 and len(mids) == n + 1, "并排支路需要前后两排及共用指蹼点")
    return [
        np.r_[front[2 * k : 2 * k + 3], mids[k + 1], back[2 * k : 2 * k + 3][::-1], mids[k]]
        for k in range(n)
    ]


def subdivide(cage, passes=1, rims=()):
    """Catmull–Clark, with tracked material loops and smooth open boundaries."""
    p, f, labels, remap, _ = cage.mesh(closed=False)
    tracks = [remap[np.asarray(ids)] for ids in rims]
    check(all((q >= 0).all() for q in tracks), "需跟踪的边界顶点已移除")
    for _ in range(passes):
        n = len(p)
        size = np.array([len(q) for q in f])
        count = len(f)
        start = np.cumsum(np.r_[0, size[:-1]])
        src = np.repeat(np.arange(count), size)
        a = np.fromiter((i for q in f for i in q), int)
        b = np.roll(a, -1)
        b[start + size - 1] = a[start]
        key, rev, mult = np.unique(
            edge_key(a, b, n), return_inverse=True, return_counts=True
        )
        rev = rev.reshape(-1)
        left = key // n
        right = key % n
        boundary = mult == 1
        check(mult.max() <= 2, "细分遇到非流形边")
        cent = np.add.reduceat(p[a], start, axis=0) / size[:, None]
        mid = (p[left] + p[right]) / 2
        edge = mid * 2
        np.add.at(edge, rev, cent[src])
        edge *= 0.25
        edge[boundary] = mid[boundary]
        val = np.bincount(a, minlength=n)
        check(val.min() > 0, "细分遇到孤点")
        q = np.zeros_like(p)
        np.add.at(q, a, cent[src] + 2 * mid[rev])
        q = (q / val[:, None] + (val[:, None] - 3) * p) / val[:, None]
        if boundary.any():
            i, j = left[boundary], right[boundary]
            ids = np.r_[i, j]
            k, h = np.unique(ids, return_counts=True)
            check(np.all(h == 2), "边界必须是闭环")
            q[k] = 0.75 * p[k]
            np.add.at(q, ids, 0.125 * p[np.r_[j, i]])
        new_rims = []
        for track in tracks:
            peer = np.roll(track, -1)
            numeric = edge_key(track, peer, n)
            idx = np.searchsorted(key, numeric)
            check(np.all(idx < len(key)) and np.array_equal(key[idx], numeric), "跟踪的点列不构成材质环")
            new_rims.append(np.column_stack([track, n + idx]).ravel())
        tracks = new_rims
        prev = np.roll(rev, 1)
        prev[start] = rev[start + size - 1]
        f = np.column_stack((a, n + rev, n + len(key) + src, n + prev)).tolist()
        p = np.vstack((q, edge, cent))
        labels = [labels[i] for i in src]
    return p, f, labels, tracks


def join_neck(cage, start, end, midrings=5):
    """Join nonuniform horizontal loops via a common polar chart around their local axes."""
    p = np.asarray(cage.points, float)

    def chart(loop):
        q = p[loop]
        c = (q.max(0) + q.min(0)) * 0.5
        s = np.ptp(q, axis=0)[:2] / 2
        phi = np.arctan2((q[:, 0] - c[0]) / s[0], -(q[:, 1] - c[1]) / s[1]) % (2 * np.pi)
        order = phi.argsort()
        check(
            np.min(np.diff(np.r_[phi[order], phi[order[0]] + 2 * np.pi])) > 1.0e-6, "颈口穿过极轴或角度重合"
        )
        check(
            np.all((np.roll(order, -1) - order) % len(order) == 1)
            or np.all((np.roll(order, -1) - order) % len(order) == len(order) - 1),
            "颈口需为星形闭环",
        )
        return np.asarray(loop)[order], phi[order]

    a, ta = chart(start)
    b, tb = chart(end)
    check(type(midrings) is int and 2 <= midrings <= 48, "接环需要2–48圈")
    rim = set(map(int, np.r_[a, b]))
    neighbors = {}
    for q in cage.faces:
        for i, k in enumerate(q):
            if k not in rim:
                continue
            for j in (q[i - 1], q[(i + 1) % len(q)]):
                if j not in rim:
                    neighbors.setdefault(k, set()).add(j)

    def adjacent(ids):
        check(all(len(neighbors.get(k, ())) == 1 for k in ids), "接环需在两侧各有一排规则支撑")
        return np.array([next(iter(neighbors[k])) for k in ids])

    upper = adjacent(a)
    lower = adjacent(b)
    prev = a
    for t in np.linspace(0, 1, midrings + 2)[1:-1]:
        # Match physical azimuth. Connect the two densities only near the middle.
        angles = ta if t < 0.5 else tb

        def interp(ids, t0):
            return np.column_stack([np.interp(angles, t0, x, period=2 * np.pi) for x in p[ids].T])

        x, y = interp(a, ta), interp(b, tb)
        diff = y - x
        before = x - interp(upper, ta)
        after = interp(lower, tb) - y

        def tangent(d):
            check((d[:, 2] * diff[:, 2] > 1.0e-9).all(), "接环高度或邻环方向不一致")
            m = d * (diff[:, 2] / d[:, 2])[:, None]
            return np.clip(m - diff, -0.58 * abs(diff[:, 2:]), 0.58 * abs(diff[:, 2:]))

        q = x + t * diff + t * (1 - t) * ((1 - t) * tangent(before) - t * tangent(after))
        dst = cage.add(q)
        if len(prev) != len(dst):
            phase_bridge(cage, prev, ta, dst, tb)
        else:
            cage.bridge(prev, dst)
        prev = dst
    cage.bridge(prev, b)


def phase_bridge(cage, a, ta, b, tb):
    """Join two rings using monotone angles with no artificial phase slip."""
    i = j = 0
    while i < len(a) or j < len(b):
        if j == len(b) or (i < len(a) and ta[i] < tb[j]):
            cage.face([a[i - 1], a[i], b[j - 1]])
            i += 1
        else:
            cage.face([a[i - 1], b[j], b[j - 1]])
            j += 1


def grouped_hits(p, tri, owner, hits, regions):
    """Attribute tessellated collisions to both original face ranges, once per pair."""
    names = np.full(max(int(owner.max()) + 1, max(r[1] for r in regions)), "未分区", dtype=object)
    for a, b, tag, _ in regions:
        names[a:b] = tag
    groups = {}
    for u, v in hits:
        key = tuple(sorted((names[owner[u]], names[owner[v]])))
        row = groups.setdefault(key, [0, u, v])
        row[0] += 1
    report = []
    for tags, (n, i, j) in sorted(groups.items(), key=lambda x: (-x[1][0], x[0])):
        if names[owner[i]] != tags[0]:
            i, j = j, i
        report.append(
            dict(
                区域=list(tags),
                交叉对=n,
                首对面号=owner[[i, j]].tolist(),
                首对中心mm=p[tri[[i, j]]].mean(axis=1).round(4).tolist(),
            )
        )
    return report
