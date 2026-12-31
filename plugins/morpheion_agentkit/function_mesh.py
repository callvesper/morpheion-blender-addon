# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Passive, portable function surfaces. This module never imports a compiler or runs source."""

import base64
import hashlib
import math
import re
import zlib

import numpy as np

from .core import check, corner_order, face_loops, groups
from .footforms import part
from .routes import canonical, number, vec

KINDS = ("片", "筒", "双环", "直建", "球面")
FIELDS = {
    "版本",
    "类型",
    "格数",
    "起始格数",
    "封口",
    "点数",
    "直建面数",
    "源摘要",
    "参数",
    "测量",
    "采样",
    "数据",
    "摘要",
}


def fingerprint(meta, data):
    h = hashlib.sha256(canonical(meta).encode())
    h.update(data)
    return h.hexdigest()


def pack(info, data):
    meta = dict(info, 版本=2 if "角点数" in info else 1)
    meta.setdefault("采样", [1, 0.0])
    payload = base64.b64encode(zlib.compress(data, 4)).decode("ascii")
    return dict(**meta, 数据=payload, 摘要=fingerprint(meta, data))


def unpack(spec, *, corners=False):
    extended = type(spec) is dict and spec.get("版本") == 2
    check(
        type(spec) is dict
        and (set(spec) == FIELDS | {"角点数"} if extended else set(spec) in (FIELDS, FIELDS - {"采样"}))
        and type(spec["版本"]) is int
        and spec["版本"] in (1, 2),
        "仅接受版本 1 函数面或版本 2 带角点 UV 的直建面",
    )
    meta = spec.copy()
    payload = meta.pop("数据")
    sig = meta.pop("摘要")
    check(meta["类型"] in KINDS and type(meta["封口"]) is bool, "函数面种类或封口无效")
    check(isinstance(meta["源摘要"], str) and re.fullmatch("[0-9a-f]{64}", meta["源摘要"]), "函数来源缺失")
    check(type(meta["参数"]) is dict and len(meta["参数"]) <= 64, "函数参数过多")
    for k, v in meta["参数"].items():
        check(k and k.isprintable() and len(k.encode()) <= 128, "函数参数名无效")
        number(v, -1e9, 1e9, "函数参数")
    for pair in (meta["格数"], meta["起始格数"]):
        check(
            type(pair) is list and len(pair) == 2 and all(type(t) is int and 0 <= t <= 4096 for t in pair),
            "函数格数无效",
        )
    options = meta.get("采样", [1, 0.0])
    check(
        type(options) is list and len(options) == 2 and type(options[0]) is int and 1 <= options[0] <= 32,
        "函数采样倍率无效",
    )
    tolerance = number(options[1], 0, 1e4, "函数误差")
    peaks = meta["测量"]
    check(type(peaks) is list and len(peaks) == 6, "函数面测量无效")
    for peak in peaks:
        value, u, v = vec(peak, 3, 1e12, "测量")
        check(value >= 0 and 0 <= u <= 1 and 0 <= v <= 1, "采样点无效")
    check(
        not tolerance or (meta["类型"] != "直建" and peaks[0][0] <= tolerance),
        "函数面未达到记录的误差要求",
    )
    n, m = meta["点数"], meta["直建面数"]
    check(
        type(n) is int
        and 3 <= n <= (250000 if meta["类型"] == "直建" else 65536)
        and type(m) is int
        and 0 <= m <= (500000 if meta["类型"] == "直建" else 131072),
        "直建面数或点数超限",
    )
    loops = meta.get("角点数", 0)
    if extended:
        check(meta["类型"] == "直建" and type(loops) is int and 0 < 3 * m <= loops <= 4 * m,
              "角点 UV 数量不符")
    size = n * 24 + m * 20 + loops * 8
    check(isinstance(payload, str) and 0 < len(payload) <= 2 * size + 256, "函数面数据大小异常")
    try:
        packed = base64.b64decode(payload, validate=True)
        stream = zlib.decompressobj()
        data = stream.decompress(packed, size + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError("函数面数据损坏") from exc
    check(
        len(data) == size and stream.eof and not stream.unconsumed_tail and not stream.unused_data,
        "函数面数据长度不符",
    )
    check(sig == fingerprint(meta, data), "函数面摘要不符，请通过原函数重新生成")
    p = np.frombuffer(data, dtype="<f8", count=n * 3).reshape(n, 3).copy()
    check(np.isfinite(p).all() and np.max(abs(p)) <= 1e5, "坐标非有限或超出 ±100000 mm")
    # Blender uses single precision in scene coordinates. Catch collapsed points before assembly.
    check(
        len(np.unique((p / 1000).astype("f"), axis=0)) == n,
        "格点位置重复或在 Blender 精度下重合。检查极点、闭合和采样密度",
    )
    table = np.frombuffer(data, dtype="<u4", offset=n * 24, count=5*m).reshape(m, 5)
    uv = None
    if extended:
        check(table[:, 0].sum() == loops, "面角数与 UV 不符")
        uv = np.frombuffer(data, dtype="<f4", offset=n*24+m*20).reshape(loops, 2)
        check(np.isfinite(uv).all() and np.max(abs(uv)) <= 1e5, "角点 UV 越界或非有限")
    return (meta, p, table, uv) if corners else (meta, p, table)


def meta_grid(meta):
    u, v = meta["格数"]
    kind = meta["类型"]
    closed = meta["封口"]
    check(not closed or kind == "筒", "仅筒面允许平封两端")
    if kind == "直建":
        check([u, v] == [0, 0] == meta["起始格数"] and meta["直建面数"] > 0, "直建网格缺少面")
        return dict(类型=kind, 列数=1, 行数=meta["点数"])
    pu, pv = kind in ("筒", "双环", "球面"), kind == "双环"
    polar = kind == "球面"
    cols, rows = u + int(not pu), v + int(not pv) - 2 * polar
    check(cols * rows + 2 * polar == meta["点数"] and meta["直建面数"] == 0, "格数和点数不符")
    a, b = meta["起始格数"]
    check(
        (3 if pu else 1) <= a <= u and (3 if pv or polar else 1) <= b <= v and u % a == v % b == 0,
        "起始格数或周期无效",
    )
    return dict(类型=kind, 列数=cols, 行数=rows, 格数=[u, v], 闭合U=pu, 闭合V=pv, 封口=closed)


def lattice(p, info):
    u, v = info["格数"]
    cols, rows = info["列数"], info["行数"]
    polar = info["类型"] == "球面"
    j, i = np.indices((v - 2 * polar, u)).reshape(2, -1)

    def vid(a, b):
        return (b % rows) * cols + (a % cols)

    order = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
    quads = np.stack([vid(a, b) for a, b in order], 1)
    faces = quads.tolist()
    uv = np.stack([np.column_stack((a / u, (b + polar) / v)) for a, b in order], 1).reshape(-1, 2)
    count = {"片": 1, "筒": 2, "双环": 0, "球面": 0}[info["类型"]]
    if polar:
        n = cols * rows
        caps = []
        for k in range(cols):
            other = (k + 1) % cols
            faces.extend([[n, other, k], [n + 1, n - cols + k, n - cols + other]])
            a, b, c = k / cols, (k + 1) / cols, (k + 0.5) / cols
            caps.extend([[c, 0], [b, 1 / v], [a, 1 / v], [c, 1], [a, 1 - 1 / v], [b, 1 - 1 / v]])
        uv = np.vstack((uv, caps))
    if info["封口"]:
        n = len(p)
        end = p.reshape(rows, cols, 3)[[0, -1]]
        centres = end.mean(1)
        p = np.vstack((p, centres))
        for ring, centre in zip(end, centres):
            r = ring - centre
            fans = np.cross(r, np.roll(r, -1, axis=0))
            avg = fans.sum(0)
            check(np.linalg.norm(avg) > 1e-8 and (fans @ avg > 0).all(), "封口截面绕序异常或中心在轮廓外")
            check(np.max(abs(r @ avg)) / np.linalg.norm(avg) < 1e-5, "端环不共面，不能平封")
        uv[:, 1] *= 0.74
        angle = np.arange(cols + 1) * 2 * np.pi / cols
        rim = 0.12 * np.column_stack((np.cos(angle), np.sin(angle)))
        caps = []
        for k in range(cols):
            other = (k + 1) % cols
            faces.extend([[n, other, k], [n + 1, n - cols + k, n - cols + other]])
            caps.extend(
                [
                    np.array([[0, 0], rim[k + 1], rim[k]]) * [1, -1] + [0.25, 0.87],
                    np.array([[0, 0], rim[k], rim[k + 1]]) + [0.75, 0.87],
                ]
            )
        uv = np.vstack([uv, *caps])
        count = 0
    return p, faces, uv, count, quads


def indexed(p, table, uv=None):
    """Each arbitrary face gets its own UV island. Require a single fan at every vertex."""
    sizes = table[:, 0]
    check(np.isin(sizes, [3, 4]).all() and (table[sizes == 3, 4] == 0).all(), "直建仅接受三角形、四边形")
    check(table[:, 1:].max() < len(p), "直建点号越界")
    faces = [row[1 : 1 + row[0]].tolist() for row in table]
    links = [{} for _ in p]
    ids = set()
    for face in faces:
        signature = tuple(sorted(face))
        check(len(set(face)) == len(face) and signature not in ids, "直建面重复或面内有重合点")
        ids.add(signature)
        for i, k in enumerate(face):
            check(face[i - 1] not in links[k], "直建面绕序不一致或多面共边")
            links[k][face[i - 1]] = face[(i + 1) % len(face)]
    for fan in links:
        check(fan, "直建含游离点")
        ends = fan.keys() - set(fan.values())
        check(len(ends) <= 1 and len(set(fan.values())) == len(fan), "直建顶点扇区分叉")
        k = next(iter(ends or fan))
        rest = fan.copy()
        while k in rest:
            k = rest.pop(k)
        check(not rest, "直建存在仅共享一个顶点的面片")
    loops = face_loops(table)
    pairs = np.column_stack((loops, loops[corner_order(sizes)[1]]))
    edges, n = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    border = edges[n == 1]
    count = len(groups(np.isin(np.arange(len(p)), border), border)) if len(border) else 0
    if uv is None:
        tiles = math.ceil(math.sqrt(len(faces)))
        quad = np.array([[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]])
        uv = np.vstack([(quad[: len(f)] + [i % tiles, i // tiles]) / tiles for i, f in enumerate(faces)])
    return p, faces, uv, count, table[sizes == 4, 1:]


def invalid_quads(points, faces):
    if not len(faces):
        return np.empty(0, dtype=int)
    q = points[faces]
    sides = np.roll(q, -1, axis=1) - q
    normals = np.cross(sides, np.roll(sides, -1, axis=1))
    avg = normals.sum(1)
    # Both possible tessellations must keep the local orientation.
    dot = np.einsum("ijk,ik->ij", normals, avg)
    lengths = np.linalg.norm(normals, axis=2)
    return np.flatnonzero((dot <= 0).any(1) | (lengths < 2e-8).any(1))


def check_quads(points, faces):
    bad = invalid_quads(points, faces)
    if len(bad):
        raise ValueError("函数四边形退化、翻折或内凹，点号 " + str(faces[bad[0]].tolist()))


def load(spec):
    meta, p, table, corners = unpack(spec, corners=True)
    info = meta_grid(meta)
    direct = info["类型"] == "直建"
    p, faces, uv, holes, quads = indexed(p, table, corners) if direct else lattice(p, info)
    if corners is not None:
        info["角点UV"] = True
    check_quads(p, quads)
    mesh = part(p, faces, [0] * len(faces), holes, uv)
    if not holes:
        a, b, c = (p[mesh["f"]] - p.mean(0)).transpose(1, 0, 2)
        volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        check(volume > 1e-9, "封闭件体积非正，请反转一个方向或核对自交")
    mesh.update(函数网格=info, 四边形=quads)
    out = dict(
        **mesh["topo"],
        函数网格=info,
        尺寸mm=np.ptp(p, axis=0).round(6).tolist(),
        单位="mm",
        函数面摘要=spec["摘要"],
        提示=[],
    )
    if direct:
        out["范围"] = ("显式顶点、面与角点 UV。" if corners is not None else "显式顶点和面，各面独立 UV。") + "无连续公式误差估计。"
        return mesh, out
    err, gap, angle, bend, turn, inner_bend = meta["测量"]
    out["格线抽检"] = dict(切向差度=round(turn[0], 6), 曲率向量差每mm=round(inner_bend[0], 6))
    for label, value, limit in (("切向", turn, 2), ("曲率向量", inner_bend, 0.035)):
        if value[0] > limit:
            out["提示"].append(f"公式截线{label}跳变，在 UV {value[1:]} 复核")
    out.update(
        起始格数=meta["起始格数"],
        生成采样偏差mm=round(err[0], 9),
        偏差峰UV=err[1:],
        范围="生成时各格与公式的有限点抽检，取两条对角线较差值。修形和加厚后另量。",
    )
    if info["闭合U"]:
        check(gap[0] <= 1e-6, "函数周期首尾位置不合")
        out["接缝"] = dict(
            位置差mm=round(gap[0], 10), 切向差度=round(angle[0], 6), 曲率向量差每mm=round(bend[0], 6)
        )
        for label, value, limit in (("切向", angle, 2), ("曲率向量", bend, 0.035)):
            if value[0] > limit:
                out["提示"].append(f"周期接缝{label}跳变，在 UV {value[1:]} 复核")
    return mesh, out


def selector(info, index):
    if info["类型"] == "直建":
        return int(index)
    rows, cols = info["行数"], info["列数"]
    polar = info["类型"] == "球面"
    if polar and index in (rows * cols, rows * cols + 1):
        return {"UV": [0, index - rows * cols]}
    check(type(index) is int and 0 <= index < rows * cols, "封口中心没有材料 UV")
    u, v = info["格数"]
    return {"UV": [round((index % cols) / u, 10), round((index // cols + polar) / v, 10)]}


def chart_position(info, spec):
    check(
        info["类型"] != "直建" and type(spec) is dict and set(spec) == {"UV"},
        '函数面用 {"UV":[u,v]}，直建用点号',
    )
    u, v = vec(spec["UV"], 2, 1, "材料 UV")
    check(u >= 0 and v >= 0, "材料 UV 须在 [0,1] 内")
    nu, nv = info["格数"]
    return u * nu, v * nv


def address(info, spec):
    x, y = chart_position(info, spec)
    row = int(y + 0.5)
    if info["类型"] == "球面":
        if row in (0, info["格数"][1]):
            return info["行数"] * info["列数"] + int(row > 0)
        row -= 1
    return row % info["行数"] * info["列数"] + int(x + 0.5) % info["列数"]


def grid_ids(info):
    rows, cols = info["行数"], info["列数"]
    ids = np.arange(rows * cols).reshape(rows, cols)
    if info["类型"] == "球面":
        ids = np.vstack((np.full(cols, rows * cols), ids, np.full(cols, rows * cols + 1)))
    return ids


def cell(info, index):
    y, x = divmod(index, info["列数"])
    if info["类型"] == "球面":
        if y == info["行数"]:
            return (info["格数"][1] if x else 0), 0
        y += 1
    return y, x


def locate(info, u, v):
    """CLI pair format for parametric surfaces or (index, 0) for indexed parts."""
    if info["类型"] == "直建":
        check(v == 0 and u == int(u) and 0 <= u < info["行数"], "直建请给有效点号和 0")
        return int(u)
    return address(info, {"UV": [u, v]})


def tangent(mesh, i, normal):
    info = mesh["函数网格"]
    if info["类型"] == "直建":
        # Choose the basis axis least aligned with the normal.
        return np.eye(3)[np.argmin(abs(normal))]
    y, x = cell(info, i)
    line = mesh["v"][grid_ids(info)[:, x]]
    rows = len(line)
    a, b = ((y - 1) % rows, (y + 1) % rows) if info["闭合V"] else (max(0, y - 1), min(rows - 1, y + 1))
    v = line[b] - line[a]
    length = np.linalg.norm(v)
    check(length > 1e-10, "V 向切线退化")
    return v / length


def snap(mesh, spec):
    info = mesh["函数网格"]
    i = address(info, spec)
    x, y = chart_position(info, spec)
    a, b = int(x), int(y)
    p = mesh["v"][grid_ids(info)]
    d, c = p.shape[:2]

    def lerp(row):
        return (1 - x + a) * p[row % d, a % c] + (x - a) * p[row % d, (a + 1) % c]

    position = lerp(b) * (1 - y + b) + lerp(b + 1) * (y - b)
    return dict(
        材料定位=spec,
        吸附材料点=selector(info, i),
        吸附距离mm=round(float(np.linalg.norm(mesh["v"][i] - position)), 7),
        定位位置mm=position.round(7).tolist(),
    )


def distances(mesh):
    """Arc-length approximation on the grid. Only wrap periodic directions."""
    info = mesh["函数网格"]
    ids = grid_ids(info)
    rows, cols = ids.shape
    p = mesh["v"][ids]
    polar = info["类型"] == "球面"
    if polar:
        arc = np.vstack([np.zeros(cols), np.linalg.norm(np.diff(p, axis=0), axis=2).cumsum(0)])

    def along(grid, wrap):
        steps = np.linalg.norm(np.roll(grid, -1, axis=1) - grid, axis=2)
        pos = np.column_stack([np.zeros(len(grid)), steps.cumsum(1)])

        tangents = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)
        if not wrap:
            tangents[:, 0] = grid[:, 1] - grid[:, 0]
            tangents[:, -1] = grid[:, -1] - grid[:, -2]
        lengths = np.linalg.norm(tangents, axis=2)
        tangents /= np.maximum(lengths, 1e-12)[:, :, None]

        def diff(i):
            v = pos[:, :-1] - pos[:, i, None]
            if wrap:
                total = pos[:, -1, None]
                v = np.where(abs(v) > total / 2, v - np.sign(v) * total, v)
            return v

        return diff, tangents

    du, u_axis = along(p, info["闭合U"])
    dv, v_axis = along(p.transpose(1, 0, 2), info["闭合V"])
    cosine = np.clip(np.einsum("ijk,jik->ij", u_axis, v_axis), -1, 1)

    def at(i, radius):
        y, x = cell(info, i)
        check(y < rows, "封口中心请用网格距离")
        a, b = du(x), dv(y).T
        # Include the mixed term of the surface metric. The two diagonals of a
        # skew cell have different physical lengths. Retain the anchor's wrap
        # direction when the shorter periodic route changes between rows.
        s = 0.5 * (abs(a) + abs(a[y])) * np.sign(a[y])
        t = 0.5 * (abs(b) + abs(b[:, x, None])) * np.sign(b[:, x, None])
        d = np.sqrt(np.maximum(0, s * s + t * t + s * t * (cosine + cosine[y, x])))
        out = np.full(len(mesh["v"]), np.inf)
        if polar:
            # A meridian through a pole can be shorter than going around a latitude.
            if y == 0:
                d = arc
            elif y == rows - 1:
                d = arc[-1] - arc
            else:
                d = np.minimum(d, np.minimum(arc[y, x] + arc, arc[-1, x] - arc[y, x] + (arc[-1] - arc)))
        # A surface path cannot be shorter than its 3D chord.
        d = np.maximum(d, np.linalg.norm(p - p[y, x], axis=2))
        np.minimum.at(out, ids.ravel(), np.where(d < radius, d, np.inf).ravel())
        check(np.isfinite(out).sum() >= 4, "影响点不足，请扩大半径")
        return out

    return at
