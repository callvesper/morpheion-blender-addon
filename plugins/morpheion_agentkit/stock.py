# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Extract a reusable single-port surface. Source indices stay on the installation side."""

import re
from collections import deque

import numpy as np

from .cage import boundary, direct, unit
from .core import check, risk
from .function_mesh import check_quads, invalid_quads, load, unpack
from .jet import ease
from .pose import stamp
from .routes import canonical, number, vec

KINDS = ("手", "足", "耳", "其他")
SIDES = ("左", "右", "中")
HEADER = {"版本", "类别", "名称", "来源", "函数面", "接口", "面组"}


def title(text):
    check(
        type(text) is str and text.strip() == text and text.isprintable() and 0 < len(text.encode()) <= 42,
        "候选名称无效",
    )
    return text


def frame(x, z, side):
    check(side in SIDES, "侧别为左、右或中")
    v = unit(vec(z, 3, 1.0e4, "上向"))
    u = np.asarray(vec(x, 3, 1.0e4, "横向"))
    u = unit(u - (u @ v) * v)
    axes = np.column_stack((u, np.cross(v, u), v))
    if side == "右":
        axes[0] *= -1
    return axes


def flip(faces, uv):
    if uv is not None:
        sizes = np.fromiter(map(len, faces), int)
        begin = np.repeat(np.cumsum(sizes) - sizes, sizes)
        order = np.arange(len(uv)) - begin
        uv = uv[begin + np.where(order == 0, 0, np.repeat(sizes, sizes) - order)]
    return [f[:1] + f[:0:-1] for f in faces], uv


def encode(kind, label, key, p, faces, runs, uv=None):
    loops = boundary(faces)
    check(len(loops) == 1, "需要一块连续表面且只有一个接口环")
    raw = dict(
        版本=1,
        类别=kind,
        名称=title(label),
        来源=key,
        函数面=direct(p, faces, uv=uv),
        接口=loops[0].tolist(),
        面组=runs,
    )
    return dict(raw, 摘要=stamp(raw))


def decode(part):
    check(
        type(part) is dict
        and set(part) == HEADER | {"摘要"}
        and type(part["版本"]) is int
        and part["版本"] == 1,
        "请选择通用件 v1 JSON",
    )
    check(
        part["类别"] in KINDS
        and title(part["名称"])
        and type(part["来源"]) is str
        and re.fullmatch("[0-9a-f]{64}", part["来源"]),
        "通用件类型或来源无效",
    )
    check(part["摘要"] == stamp({k: part[k] for k in HEADER}), "通用件内容已变")
    check(type(part["函数面"]) is dict and part["函数面"].get("类型") == "直建", "需要直建网格")
    mesh, _ = load(part["函数面"])
    rings = boundary(mesh["faces"])
    ring = part["接口"]
    check(
        type(ring) is list
        and 3 <= len(ring) <= 4096
        and all(type(i) is int for i in ring)
        and len(rings) == 1
        and ring == rings[0].tolist(),
        "接口环不符",
    )
    check(type(part["面组"]) is list and 1 <= len(part["面组"]) <= 128, "面组数异常")
    prev = 0
    for row in part["面组"]:
        check(type(row) is list and len(row) == 3, "面组按起点、终点、标签声明")
        a, b, g = row
        check(
            type(a) is type(b) is int and a == prev and a < b <= len(mesh["faces"]) and title(g),
            "面组范围不连续",
        )
        prev = b
    check(prev == len(mesh["faces"]), "面组覆盖不完整")
    return mesh


def pack(parts):
    """One passive file can be read by the panel without loading a Blender project."""
    check(type(parts) is list and parts, "建库至少传一个单件候选")
    seen = set()
    for part in parts:
        decode(part)
        check(part["摘要"] not in seen, "同一候选重复")
        seen.add(part["摘要"])
    body = dict(候选库版本=1, 候选=parts)
    result = dict(body, 摘要=stamp(body))
    check(len(canonical(result).encode()) <= 24 * 1024 * 1024, "候选库超过 24 MiB，请分开建库")
    return result


def unpack_library(data):
    if isinstance(data, dict) and "候选库版本" in data:
        check(
            set(data) == {"候选库版本", "候选", "摘要"}
            and type(data["候选库版本"]) is int
            and data["候选库版本"] == 1
            and pack(data["候选"])["摘要"] == data["摘要"],
            "候选库版本或内容变化",
        )
        return data["候选"]
    decode(data)
    return [data]


def uv_of(mesh):
    return mesh["uv"] if mesh["函数网格"].get("角点UV") else None


def preview(part, side="左", scale=(1.0, 1.0, 1.0)):
    m = decode(part)
    check(side in SIDES, "未知侧别")
    p = m["v"] * factors(scale)
    f = m["faces"]
    uv = uv_of(m)
    if side == "右":
        f, uv = flip(f, uv)
        p[:, 0] *= -1
    name = part["名称"]
    groups = [[a, b, g, "灰模"] for a, b, g in part["面组"]]
    return dict(
        部件=[dict(名称=name, 材质="灰模", 光滑=True, 面组=groups, 形体=dict(函数面=direct(p, f, uv=uv)))]
    )


def factors(spec):
    scale = np.asarray(vec(spec, 3, 2.0, "比例"))
    check(np.all((scale >= 0.80) & (scale <= 1.2)), "微调每轴限 0.8 到 1.2")
    return scale


def split_concave(points, faces, uv, triangles):
    """Only split simple concave quads along the diagonal Blender actually draws.

    triangles(i) gives the selected polygon's two triangles as face-local loop
    numbers. Preserve UV seams by copying *corners*, not a per-vertex lookup.
    """
    ids = np.array([i for i, f in enumerate(faces) if len(f) == 4], dtype=int)
    if not len(ids):
        return faces, uv, []
    quads = np.asarray([faces[i] for i in ids], dtype=int)
    bad = ids[invalid_quads(points, quads)].tolist()
    if not bad:
        return faces, uv, []
    target = set(bad)
    out, order = [], []
    offset = 0
    for i, row in enumerate(faces):
        if i not in target:
            out.append(row)
            order.extend(range(offset, offset + len(row)))
        else:
            q = points[row]
            sides = np.roll(q, -1, axis=0) - q
            turns = np.cross(sides, np.roll(sides, -1, axis=0))
            axis = turns.sum(axis=0)
            dots = turns @ axis
            check(
                np.isfinite(turns).all()
                and np.all(np.linalg.norm(turns, axis=1) >= 2e-8)
                and np.count_nonzero(dots < 0) == 1
                and np.count_nonzero(dots > 0) == 3,
                "仅能拆分单个内凹角，拒绝退化或交叉四边面 " + str(row),
            )
            tri = np.asarray(triangles(i))
            check(
                tri.shape == (2, 3) and tri.dtype.kind in "iu" and tri.max() <= 3 and tri.min() >= 0,
                "缺少有效的原面三角剖分",
            )
            # The directed boundary must stay intact with one opposite internal pair.
            edges = [(int(a), int(b)) for block in tri for a, b in zip(block, np.roll(block, -1))]
            for a in range(4):
                edge = a, (a + 1) % 4
                check(edge in edges, "三角绕序改变")
                edges.remove(edge)
            check(edges[0] == edges[1][::-1] and abs(edges[0][0] - edges[0][1]) == 2, "剖分没有共用对角线")
            a, b, c = q[tri].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            check(
                np.all(normals @ axis > 0) and normals[0] @ normals[1] > 0,
                "原剖分出现翻面或过度折叠，点号 " + str(row),
            )
            out.extend(np.asarray(row)[tri].tolist())
            order.extend((tri.ravel() + offset).tolist())
        offset += len(row)
    check(uv is None or len(uv) == offset, "角点 UV 数不符")
    return out, None if uv is None else uv[order], bad


def localize(points, faces, runs, uv, params, key):
    """points and faces describe one compact selection, already in mm."""
    check(
        type(params) is dict
        and {"类别", "名称", "侧别"} <= set(params) <= {"类别", "名称", "侧别", "上向", "横向", "原点mm"},
        "通用件需要名称、类别、侧别，可指定横向、上向及原点mm",
    )
    basis = frame(params.get("横向", [1, 0, 0]), params.get("上向", [0, 0, 1]), params["侧别"])
    if params["侧别"] == "右":
        faces, uv = flip(faces, uv)
    ring = boundary(faces)
    check(len(ring) == 1, "选面应有唯一的开放接口环")
    center = points[ring[0]].mean(0)
    if "原点mm" in params:
        center = np.array(vec(params["原点mm"], 3, 1e5, "原点"))
    q = (points - center) @ basis
    part = encode(params["类别"], params["名称"], key, q, faces, runs, uv)
    return part, decode(part), basis, center


class Port:
    def __init__(self, doc, rule):
        check(
            type(rule) is dict
            and {"来源", "部件", "面组", "定位"} == set(rule)
            and rule["来源"] == stamp(doc),
            "选区来源或字段不符",
        )
        check(type(doc) is dict and type(doc.get("部件")) is list, "需要组合配方")
        src = [(j, item) for j, item in enumerate(doc["部件"]) if item["名称"] == rule["部件"]]
        check(len(src) == 1, "需指定唯一的目标部件")
        index, item = src[0]
        spec = item["形体"]["函数面"]
        meta, p, tab, uv = unpack(spec, corners=True)
        check(meta["类型"] == "直建", "选面限直建件")
        names = rule["面组"]
        check(
            type(names) is list
            and names
            and all(type(k) is str for k in names)
            and len(set(names)) == len(names),
            "需要互异面组名",
        )
        seen = set()
        rows = []
        runs = []
        n = 0
        prev = 0
        for first, last, group, _ in item["面组"]:
            check(type(first) is type(last) is int and prev <= first < last <= len(tab), "面组索引无效")
            prev = last
            if group in names:
                seen.add(group)
                rows.append(np.arange(first, last))
                runs.append([n, n + last - first, group.removesuffix(".L").removesuffix(".R")])
                n += last - first
        check(seen == set(names), "存在未知面组")
        idx = np.concatenate(rows)
        sizes = tab[:, 0].astype(int)
        check(np.isin(sizes, [3, 4]).all() and tab[:, 1:].max() < len(p), "直建面无效")
        selected = tab[idx]
        ids = np.unique(selected[:, 1:][np.arange(4)[None, :] < selected[:, 0, None]])
        dest = np.full(len(p), -1, dtype=int)
        dest[ids] = np.arange(len(ids))
        faces = [dest[row[1 : 1 + int(row[0])]].tolist() for row in selected]
        mask = np.zeros(len(tab), bool)
        mask[idx] = True
        corners = uv[np.repeat(mask, sizes)] if uv is not None else None
        self.part, self.mesh, self.axes, self.center = localize(
            p[ids], faces, runs, corners, rule["定位"], stamp(rule)
        )
        seam = np.array(self.part["接口"])
        rest = tab[~mask]
        restids = np.unique(rest[:, 1:][np.arange(4)[None, :] < rest[:, 0, None]])
        shared = np.intersect1d(ids, restids)
        check(not len(shared) or np.array_equal(np.sort(ids[seam]), shared), "接口环与共享点不一致")
        self.doc, self.idx, self.p, self.ids, self.f, self.uv = doc, index, p, ids, tab, uv

    def apply(self, part, settings=None):
        saved = self.p[self.ids]
        after, record = fit(part, self.part, self.mesh, settings)
        moved = (after - self.mesh["v"]) @ self.axes.T
        trial = self.p.copy()
        trial[self.ids] = saved + moved
        check(np.array_equal(trial[self.ids[self.part["接口"]]], saved[self.part["接口"]]), "接口移动")
        if np.array_equal(trial, self.p):
            return self.doc, record
        from .seating import replace

        items = self.doc["部件"].copy()
        item = items[self.idx]
        meta = unpack(item["形体"]["函数面"])[0]
        items[self.idx] = replace(
            item, trial, meta, self.f, self.uv, stamp([self.part["来源"], part["摘要"], settings])
        )
        return dict(self.doc, 部件=items), record


def registration(candidate, ring, target, other, phase, align):
    """Rigid local frames from the rim. A tie uses the rest of the shape and finally the supplied axes."""
    check(type(align) is bool, "对齐接口用布尔值")
    check(phase is None or type(phase) is int and 0 <= phase < len(ring), "环起点超出范围")
    a, b = candidate[ring], target[other]
    ca, cb = a.mean(0), b.mean(0)
    a, b = a - ca, b - cb
    axes = np.eye(3)
    if align:
        # For each cyclic seed get the 3x3 cross-covariance without a quadratic array.
        aa = np.fft.rfft(a, axis=0)
        bb = np.fft.rfft(b, axis=0)
        cov = np.fft.irfft(aa[:, :, None] * bb[:, None, :].conj(), n=len(a), axis=0)
        u, s, v = np.linalg.svd(cov)
        check(s[:, 1].max() > 1.0e-8, "接口环退化")
        sign = np.sign(np.linalg.det(u @ v))
        u[:, :, 2] *= sign[:, None]
        s[:, 2] *= sign
        rotations = u @ v
        if phase is None:
            ring_error = np.maximum(0.0, (np.sum(a * a) + np.sum(b * b) - 2 * s.sum(1)) / len(a))
            bias = (candidate.mean(0) - ca) @ rotations - (target.mean(0) - cb)
            err = (
                ring_error
                + np.sum(bias * bias, axis=1) * 1.0e-5
                + np.sum((rotations - axes) ** 2, axis=(1, 2)) * 1.0e-10
            )
            phase = int(np.argmin(err))
        rot = rotations[phase]
        check(s[phase, 1] > 1.0e-8 and np.linalg.det(rot) > 0.99999, "旋转配准失败")
        return phase, rot, cb - ca @ rot
    if phase is None:
        phase = int(np.argmin([np.sum((np.roll(a, -i, axis=0) - b) ** 2) for i in range(len(ring))]))
    return phase, axes, np.zeros(3)


def bijection(stock, candidate, socket, target, phase=None, align=True):
    """Seed a directed boundary, then derive and validate a complete vertex bijection by face walks."""
    ring = np.array(stock["接口"])
    other = np.array(socket["接口"])
    n = len(candidate["v"])
    check(
        n == len(target["v"])
        and len(candidate["faces"]) == len(target["faces"])
        and len(ring) == len(other),
        "拓扑不同，保留独立预览",
    )
    phase, rotation, shift = registration(candidate["v"], ring, target["v"], other, phase, align)
    ring = np.roll(ring, -phase)

    def links(rows):
        return {
            (x, y): (i, j)
            for i, row in enumerate(rows)
            for j, (x, y) in enumerate(zip(row, row[1:] + row[:1]))
        }

    a, b = candidate["faces"], target["faces"]
    left, right = links(a), links(b)
    forward = np.full(n, -1, dtype=int)
    reverse = forward.copy()
    reverse[ring] = other
    forward[other] = ring
    queue = deque([(int(other[0]), int(other[1]))])
    seen = set()
    while queue:
        x, y = queue.popleft()
        if (x, y) not in right:
            continue
        k, t = right[x, y]
        if k in seen:
            continue
        seen.add(k)
        edge = forward[x], forward[y]
        check(edge in left, "接口相邻面方向不一致")
        j, s = left[edge]
        src = a[j][s:] + a[j][:s]
        dst = b[k][t:] + b[k][:t]
        check(len(src) == len(dst), "接口邻面点数不一致")
        for i, h in zip(src, dst):
            check(forward[h] in (-1, i) and reverse[i] in (-1, h), "点对应冲突，检查接口起点和布线")
            forward[h] = i
            reverse[i] = h
        queue.extend(zip(dst[1:] + dst[:1], dst))
    check(len(seen) == len(b) and np.all(forward >= 0) and np.all(reverse >= 0), "选区没有完整的材料对应")
    return forward, phase, rotation, shift


def falloff(mesh, ring, band):
    """Number of traversed mesh edges, not world distance through nearby fingers."""
    edge = mesh["e"]
    gain = np.ones(len(mesh["v"]))
    gain[ring] = 0.0
    a, b = edge.T
    for j in range(1, band):
        near = np.unique(np.r_[a[gain[b] < 1.0], b[gain[a] < 1.0]])
        gain[near] = np.minimum(gain[near], ease(j / band))
    return gain


def fit(part, socket, target, settings=None):
    options = {} if settings is None else settings
    check(
        type(options) is dict
        and set(options) <= {"比例", "过渡圈", "起点", "限移mm", "偏移mm", "对齐接口"},
        "微调参数无效",
    )
    check(part["类别"] == socket["类别"], "候选类别与目标不符")
    stock = decode(part)
    band = options.get("过渡圈", 6)
    check(type(band) is int and 1 <= band <= 64, "接口过渡需要 1 到 64 圈")
    scale = factors(options.get("比例", [1.0, 1.0, 1.0]))
    offset = np.asarray(vec(options.get("偏移mm", [0, 0, 0]), 3, 10.0, "偏移"))
    limit = number(options.get("限移mm", 15.0), 0, 100, "限移")
    ids, phase, rotation, shift = bijection(
        part, stock, socket, target, options.get("起点"), options.get("对齐接口", True)
    )
    q = target["v"]
    gain = falloff(target, socket["接口"], band)
    raw = (stock["v"][ids] * scale + offset) @ rotation + shift - q
    delta = raw * gain[:, None]
    delta[np.linalg.norm(delta, axis=1) < 1.0e-9] = 0.0
    out = q + delta
    mag = np.linalg.norm(delta, axis=1)
    check(mag.max() <= limit, "试装超过限移")
    check_quads(out, target["四边形"])
    guard = risk(q, out, target["f"])
    check(
        not guard["翻面或垂直"] and guard["面积倍率"][0] > 0.15 and guard["面积倍率"][1] < 5.0,
        "试装面翻折或面积超限",
    )
    return out, dict(
        候选摘要=part["摘要"],
        对应点数=len(ids),
        接口点数=len(socket["接口"]),
        环起点=phase,
        对齐转角度=float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) * 0.5, -1, 1)))),
        过渡前接口峰差mm=float(np.linalg.norm(raw[socket["接口"]], axis=1).max()),
        重排点数=int(np.sum(ids != np.arange(len(ids)))),
        移动点数=int(np.sum(mag > 0)),
        峰移mm=float(mag.max()),
        接口峰移mm=float(mag[socket["接口"]].max()),
        **guard,
    )
