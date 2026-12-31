# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Recipes shared by the add-on, the headless study scene and the offline station."""

import numpy as np

from .core import check
from .forms import rounded
from .loft import build
from .routes import number

FABRICS = {
    # Linear colour, roughness, metallicity, sheen.
    "灰模": ((0.43, 0.45, 0.51), 0.58, 0, 0),
    "素瓷": ((0.82, 0.73, 0.66), 0.34, 0.02, 0.10),
    "墨缎": ((0.012, 0.007, 0.027), 0.41, 0.04, 0.23),
    "紫缎": ((0.090, 0.036, 0.160), 0.34, 0.10, 0.22),
    "丝绒": ((0.040, 0.013, 0.072), 0.58, 0, 0.55),
    "绣线": ((0.27, 0.13, 0.37), 0.35, 0.42, 0.25),
    "金线": ((0.79, 0.47, 0.17), 0.25, 0.86, 0.0),
    "银线": ((0.69, 0.66, 0.82), 0.24, 0.83, 0.0),
    "珍珠": ((0.78, 0.68, 0.83), 0.2, 0.14, 0.05),
    "紫釉": ((0.052, 0.018, 0.115), 0.32, 0.27, 0),
    "乌金": ((0.074, 0.046, 0.079), 0.22, 0.74, 0.0),
    "鎏金": ((0.74, 0.37, 0.115), 0.25, 0.92, 0),
    "眼白": ((0.50, 0.46, 0.56), 0.23, 0, 0),
    "瞳心": ((0.039, 0.024, 0.069), 0.10, 0, 0),
    "虹膜灰": ((0.246, 0.179, 0.352), 0.13, 0, 0),
    "虹膜缘": ((0.096, 0.062, 0.161), 0.12, 0, 0),
    "深灰": ((0.08, 0.088, 0.115), 0.56, 0, 0),
    "暖灰": ((0.31, 0.225, 0.25), 0.6, 0, 0),
    "哑白": ((0.76, 0.745, 0.795), 0.45, 0, 0),
    "亮瓷": ((0.69, 0.68, 0.76), 0.21, 0, 0),
    "冷陶": ((0.215, 0.20, 0.30), 0.27, 0, 0),
    "玄瓷": ((0.029, 0.023, 0.046), 0.24, 0, 0),
    "紫晶": ((0.28, 0.058, 0.49), 0.16, 0.47, 0),
}


def components(raw):
    check(type(raw) is dict, "放样需要 JSON 对象")
    if "部件" not in raw:
        # Keep the shorthand and explicit one-part forms on the same defaults.
        raw = dict(部件=[dict(名称="放样", 形体=raw)])
    check(set(raw) <= {"部件", "名称"}, "组合只接受名称与部件")
    items = raw["部件"]
    check(type(items) is list and 1 <= len(items) <= 12, "组合放样需要 1–12 个部件")
    names, parsed = set(), []
    for item in items:
        check(
            type(item) is dict
            and "形体" in item
            and set(item)
            <= {"名称", "形体", "材质", "厚度", "饰线", "珠饰", "分色", "布纹", "面组", "光滑"},
            "每个部件需要名称、形体，可加材质、厚度、饰线和珠饰",
        )
        name = item.get("名称")
        check(
            type(name) is str
            and name.isprintable()
            and name.strip()
            and len(name.encode()) <= 42
            and name not in names,
            "部件名称重复或无效",
        )
        names.add(name)
        mat = item.get("材质", "灰模")
        check(type(mat) is str and mat in FABRICS, "材质可选 " + "、".join(FABRICS))
        direction = item.get("布纹", "环向" if mat in ("墨缎", "紫缎") else "自动")
        check(direction in ("环向", "纵向", "自动"), "缎面布纹用环向、纵向或自动")
        thickness = number(item.get("厚度", 0), 0, 5, "厚度")
        check(type(item["形体"]) is dict, "形体必须是放样对象")
        check(not (thickness and item["形体"].get("封口")), "封口件不可再向内加厚")
        regions = item.get("面组", [])
        smooth = item.get("光滑", False)
        check(
            type(smooth) is bool and type(regions) is list and len(regions) <= 128,
            "光滑需布尔值，面组至多128组",
        )
        if regions or smooth:
            check(item["形体"].get("函数面", {}).get("类型") == "直建", "面组和光滑开关用于直建面")
        parsed.append(
            dict(
                厚度=thickness,
                材质=mat,
                布纹=direction,
                饰线=item.get("饰线", []),
                珠饰=item.get("珠饰", []),
                形体=item["形体"],
                名称=name,
                面组=regions,
                光滑=smooth,
                分色=item.get("分色", []),
            )
        )
    return parsed


def samples(raw):
    total = 0
    for spec in components(raw):
        try:
            mesh, report = build(spec["形体"])
            total += len(mesh["v"])
            check(total <= 250000, "组合放样上限 25 万个控制网格点")
            if "函数网格" in mesh:
                check(
                    all(spec[k] == [] for k in ("饰线", "珠饰", "分色")),
                    "函数面请用独立部件表达饰线、珠饰和分色",
                )
                check(not spec["厚度"] or report["开口数"], "闭合函数件不能再向内加厚")
                if spec["面组"]:
                    end = 0
                    for region in spec["面组"]:
                        check(
                            type(region) is list and len(region) == 4, "面组用 [起面,终面不含,分区名,材质]"
                        )
                        a, b, tag, mat = region
                        check(
                            type(a) is int and type(b) is int and end <= a < b <= len(mesh["faces"]),
                            "面组重叠、乱序或越界",
                        )
                        check(
                            type(tag) is str
                            and tag.isprintable()
                            and 0 < len(tag.encode()) <= 58
                            and type(mat) is str
                            and mat in FABRICS,
                            "面组名称或材质无效",
                        )
                        end = b
                mesh["装饰"] = []
                yield spec, mesh, report
                continue
            changes = spec["分色"]
            check(type(changes) is list and len(changes) <= 32, "最多 32 段分色")
            previous = 0
            for row in changes:
                check(
                    type(row) is list and len(row) == 2 and type(row[1]) is str and row[1] in FABRICS,
                    "分色为 [起始截面,材质] 数组",
                )
                pos = number(row[0], 0, 63, "分色截面") * mesh["步数"]
                check(
                    previous < round(pos) < len(mesh["轴"]) - 1 and abs(pos - round(pos)) < 1e-6,
                    "分色起点需按序落在内部材料环上，请核对分段",
                )
                previous = round(pos)
            mesh["装饰"] = ornaments(mesh, spec)
        except ValueError as exc:
            raise ValueError(spec["名称"] + " · " + str(exc)) from exc
        yield spec, mesh, report


def surface(mesh):
    """Interpolate on the edited material lattice. A wrap crosses the UV seam continuously."""
    n, steps, rows = mesh["环点"], mesh["步数"], len(mesh["轴"])
    p = mesh["v"][: n * rows].reshape(rows, n, 3)
    du = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    dv = np.gradient(p, axis=0)
    normals = np.cross(du, dv)
    size = np.linalg.norm(normals, axis=2)
    check(size.min() > 1e-9, "装饰锚点法线退化")
    normals /= size[:, :, None]

    def chart(station, angle):
        y = station * steps
        x = (angle % 360) * (n / 360)
        r = np.minimum(y.astype(int), rows - 2)
        i = x.astype(int) % n
        j = (i + 1) % n
        a, b = (y - r)[:, None], (x - np.floor(x))[:, None]

        def interpolate(v):
            return (1 - a) * ((1 - b) * v[r, i] + b * v[r, j]) + a * (
                (1 - b) * v[r + 1, i] + b * v[r + 1, j]
            )

        normal = interpolate(normals)
        norm = np.linalg.norm(normal, axis=1, keepdims=True)
        check(norm.min() > 1e-8, "装饰锚点跨折面")
        return interpolate(p), normal / norm

    return chart


def seats(chart, points, radius, lift, mat, last):
    """Project small bezel circles in the tangent plane back onto the material grid."""
    check(0 < lift < radius, "镶圈要求珠心在外且珠面接触主体")
    center, normal = chart(*points.T)
    # Use a consistent tangent direction so the ring can be keyed between two edits.
    axis = chart(points[:, 0], points[:, 1] + 0.01)[0] - chart(points[:, 0], points[:, 1] - 0.01)[0]
    axis -= normal * (axis * normal).sum(1)[:, None]
    size = np.linalg.norm(axis, axis=1, keepdims=True)
    check(size.min() > 1e-9, "周向退化，不能镶珠")
    axis /= size
    basis = np.stack([axis, np.cross(normal, axis)], axis=1)
    tube = 0.14 * radius
    diameter = np.sqrt(radius**2 - (max(0, lift - 0.075 * radius)) ** 2)
    theta = np.arange(32) * np.pi / 16
    desired = np.column_stack((np.cos(theta), np.sin(theta))) * (diameter + tube * 0.15)
    xy = np.repeat(points, len(theta), axis=0)
    axes = np.repeat(basis, len(theta), axis=0)
    c = np.repeat(center, len(theta), axis=0)
    target = np.tile(desired, (len(points), 1))

    def coords(a, b):
        return np.einsum("nij,nj->ni", axes, chart(a, b)[0] - c)

    for step in range(9):
        a, b = xy.T
        check(
            np.isfinite(xy).all() and a.min() >= 0 and a.max() <= last,
            "镶圈越过开口，请缩小珠径或移开锚点",
        )
        residual = target - coords(a, b)
        if np.linalg.norm(residual, axis=1).max() < max(2e-5, radius * 0.001):
            break
        hi, lo = np.minimum(last, a + 1e-4), np.maximum(0, a - 1e-4)
        dt = (coords(hi, b) - coords(lo, b)) / (hi - lo)[:, None]
        da = (coords(a, b + 0.01) - coords(a, b - 0.01)) / 0.02
        matrix = np.stack([dt, da], axis=-1)
        check(abs(np.linalg.det(matrix)).min() > 1e-10, "镶圈越过转面，请缩小珠径")
        xy += np.linalg.solve(matrix, residual[:, :, None])[:, :, 0]
    else:
        raise ValueError("镶圈未贴合，请缩小珠径或避开折面")
    surface, n = chart(*xy.T)
    check(
        np.min(np.sum(n * np.repeat(normal, len(theta), axis=0), axis=1)) > 0.65,
        "镶圈绕到背面，请缩小珠径",
    )
    return dict(
        类型="饰线",
        半径=tube,
        材质=mat,
        闭合=True,
        坐标=list((surface + n * (tube * 0.48)).reshape(-1, 32, 3)),
        锚点=list(xy.reshape(-1, 32, 2)),
    )


def curved(anchors, lengths, counts, closed):
    """Round corners in the chart without overshooting a knot range."""
    from .sweep import interpolate

    s = np.r_[0, lengths.cumsum()]
    t = np.concatenate([v + np.arange(n) * d / n for v, d, n in zip(s, lengths, counts)])
    if closed:
        offset = anchors[-1] - anchors[0]
        anchors = np.vstack((anchors[-2] - offset, anchors, anchors[1] + offset))
        s = np.r_[-lengths[-1], s, s[-1] + lengths[0]]
    return interpolate(np.column_stack([s, anchors]), 1, at=t)[:, 1:]


def ornaments(mesh, spec):
    """Return sampled 3D curves and bead centres. Coordinates are [section, angle] pairs."""
    result = []
    chart = None
    budget = 0
    last = (len(mesh["轴"]) - 1) / mesh["步数"]
    for kind in ("饰线", "珠饰"):
        items = spec[kind]
        check(type(items) is list and len(items) <= 32, kind + " 最多 32 组")
        for row in items:
            opt = "圆滑" if kind == "饰线" else "镶圈"
            check(
                type(row) is dict and set(row) <= {"轨迹", "重复", "半径", "材质", "抬高", "闭合", opt},
                "装饰需要轨迹，可选重复、半径、材质、抬高、闭合、" + opt,
            )
            smooth = row.get("圆滑", False)
            check(type(smooth) is bool, "圆滑用布尔值")
            if "镶圈" in row:
                check(type(row["镶圈"]) is str and row["镶圈"] in FABRICS, "镶圈指定材质名称")
            radius = number(row.get("半径", 0.25 if kind == "饰线" else 0.8), 0.01, 12, "半径")
            embed = radius * (0.30 if kind == "珠饰" else 0.48)
            if spec["厚度"]:
                embed = min(embed, spec["厚度"] * 0.66)
            lift = number(row.get("抬高", radius - embed), -5, 15, "抬高")
            repeat = row.get("重复", 1)
            closed = row.get("闭合", False)
            check(
                type(repeat) is int and 1 <= repeat <= 128 and type(closed) is bool,
                "重复 1–128 次，闭合为布尔值",
            )
            mat = row.get("材质", "银线" if kind == "饰线" else "珍珠")
            check(type(mat) is str and mat in FABRICS, "未知装饰材质")
            line = row.get("轨迹")
            check(
                type(line) is list
                and 1 <= len(line) <= 512
                and all(type(pair) is list and len(pair) == 2 for pair in line),
                "轨迹为 [截面序号,角度] 数组",
            )
            anchors = np.array(
                [[number(t, 0, last, "截面序号"), number(angle, -3600, 3600, "角度")] for t, angle in line]
            )
            if kind == "饰线":
                check(len(line) >= 2, "饰线至少需要两点")
                if closed:
                    end = anchors[0].copy()
                    end[1] += 360 * round((anchors[-1, 1] - end[1]) / 360)
                    if not np.allclose(anchors[-1], end):
                        anchors = np.vstack([anchors, end])
                segments = np.diff(anchors, axis=0)
                lengths = np.max(abs(segments) * [mesh["步数"], mesh["环点"] / 360], axis=1)
                check(lengths.min() > 1e-7, "饰线存在重合点")
                counts = np.ceil(lengths * 1.5).astype(int)
                if smooth:
                    counts = np.maximum(counts, 6)
                check(counts.sum() * repeat <= 60000, "饰线过密")
                points = (
                    curved(anchors, lengths, counts, closed)
                    if smooth
                    else np.vstack(
                        [
                            p + np.arange(count)[:, None] / count * d
                            for p, d, count in zip(anchors, segments, counts)
                        ]
                    )
                )
                if not closed:
                    points = np.vstack([points, anchors[-1]])
                check(len(points) >= 3 or not closed, "闭合饰线至少三点")
            else:
                check(not closed and len(anchors) * repeat <= 512, "珠饰每组上限 512，不能闭合")
                points = anchors
            budget += len(points) * repeat * (20 if kind == "珠饰" else 1)
            check(budget <= 100000, "装饰采样过密")
            if chart is None:
                chart = surface(mesh)
            coords = []
            anchors = []
            for phase in np.arange(repeat) * (360 / repeat):
                p, normal = chart(points[:, 0], points[:, 1] + phase)
                coords.append(p + normal * lift)
                anchors.append(np.column_stack([points[:, 0], (points[:, 1] + phase) % 360]))
            result.append(dict(类型=kind, 半径=radius, 材质=mat, 闭合=closed, 坐标=coords, 锚点=anchors))
            if "镶圈" in row:
                budget += len(points) * repeat * 32
                check(budget <= 100000, "镶圈过密")
                result.append(seats(chart, np.vstack(anchors), radius, lift, row["镶圈"], last))
    return result


def compare_brush(raw, index, radii):
    check(type(raw) is dict and "修形" in raw, "比半径需要带修形的单件配方")
    strokes = raw["修形"] if type(raw["修形"]) is list else [raw["修形"]]
    check(1 <= index <= len(strokes) and 2 <= len(radii) <= 16, "选择第几笔（从1起）和2–16个半径")
    check(
        all(np.isfinite(r) and 0.01 <= r <= 80 for r in radii) and len(set(radii)) == len(radii),
        "需要不同半径，范围 0.01–80 mm",
    )
    answers = []
    window = (index, min(radii) * 0.7, max(radii))
    for r in radii:
        trial = strokes.copy()
        check(type(trial[index - 1]) is dict, "修形应为对象")
        trial[index - 1] = dict(trial[index - 1], 半径=r)
        try:
            mesh, log = build(dict(raw, 修形=trial), window=window)
            stroke = log["修形"][index - 1]
            final = np.linalg.norm(mesh["v"] - mesh["original"], axis=1)
            stats = stroke["同边复核"]
            answers.append(
                dict(
                    半径=r,
                    本笔影响点=stroke["影响点"],
                    本笔峰值mm=stroke["峰值mm"],
                    本笔增角度={k: x["最大增角度"] for k, x in stats.items()},
                    同范围增角度={k: x["最大增角度"] for k, x in stroke["固定范围"].items()},
                    同范围边数={k: x["边数"] for k, x in stroke["固定范围"].items()},
                    后笔带动mm=stroke["后笔带动mm"],
                    全部笔后峰值mm=rounded(final.max()),
                    需复核笔=[i for i, x in enumerate(log["修形"], 1) if x.get("提示")],
                )
            )
        except ValueError as exc:
            answers.append(dict(半径=r, 排除=str(exc)))
    return dict(
        笔次=index,
        试算=answers,
        内外半径mm=rounded(window[1:]),
        口径="仅更换指定笔半径，按原顺序重放。另按最小半径七成至最大半径固定内外区，含邻面。",
    )


def component(raw, name=None):
    items = components(raw)
    if name is None:
        check(len(items) == 1, "组合有多件，请用 --部件 " + " / ".join(i["名称"] for i in items))
        return items[0]
    item = next((s for s in items if s["名称"] == name), None)
    check(item is not None, "找不到部件 " + str(name))
    return item


def change(raw, name, edits):
    """Keep the complete assembly and apply ordered, validated operations to one part."""
    import copy

    trial = copy.deepcopy(raw)
    shape = component(trial, name)["形体"]
    for op, payload in edits:
        pens = shape.get("修形", [])
        pens = pens if type(pens) is list else [pens]
        check(all(type(s) is dict for s in pens), "修形应为对象或数组")
        if op == "加笔":
            check(type(payload) is dict, "加笔指定一笔修形")
            shape["修形"] = [*pens, payload]
        elif op == "对齐":
            align(shape, pens)
        else:
            check(op in ("去笔", "改半径"), "未知修形操作")
            index = payload if op == "去笔" else payload[0]
            check(1 <= index <= len(pens), "笔次从 1 开始，当前仅有 " + str(len(pens)) + " 笔")
            if op == "去笔":
                pens.pop(index - 1)
                if not pens:
                    shape.pop("修形")
            else:
                pens[index - 1]["半径"] = payload[1]
    return trial


def align(shape, pens):
    """Find the smallest refinement that puts every material anchor on a vertex."""
    from .loft import anchor

    check("函数面" not in shape, "已生成的函数面不自动重排，请在 函数 命令用 --倍率 或 --误差 重采样")
    if "轮廓" in shape:
        from .sweep import profiles

        rows = len(profiles(shape, 1)[0])
    else:
        rows = len(shape.get("截面", shape.get("路径", [])))
    n, m = shape.get("环点", 32), shape.get("分段", 6)
    check(
        type(n) is int
        and 8 <= n <= 256
        and n % 4 == 0
        and type(m) is int
        and 1 <= m <= 64
        and 2 <= rows <= 64,
        "请先核对环点、分段和截面数",
    )
    coords = []
    for pen in pens:
        check(
            "网格指纹" not in pen
            and (type(pen.get("控点")) is list or "目标曲率" in pen)
            and type(pen.get("保护", [])) is list,
            "请先将控点与保护改用材料定位，并核对指纹",
        )
        controls = [pen] if "目标曲率" in pen else pen["控点"]
        points = [h.get("定位") if isinstance(h, dict) else None for h in controls] + pen.get("保护", [])
        for p in points:
            check(
                type(p) is dict and set(p) == {"截面", "角度"},
                "对齐会重排点号，所有控点和保护须用截面和角度",
            )
            anchor({"轴": range(1 + (rows - 1) * m), "步数": m, "环点": n}, p)
            coords.append((p["截面"], p["角度"] / 360))
    check(coords, "对齐需要材料控点")

    def first(values, choices, label):
        for k in choices:
            if all(abs(x * k - round(x * k)) <= 1e-6 for x in values):
                return k
        raise ValueError(label + "上限内不能同时对齐，请修改材料定位或单独核对吸附距离")

    t, a = zip(*coords)
    count = first(a, range(n, 257, 4), "环点")
    steps = first(t, range(m, 65), "分段")
    check(count * (1 + (rows - 1) * steps) <= 65536, "精确对齐需要超过 65536 个点，请拆件或调整材料点")
    shape.update(环点=count, 分段=steps)


def shape_id(shape):
    from hashlib import sha256

    from .routes import canonical

    return sha256(canonical(shape).encode()).hexdigest()


def probe(raw, name, station, angle):
    from .detail import material_normals
    from .loft import anchor, snap

    spec = component(raw, name)
    mesh, _ = build(spec["形体"])
    from . import function_mesh

    info = mesh.get("函数网格")
    if info:
        i = function_mesh.locate(info, station, angle)
        selector = {"UV": [station, angle]} if info["类型"] != "直建" else i
    else:
        selector = dict(截面=station, 角度=angle)
        i = anchor(mesh, selector)
    point = mesh["v"][i]
    normal = material_normals(mesh["v"], mesh["f"])[i]
    axis = function_mesh.tangent(mesh, i, normal) if info else mesh["轴"][i // mesh["环点"]]
    mark = (
        snap(mesh, selector)
        if type(selector) is dict
        else dict(材料定位=i, 吸附材料点=i, 吸附距离mm=0, 定位位置mm=rounded(point))
    )
    return dict(
        部件=spec["名称"],
        点=i,
        形体签名=shape_id(spec["形体"]),
        **mark,
        坐标mm=rounded(point),
        法线=rounded(normal),
        截面轴=rounded(axis),
        累计位移mm=rounded(point - mesh.get("original", mesh["v"])[i]),
        口径="直建以点号定位，法线取控制网格，截面轴为局部参考轴"
        if type(selector) is int
        else "双线性材料位置至落点，坐标为试样局部毫米。法线取控制网格",
    )


def sections(mesh, t, a, half=14, pitch=2):
    """Resample both grid lines in millimetres. Use the same window after a tessellation change."""
    from .loft import anchor, material_point

    info = mesh.get("函数网格")
    if info:
        from .function_mesh import locate, cell, grid_ids

        index = locate(info, t, a)
        if info["类型"] == "直建":
            return dict(材料点=index, 提示="直建无规则截线，可用 --连续 检查邻域")
        ring = grid_ids(info)
        y, x = cell(info, index)
    else:
        index = anchor(mesh, dict(截面=t, 角度=a))
        cols, rows = mesh["环点"], len(mesh["轴"])
        y, x = divmod(index, cols)
        ring = np.arange(cols)[None, :] + cols * np.arange(rows)[:, None]
    result = dict(材料点=material_point(mesh, index), 步距mm=pitch, 半长mm=half)

    def path(line, center, wrap):
        n = len(line)
        if wrap:
            return line[(np.arange(n + 1) + center - n // 2) % n], n // 2
        return line, center

    paths = {
        "V向" if info else "纵向": path(ring[:, x], y, info and info["闭合V"]),
        "U向" if info else "周向": path(ring[y, :], x, not info or info["闭合U"]),
    }
    for k, (ids, center) in paths.items():
        if np.all(ids == ids[0]):
            result[k] = dict(提示="极点经线汇合，不存在独立纬线")
            continue
        p = mesh["v"][ids]
        arc = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        arc -= arc[center]
        q = np.arange(-int(half // pitch), int(half // pitch) + 1) * pitch
        q = q[(q >= arc[0]) & (q <= arc[-1])]
        if len(q) < 3:
            result[k] = dict(提示="可用长度不足，缩小步距")
            continue
        v = np.stack([np.interp(q, arc, coord) for coord in p.T], axis=1)
        edge = np.diff(v, axis=0)
        length = np.linalg.norm(edge, axis=1)
        check(length.min() > 1e-8, "截线折回")
        tangent = edge / length[:, None]
        bend = np.degrees(np.arccos(np.clip((tangent[1:] * tangent[:-1]).sum(1), -1, 1)))
        depth = np.linalg.norm(v[1:-1] - 0.5 * (v[2:] + v[:-2]), axis=1)
        peak = int(bend.argmax())
        result[k] = dict(
            距中心mm=rounded(q[1:-1]),
            转角度=rounded(bend),
            最大转角度=rounded(bend[peak]),
            峰位mm=rounded(q[peak + 1]),
            最大弦中偏移mm=rounded(depth.max()),
            相邻转角最大差度=rounded(abs(np.diff(bend)).max()) if len(bend) > 1 else None,
        )
    return result
