# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Independent lofts in mm. The same cage, section chart and edits feed the CLI and Blender."""

import numpy as np

from . import function_mesh
from .core import check
from .footforms import part
from .forms import body_trial, deform_sections, edited, rounded
from .routes import number, parse, vec
from .sweep import advance, chart_distances, profile_readings, sweep, widths


def anchor(chart, spec):
    """Material coordinates survive changes to resolution. Round to the nearest ring sample."""
    if isinstance(spec, dict) and ("截面" in spec or "UV" in spec):
        if "函数网格" in chart:
            return function_mesh.address(chart["函数网格"], spec)
        check("UV" not in spec, "普通放样用截面、角度，函数面用 UV")
    if not isinstance(spec, dict) or "截面" not in spec:
        return spec
    check(set(spec) == {"截面", "角度"}, "材料点用截面序号和角度")
    steps, n = chart["步数"], chart["环点"]
    t = number(spec["截面"], 0, (len(chart["轴"]) - 1) / steps, "截面序号")
    theta = number(spec["角度"], -3600, 3600, "角度") % 360
    return int(t * steps + 0.5) * n + int(theta * n / 360 + 0.5) % n


def material_point(mesh, i):
    """A stable selector for a lattice vertex. Cap centres have no material angle."""
    if "函数网格" in mesh:
        return function_mesh.selector(mesh["函数网格"], int(i))
    row, col = divmod(int(i), mesh["环点"])
    check(0 <= row < len(mesh["轴"]), "封口中心没有材料角度，请选择环上的点")
    return dict(截面=round(row / mesh["步数"], 8), 角度=round(360 * col / mesh["环点"], 8))


def snap(mesh, spec):
    if "函数网格" in mesh:
        return function_mesh.snap(mesh, spec)
    i = anchor(mesh, spec)
    n = mesh["环点"]
    v = mesh["v"][: len(mesh["轴"]) * n].reshape(-1, n, 3)
    y, x = spec["截面"] * mesh["步数"], (spec["角度"] % 360) * n / 360
    row, col = min(int(y), len(v) - 2), int(x) % n
    a, b = y - row, x - int(x)

    def lerp(r):
        return (1 - b) * v[r, col] + b * v[r, (col + 1) % n]

    pos = (1 - a) * lerp(row) + a * lerp(row + 1)
    return dict(
        材料定位=spec,
        吸附材料点=material_point(mesh, i),
        吸附距离mm=rounded(np.linalg.norm(mesh["v"][i] - pos)),
        定位位置mm=rounded(pos),
    )


def brush_for(mesh, raw):
    check(
        type(raw) is dict and not set(raw) & {"对象", "流程", "操作", "帧"},
        "修形只允许当前白坯的控点字段",
    )
    src, pins = raw.get("控点"), raw.get("保护", [])
    check(type(src) is list and type(pins) is list, "修形需要控点数组")
    handles = []
    for item in src:
        check(type(item) is dict and "定位" in item, "控点缺少定位")
        c = dict(item, 定位=anchor(mesh, item["定位"]))
        if "局部位移" in c:
            check("函数网格" not in mesh, "函数面请用法向、位移或目标")
            check(
                set(c) == {"定位", "局部位移"}
                and isinstance(item["定位"], dict)
                and "截面" in item["定位"],
                "局部位移需单独配合截面和角度",
            )
            row, col = divmod(c["定位"], mesh["环点"])
            a = col * 2 * np.pi / mesh["环点"]
            u, v, w = (mesh[k][row] for k in ("宽向", "深向", "轴"))
            x, y, z = vec(c.pop("局部位移"), 3, 3, "局部位移")
            c["位移"] = (
                (x * np.cos(a) - y * np.sin(a)) * u + (x * np.sin(a) + y * np.cos(a)) * v + z * w
            ).tolist()
        handles.append(c)
    return parse(dict(raw, 流程="身体", 操作="控点", 控点=handles, 保护=[anchor(mesh, p) for p in pins]))


def curvature_pen(mesh, brush):
    """A curvature patch binds to a material point. No implicit rounding of a world-space target."""
    check(not set(brush) & {"流程", "操作", "对象", "帧", "控点"}, "曲率笔只给一个中心和目标曲率")
    pos = anchor(mesh, brush.get("定位"))
    check(type(pos) is int, "放样曲率笔用材料定位或点号，世界坐标请用座舱曲率")
    pins = brush.get("保护", [])
    check(type(pins) is list, "保护需要数组")
    raw = dict(brush, 定位=pos, 保护=[anchor(mesh, x) for x in pins])
    return parse(dict(raw, 流程="身体", 操作="曲率"))


def common_window(mesh, after, controls, inner, outer):
    """Compare the same physical neighbourhood for all radii around a given set of handles."""
    from .core import distances
    from .surface import hinges

    def field(index):
        if "_distance" in mesh:
            return mesh["_distance"](index, outer)
        return distances(dict(p1=mesh["v"], e=mesh["e"]), index, outer)

    dist = np.minimum.reduce([field(c["点"]) for c in controls])
    return hinges(mesh["v"], after, mesh["f"], dist, inner, outer)


def constrain(fields, affinity, pins):
    """Project compact influence fields onto zero-valued pins, preserving brush support.

    The correction is tapered by the union of the original compact supports, so
    solving for a pin cannot move the far side of the pin or a disconnected island
    beyond the brush. Projection removes the need for a zero slope at every pin.
    """
    # Each field vanishes to fourth order. A 3/4 power retains a C2 boundary.
    active = [i for i in pins if fields[i].max() > 1e-12]
    if active:
        u = np.clip(fields, 0, 1) ** 0.75
        cover = 1 - np.prod((1 - u) ** 3, axis=1)
        basis = np.column_stack([affinity(i) for i in active])
        matrix = basis[active]
        check(np.linalg.cond(matrix) < 1e8, "保护点过密，请拉开间距或缩小半径")
        weights = np.linalg.solve(matrix, fields[active] / cover[active, None])
        fields -= cover[:, None] * (basis @ weights)
    fields[pins] = 0.0


def swept(raw):
    check(
        type(raw) is dict
        and set(raw)
        <= {"截面", "路径", "轮廓", "过渡", "转角", "宽向", "起伏", "环点", "分段", "封口", "修形"},
        "放样字段有误",
    )
    count, steps, closed = raw.get("环点", 32), raw.get("分段", 6), raw.get("封口", False)
    check(type(count) is int and 8 <= count <= 256 and count % 4 == 0, "环点为 8–256 间的 4 的倍数")
    check(type(steps) is int and 1 <= steps <= 64, "每段分段 1–64")
    check(type(closed) is bool, "封口用布尔值")
    rings, chart = sweep(raw, count, steps)
    nr = len(rings)
    u, v, axis = (chart[k] for k in ("宽向", "深向", "轴"))
    forward = advance(rings, axis)
    p = rings.reshape(-1, 3)
    a = np.arange((nr - 1) * count)
    b = a + 1 - (a % count == count - 1) * count
    faces = np.stack([a, b, b + count, a + count], 1).tolist()
    if closed:
        bottom = len(p)
        p = np.vstack([p, chart["中心"][[0, -1]]])
        for i in range(count):
            j = (i + 1) % count
            faces.extend([[bottom, j, i], [bottom + 1, bottom - count + i, bottom - count + j]])
    mesh = part(p, faces, [0] * len(faces), 0 if closed else 2)
    mesh.update(chart)
    actual = widths(rings, u, v)[::steps]
    span = chart["标称"][::steps]
    report = dict(
        **mesh["topo"],
        环数=nr,
        每环点=count,
        每段分段=steps,
        放样宽深mm=rounded(span),
        放样最大误差mm=rounded(chart["基环误差"]),
        单位="mm",
        最小纵向推进mm=rounded(forward),
        范围="放样误差仅指起伏前基环宽深。材料环沿各自宽深轴投影。穿插需回装核对",
    )
    if raw.get("过渡") == "柔顺":
        report["截面间超出端值mm"] = rounded(chart["越界"])
    if raw.get("起伏"):
        report["起伏后宽深mm"] = rounded(actual)
    return mesh, report


def _before_ears(mark):
    """UV operations act on the continuous skin. Indexed and 3D picks refer to the final object."""
    check(type(mark) is dict, "修形应为控点配方")
    if "区域重建" in mark or "雕刻" in mark:
        return True
    controls = mark.get("控点", [mark])
    check(type(controls) is list and all(type(c) is dict for c in controls), "控点格式无效")
    check(type(mark.get("保护", [])) is list, "保护需要数组")
    locations = [c.get("定位") for c in controls] + mark.get("保护", [])
    mask = [type(x) is dict and "UV" in x for x in locations]
    check(not any(mask) or all(mask), "同笔不能混用底面 UV 和成形点号")
    return all(mask)


def build(raw, window=None):
    coded = type(raw) is dict and "函数面" in raw
    if coded and "立耳" in raw:
        from .auricle import patch

        skin = {k: v for k, v in raw.items() if k not in ("立耳", "修形")}
        check(type(skin["函数面"]) is dict and type(skin["函数面"].get("参数")) is dict, "立耳需要原函数面")
        params = skin["函数面"]["参数"]
        check(
            params.get("粗模") == 1 and params.get("肖像") == 1 and not params.get("试验"),
            "立耳仅支持肖像头部无缺陷注入的粗模",
        )
        strokes = raw.get("修形", [])
        edits = strokes if isinstance(strokes, list) else [strokes]
        check(len(edits) <= 16 and ("修形" not in raw or edits), "一次放样支持 1–16 次顺序修形")
        uv = [_before_ears(mark) for mark in edits]
        cut = sum(uv)
        check(all(uv[:cut]), "成形点号笔之后不能再叠底面笔，请先撤回成形笔")
        if cut:
            skin["修形"] = edits[:cut]
        base, report = build(skin, window)
        for mark in edits[:cut]:
            check(
                not any(
                    l["名称"] in {"耳轮", "对耳轮", "耳根", "耳甲", "耳垂"} for l in mark.get("雕刻", [])
                ),
                "请先移除同部位的旧浮雕耳",
            )
        mesh = patch(base, raw["立耳"])
        for entry in report.get("修形", []):
            entry["点号来源"] = "连续底面"
        if cut < len(edits):
            # Re-use the native geodesic brush, now with both sides of the ear
            # and the welded root present in the very same material index space.
            initial = mesh["original"]
            prior = report.get("修形", [])
            lookup = {int(j): i for i, j in enumerate(mesh["保留点"])}
            anchors = {
                point for entry in prior for point in [*[c["点"] for c in entry["控点"]], *entry["保护点"]]
            }
            if any(e.get("保持前笔") for e in edits[cut:]):
                check(anchors <= lookup.keys(), "有前笔点已被耳根替换，不能保持")
            previous = {lookup[j] for j in anchors if j in lookup}
            current = window and (window[0] - cut, *window[1:])
            mesh, post = _edit(dict(修形=edits[cut:]), mesh, {}, True, current, previous)
            mesh["original"] = initial
            for entry in post["修形"]:
                entry["点号来源"] = "成形网格"
            report["修形"] = prior + post["修形"]
            report["成形笔累计"] = post["累计"]
        report["累计"] = edited(dict(v=mesh["original"], f=mesh["f"]), mesh["v"])
        check(not report["累计"].get("翻面或垂直"), "耳廓或修形累计翻面，请缩小位移")
        if not isinstance(strokes, list):
            report["修形"] = report["修形"][0]
        size = rounded(np.ptp(mesh["v"], axis=0))
        report.update(
            mesh["topo"],
            函数网格=mesh["函数网格"],
            修形后尺寸mm=size,
            范围="原粗模截线仅描述底面。双耳已接入，成形网格另测耳背与耳根。",
        )
        return mesh, report
    if coded:
        check(set(raw) <= {"函数面", "修形"}, "函数面只可另外指定修形")
        mesh, report = function_mesh.load(raw["函数面"])
    else:
        mesh, report = swept(raw)
    return _edit(raw, mesh, report, coded, window)


def _edit(raw, mesh, report, coded, window, previous=()):
    if "修形" in raw:
        p = mesh["v"]
        if not coded:
            u, v, axis = (mesh[k] for k in ("宽向", "深向", "轴"))
            nr, count, steps = len(axis), mesh["环点"], mesh["步数"]
        direct = coded and mesh["函数网格"]["类型"] == "直建"
        mesh["original"] = p.copy()
        strokes = raw["修形"]
        edits = strokes if isinstance(strokes, list) else [strokes]
        check(1 <= len(edits) <= 16, "一次放样支持 1–16 次顺序修形")
        log = []
        retained = set(previous)
        tracked = []
        for i, brush in enumerate(edits, 1):
            try:
                check(type(brush) is dict, "修形应为控点配方")
                brush = brush.copy()
                if "截面变形" in brush:
                    check(len(brush) == 1 and not window, "截面变形单独成笔，不使用比半径")
                    stats, moved = deform_sections(mesh, brush["截面变形"])
                    if coded:
                        function_mesh.check_quads(moved, mesh["四边形"])
                    else:
                        trial = moved[: nr * count].reshape(nr, count, 3)
                        report["最小纵向推进mm"] = rounded(advance(trial, axis))
                    ids = np.flatnonzero(np.any(moved != mesh["v"], axis=1))
                    tracked.append((ids, moved[ids]))
                    mesh["v"] = moved
                    log.append(stats)
                    continue
                if "自适应" in brush or "精修笔" in brush or "联解笔" in brush:
                    if "联解笔" in brush:
                        from .joint import replay
                    elif "精修笔" in brush:
                        from .finish import replay
                    else:
                        from .adaptive import replay

                    check(coded and not window, "重放笔用于函数面，改半径需重新试算")
                    stats, moved = replay(mesh, brush)
                    ids = [c["点"] for c in stats["控点"]] + stats["保护点"]
                    retained.update(ids)
                    tracked.append((ids, moved[ids]))
                    mesh["v"] = moved
                    log.append(stats)
                    continue
                if "约束笔" in brush or "散点纵深" in brush:
                    if "散点纵深" in brush:
                        from .relief_field import edit as apply
                    else:
                        from .surface_brush import apply

                    check(coded and not window, "约束笔用于函数面，不使用旧圆笔窗口")
                    stats, moved = apply(mesh, brush)
                    ids = [c["点"] for c in stats["控点"]]
                    retained.update(ids)
                    tracked.append((ids, moved[ids]))
                    mesh["v"] = moved
                    log.append(stats)
                    continue
                if "区域重建" in brush or "雕刻" in brush:
                    if "雕刻" in brush:
                        from .sculpt import sculpt as edit_patch
                    else:
                        from .region import rebuild as edit_patch

                    check(coded and not direct, "区域重建和雕刻仅支持连续 UV 函数面")
                    check(not window or window[0] != i, "区域重建和雕刻不使用圆笔比半径")
                    stats, moved = edit_patch(mesh, brush)
                    ids = [stats["控点"][0]["点"]]
                    retained.update(ids)
                    tracked.append((ids, moved[ids]))
                    mesh["v"] = moved
                    log.append(stats)
                    continue
                bending = "目标曲率" in brush
                check(
                    not bending or not (set(brush) & {"距离", "联立保护"}),
                    "曲率笔按切平面半径，保护点冲突会中止",
                )
                chart_mode = "参数面" if coded else "环面"
                folded = direct and bool(mesh["函数网格"].get("耳廓"))
                default = (
                    "耳面" if folded else "面片" if direct else "网格" if "截面" in raw else chart_mode
                )
                distance = brush.pop("距离", default)
                check(
                    distance in ("网格", "面片")
                    or (folded and distance == "耳面")
                    or (not direct and distance == chart_mode),
                    "带耳点号笔使用耳面、面片或网格距离"
                    if folded
                    else "直建使用面片或网格距离"
                    if direct
                    else f"距离只支持{chart_mode}、面片或网格",
                )
                keep = brush.pop("保持前笔", False)
                check(type(keep) is bool, "保持前笔用布尔值")
                project = brush.pop("联立保护", distance == "面片")
                check(type(project) is bool, "联立保护用布尔值")
                if project:
                    mesh["_project_pins"] = constrain
                q = curvature_pen(mesh, brush) if bending else brush_for(mesh, brush)
                if bending:
                    brush["控点"] = [dict(定位=brush["定位"])]
                    distance = "切平面"
                from .surface import resolve_point

                pins = []
                explicit = []
                for original, s in zip(brush.get("保护", []), q["保护"]):
                    idx, info = resolve_point(mesh, s, q["容差"])
                    if isinstance(original, dict) and set(original) & {"截面", "UV"}:
                        info.update(snap(mesh, original))
                        check(info["吸附距离mm"] <= q["容差"], "保护点吸附超出容差，请增加采样密度")
                    pins.append(dict(点=idx, **info))
                    explicit.append(idx)
                if keep:
                    q["保护"] = explicit + sorted(retained - set(explicit))
                    check(len(q["保护"]) <= 32, "保持前笔后超过 32 个保护点，请缩小保护范围")
                if distance == "耳面":
                    from .auricle import brush_distances

                    mesh["_distance"], methods = brush_distances(mesh)
                elif distance == "面片":
                    from .patch_distance import connected

                    mesh["_distance"] = connected(mesh)
                    mesh["_round_patch"] = True
                elif distance == "参数面":
                    mesh["_distance"] = function_mesh.distances(mesh)
                elif distance == "环面":
                    mesh["_distance"] = chart_distances(
                        mesh["v"][: nr * count].reshape(nr, count, 3), len(p)
                    )
                if bending:
                    from .curvature import rebuild

                    stats, moved = rebuild(mesh, q)
                    k = q["定位"]
                    stats["控点"] = [
                        dict(
                            点=k,
                            吸附距离mm=0.0,
                            原坐标mm=stats["测点mm"],
                            现坐标mm=stats["新测点mm"],
                            实移mm=rounded(moved[k] - mesh["v"][k]),
                        )
                    ]
                else:
                    stats, moved = body_trial(mesh, q)
                    if distance == "耳面":
                        distance = "、".join(sorted(methods))
                if window and i == window[0]:
                    stats["固定范围"] = common_window(mesh, moved, stats["控点"], window[1], window[2])
                mesh.pop("_distance", None)
                mesh.pop("_round_patch", None)
                mesh.pop("_project_pins", None)
                for control, request in zip(stats["控点"], brush["控点"]):
                    selector = request["定位"]
                    if isinstance(selector, dict) and set(selector) & {"截面", "UV"}:
                        control.update(snap(mesh, selector))
                        check(control["吸附距离mm"] <= q["容差"], "材料点吸附超出容差，请增加采样密度")
                ids = [a["点"] for a in stats["控点"]] + stats["保护点"]
                retained.update(ids)
                tracked.append((ids, moved[ids]))
                stats.update(距离=distance, 保持前笔=keep, 保护落点=pins, 联立保护=project)
                check(not stats.get("翻面或垂直"), "修形产生翻面，降低位移或扩大过渡")
                if coded:
                    function_mesh.check_quads(moved, mesh["四边形"])
                else:
                    trial = moved[: nr * count].reshape(nr, count, 3)
                    report["最小纵向推进mm"] = rounded(advance(trial, axis))
            except ValueError as exc:
                raise ValueError(f"第 {i} 笔修形失败，{exc}") from exc
            mesh["v"] = moved
            log.append(stats)
        for entry, (ids, at_step) in zip(log, tracked):
            drift = np.linalg.norm(moved[ids] - at_step, axis=1)
            peak = drift.max(initial=0.0)
            entry["后笔带动mm"] = rounded(peak)
            if peak > 1e-5:
                entry["后笔带动点"] = [i for i, d in zip(ids, drift) if d > 1e-5]
                entry.setdefault("提示", []).append("后笔移动了本笔目标或保护点，可在后笔设置保持前笔")
        net = edited(dict(v=mesh["original"], f=mesh["f"]), moved)
        check(not net.get("翻面或垂直"), "多笔累计翻面，请缩小位移或改变过渡")
        report.update(
            累计=net,
            修形=log if isinstance(strokes, list) else log[0],
        )
        if coded:
            report["修形后尺寸mm"] = rounded(np.ptp(moved, axis=0))
        else:
            report["修形后材料环宽深mm"] = rounded(widths(trial, u, v)[::steps])
    if "轮廓" in raw:
        report["轮廓实测"] = profile_readings(mesh["v"], mesh["f"], mesh)
    return mesh, report
