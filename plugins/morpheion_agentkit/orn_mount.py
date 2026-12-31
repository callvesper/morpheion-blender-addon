# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Named mounts with barycentric origins and material frames. Rigid output, no hidden scene."""

from copy import deepcopy

import numpy as np

from .core import check
from .flow_grid import apply
from .locks import count, label
from .ornament import Assembly
from .routes import number, vec
from .sweep import normalized


def rigid(r, p):
    matrix = np.eye(4)
    matrix[:3, :3] = r
    matrix[:3, 3] = p
    return matrix


def rotate(axis, degrees):
    x, y, z = normalized(np.asarray(axis, dtype=float), "旋转轴无效")
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)


def hinge(center, axis, degrees):
    r = rotate(axis, degrees)
    return rigid(r, center - r @ center)


def transform_item(raw, matrix, scale=1.0):
    t = deepcopy(raw)
    rot = matrix[:3, :3]

    def world(p):
        return apply(matrix, np.array(p) * scale).tolist()

    if "弧面" in t:
        bend = t["弧面"]
        bend["原点"] = world(bend["原点"])
        for k in ("横轴", "纵轴"):
            bend[k] = (rot @ bend[k]).tolist()
        for k in ("横站", "纵站", "原深度", "目标深度"):
            bend[k] = (np.asarray(bend[k]) * scale).tolist()
    if t["形"] in ("翼片", "圆线"):
        if t["形"] == "圆线" and "正向" not in t:
            p, q = t["路径"][:2]
            axis = normalized(np.asarray(q[:3]) - p[:3], "路径首段重合")
            trial = np.eye(3)[int(abs(axis[0]) > 0.95)]
            t["正向"] = normalized(np.cross(axis, trial), "起向不稳").tolist()
        for v in t["路径"]:
            v[:3] = world(v[:3])
            for j in range(3, 4 if t["形"] == "圆线" else 6):
                v[j] *= scale
        if "正向" in t:
            t["正向"] = (rot @ t["正向"]).tolist()
    else:
        t["中心"] = world(t["中心"])
        for axis in ("横轴", "纵轴"):
            t[axis] = (rot @ t[axis] * scale).tolist()
        for key in ("管半径", "半厚"):
            if key in t:
                t[key] *= scale
    return t


class Mounts:
    """Face indices remain fixed, including after the support moves."""

    def __init__(self, points, tri, records):
        p = np.asarray(points, float)
        f = np.asarray(tri)
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and 3 <= len(p) <= 2000000
            and f.ndim == 2
            and f.shape[1] == 3
            and len(f) > 0
            and np.issubdtype(f.dtype, np.integer)
            and f.min() >= 0
            and f.max() < len(p)
            and np.isfinite(p).all(),
            "需要有效的承载点和三角面",
        )
        check(type(records) is list and 1 <= len(records) <= 4096, "需要 1–4096 个挂点")
        self.shape = p.shape
        self.names = []
        self.weights = []
        self.tri = []
        self.roll = []
        self.offset = []
        self.scale = []
        for slot in records:
            check(
                type(slot) is dict
                and {"编号", "面", "重心"}
                <= slot.keys()
                <= {"编号", "面", "重心", "局部偏移mm", "转角度", "比例"},
                "挂点参数不全",
            )
            name = label(slot["编号"])
            check(name not in self.names, "重复挂点 " + name)
            self.names.append(name)
            index = count(slot["面"], 0, len(f) - 1, "承载面号")
            bary = vec(slot["重心"], 3, 1.0, "重心")
            check(min(bary) >= 0.0 and abs(sum(bary) - 1.0) <= 1.0e-8, "重心系数之和须为 1")
            self.weights.append(np.array(bary) / sum(bary))
            self.tri.append(f[index].copy())
            self.roll.append(rotate([0, 0, 1], number(slot.get("转角度", 0.0), -3600.0, 3600.0, "转角度")))
            self.offset.append(vec(slot.get("局部偏移mm", [0.0, 0.0, 0.0]), 3, 1.0e4, "局部偏移mm"))
            self.scale.append(number(slot.get("比例", 1.0), 0.001, 1000.0, "比例"))
        self.tri = np.asarray(self.tri)
        self.base = self.frames(p)

    def frames(self, points):
        p = np.asarray(points, dtype=float)
        check(p.shape == self.shape and np.isfinite(p).all(), "承载点数或坐标无效")
        tri = p[self.tri]
        a, b, c = tri.transpose(1, 0, 2)
        x = normalized(b - a, "承载首边坍缩")
        z = normalized(np.cross(x, c - a), "承载面坍缩")
        y = np.cross(z, x)
        local = np.stack((x, y, z), axis=2)
        frames = np.tile(np.eye(4), (len(a), 1, 1))
        frames[:, :3, :3] = local @ self.roll
        frames[:, :3, 3] = np.einsum("ij,ijk->ik", self.weights, tri) + np.einsum(
            "ijk,ik->ij", local, self.offset
        )
        return frames

    def at(self, points):
        live = self.frames(points)
        r = live[:, :3, :3] @ self.base[:, :3, :3].transpose(0, 2, 1)
        t = live[:, :3, 3] - np.einsum("ijk,ik->ij", r, self.base[:, :3, 3])
        return {name: rigid(r[j], t[j]) for j, name in enumerate(self.names)}

    def stamp(self, template):
        pilot = Assembly(template)
        check(
            pilot.n * len(self.names) <= 400000 and len(pilot.parts) * len(self.names) <= 4096,
            "曲面排列超过单组预算",
        )
        items = []
        for name, m, scale in zip(self.names, self.base, self.scale, strict=True):
            for t in pilot.parts.values():
                raw = transform_item(t.spec, m, scale)
                raw["名"] = label(name + "." + t.name)
                items.append(raw)
        result = dict(组名=pilot.name, 零件=items)
        Assembly(result)
        return result


def revolve(record):
    """Repeat positioned parts around a given axis. Input and output remain in world millimetres."""
    check(type(record) is dict and {"模板", "环排"} == set(record), "环排需要模板和轴参数")
    data = record["环排"]
    check(
        type(data) is dict
        and {"中心", "转轴", "数量"}
        <= data.keys()
        <= {"中心", "转轴", "数量", "起角度", "总角度", "包含末端", "分层", "前缀"},
        "环排参数不符",
    )
    center = np.asarray(vec(data["中心"], 3, 1e5, "中心"))
    axis = normalized(np.asarray(vec(data["转轴"], 3, 1e5, "转轴")), "环排转轴为空")
    n = count(data["数量"], 1, 1024, "数量")
    start = number(data.get("起角度", 0.0), -3600.0, 3600.0, "起角度")
    total = number(data.get("总角度", 360.0), -360.0, 360.0, "总角度")
    end = data.get("包含末端", False)
    split = data.get("分层", False)
    check(
        type(end) is bool
        and type(split) is bool
        and abs(total) > 1.0e-5
        and not (end and abs(total) == 360.0),
        "整周不重复首件，总角度不可为零",
    )
    prefix = label(data["前缀"]) if "前缀" in data else ""
    pilot = Assembly(record["模板"])
    check(pilot.n * n <= 400000 and len(pilot.parts) * n <= 4096, "环排超过单组预算")
    parts = []
    for i, a in enumerate(np.linspace(start, start + total, n, endpoint=end), 1):
        m = hinge(center, axis, a)
        for key, t in pilot.parts.items():
            p = transform_item(t.spec, m)
            p["名"] = label(prefix + str(i) + "." + key)
            if split:
                p["层"] = label(prefix + str(i) + "." + t.layer)
            parts.append(p)
    return dict(组名=pilot.name, 零件=parts)


def arrange(record):
    if type(record) is dict and "环排" in record:
        return revolve(record)
    check(
        type(record) is dict and set(record) == {"模板", "挂点", "承载面"}, "曲面排列需要模板、承载面和挂点"
    )
    source = record["承载面"]
    check(
        type(source) is dict
        and set(source) == {"点", "三角"}
        and type(source["点"]) is list
        and type(source["三角"]) is list
        and len(source["点"]) <= 400000
        and len(source["三角"]) <= 1000000,
        "承载面需要毫米坐标和三角面",
    )
    p = np.array([vec(row, 3, 1.0e5, "承载点") for row in source["点"]])
    check(
        all(
            type(face) is list and len(face) == 3 and all(type(k) is int and 0 <= k < len(p) for k in face)
            for face in source["三角"]
        ),
        "三角面号越界",
    )
    return Mounts(p, source["三角"], record["挂点"]).stamp(record["模板"])
