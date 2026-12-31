# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""An explicitly supplied two-bone skin. The same schema supports arbitrary closed section shapes."""

import numpy as np

from .bend import Bend
from .bend_pack import Chain, compress, lengths
from .bend_probe import Window, faces_for, probe
from .core import check
from .routes import number
from .sections import solid


def example(kind="弯膝"):
    check(kind in ("弯膝", "屈肘", "屈踝"), "示例可选弯膝、屈肘或屈踝")
    index = ("弯膝", "屈肘", "屈踝").index(kind)
    r = (18.0, 11.0, 15.0)[index]
    count = (24, 28, 32)[index]
    steps = (64, 54, 58)[index]
    center = np.array([[0.0, 0.0, 0.0], [5.0, -34.0, 19.0], [21.0, 37.0, -53.0]][index])
    z = np.array([[0.0, 0.0, 1.0], [0.31, 0.86, -0.47], [0.67, -0.23, 0.76]][index])
    z /= np.linalg.norm(z)
    lateral = np.cross(z, [1.0, 0.0, 0.0])
    lateral /= np.linalg.norm(lateral)
    inner = np.cross(lateral, z)
    points = []
    faces = []
    weights = []
    influence = []
    protected = []
    height = 6.8 * r
    for i in range(steps + 1):
        t = 2.0 * i / steps - 1.0
        h = height * t
        slope = (0.18, -0.26, 0.1)[index]
        side = (0.84, 0.92, 0.68)[index]
        radius = r * (1.0 + slope * t + 0.09 * np.sin(4.5 * t))
        for j in range(count):
            a = j * np.pi * 2.0 / count
            y = radius * np.cos(a) * (1.0 - 0.075 * index * np.sin(a))
            x = side * radius * np.sin(a) * (1.0 - 0.1 * np.cos(a))
            points.append(center + h * z + y * inner + x * lateral)
            start = i * count + j
            nxt = i * count + (j + 1) % count
            if i < steps:
                faces += [[start, nxt, nxt + count], [start, nxt + count, start + count]]
            w = np.clip(0.5 + 0.5 * h / (r * 2.57), 0.0, 1.0)
            weights.append(float(w * w * (3.0 - 2.0 * w)))
            influence.append(float(np.clip((0.82 - abs(t)) / 0.32, 0.12, 1.0)))
            if abs(t) >= 0.74:
                protected.append(start)
    top = len(points)
    points.extend([center - height * z, center + height * z])
    weights.extend([0.0, 1.0])
    influence.extend([1.0, 1.0])
    protected.extend([top, top + 1])
    for j in range(count):
        k = (j + 1) % count
        faces.extend([[k, j, top], [steps * count + j, steps * count + k, top + 1]])
    cfg = dict(
        中心mm=center.tolist(),
        骨向=z.tolist(),
        弯向=inner.tolist(),
        范围mm=[5.6 * r, 5.7 * r, 1.9 * r],
        外弧=0.8,
        内弧=0.65,
        侧展=(0.20, 0.17, 0.13)[index],
        褶口=0.55,
        外弧纵向=(0.17, 0.12, 0.02)[index],
        限移mm=0.7 * r,
    )
    end = (108.0, 91.0, 46.0)[index]
    a = np.sin(np.linspace(0.0, np.pi, 17)) ** 2
    return dict(
        名称=kind,
        点mm=np.asarray(points).round(8).tolist(),
        三角=faces,
        远端权重=weights,
        保护点=protected,
        影响=influence,
        应变=dict(迭代=12, 下限=0.55, 上限=1.45, 限移mm=4.0),
        弯角度=(end * a).round(6).tolist(),
        参数=cfg,
    )


def coordinates(points):
    check(
        type(points) is list
        and 4 <= len(points) <= 250000
        and all(
            type(v) is list and len(v) == 3 and all(type(x) in (int, float) for x in v) for v in points
        ),
        "点mm 需为有限三维坐标列表",
    )
    p = np.asarray(points, float)
    check(np.isfinite(p).all() and np.abs(p).max() <= 100000.0, "点超出世界范围")
    return p


def turn(center, axis, angle):
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    t = np.radians(angle)
    mat = np.eye(4)
    mat[:3, :3] += np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)
    mat[:3, 3] = center - mat[:3, :3] @ center
    return mat


class Case:
    def __init__(self, spec):
        required = {"名称", "点mm", "三角", "远端权重", "弯角度", "参数"}
        check(
            type(spec) is dict
            and required <= spec.keys() <= required | {"保护点", "影响", "应变"}
            and type(spec["名称"]) is str
            and 1 <= len(spec["名称"].encode()) <= 45,
            "关节试片需有名称、点mm、三角、远端权重、弯角度和参数",
        )
        self.spec = spec
        self.p = p = coordinates(spec["点mm"])
        t = spec["三角"]
        check(
            type(t) is list
            and 1 <= len(t) <= 550000
            and all(
                type(x) is list and len(x) == 3 and all(type(i) is int and 0 <= i < len(p) for i in x)
                for x in t
            ),
            "三角需要三个有效点号",
        )
        self.f = np.asarray(t, int)

        def field(key):
            d = spec.get(key, [1.0] * len(p))
            check(type(d) is list and len(d) == len(p), "权重或影响长度需要和点数一致")
            return np.asarray([number(x, 0.0, 1.0, key) for x in d])

        self.w = field("远端权重")
        self.influence = strength = field("影响")
        frozen = spec.get("保护点", [])
        check(
            type(frozen) is list
            and all(type(i) is int and 0 <= i < len(p) for i in frozen)
            and len(frozen) == len(set(frozen)),
            "保护点号重复或越界",
        )
        self.frozen = frozen
        strength = strength.copy()
        strength[frozen] = 0.0
        self.bend = b = Bend(p, np.arange(len(p)), spec["参数"], influence=strength)
        check("弯向" in b.params, "试片需要给定弯向")
        self.axis = np.cross(b.params["骨向"], b.params["弯向"])
        self.center = b.params["中心mm"]
        angles = spec["弯角度"]
        check(
            type(angles) is list and 1 <= len(angles) <= 1201 and len(b.ids) * len(angles) <= 50_000_000,
            "帧数或材料过大",
        )
        self.angles = [number(x, 0.0, 162.0, "弯角度") for x in angles]
        weights = np.column_stack([1.0 - self.w, self.w])
        self.strain = spec.get("应变")
        self.chain = Chain(
            [(b, "近端", "远端")], ["近端", "远端"], weights, surface=(p, self.f), strain=self.strain
        )
        self.faces = faces_for(self.f, len(p), b.ids)
        self.window = Window(p, self.faces)

    def sample(self, angle):
        a = np.eye(4)
        b = turn(self.center, self.axis, angle)
        q = self.p + self.w[:, None] * (self.p @ b[:3, :3].T + b[:3, 3] - self.p)
        delta, local, _ = self.chain.solve(q, {"近端": a, "远端": b})
        target = q.copy()
        target[self.bend.ids] += delta
        return q, target, local, a, b

    def study(self, *, detail=False):
        rows = []
        moves = []
        try:
            volume = solid(self.p, self.f)["体积mm3"]
        except ValueError:
            volume = None
        for i, angle in enumerate(self.angles, 1):
            q, target, local, prox, far = self.sample(angle)
            moves.append(local.astype("f"))

            def read(v, prior):
                result = self.window.read(v, prior=prior)
                try:
                    station = probe(self.p, v, self.faces, self.bend, prox, far, [0.0])["截面"][0]
                    result.update(中心截面=station)
                except ValueError as ex:
                    result.update(缺测=str(ex))
                if volume:
                    result.update(体积比=solid(v, self.f)["体积mm3"] / volume)
                return result

            rows.append(
                dict(
                    帧=i,
                    弯角度=angle,
                    原姿=read(q, None),
                    修正=read(target, q),
                    最大移动mm=float(lengths(target - q).max()),
                    保护峰差mm=float(lengths(target[self.frozen] - q[self.frozen]).max(initial=0.0)),
                )
            )
        layer = compress("受压", self.bend.ids, np.asarray(moves))
        extremes = [max(x[k]["最长主伸缩"][0] for x in rows) for k in ("原姿", "修正")]
        result = dict(
            全段最长主伸缩=extremes,
            名称=self.spec["名称"],
            帧数=len(rows),
            点数=len(self.p),
            保护点数=len(self.frozen),
            受压最重=min(rows, key=lambda x: x["原姿"]["最短主伸缩"][0]),
            材料=layer.summary(),
            相对翻面总数=sum(x["修正"]["相对原姿翻面数"] for x in rows),
            截面缺测数=sum(any("缺测" in x[k] for k in ("原姿", "修正")) for x in rows),
            保护峰差mm=max(x["保护峰差mm"] for x in rows),
        )
        if detail:
            result["分帧"] = rows
        return result

    def controls(self):
        return dict(远端骨="远端", 参数=self.spec["参数"], 影响组="作用材料", 保护组="保护材料")
