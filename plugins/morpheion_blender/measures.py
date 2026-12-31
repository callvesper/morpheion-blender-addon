# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Material landmarks, proportions, girths and part-to-part clearances."""

from contextlib import contextmanager
import numpy as np
from .core import check
from .routes import vec
from .sections import section, solid, unit
from .clearance import Tree, measure, barycentric


@contextmanager
def located(kind, label):
    try:
        yield
    except ValueError as exc:
        raise ValueError(f"{kind}「{label}」 {exc}") from exc


def name(s):
    check(type(s) is str and s.strip() == s and s.isprintable() and 1 <= len(s) <= 64, "量体名称无效")
    return s


def fields(d, required, optional=()):
    check(type(d) is dict and set(required) <= set(d) <= set(required) | set(optional), "量体字段不符")


def indexed(items, maximum=128):
    check(type(items) is dict and len(items) <= maximum, "需要按名称给出测量项目，或数量过多")
    return [(name(k), v) for k, v in items.items()]


def choice(values, options, count=None):
    check(
        type(values) is list
        and 0 < len(values) <= 256
        and (count is None or len(values) == count)
        and all(name(k) in options for k in values)
        and len(values) == len(set(values)),
        "测量引用缺失、数量不符或重复",
    )
    return values


def axis(v):
    return unit(vec(v, 3, 1.0e6, "三维方向"))


def validate(r, source, poses):
    fields(
        r,
        ["来源", "选区"],
        ["姿势", "标志", "量距", "比例", "夹角", "围量", "体量", "贴合", "静区排除", "视窗"],
    )
    check(r["来源"] == source, "量体标记属于另一配方")
    choices = choice(r.get("姿势", list(poses)), poses)
    check(
        1 <= len(indexed(r["选区"])) and any(r.get(k) for k in ("标志", "围量", "体量", "贴合", "视窗")),
        "缺少量体内容",
    )
    return choices


class Landmarks:
    def __init__(self, request, parts):
        self.locations = {}
        self.index = {}
        self.keys = {}
        for key, spec in indexed(request["选区"]):
            fields(spec, ["部件"], ["面组"])
            target = name(spec["部件"])
            check(target in parts, "选区缺少部件 " + target)
            part = parts[target]
            bounds = None
            if "面组" in spec:
                groups = part["groups"]
                allowed = choice(spec["面组"], {k for _, _, k, _ in groups})
                bounds = np.array([(lo, hi) for lo, hi, k, _ in groups if k in allowed])
            self.keys[key] = (target, bounds)
        self.parts = parts
        self.request = request
        self.problems = []
        self.trees = {}

    def selection(self, key):
        check(name(key) in self.keys, "选区不存在 " + key)
        if key not in self.index:
            part, bounds = self.keys[key]
            a = self.parts[part]
            ids = np.arange(len(a["f"]))
            if bounds is not None:
                take = np.zeros(int(a["owner"].max()) + 1, bool)
                for lo, hi in bounds:
                    check(0 <= lo < hi <= len(take), "面组与当前求值面不对应")
                    take[lo:hi] = True
                ids = ids[take[a["owner"]]]
            check(len(ids) > 0, "选区没有可用三角面")
            f = a["f"][ids]
            self.index[key] = (a["v"], f, ids, np.unique(f))
        return self.index[key]

    def landmark(self, spec):
        fields(spec, ["选区"], ["点", "点集", "极向"])
        key = name(spec["选区"])
        p, _, _, ids = self.selection(key)
        check(len(spec) == 2, "地标用单点、等权点集或方向极值")
        if "极向" in spec:
            # Directional support reselects a vertex on each pose.
            indices = [int(ids[np.argmax(p[ids] @ axis(spec["极向"]))])]
        else:
            indices = [spec["点"]] if "点" in spec else spec["点集"]
            check(
                type(indices) is list
                and 0 < len(indices) <= 65536
                and all(type(k) is int and 0 <= k < len(p) for k in indices)
                and len(set(indices)) == len(indices)
                and np.isin(indices, ids).all(),
                "标志点重复或不在选区",
            )
        point = p[indices].mean(0)
        out = dict(位置mm=point.tolist(), 点数=len(indices), 部件=self.keys[key][0])
        if len(indices) == 1:
            out["点"] = indices[0]
        return point, out

    def gate(self, key, spec, unit_key, value):
        if unit_key in spec:
            threshold = vec(spec[unit_key], 2, 1.0e12, unit_key)
            check(threshold[0] <= threshold[1], "量体范围上下限颠倒")
            if not threshold[0] <= value <= threshold[1]:
                self.problems.append(dict(项目=key, 实测=value, **{unit_key: threshold}))

    def clearance(self, key, spec):
        fields(spec, ["双方"], ["范围mm"])
        pair = choice(spec["双方"], self.keys, 2)
        if self.keys[pair[0]][0] == self.keys[pair[1]][0]:
            a, b = [self.selection(k)[3] for k in pair]
            check(not np.intersect1d(a, b, assume_unique=True).size, "同件贴合测区不能共用点")
        for loc in pair:
            if loc not in self.trees:
                p, f, _, _ = self.selection(loc)
                self.trees[loc] = Tree(p[f])
        out = measure(*[self.trees[loc] for loc in pair])
        indices = out.pop("面序")
        info = []
        for loc, j, q in zip(pair, indices, out["最近点mm"], strict=True):
            p, f, order, _ = self.selection(loc)
            row = f[j]
            tri = p[row]
            coords = barycentric(tri, q)
            check(
                min(coords) >= -1.0e-6 and np.linalg.norm(coords @ tri - q) < 1.0e-6,
                "最近点不在记录的三角面上",
            )
            part = self.keys[loc][0]
            info.append(
                dict(
                    选区=loc,
                    部件=part,
                    三角面=int(order[j]),
                    多边面=int(self.parts[part]["owner"][order[j]]),
                    点号=row.tolist(),
                    重心坐标=coords,
                )
            )
        out["定位"] = info
        self.gate(key, spec, "范围mm", out["间距mm"])
        return out

    def read(self, details=False):
        gauges = self.request
        report = {}
        for key, spec in indexed(gauges.get("标志", {}), 256):
            with located("标志", key):
                point, info = self.landmark(spec)
            self.locations[key] = point
            report.setdefault("标志", {})[key] = info
        lengths = {}
        for key, spec in indexed(gauges.get("量距", {})):
            fields(spec, ["两点"], ["方向", "范围mm"])
            a, b = [self.locations[k] for k in choice(spec["两点"], self.locations, 2)]
            value = float((b - a) @ axis(spec["方向"]) if "方向" in spec else np.linalg.norm(b - a))
            self.gate(key, spec, "范围mm", value)
            lengths[key] = value
        if lengths:
            report["量距mm"] = lengths
        for key, spec in indexed(gauges.get("比例", {})):
            fields(spec, ["两距"], ["范围"])
            a, b = [lengths[k] for k in choice(spec["两距"], lengths, 2)]
            check(abs(b) > 1.0e-9, "比例分母为零")
            self.gate(key, spec, "范围", a / b)
            report.setdefault("比例", {})[key] = a / b
        for key, spec in indexed(gauges.get("夹角", {})):
            fields(spec, ["三点"], ["范围度"])
            a, b, c = [self.locations[k] for k in choice(spec["三点"], self.locations, 3)]
            angle = float(np.degrees(np.arccos(np.clip(unit(a - b) @ unit(c - b), -1, 1))))
            self.gate(key, spec, "范围度", angle)
            report.setdefault("夹角度", {})[key] = angle
        for key, spec in indexed(gauges.get("围量", {}), 64):
            fields(spec, ["选区", "过点", "法向", "横向"], ["周长范围mm", "面积范围mm2"])
            p, f, _, _ = self.selection(spec["选区"])
            src = spec["过点"]
            if type(src) is str:
                check(src in self.locations, "截面缺少标志")
                origin = self.locations[src]
            else:
                origin = vec(src, 3, 1.0e6, "截面基点")
            with located("围量", key):
                info = section(p, f, origin, axis(spec["法向"]), axis(spec["横向"]))
            self.gate(key, spec, "周长范围mm", info["周长mm"])
            self.gate(key, spec, "面积范围mm2", info["面积mm2"])
            info["部件"] = self.keys[spec["选区"]][0]
            if not details:
                info.pop("轮廓mm")
            report.setdefault("围量", {})[key] = info
        for key, spec in indexed(gauges.get("体量", {}), 32):
            fields(spec, ["部件"], ["范围mm3"])
            part = name(spec["部件"])
            check(part in self.parts, "体量部件缺失")
            data = self.parts[part]
            with located("体量", key):
                item = solid(data["v"], data["f"])
            self.gate(key, spec, "范围mm3", item["体积mm3"])
            report.setdefault("体量", {})[key] = item
        for key, spec in indexed(gauges.get("贴合", {}), 64):
            with located("贴合", key):
                report.setdefault("贴合", {})[key] = self.clearance(key, spec)
        if "静区排除" in gauges:
            import hashlib

            proofs = {}
            for key, indices in indexed(gauges["静区排除"]):
                check(key in self.parts and type(indices) is list, "静区请列出部件及排除点号")
                points = self.parts[key]["v"]
                check(
                    all(type(i) is int and 0 <= i < len(points) for i in indices)
                    and len(set(indices)) == len(indices),
                    "静区排除点越界或重复",
                )
                mask = np.ones(len(points), bool)
                mask[indices] = False
                proofs[key] = dict(
                    点数=int(mask.sum()), 摘要=hashlib.sha256(points[mask].astype("<f8")).hexdigest()
                )
            report["静区"] = proofs
        return report, self.problems
