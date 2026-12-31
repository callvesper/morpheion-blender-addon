# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read signed sagittal excursions, lateral drift and centre separation from a stated chain.

The primary rotation is the angle of a transformed distal direction in the
parent's specified flexion plane. Reference events are annotations, not limits.
"""

import numpy as np

from .bend import matrix
from .core import check
from .flex_arc import basis
from .locks import label
from .pose import stamp
from .routes import number, vec


def parse(raw):
    check(
        type(raw) is dict and {"名称", "链"} <= raw.keys() <= {"名称", "链", "事件"},
        "请指定关节链名称和跟踪关节",
    )
    seq = raw["链"]
    check(type(seq) is list and 1 <= len(seq) <= 24, "一次可量一至二十四个关节")
    points = {}
    for item in seq:
        check(
            type(item) is dict and set(item) == {"名称", "近端骨", "远端骨", "中心mm", "骨向", "弯向"},
            "跟踪需要近远端骨、关节中心、参考骨向和正弯向",
        )
        name = label(item["名称"])
        a, b = label(item["近端骨"]), label(item["远端骨"])
        check(a != b and name not in points, "关节名称重复或近远端同骨")
        d = basis(vec(item["骨向"], 3, 1.0e5, "骨向"), vec(item["弯向"], 3, 1.0e5, "弯向"))
        c = np.asarray(vec(item["中心mm"], 3, 1.0e5, "中心mm"))
        points[name] = (a, b, c, d)
    events = raw.get("事件", [])
    check(type(events) is list and len(events) <= 256, "事件最多二百五十六个")
    for event in events:
        check(
            type(event) is dict
            and {"名称", "帧"} <= event.keys() <= {"名称", "帧", "来源", "对照度"}
            and type(event["帧"]) is int,
            "事件请指定名称和帧号",
        )
        label(event["名称"])
        if "对照度" in event:
            check(
                type(event.get("来源")) is str
                and 1 <= len(event["来源"]) <= 512
                and event["来源"].strip()
                and type(event["对照度"]) is dict
                and event["对照度"]
                and event["对照度"].keys() <= points.keys(),
                "角度对照要有来源，并只列出跟踪中的关节",
            )
            for n, v in event["对照度"].items():
                number(v, -180.0, 180.0, n)
        else:
            check("来源" not in event, "来源需与对照度同时提供")
    return points, events


class Tracker:
    def __init__(self, raw, fps):
        self.name = label(raw["名称"]) if type(raw) is dict and "名称" in raw else ""
        self.parts, self.events = parse(raw)
        self.fps = number(fps, 0.1, 1000.0, "每秒帧数")
        self.doc = stamp(raw)
        self.series = {}

    def record(self, frame, transforms):
        t = number(frame, -1.0e6, 1.0e6, "时刻")
        check(not self.series or t > next(reversed(self.series)), "采样时刻应严格递增")
        row = {}
        for name, (a, b, c, d) in self.parts.items():
            check(a in transforms and b in transforms, "跟踪骨不存在 " + name)
            p, q = matrix(transforms[a]), matrix(transforms[b])
            pc = p[:3, :3] @ c + p[:3, 3]
            qc = q[:3, :3] @ c + q[:3, 3]
            relative = d.T @ p[:3, :3].T @ q[:3, :3] @ d
            end = -relative[:, 2]
            check(np.hypot(*end[1:]) > 1.0e-5, "远端骨垂直于测量平面，角度缺测 " + name)
            theta = float(np.degrees(np.arctan2(end[1], -end[2])))
            out = float(np.degrees(np.arcsin(np.clip(end[0], -1.0, 1.0))))
            offset = (q[:3, :3] @ d).T @ (qc - pc)
            row[name] = dict(
                屈伸度=theta,
                轴旋度=float(np.degrees(np.arctan2(-relative[0, 1], relative[0, 0]))),
                外弧滑移mm=float(-offset[1]),
                横滑mm=float(offset[0]),
                近端mm=pc.tolist(),
                远端mm=qc.tolist(),
                离面度=out,
                中心偏离mm=float(np.linalg.norm(pc - qc)),
                中心mm=((pc + qc) * 0.5).tolist(),
            )
        self.series[t] = row
        return row

    def result(self, detail=True):
        check(self.series, "没有关节样本")
        event_rows = []
        for event in self.events:
            t = event["帧"]
            check(t in self.series, "事件帧未采样")
            row = self.series[t]
            base = dict(event, 实测=row)
            if "对照度" in event:
                base["实测减对照度"] = {k: row[k]["屈伸度"] - v for k, v in event["对照度"].items()}
            event_rows.append(base)
        overview = {}
        times = np.array(list(self.series))
        for name in self.parts:
            rows = [v[name] for v in self.series.values()]
            data = np.array([x["屈伸度"] for x in rows])
            turn = np.degrees(np.unwrap(np.radians(data)))
            high = int(abs(turn).argmax())
            changes = np.diff(turn) / np.diff(times) * self.fps
            travel = np.linalg.norm(np.diff([x["中心mm"] for x in rows], axis=0), axis=1)
            k = int(abs(changes).argmax()) if len(changes) else 0
            overview[name] = dict(
                弯角峰值度=float(turn[high]),
                所在帧=float(times[high]),
                离面峰值度=max(abs(x["离面度"]) for x in rows),
                中心偏离峰值mm=max(x["中心偏离mm"] for x in rows),
                轴旋峰值度=max(abs(x["轴旋度"]) for x in rows),
                外弧滑移峰值mm=max(abs(x["外弧滑移mm"]) for x in rows),
                中心路程mm=float(travel.sum()),
                峰角速度度每秒=float(abs(changes[k])) if len(changes) else 0.0,
                峰速区间=times[k : k + 2].tolist(),
            )
        sample = [[t, row] for t, row in self.series.items()]
        result = dict(
            名称=self.name,
            输入=self.doc,
            汇总=overview,
            事件=event_rows,
            采样数=len(times),
            每秒帧数=self.fps,
            轨迹=stamp(sample),
        )
        if detail:
            result["逐帧"] = sample
        return result
