# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Joint arc plans and per-frame readouts; no scene or character discovery."""

import numpy as np

from .bend_membrane import options as strain_options
from .bend_probe import Window, faces_for
from .core import check
from .flex_arc import settings
from .flex_link import parse as read_motion
from .flex_region import parse as read_regions
from .flex_slice import Gauge
from .locks import count, label
from .pose import stamp
from .routes import number


def plan(raw):
    needed = {"名称", "关节"}
    optional = {"静帧", "对照帧", "应变", "材料误差mm", "形态预算", "检查宽度mm", "运动轨", "跨区应变"}
    check(
        type(raw) is dict and needed <= raw.keys() <= needed | optional,
        "请指定关节弧名称、关节与可选复查帧",
    )
    arcs = raw["关节"]
    check(type(arcs) is list and 1 <= len(arcs) <= 12, "需要一至十二个关节")
    specs = [settings(row) for row in arcs]
    check(len({row["名称"] for row in specs}) == len(specs), "关节名称重复")
    frames = raw.get("对照帧", [])
    check(
        type(frames) is list
        and len(frames) <= 80
        and all(type(i) is int for i in frames)
        and frames == sorted(set(frames)),
        "对照帧须递增且不重复，最多八十个",
    )
    frozen = raw.get("静帧", None)
    check(frozen is None or type(frozen) is int, "静帧请给出关节处于绑定姿势的整数帧")
    return dict(
        名称=label(raw["名称"]),
        关节=specs,
        静帧=frozen,
        对照帧=list(frames),
        应变=strain_options(raw.get("应变", {})),
        材料误差mm=number(raw.get("材料误差mm", 0.003), 1.0e-5, 0.5, "材料误差mm"),
        形态预算=count(raw.get("形态预算", 36), 1, 128, "形态预算"),
        **({"运动轨": read_motion(raw["运动轨"])} if "运动轨" in raw else {}),
        **({"跨区应变": read_regions(raw["跨区应变"])} if "跨区应变" in raw else {}),
        检查宽度mm=number(raw.get("检查宽度mm", 0.0), 0.0, 1.0e4, "检查宽度mm"),
    )


def group_names(doc):
    names = {o[k] for o in doc["关节"] for k in ("影响组", "保护组") if o[k]}
    names.update(o[k] for o in doc["关节"] if o.get("仅本骨组") for k in ("近端骨", "远端骨"))
    names.update(z[k] for z in doc.get("跨区应变", []) for k in ("影响组", "保护组") if z[k])
    return sorted(names)


def sample_frames(doc, frames):
    idle = frames.start if doc["静帧"] is None else doc["静帧"]
    show = set(doc["对照帧"] or [frames.start, (frames.start + frames.stop - 1) // 2, frames.stop - 1])
    show.add(idle)
    check(all(i in frames for i in show), "静帧或对照帧超出时间轴")
    return idle, show


class Study:
    def __init__(self, chain, doc, frames):
        self.plan = doc
        self.chain = chain
        self.sample = frames
        self.flow = []
        self.scans = []
        self.gauges = []
        self.windows = []
        self.floors = [None] * len(chain.arcs)
        for arc in chain.arcs:
            self.gauges.append(Gauge(arc, chain.reference, chain.faces))
            margin = doc["检查宽度mm"] or arc.r * 3.65
            ids = arc.ids[abs(arc.s) < margin]
            tri = faces_for(chain.faces, len(chain.reference), ids)
            self.windows.append((Window(chain.reference, tri), Window(chain.standing, tri)))

    def sample_area(self, f, q):
        for i, (_, last) in enumerate(self.windows):
            self.floors[i] = last.area_floor(q, f, self.floors[i])

    def read(self, f, p, q, poses, *, source=None):
        self.sample_area(f, q)
        displacements = []
        records = {}
        for arc, g, windows, pose in zip(
            self.chain.arcs, self.gauges, self.windows, poses, strict=True
        ):
            ix = arc.ids
            peak = float(np.linalg.norm(q[ix] - p[ix], axis=1).max())
            displacements.append([pose.angle, pose.extra, pose.gap, peak])
            if f in self.sample:
                first, last = windows
                old = g.scan(arc.pose(source) if source is not None else pose, p)
                new = g.scan(pose, q)
                before = first.read(p)
                after = last.read(q, prior=p)
                check(after["相对原姿翻面数"] == 0, "试算截面出现相对翻面")
                records[arc.opt["名称"]] = dict(原截面=old, 现截面=new, 原应变=before, 现应变=after)
        self.flow.append([f, displacements])
        if records:
            self.scans.append([f, records])

    def result(self, detail=False):
        compact = {}
        for k, row in enumerate(self.plan["关节"]):
            name = row["名称"]
            intervals = [(f, positions[k]) for f, positions in self.flow]
            angle = max(intervals, key=lambda v: abs(v[1][0]))
            peak = max(intervals, key=lambda v: v[1][3])
            samples = [(f, doc[name]["现截面"]["沿段"], doc[name]["原截面"]["沿段"])
                       for f, doc in self.scans]
            complete = [row for row in samples if row[1]["中线"] is not None]
            profile = None
            if complete:
                frame, traces, original = max(complete, key=lambda item: item[1]["中线"]["起伏mm"])
                profile = dict(时刻=frame, 有效=len(complete), 总计=len(samples),
                               中线起伏mm=traces["中线"]["起伏mm"], 同帧厚度起伏mm=traces["厚度"]["起伏mm"],
                               原中线起伏mm=original["中线"] and original["中线"]["起伏mm"],
                               原厚度起伏mm=original["厚度"] and original["厚度"]["起伏mm"])
            compact[name] = dict(
                弯角度=angle[1][0],
                弯角帧=angle[0],
                离面峰值度=max(abs(v[1]) for _, v in intervals),
                关节峰差mm=max(v[2] for _, v in intervals),
                峰移mm=peak[1][3],
                峰帧=peak[0],
                局部压缩=self.floors[k],
                沿段=profile,
                缺测=sum(doc[name][i]["缺测"] for _, doc in self.scans for i in ("原截面", "现截面")),
            )
        out = dict(
            分项=compact,
            逐帧量测=stamp(self.flow),
            对照=stamp(self.scans),
            对照帧=[i for i, _ in self.scans],
            作用点数=len(self.chain.ids),
            保护点数=int(self.chain.frozen.sum()),
            帧数=len(self.flow),
        )
        if detail:
            out.update(弯角离面中心偏差与峰移=self.flow, 量测=self.scans)
        return out
