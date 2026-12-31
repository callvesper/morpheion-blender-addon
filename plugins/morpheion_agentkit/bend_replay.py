# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Commit only after reading the evaluated mesh back on the same integer samples."""

from math import ceil

import numpy as np

from . import bend_keys
from .bend import selected
from .bend_pack import Chain, compress, lengths
from .bend_probe import Window, faces_for, probe
from .bend_scene import OWNER, Surface
from .continuity import intersection_segment
from .core import check
from .live import fingerprint, tree
from .pose import stamp
from .routes import canonical, number


class Contact:
    """Test triangles touching corrected points against the full mesh, skipping shared corners."""

    def __init__(self, tri, n, ids):
        self.tri = tri
        mask = np.zeros(n, bool)
        mask[ids] = True
        self.affected = mask[tri].any(1)

    def find(self, v):
        tri = self.tri
        active = np.flatnonzero(self.affected)
        result = []
        # Split on the long axis to limit overlapping candidate lists.
        axis = int(np.ptp(v, axis=0).argmax())
        heights = v[:, axis][tri]
        lo, hi = heights.min(1), heights.max(1)
        order = active[np.argsort(lo[active])]
        for group in np.array_split(order, max(1, ceil(len(active) / 10000))):
            other = np.flatnonzero((hi >= lo[group].min()) & (lo <= hi[group].max()))

            def build(ids):
                points, faces = np.unique(tri[ids], return_inverse=True)
                return tree(dict(v=v[points], f=faces.reshape(-1, 3)))

            hit = np.array(build(group).overlap(build(other)), np.int64).reshape(-1, 2)
            a = group[hit[:, 0]]
            b = other[hit[:, 1]]
            keep = (~self.affected[b]) | (a < b)
            for k in range(3):
                keep &= ~(tri[a, k, None] == tri[b]).any(1)
            for i, j in zip(a[keep], b[keep]):
                line = intersection_segment(v[tri[i]], v[tri[j]])
                if line is not None:
                    result.append([int(i), int(j)])
                    if len(result) >= 8:
                        return result
        return result


class Replay:
    """Retain the target at movable points and a bit-exact signature everywhere else."""

    def __init__(self, surface, ids):
        self.src = s = surface
        self.ids = selected(ids, len(s.rest))
        self.frozen = np.ones(len(s.rest), bool)
        self.frozen[self.ids] = False
        self.timeline = []
        check(len(self.ids) * len(s.frames) <= 50_000_000, "逐帧修正区超过容量，请缩小范围")
        self.window = Window(s.rest, faces_for(s.tri, len(s.rest), self.ids))
        self.contact = Contact(s.tri, len(s.rest), self.ids)
        self.peak = 0.0
        self.rows = []

    def keep(self, frame, points, transforms, delta):
        check(self.src.frames[len(self.timeline)] == frame, "采样帧号不连续")
        target = points[self.ids] + delta
        check(target.shape == (len(self.ids), 3) and np.isfinite(target).all(), "目标点无效")
        self.timeline.append(
            (
                target.astype("f"),
                points[self.ids].astype("f"),
                fingerprint(points[self.frozen]),
                fingerprint(np.array(list(transforms.values()))),
            )
        )

    def commit(self, layers, settings, *, budget=0.012, extra=(), audit=None):
        s = self.src
        bound = number(budget, 0.0001, 1.0, "世界误差mm")
        check(
            len(self.timeline) == len(s.frames)
            and len(self.rows) == 0
            and "压缩登记" not in s.obj
            and s.signature(s.capture()) == s.initial,
            "缺采样、已写入或姿势已变",
        )
        check(all(np.isin(x.ids, self.ids).all() for x in layers), "形态超出保护区")
        p = dict(调用方=OWNER, 附加组=list(extra), 绑定=s.binding, 旧记录=s.log.old, 参数=settings)

        def inspect():
            for i, frame in enumerate(s.frames):
                s.scene.frame_set(frame)
                live = s.capture()
                q, t = live
                current = s.signature(live)
                ref, prior, protected, matrix = self.timeline[i]
                check(
                    protected == fingerprint(q[self.frozen]) and matrix == current[1],
                    f"第 {frame} 帧保护点或骨架变化",
                )
                err = lengths(q[self.ids] - ref).max()
                self.peak = max(self.peak, float(err))
                check(err <= bound, f"第 {frame} 帧实际回装偏差 {err:.6f} mm")
                original = q.copy()
                original[self.ids] = prior
                check(
                    self.window.read(q, prior=original)["相对原姿翻面数"] == 0,
                    f"第 {frame} 帧修正区出现相对翻面",
                )
                contact = (
                    self.contact
                    if np.array_equal(s.tri, s.live_tri)
                    else Contact(s.live_tri, len(q), self.ids)
                )
                hits = contact.find(q)
                check(not hits, f"第 {frame} 帧关节与网格相穿，面号 {hits}")
                s.log.read(frame, target=True, points=q)
                self.rows.append(current)
                if audit:
                    audit(frame, q, t)

        item = bend_keys.install(s.c, s.obj, layers, p, audit=inspect)
        try:
            p.update(回放=stamp(self.rows))
            s.log.write()
            keys = tuple(s.log.old)
            s.obj["压缩登记"] = stamp({k: s.obj[k] for k in keys})
            item["核对"] = bend_keys.seal(s.obj, item)
            s.obj[bend_keys.ATTR] = canonical(item)
            bend_keys.verify(s.obj, frame=s.tick)
        except BaseException:
            bend_keys.remove(
                s.obj,
                item["原键数"],
                item["原动画"],
                item["原活动"],
                s.obj.data.shape_keys.animation_data.action,
            )
            for k, v in s.log.old.items():
                s.obj[k] = v
            if "压缩登记" in s.obj:
                del s.obj["压缩登记"]
            s.scene.frame_set(s.tick)
            raise
        return dict(回装峰差mm=self.peak, 逐帧摘要=p["回放"], 保护点数=int(self.frozen.sum()), 涉及相穿对=0)


def evaluate(c, patches, *, install=False, tolerance=0.003, budget=64, detail=False, strain=None):
    check(
        type(patches) is list and 1 <= len(patches) <= 32 and all(type(x) is dict for x in patches),
        "请选择 1 至 32 个关节",
    )
    groups = sorted({x[k] for k in ("影响组", "保护组") for x in patches if x.get(k)})
    s = Surface(c, extra=groups)
    bend_keys.ready(s.obj)
    fields = [s.patch(x) for x in patches]
    chain = Chain(fields, s.names, s.weights, surface=(s.rest, s.tri), strain=strain)
    tape = Replay(s, chain.ids)
    part_faces = [faces_for(s.tri, len(s.rest), x.ids) for x, _, _ in fields]
    window = Window(s.rest, faces_for(s.tri, len(s.rest), chain.ids))
    moves = []
    result = []
    for frame, v, trans in s.before():
        d, local, angles = chain.solve(v, trans)
        q = v.copy()
        q[chain.ids] += d
        current = window.read(q, prior=v)
        before = window.read(v)
        sites = []
        for (patch, prox, far), faces in zip(fields, part_faces, strict=True):

            def cut(data):
                return probe(s.rest, data, faces, patch, trans[prox], trans[far], [0.0])["截面"][0]

            try:
                site = dict(原姿=cut(v), 修正=cut(q))
            except ValueError as exc:
                site = dict(缺测=str(exc))
            sites.append(dict(远端骨=far, **site))
        row = dict(
            帧=frame,
            弯角度=angles,
            截面=sites,
            原姿=before,
            修正=current,
            最大移动mm=float(lengths(d).max()),
        )
        result.append(row)
        if install:
            check(current["相对原姿翻面数"] == 0, f"第 {frame} 帧出现相对翻面")
            tape.keep(frame, v, trans, d)
        moves.append(local.astype("f"))
    layer = compress("受压", chain.ids, np.asarray(moves), tolerance, budget)
    worst = min(result, key=lambda x: x["原姿"]["最短主伸缩"][0])
    extremes = [max(x[k]["最长主伸缩"][0] for x in result) for k in ("原姿", "修正")]
    summary = dict(
        全段最长主伸缩=extremes,
        帧数=len(s.frames),
        关节数=len(fields),
        材料=layer.summary(),
        受压最重=worst,
        截面缺测数=sum("缺测" in x for row in result for x in row["截面"]),
        相对翻面总数=sum(row["修正"]["相对原姿翻面数"] for row in result),
        最大移动mm=max(x["最大移动mm"] for x in result),
    )
    if detail:
        summary["分帧"] = result
    if install:
        summary.update(
            tape.commit([layer], dict(关节=patches, 应变=strain), budget=tolerance + 0.002, extra=groups)
        )
    return summary
