# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Per-frame collision candidates on explicitly supplied evaluated meshes, in world units."""

import numpy as np

from .core import check
from .lock_guard import evaluated, tree


class Shell:
    """The caller owns the arrays and keeps them unchanged for the duration of this sample."""

    def __init__(self, points, tri, group=None):
        p = np.asarray(points, float)
        f = np.asarray(tri)
        check(
            p.ndim == 2
            and p.shape[1] == 3
            and len(p)
            and np.isfinite(p).all()
            and f.ndim == 2
            and f.shape[1] == 3
            and len(f)
            and np.issubdtype(f.dtype, np.integer)
            and f.min() >= 0
            and f.max() < len(p),
            "碰撞需要有限点列和有效三角面",
        )
        self.p, self.f = p, f
        self.low, self.high = p.min(0), p.max(0)
        self.nodes = None
        self.ids = None
        self.group = group
        if group is not None:
            self.names = list(group.parts)
            self.ends = np.cumsum([x.triangles for x in group.parts.values()])
            check(len(p) == group.n and len(f) == self.ends[-1], "饰组求值拓扑不同")
            first = np.fromiter((s.start for s in group.spans.values()), int)
            last = np.fromiter((s.stop for s in group.spans.values()), int)
            start = np.r_[0, self.ends[:-1]]
            check(
                np.array_equal(np.minimum.reduceat(f.min(1), start), first)
                and np.array_equal(np.maximum.reduceat(f.max(1), start) + 1, last),
                "饰件或点面顺序变化",
            )

    def part(self, face):
        return self.names[int(np.searchsorted(self.ends, face, side="right"))] if self.group else None

    def overlaps(self, low, high):
        return bool(np.all(self.high >= low) and np.all(self.low <= high))

    def build(self):
        if self.nodes is None:
            self.nodes = tree(self.p, self.f)
        return self.nodes

    def crop(self, low, high):
        # A triangle cannot overlap if all three vertices are on one exterior side.
        key = ((self.p < low).astype(np.uint8) + 2 * (self.p > high).astype(np.uint8)) @ np.array(
            [1, 4, 16], np.uint8
        )
        code = key[self.f]
        mask = np.flatnonzero((code[:, 0] & code[:, 1] & code[:, 2]) == 0)
        if not len(mask):
            return None, None
        if len(mask) > 0.4 * len(self.f):
            return self.build(), None
        selection, inv = np.unique(self.f[mask], return_inverse=True)
        return tree(self.p[selection], inv.reshape(-1, 3)), mask

    def query(self, other, *, crop=True):
        if not self.overlaps(other.low, other.high):
            return []
        a = b = None
        ia = ib = None
        if crop and len(self.f) >= 12000 and self.nodes is None:
            a, ia = self.crop(other.low, other.high)
            if a is None:
                return []
        if crop and len(other.f) >= 12000 and other.nodes is None:
            b, ib = other.crop(self.low, self.high)
            if b is None:
                return []
        hits = (a if a is not None else self.build()).overlap(b if b is not None else other.build())
        if not hits:
            return []
        if ia is None and ib is None:
            return hits
        return [(int(ia[i]) if ia is not None else i, int(ib[j]) if ib is not None else j) for i, j in hits]

    def report(self, other, *, crop=True, limit=12):
        hits = self.query(other, crop=crop)
        if not hits:
            return None
        data = {}
        for i, j in hits:
            key = (self.part(i), other.part(j))
            if key not in data:
                left, right = key
                data[key] = dict(
                    本件=left,
                    对件=right,
                    三角形对=[i, j],
                    本面中心mm=self.p[self.f[i]].mean(0).tolist(),
                    候选对=0,
                )
            data[key]["候选对"] += 1
        rows = sorted(data.values(), key=lambda item: (-item["候选对"], item["三角形对"]))
        return dict(候选对=len(hits), 涉及组合=len(rows), 位置=rows if limit is None else rows[:limit])


def sample(c, obj, group=None):
    dg = c.evaluated_depsgraph_get()
    return Shell(*evaluated(obj, dg, c.scene.unit_settings.scale_length * 1000.0), group)


def compare(c, obj, group, other, begin, end, half=False):
    """Collect locations for the first and worst samples, including half steps if requested."""
    check(
        type(begin) is int
        and type(end) is int
        and begin <= end
        and type(half) is bool
        and 1 <= (end - begin) * (1 + int(half)) + 1 <= 1200,
        "区间应有 1–1200 个时刻",
    )
    check(obj != other and obj.type == other.type == "MESH" and c.mode == "OBJECT", "请选择两个不同的网格")
    scene = c.scene
    old = (scene.frame_current, scene.frame_subframe)
    first = worst = None
    count = 0
    multiple = 1 + int(half)
    try:
        for i in range(multiple * begin, multiple * end + 1):
            frame, j = divmod(i, multiple)
            scene.frame_set(frame, subframe=j * 0.5)
            findings = sample(c, obj, group).report(sample(c, other))
            if findings is not None:
                count += 1
                if first is None:
                    first = dict(findings, 帧=i / multiple)
                if worst is None or worst["候选对"] < findings["候选对"]:
                    worst = dict(findings, 帧=i / multiple)
    finally:
        scene.frame_set(old[0], subframe=old[1])
    check((scene.frame_current, scene.frame_subframe) == old, "检查后没有回到原时刻")
    return dict(
        采样数=(end - begin) * multiple + 1, 检出时刻数=count, 首次=first, 候选最多=worst, 回位=True
    )
