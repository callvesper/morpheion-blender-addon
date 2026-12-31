# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Generic evaluated meshes in world mm. The caller supplies object names."""
import numpy as np
from hashlib import sha256
from mathutils.bvhtree import BVHTree
from .core import check

def array(seq, key, width=1, dtype="f"):
    a = np.empty(len(seq) * width, dtype)
    if len(a):
        seq.foreach_get(key, a)
    return a.reshape(-1, width)


def guide_owner(c, guide, key, message):
    owners = [obj for obj in c.scene.objects if obj.get(key) == guide]
    check(len(owners) == 1, message)
    return owners[0]


def point_uv(m, name):
    layer = m.uv_layers.get(name)
    check(layer is not None, "找不到 UV " + name)
    loops = array(m.loops, "vertex_index", 1, "i").ravel()
    uv = array(layer.uv, "vector", 2)
    out = np.full((len(m.vertices), 2), np.nan)
    out[loops] = uv
    check(np.isfinite(out).all(), "UV 未覆盖全部顶点")
    return out, loops, uv


def tree(m, box=None):
    v, f = m["v"], m["f"]
    if box is not None:
        lo, hi = box
        use = np.ones(len(f), bool)
        for j in range(3):
            low = v[:, j] < lo[j]
            high = v[:, j] > hi[j]
            use &= ~(low[f].all(1) | high[f].all(1))
        f = f[use]
        if not len(f):
            return None
        ids, idx = np.unique(f, return_inverse=True)
        f = idx.reshape(-1, 3)
        v = v[ids]
    return BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)


def bounds(v, pad=1):
    return v.min(0) - pad, v.max(0) + pad


def self_hits(m, bvh):
    f = m["f"]
    return sum(a < b and not set(f[a]).intersection(f[b]) for a, b in bvh.overlap(bvh))


def pair_count(a, b):
    return len(a.overlap(b)) if a is not None and b is not None else 0


def fingerprint(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


class Frame:
    def __init__(self, context, preview=False):
        self.preview = preview
        self.c = context
        self.meshes = {}
        self.extra = {}
        self.reads = 0
        self.units = 1000 * context.scene.unit_settings.scale_length
        check(self.units > 0, "单位无效")
        self.hint = None

    def obj(self, k):
        name = k
        o = self.c.scene.objects.get(name)
        check(o is not None, "场景缺少 " + name)
        return o

    def evaluated(self, k):
        o = self.obj(k)
        check(o.type == "MESH", "需要网格 " + o.name)
        return o.evaluated_get(self.c.evaluated_depsgraph_get())

    def get(self, k):
        if k not in self.meshes:
            o = self.evaluated(k)
            mat = np.array(o.matrix_world)
            m = o.data
            p = array(m.vertices, "co", 3)
            v = (p @ mat[:3, :3].T + mat[:3, 3]) * self.units
            e = array(m.edges, "vertices", 2, "i")
            f = array(m.loop_triangles, "vertices", 3, "i")
            check(len(v) > 0 and np.isfinite(v).all(), "空网格或非有限坐标 " + o.name)
            self.meshes[k] = dict(v=v, f=f, e=e, signature=fingerprint(p))
            self.reads += 1
        return self.meshes[k]

    def surface(self, k):
        """World triangles with the exterior orientation retained through reflected transforms."""
        m = self.get(k)
        transform = np.asarray(self.evaluated(k).matrix_world)[:3, :3]
        sign = np.linalg.slogdet(transform)[0]
        check(sign != 0, "测量对象存在零缩放")
        return dict(m, f=m["f"][:, ::-1]) if sign < 0 else m
