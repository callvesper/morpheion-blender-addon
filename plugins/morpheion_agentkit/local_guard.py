# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Same-topology local edit checks on the original polygons, in millimetres.

Vertex IDs are the contract. A changing quad diagonal is not a topology event.
"""

from .activity import measured
import numpy as np
from .core import check, corner_order, edge_key, edge_runs

LIMITS = {
    "邻环位移": 0.05,
    "区外位移": 0.001,
    "保护位移": 0.001,
    "最小响应": 0.001,
    "伸缩百分比": 35.0,
    "陡折角": 45.0,
    "新增角": 20.0,
    "法线转角": 90.0,
}
ZONES = ("内部", "接边", "邻环", "区外")


def thresholds(overrides):
    check(type(overrides) is dict and overrides.keys() <= LIMITS.keys(), "未知保护阈值")
    out = {**LIMITS, **overrides}
    for k, x in out.items():
        check(
            type(x) in (int, float) and np.isfinite(float(x)) and x >= 0,
            "阈值应为有限非负数 " + k,
        )
    check(out["最小响应"] > 0, "最小响应必须大于零")
    check(
        all(0 < out[k] <= 180 for k in ("陡折角", "新增角", "法线转角")), "角度须在 0–180 度内"
    )
    return out


def indices(values, n, optional=False):
    a = np.asarray(values)
    check(a.ndim == 1 and (a.size or optional), "点号列表不能为空")
    if a.size:
        check(
            a.dtype.kind in "iu"
            and a.min() >= 0
            and a.max() < n
            and np.unique(a).size == a.size,
            "点号越界或重复",
        )
    return a.astype(np.int64)


def xyz(a, n):
    p = np.asarray(a)
    check(
        p.shape == (n, 3) and p.dtype.kind in "fiu" and np.isfinite(p).all(),
        "顶点数量或坐标异常",
    )
    return p.astype(float, copy=False)


def angle(x, y):
    return np.degrees(np.arccos(np.einsum("ij,ij->i", x, y).clip(-1.0, 1.0)))


def world_corners(normals, transform):
    """World normals for row vectors. Preserve missing/degenerate corners as zero."""
    a = np.asarray(transform, dtype=float)[:3, :3]
    check(np.isfinite(a).all() and a.shape == (3, 3), "无效法线变换")
    try:
        n = np.asarray(normals, dtype=float) @ np.linalg.inv(a)
    except np.linalg.LinAlgError:
        raise ValueError("缩放退化，无法变换分角法线") from None
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-14)


def band(lo, hi, ring):
    return np.where(hi == 0, 0, np.where(lo == 0, 1, np.where(lo <= ring, 2, 3)))


class Protection:
    def __init__(self, count, loops, sizes, target, locked=(), rings=2, limits=None, folds=()):
        self.n = count
        self.rules = thresholds({} if limits is None else limits)
        check(type(rings) is int and 1 <= rings <= 64, "邻环应为 1 至 64 的整数")
        self.rings = rings
        l, s = np.asarray(loops), np.asarray(sizes)
        check(
            l.ndim == s.ndim == 1
            and l.dtype.kind in "iu"
            and s.dtype.kind in "iu"
            and len(s) > 0
            and s.min() >= 3
            and s.sum() == len(l)
            and l.min() >= 0
            and l.max() < count,
            "非法多边形拓扑",
        )
        self.l = l = l.astype(np.int64)
        self.s = s = s.astype(np.int64)
        self.start, self.next = first, nxt = corner_order(s)
        self.face = face = np.repeat(np.arange(len(s)), s)
        a, b = l, l[nxt]
        check((a != b).all() and len(np.unique(face * count + a)) == len(a), "面内点号重复")
        order, start, degree = edge_runs(edge_key(a, b, count))
        self.edges = edges = np.stack([a[order[start]], b[order[start]]], axis=1)
        self.degree = degree
        # Faces meeting at one edge, indexed in the original polygon soup.
        self.side = np.stack([face[order[start]], face[order[start + degree - 1]]], axis=1)
        self.invalid = (degree > 2) | (
            (degree == 2) & (a[order[start]] == a[order[start + degree - 1]])
        )
        # Include the third or later incident polygon in the non-manifold check.
        self.bad_faces = np.unique(face[order[np.repeat(self.invalid, degree)]])
        self.target = indices(target, count)
        self.locked = indices(locked, count, True)
        self.folds = indices(folds, count, True)
        check(
            len(self.folds) < len(self.target) and np.isin(self.folds, self.target).all(),
            "内褶点必须是目标区的真子集",
        )
        fold_points = np.zeros(count, bool)
        fold_points[self.folds] = True
        self.fold_face = np.logical_and.reduceat(fold_points[l], first)
        check(not len(self.folds) or self.fold_face.any(), "指定内褶没有完整多边形")
        check(
            len(self.target) < count and not np.intersect1d(self.target, self.locked).size,
            "目标覆盖全体或与保护重叠",
        )
        distance = np.full(count, rings + 1, dtype=np.int32)
        distance[self.target] = 0
        check(np.isin(self.target, np.unique(l)).all(), "目标含孤立点")
        for j in range(rings):
            touch = edges[np.any(distance[edges] == j, axis=1)].ravel()
            distance[touch] = np.minimum(distance[touch], j + 1)
        self.distance = distance
        self.parts = dict(
            目标=self.target,
            邻环=np.flatnonzero((distance > 0) & (distance <= rings)),
            区外=np.flatnonzero(distance > rings),
            保护=self.locked,
        )
        fmin = np.minimum.reduceat(distance[l], first)
        fmax = np.maximum.reduceat(distance[l], first)
        self.zones = band(fmin, fmax, rings)
        self.edge_zones = band(distance[edges].min(1), distance[edges].max(1), rings)
        self.fold_zones = band(fmin[self.side].min(1), fmax[self.side].max(1), rings)
        self.shared = (degree == 2) & ~self.invalid

    def normals(self, v, ids):
        if not len(ids):
            return np.empty((0, 3)), np.empty(0, bool)
        s = self.s[ids]
        starts = self.start[ids]
        index = np.r_[0, np.cumsum(s)[:-1]]
        use = np.arange(int(s.sum())) + np.repeat(starts - index, s)
        center = np.repeat(v[self.l[starts]], s, axis=0)
        x = v[self.l[use]] - center
        y = v[self.l[self.next[use]]] - center
        N = np.add.reduceat(np.cross(x, y), index, axis=0)
        size = np.linalg.norm(N, axis=1)
        ok = size > 1.0e-10
        N[ok] /= size[ok, None]
        return N, ok

    @staticmethod
    def peak(vals, ids, **more):
        if len(vals) == 0:
            return None
        j = int(np.argmax(vals))
        return dict(
            值=float(vals[j]),
            点号=np.atleast_1d(ids[j]).tolist(),
            **{k: np.asarray(v[j]).tolist() for k, v in more.items()},
        )

    def shading(self, before, after):
        """Read both ends of each polygon side independently, including sharp edges.

        Geometry alone cannot detect a change confined to a shading weight mask.
        Never average across the two sides of a marked seam.
        """
        a, b = (xyz(x, len(self.l)) for x in (before, after))
        an, bn = (np.linalg.norm(x, axis=1) for x in (a, b))
        ok = (an > 1e-10) & (bn > 1e-10)
        valid = ok & ok[self.next]
        a = a / np.maximum(an[:, None], 1e-10)
        b = b / np.maximum(bn[:, None], 1e-10)
        moved = angle(a, b)
        x, y = angle(a, a[self.next]), angle(b, b[self.next])
        inc = np.maximum(y - x, 0.)
        z = self.distance[self.l]
        sector = band(np.minimum(z, z[self.next]), np.maximum(z, z[self.next]), self.rings)
        rows = {}
        for j, label in enumerate(ZONES):
            use = (sector == j) & valid
            idx = np.flatnonzero(use)
            edge = np.column_stack((self.l[idx], self.l[self.next[idx]]))
            rows[label] = dict(
                有效面边=len(idx),
                缺测面边=int(np.sum((sector == j) & ~valid)),
                转角峰=self.peak(y[idx], edge, 面号=self.face[idx], 前=x[idx], 后=y[idx]),
                新增峰=self.peak(inc[idx], edge, 面号=self.face[idx], 前=x[idx], 后=y[idx]),
            )
        return dict(
            区域=rows,
            有效面角=int(ok.sum()),
            缺测面角=int((~ok).sum()),
            改向峰=self.peak(moved[ok], self.l[ok], 面号=self.face[ok]),
        )

    @measured
    def evaluate(self, before, after, *, na=None, nb=None):
        a, b = xyz(before, self.n), xyz(after, self.n)
        delta = np.linalg.norm(b - a, axis=1)
        check(np.isfinite(delta).all(), "位移无效")
        rules = self.rules
        report = dict(区域={}, 几何={}, 拦截=[], 提示=[])
        check((na is None) == (nb is None), "前后分角法线需要成对提供")
        if na is not None:
            report["着色"] = self.shading(na, nb)

        def issue(k, zone, mask, values, ids, advisory=False, **details):
            if not mask.any():
                return
            peak = self.peak(
                values[mask], ids[mask], **{n: v[mask] for n, v in details.items()}
            )
            record = dict(检查=k, 区域=zone, 数量=int(mask.sum()), 峰值=peak)
            report["提示" if advisory else "拦截"].append(record)

        for name, ids in self.parts.items():
            d = delta[ids]
            report["区域"][name] = dict(
                点数=len(ids),
                位移峰=self.peak(d, ids),
                响应点=int((d >= rules["最小响应"]).sum()),
            )
            if name != "目标":
                issue("位移", name, d > rules[name + "位移"], d, ids)
        moved = delta > 0
        face_move = np.logical_or.reduceat(moved[self.l], self.start)
        # Include the unchanged neighbour of any moved polygon in a fold calculation.
        for f in self.bad_faces:
            if face_move[f]:
                report["拦截"].append(
                    dict(
                        区域=ZONES[self.zones[f]],
                        检查="非流形或面向不一致",
                        数量=1,
                        峰值=dict(值=1.0, 面号=int(f), 点号=[int(self.l[self.start[f]])]),
                    )
                )
                break
        edge_move = moved[self.edges].any(1)
        fold_move = face_move[self.side].any(1)
        edge_ids = np.flatnonzero(edge_move)
        joint_ids = np.flatnonzero(fold_move & self.shared)
        faces = np.flatnonzero(face_move)
        active = np.unique(np.r_[faces, self.side[joint_ids].ravel()])
        face_map = np.full(len(face_move), -1, int)
        face_map[active] = np.arange(len(active))
        loc = face_map[faces]
        n0, valid0 = self.normals(a, active)
        n1, valid1 = self.normals(b, active)
        normal = angle(n0[loc], n1[loc])
        usable = valid0[loc] & valid1[loc]
        e = self.edges[edge_ids]
        len0 = np.linalg.norm(a[e[:, 0]] - a[e[:, 1]], axis=1)
        len1 = np.linalg.norm(b[e[:, 0]] - b[e[:, 1]], axis=1)
        change = np.abs(len1 - len0) / np.maximum(len0, 1.0e-9) * 100
        before_bad = len0 <= 1.0e-9
        both = face_map[self.side[joint_ids]]
        ok = (valid0[both] & valid1[both]).all(1)
        joint_ids = joint_ids[ok]
        f0, f1 = both[ok].T
        x, y = angle(n0[f0], n0[f1]), angle(n1[f0], n1[f1])
        increase = np.maximum(y - x, 0.0)
        for z, zone in enumerate(ZONES):
            fz = self.zones[faces] == z
            ez = self.edge_zones[edge_ids] == z
            hz = self.fold_zones[joint_ids] == z
            normal_set = usable & fz
            degenerate = (~valid1[loc]) & fz
            points = self.l[self.start[faces]]
            issue("退化面", zone, degenerate, np.ones(len(faces)), points, 面号=faces)
            issue(
                "基面已退化", zone, (~valid0[loc]) & fz, np.ones(len(faces)), points, 面号=faces
            )
            issue("零长边", zone, ez & (before_bad | (len1 <= 1.0e-9)), np.ones(len(e)), e)
            issue(
                "法线转角",
                zone,
                normal_set & ~self.fold_face[faces] & (normal >= rules["法线转角"]),
                normal,
                points,
                面号=faces,
            )
            issue(
                "内褶法线转角",
                zone,
                normal_set & self.fold_face[faces] & (normal >= rules["法线转角"]),
                normal,
                points,
                True,
                面号=faces,
            )
            issue(
                "伸缩百分比",
                zone,
                ez & ~before_bad & (change > rules["伸缩百分比"]),
                change,
                e,
                z == 0,
                前=len0,
                后=len1,
            )
            issue(
                "新增陡折",
                zone,
                hz & (y >= rules["陡折角"]) & (increase >= rules["新增角"]),
                increase,
                self.edges[joint_ids],
                z == 0,
                前=x,
                后=y,
            )
            report["几何"][zone] = dict(
                变动面=int(fz.sum()),
                变动边=int(ez.sum()),
                复测共边=int(hz.sum()),
                转角峰=self.peak(
                    normal[normal_set], points[normal_set], 面号=faces[normal_set]
                ),
                伸缩峰=self.peak(change[ez], e[ez], 前=len0[ez], 后=len1[ez]),
                新增折角峰=self.peak(
                    increase[hz], self.edges[joint_ids[hz]], 前=x[hz], 后=y[hz]
                ),
            )
        for issue_data in report["拦截"] + report["提示"]:
            peak = issue_data["峰值"]
            if "面号" in peak:
                fid = peak["面号"]
                peak["点号"] = self.l[self.start[fid] : self.start[fid] + self.s[fid]].tolist()
                if issue_data["检查"] in ("法线转角", "内褶法线转角"):
                    # A folded source may turn by nearly 180 degrees during a
                    # repair. Keep the guard intact and show the adjacent faces.
                    near = ((self.side == fid).any(1)) & self.shared
                    other = self.side[near].sum(1) - fid
                    ids = np.r_[fid, other]
                    p, vp = self.normals(a, ids)
                    q, vq = self.normals(b, ids)
                    peak["共边邻面"] = [
                        dict(
                            面号=int(face),
                            前度=float(angle(p[:1], p[j:j+1])[0]),
                            后度=float(angle(q[:1], q[j:j+1])[0]),
                        )
                        for j, face in enumerate(other, 1) if vp[j] and vq[j]
                    ]
            peak.update(原坐标=a[peak["点号"]].tolist(), 新坐标=b[peak["点号"]].tolist())
        for part in report["区域"].values():
            peak = part["位移峰"]
            if peak:
                peak.update(原坐标=a[peak["点号"]].tolist(), 新坐标=b[peak["点号"]].tolist())
        return report
