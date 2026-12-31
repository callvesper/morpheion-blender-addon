# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Straight radial sections on unfolded triangles. All distances use physical millimetres."""

from collections import Counter
import math
import numpy as np

from .core import check
from .landform import MIN_SAMPLES, MAX_SAMPLES, quadratic

RAYS = 24
# A section may pass a sharp bend, but must not continue down a returning sheet.
BACK_LIMIT = -0.5
BEND_DEG = 30.0
MAX_STEPS = 512


class Surface:
    """For each oriented exit edge, prepare the next vertex reflected across it."""

    def __init__(self, patch):
        self.patch = patch
        self.p = p = patch.p
        self.f = f = patch.f
        self.size = len(p)
        a, b, c = p[f].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-25)
        x, y, z = f.ravel().astype(np.int64), f[:, [1, 2, 0]].ravel(), f[:, [2, 0, 1]].ravel()
        self.next = (np.arange(len(x)) // 3) * 3 + np.tile([1, 2, 0], len(f))
        self.prev = self.next[self.next]
        # Reversed half-edges are the ONLY way to reach a neighbour.
        ids = x * self.size + y
        order = ids.argsort()
        other = y.astype(np.int64) * self.size + x
        twin = order[np.minimum(np.searchsorted(ids[order], other), len(ids) - 1)]
        border = ids[twin] != other
        e = p[y] - p[x]
        v = p[z[twin]] - p[x]
        l2 = np.einsum("ij,ij->i", e, e)
        along = np.einsum("ij,ij->i", v, e) / np.maximum(l2, 1e-25)
        height = np.linalg.norm(np.cross(e, v), axis=1) / np.maximum(l2, 1e-25)
        self.twin = np.where(border, -1, twin)
        self.along = along
        self.height = height
        self.edge_vertices = np.column_stack((x, y))
        off = x.argsort(kind="stable")
        first = np.r_[0, np.cumsum(np.bincount(x, minlength=self.size))]
        self.arcs = off
        self.offset = first
        self.length = np.sqrt(l2)
        self.angle = np.arctan2(
            np.linalg.norm(np.cross(e, p[z] - p[x]), axis=1), np.einsum("ij,ij->i", e, p[z] - p[x])
        )

    def rays(self, j, reference):
        """Keep the same material zero direction on both meshes, including a split edge."""
        half = self.arcs[self.offset[j] : self.offset[j + 1]]
        check(len(half) >= 3 and not self.patch.bad[j], "测站触边或退化")
        # Rotate about the start vertex in true face order, not sorted vertex numbers.
        v = self.p[self.f.ravel()[self.next[half]]] - self.p[j]
        start = int(half[np.argmax(v @ reference / self.length[half])])
        ring = []
        h = start
        while h not in ring:
            ring.append(h)
            h = int(self.twin[self.prev[h]])
            check(h >= 0, "测站扇面有开口")
        check(h == start and len(ring) == len(half), "测站扇面不连续")
        ends = np.cumsum(self.angle[ring])
        total = ends[-1]
        check(1.5 * math.pi <= total <= 2.5 * math.pi, "测站角亏过大")
        for i in range(RAYS):
            t = total * (i + 0.5) / RAYS
            k = int(np.searchsorted(ends, t))
            h = ring[k]
            alpha = t - (ends[k - 1] if k else 0.0)
            beta = ends[k] - t
            left, right = self.length[h], self.length[self.prev[h]]
            yield (
                int(self.next[h]),
                left * math.cos(alpha),
                -left * math.sin(alpha),
                right * math.cos(beta),
                right * math.sin(beta),
            )

    def trace(self, j, arc, radius):
        """Intersect the positive X axis with successive shared edges in the developed plane."""
        e, x, y, u, v = arc
        reach = 0.0
        seen = set()
        hits = []
        cause = "步数上限"
        for _ in range(MAX_STEPS):
            face = e // 3
            if face in seen:
                cause = "路径回绕"
                break
            seen.add(face)
            if self.normals[face] @ self.patch.n[j] <= BACK_LIMIT:
                cause = "面片折返"
                break
            if v - y <= 1e-12:
                cause = "截面退化"
                break
            t = -y / (v - y)
            end = x + (u - x) * t
            if end <= reach + 1e-10 or not 0 <= t <= 1:
                cause = "经过顶点"
                break
            reach = end
            hits.append((end, e, t))
            if end > radius + 1e-10:
                cause = None
                break
            if min(t, 1 - t) <= 1e-9:
                cause = "经过顶点"
                break
            pair = self.twin[e]
            if pair < 0:
                cause = "触及开口"
                break
            # B to C goes from negative to positive Y. D lies to its right
            # in this chart. The next forward edge is either B-D or D-C.
            dx, dy = u - x, v - y
            a, h = self.along[e], self.height[e]
            xx = x + a * dx + h * dy
            yy = y + a * dy - h * dx
            if yy >= 0:
                u, v, e = xx, yy, int(self.next[pair])
            else:
                x, y, e = xx, yy, int(self.prev[pair])
        return hits, cause


class Sections:
    """Trace the longest window once, then clip exactly at each requested arc length."""

    def __init__(self, surface, j, zero, limit):
        self.s = surface
        self.j = j
        self.origin = surface.p[j]
        self.n = surface.patch.n[j]
        self.traces = []
        self.axes = np.zeros((RAYS, 3))
        for i, arc in enumerate(surface.rays(j, zero)):
            hits, cause = surface.trace(j, arc, limit)
            if not hits:
                self.traces.append((np.zeros(1), None, None, None, cause))
                continue
            lengths, edges, t = zip(*hits)
            ids = np.asarray(edges)
            a, b = surface.p[surface.edge_vertices[ids]].transpose(1, 0, 2)
            xyz = np.vstack((np.zeros(3), a - self.origin + np.asarray(t)[:, None] * (b - a)))
            path = np.r_[0, lengths]
            step = np.diff(xyz, axis=0)
            scale = np.linalg.norm(step, axis=1)
            check(
                np.allclose(scale, np.diff(path), rtol=1e-7, atol=1e-8) and scale.min() > 1e-10,
                "截面弧长不符",
            )
            tangents = step / scale[:, None]
            self.axes[i] = tangents[0]
            turns = np.degrees(
                np.arccos(np.clip(np.einsum("ij,ij->i", tangents[:-1], tangents[1:]), -1, 1))
            )
            self.traces.append((path, xyz, turns, ids, cause))

    def sample(self, i, sample):
        path, xyz, turns, _, _ = self.traces[i]
        k = np.searchsorted(path, sample)
        fraction = (sample - path[k - 1]) / (path[k] - path[k - 1])
        curve = xyz[k - 1] + (xyz[k] - xyz[k - 1]) * fraction[:, None]
        stop = int(k[-1])
        return curve, stop, float(turns[: stop - 1].max(initial=0.0))

    def flank(self, i, r, curve, stop, turn, detail):
        # Perpendicular distance to the chord, independent of tangential displacement.
        chord = float(np.linalg.norm(curve[-1]))
        if chord < 1.0e-9:
            return None
        xyz = self.traces[i][1]
        sag = np.linalg.norm(np.cross(xyz[:stop], curve[-1] / chord), axis=1)
        item = dict(
            射线号=int(i),
            出向=self.axes[i].round(7).tolist(),
            弧长mm=r,
            弦长mm=round(chord, 8),
            弦高mm=round(float(sag.max()), 8),
            法向高度mm=np.round(curve @ self.n, 8).tolist(),
            最大折转度=round(turn, 5),
        )
        if detail:
            item["截面点mm"] = (np.vstack([xyz[:stop], curve[-1]]) + self.origin).round(7).tolist()
        return item

    def interruption(self, i, detail):
        """Last reached material edge and, on a fold, the rejected next triangle."""
        path, xyz, _, edges, cause = self.traces[i]
        record = dict(射线号=i, 原因=cause, 已走mm=round(float(path[-1]), 8))
        if edges is not None:
            edge = edges[-1]
            ix = self.s.patch.ix
            record.update(
                止边=ix[self.s.edge_vertices[edge]].tolist(),
                止点mm=(self.origin + xyz[-1]).round(7).tolist(),
            )
            if detail:
                record["路径mm"] = (self.origin + xyz).round(7).tolist()
            if cause == "面片折返":
                face = self.s.twin[edge] // 3
                check(face >= 0, "折返处无邻面")
                record.update(
                    折返面=ix[self.s.f[face]].tolist(),
                    法向点积=round(float(self.s.normals[face] @ self.n), 8),
                )
        return record

    def neighbor(self, chosen, live, r, detail):
        """Look only in the next two sectors on either side. Never combine different axes."""
        pair = (chosen, (chosen + RAYS // 2) % RAYS)
        ref = dict(
            指定射线=list(pair),
            指定出向=self.axes[list(pair)].round(7).tolist(),
            测站法向=self.n.round(9).tolist(),
        )
        # Compare each outgoing tangent in the station plane. A wrapped ray number
        # or a large angle deficit at the centre must not look like a small turn.
        options = []
        for step in (-1, 1, -2, 2):
            near = [(i + step) % RAYS for i in pair]
            if not all(live[i] for i in near):
                continue
            angles = offsets(self.axes[list(pair)], self.axes[near], self.n)
            if angles is None or any(x * step <= 0 or abs(x) > 30 for x in angles):
                continue
            options.append((max(map(abs, angles)), abs(step), step, near, angles))
        for _, _, step, near, angles in sorted(options):
            sample = r * np.arange(1, 5) / 4
            parts = {
                name: self.flank(i, r, *self.sample(i, sample), detail)
                for name, i in zip(("正向", "反向"), near)
            }
            if all(parts.values()):
                return dict(**ref, 偏移格=step, 偏角度=angles, 分侧截面=parts)
        return dict(**ref, 未取原因="两侧均在 30° 内的完整邻向不可用")

    def read(self, r, axis, detail, extra=None):
        # Only real material vertices count towards the sampling floor.
        # Interpolations on a triangle do not create new measurements.
        live = np.asarray([path[-1] > r + 1e-10 for path, *_ in self.traces])
        reasons = Counter(v[-1] for v, ok in zip(self.traces, live) if not ok)
        inds = np.flatnonzero(live)
        largest = int(np.diff(np.r_[inds, inds[0] + RAYS]).max()) if len(inds) else RAYS
        row = dict(
            有效方向=len(inds),
            中断=dict(reasons),
            中断射线=np.flatnonzero(~live).tolist(),
            最大缺口度=largest * 360 / RAYS,
        )

        if extra is not None and reasons:
            extra["中断来源"] = [self.interruption(i, False) for i in row["中断射线"]]

        def lost(reason):
            return dict(**row, 缺测=reason)

        if "触及开口" in reasons:
            return lost("截面触及开口")
        if len(inds) < 18 or largest * (2 * np.pi / RAYS) >= 1.4:
            return lost("展开方向不足")
        # Use a fixed offset from the reference edge on complete stations.
        # At an actual gap pick the closest outgoing tangent to its midpoint.
        chosen = 0
        if axis is not None:
            # The measured azimuth is in the fitted tangent plane. A raw
            # 3-D angle would count the very bend we are trying to follow.
            normal = np.asarray(axis["拟合法向"])
            normal /= np.linalg.norm(normal)
            heading = np.asarray(axis["缺口中向"])
            heading /= np.linalg.norm(heading)
            tangent = self.axes - np.outer(self.axes @ normal, normal)
            length = np.linalg.norm(tangent, axis=1)
            dots = np.where(length > 0.25, tangent @ heading / np.maximum(length, 1e-12), -1.0)
            chosen = int(np.argmax(dots))
            row["缺口偏角度"] = round(math.degrees(math.acos(float(np.clip(dots[chosen], -1, 1)))), 5)
            if dots[chosen] < math.cos(math.pi / 8):
                return lost("缺口方向与可用射线不符")
        other = (chosen + RAYS // 2) % RAYS
        # A missing flank cannot be replaced by a neighbouring good ray.
        if not live[chosen] or not live[other]:
            if extra is not None:
                extra["邻向参考"] = self.neighbor(chosen, live, r, detail)
                if detail:
                    extra["中断来源"] = [
                        self.interruption(i, i in (chosen, other)) for i in row["中断射线"]
                    ]
            return lost("指定分侧截面未走全")
        extent = np.array([0.25, 0.5, 0.75, 1.0])
        sample = r * extent
        faces = []
        profiles = []
        bend = 0.0
        sides = {}
        for i in inds:
            curve, stop, turn = self.sample(i, sample)
            profiles.append(curve @ self.n)
            faces.append(self.traces[i][3][:stop] // 3)
            bend = max(bend, turn)
            if i == chosen or i == other:
                item = self.flank(i, r, curve, stop, turn, detail)
                if item is None:
                    return lost("截面弦长退化")
                sides["正向" if i == chosen else "反向"] = item
        tri = self.s.f[np.unique(np.concatenate(faces))]
        adjacent = np.unique(tri)
        patch = self.s.patch
        within = adjacent[np.linalg.norm(patch.p[adjacent] - self.origin, axis=1) < r]
        row.update(材料点数=len(within), 分侧截面=sides)
        if detail:
            row.update(
                材料点号=patch.ix[within[:128]].tolist(),
                省略=max(0, len(within) - 128),
                测站法向=self.n.round(9).tolist(),
            )
        if patch.bad[within].any():
            return lost("展开触边或异常点")
        if len(within) < MIN_SAMPLES or len(within) > MAX_SAMPLES:
            return lost("展开材料点数不足或越界")
        opposite = (inds + RAYS // 2) % RAYS
        at_center = np.degrees(
            np.arccos(np.clip(-np.einsum("ij,ij->i", self.axes[inds], self.axes[opposite]), -1, 1))
        )
        bend = max(bend, float(at_center[live[opposite]].max(initial=0.0)))
        # This is a diagnostic in intrinsic polar coordinates, never the
        # original tangent-plane residual. Area weights grow with radius.
        theta = (2 * np.pi / RAYS) * (inds + 0.5)
        x = (np.cos(theta[:, None]) * extent).ravel()
        y = (np.sin(theta[:, None]) * extent).ravel()
        z = np.asarray(profiles).ravel()
        root = np.sqrt(np.tile(extent, len(inds)) / (extent.sum() * len(inds)))
        design = quadratic(x, y) * root[:, None]
        coeff, _, rank, s = np.linalg.lstsq(design, z * root, rcond=None)
        if rank != 6 or s[-1] <= 0.003 * s[0]:
            return lost("展开拟合退化")
        return dict(
            **row,
            缺测=None,
            展开残差mm=round(float(np.linalg.norm(z * root - design @ coeff)), 8),
            最大折转度=round(bend, 5),
            急转候选=bool(bend >= BEND_DEG),
        )


def offsets(a, b, n):
    """Signed physical azimuth for each side, relative to its requested ray."""
    x = a - np.outer(a @ n, n)
    y = b - np.outer(b @ n, n)
    if min(np.linalg.norm(x, axis=1).min(), np.linalg.norm(y, axis=1).min()) <= 0.25:
        return None
    return np.degrees(np.arctan2(np.cross(x, y) @ n, np.einsum("ij,ij->i", x, y))).round(5).tolist()


def review(patch, ref, marks, scales, rows, focus=None, verbose=False, targets=None, nearby=False):
    surface = Surface(patch)
    table = {(v["点号"], v["档"]): v for v in rows}
    readings = {}
    missing = {}
    rays = {}
    for key in marks:
        k = int(key)
        j = int(np.searchsorted(patch.ix, k))
        i = int(np.searchsorted(ref.ix, k))
        axis = ref.p[ref.nbr[i].min()] - ref.p[i]
        try:
            check(j < len(patch.ix) and patch.ix[j] == k and patch.sheet[j], "测站失配")
            cuts = Sections(surface, j, axis, max(scales))
            reason = None
        except ValueError as exc:
            reason = str(exc)
        for m, r in enumerate(scales):
            addr = k, m
            station = table[addr]
            second = station.get("逐站沿面", {})
            target = second if station["沿面缺测"] and "缺口中向" in second else None
            if targets is not None:
                target = targets.get(addr)
            detail = verbose and (addr == focus if focus else k == ref.ix[ref.k])
            item = dict(缺测=reason) if reason else cuts.read(r, target, detail, station if nearby else None)
            item["截面依据"] = "沿面缺口" if target is not None else "原网基准边"
            station["展开"] = item
            if item["缺测"]:
                missing[addr] = item["缺测"]
            else:
                readings[addr] = item
                rays[addr] = cuts.axes
    gaps = {key for key, row in table.items() if row["沿面缺测"]}
    summary = dict(
        方向数=RAYS,
        部分射线中断=sum(bool(v["中断"]) for v in readings.values()),
        可测=len(readings),
        缺测=len(missing),
        缺测原因=dict(Counter(missing.values())),
        沿面缺测中可展开=len(gaps & readings.keys()),
        沿面可测但展开缺测=len(missing.keys() - gaps),
        两者均缺测=len(gaps & missing.keys()),
        急转候选数=sum(a["急转候选"] for a in readings.values()),
        缺测示例=[[k, m, reason] for (k, m), reason in list(missing.items())[:3]],
    )
    if readings:
        peak = max(readings, key=lambda k: readings[k]["展开残差mm"])
        summary.update(
            展开残差峰值mm=readings[peak]["展开残差mm"],
            峰值点档=list(peak),
            最大折转度=max(a["最大折转度"] for a in readings.values()),
        )
    return summary, readings, missing, rays


def aligned_rays(first, second, x, y):
    if first["中断射线"] != second["中断射线"] or any(
        first["分侧截面"][key]["射线号"] != second["分侧截面"][key]["射线号"] for key in ("正向", "反向")
    ):
        return False
    valid = np.ones(RAYS, bool)
    valid[first["中断射线"]] = False
    return bool((np.einsum("ij,ij->i", x[valid], y[valid]) > 0.9999).all())


def attach(row, patches, ref, marks, scales, verbose, focus, nearby=False):
    """Compare only identically sampled directions. Keep traditional readings intact."""
    targets = {}
    for name in patches:
        for rec in row[name]["逐站"]:
            if rec["沿面缺测"] and rec.get("逐站沿面", {}).get("缺口中向"):
                targets.setdefault((rec["点号"], rec["档"]), rec["逐站沿面"])
    both = []
    neighbors = []
    for name, patch in patches.items():
        out = row[name]
        full = out["逐站"]
        summary, good, bad, rays = review(patch, ref, marks, scales, full, focus, verbose, targets, nearby)
        if nearby:
            refs = {(r["点号"], r["档"]): r["邻向参考"] for r in full if "邻向参考" in r}
            pairs = {k: v for k, v in refs.items() if "分侧截面" in v}
            out["邻向复查"] = dict(
                指定中断=len(refs), 有参考=len(pairs), 无参考=len(refs) - len(pairs),
                参考点档=sorted(pairs) if verbose else sorted(pairs)[:3],
            )
            neighbors.append(pairs)
        out["展开"] = summary
        both.append((good, bad, rays))
        if not verbose:
            out["缺测示例"] = [
                [r["点号"], r["档"], r["归因"]] for r in full if r["原窗缺测"] or r["沿面缺测"]
            ][:3]
            del out["逐站"]
            if out.get("查站"):
                for key in ("原窗口", "逐站沿面"):
                    cut = out["查站"].get(key, {})
                    cut.pop("样本点号", None)
                    cut.pop("省略", None)
    if len(both) == 2:
        (a, f, x), (b, g, y) = both
        common = a.keys() & b.keys()
        aligned = [k for k in sorted(common) if aligned_rays(a[k], b[k], x[k], y[k])]
        row["展开对比"] = dict(
            同向可比=len(aligned),
            方向有别=len(common) - len(aligned),
            新增缺测=len(g.keys() - f.keys()),
            恢复=len(f.keys() - g.keys()),
            残差最大变化mm=round(
                max((abs(a[k]["展开残差mm"] - b[k]["展开残差mm"]) for k in aligned), default=0), 8
            )
            if aligned
            else None,
            新增急转候选数=sum(b[k]["急转候选"] and not a[k]["急转候选"] for k in aligned),
        )
        if verbose:
            row["展开对比"].update(
                方向有别点档=sorted(common - set(aligned)),
                新增急转点档=[k for k in aligned if b[k]["急转候选"] and not a[k]["急转候选"]],
                新增缺测点档=sorted(g.keys() - f.keys()),
                恢复点档=sorted(f.keys() - g.keys()),
            )

        if nearby:
            left, right = neighbors
            paired = sorted(left.keys() & right.keys())
            same = [
                k for k in paired
                if left[k]["指定射线"] == right[k]["指定射线"]
                and left[k]["偏移格"] == right[k]["偏移格"]
                and all(np.dot(u, v) > 0.9999 for u, v in zip(left[k]["指定出向"], right[k]["指定出向"]))
                and all(
                    np.dot(left[k]["分侧截面"][s]["出向"], right[k]["分侧截面"][s]["出向"]) > 0.9999
                    for s in ("正向", "反向")
                )
            ]
            different = sorted(common - set(aligned))
            row["邻向对比"] = dict(
                两网均有参考=len(paired),
                邻向同向=len(same),
                邻向有别=len(paired) - len(same),
                单网有参考=len(left.keys() ^ right.keys()),
                原方向差异=[
                    dict(点档=k, 原网中断=a[k]["中断射线"], 密网中断=b[k]["中断射线"])
                    for k in (different if verbose else different[:3])
                ],
            )
            if verbose:
                row["邻向对比"].update(
                    邻向同向点档=same,
                    邻向有别点档=sorted(set(paired) - set(same)),
                    单网有参考点档=sorted(left.keys() ^ right.keys()),
                )
