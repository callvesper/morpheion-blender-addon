# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Check only supplied objects at explicit times, then replay an event from evaluated meshes."""

import hashlib
from collections import Counter
from copy import deepcopy

import numpy as np

from .contact_plan import Plan, expand, split, summarize
from .contact_plan import require as require
from .clearance import Tree, measure
from .continuity import intersection_segment
from .core import check
from .flow_grid import apply
from .lock_guard import evaluated
from .orn_probe import Shell
from .contact_regions import RegionShell, ownership, regions
from .pose import stamp


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def bounds(obj, unit):
    check(
        obj.type == "MESH" and len(obj.data.polygons) > 0 and len(obj.data.vertices) >= 3,
        "空网格 " + obj.name,
    )
    p = apply(np.asarray(obj.matrix_world), np.asarray(obj.bound_box)) * unit
    check(p.shape == (8, 3) and np.isfinite(p).all(), "求值边界无效 " + obj.name)
    return np.stack([p.min(0), p.max(0)])


def describe(a, b, i, j):
    x = a.p[a.f[i]]
    y = b.p[b.f[j]]
    seg = intersection_segment(x, y)
    point = seg.mean(0) if seg is not None else x.mean(0)
    return dict(
        三角形对=[int(i), int(j)],
        本面点号=a.f[i].tolist(),
        对面点号=b.f[j].tolist(),
        定位mm=point.tolist(),
        定位依据="相穿线段中点" if seg is not None else "本面中心",
        线段mm=seg.tolist() if seg is not None else None,
    )


def hit_rows(policy, pair, a, b, links):
    # BVH traversal order is not persistent. Report the lowest stable face indices per pair of parts.
    hits = sorted(a.query(b))
    out = {}
    checked = 0
    for i, j in hits:
        p, q = a.part(i), b.part(j)
        rule = policy.match(pair, p, q)
        if rule is not None and rule not in policy.bands:
            links[rule] += 1
            continue
        key = p, q
        if key not in out:
            check(len(out) < 20000, "异常零件组合太多，缩小关注范围")
            out[key] = dict(对象=list(pair), 零件=[p, q], 候选对=0, 严格相穿对=0, 未细分对=0)
        row = out[key]
        row["候选对"] += 1
        if checked >= 2000 and "三角形对" in row:
            row["未细分对"] += 1
            continue
        checked += 1
        loc = describe(a, b, i, j)
        sure = loc["线段mm"] is not None
        if "三角形对" not in row or (sure and not row["严格相穿对"]):
            row.update(loc)
            if isinstance(a, RegionShell) or isinstance(b, RegionShell):
                row["分区说明"] = [
                    a.reason(i) if isinstance(a, RegionShell) else None,
                    b.reason(j) if isinstance(b, RegionShell) else None,
                ]
        row["严格相穿对"] += int(sure)
    return list(out.values())


def probe_rows(plan, layers, contacts):
    """Positive surface gaps are required independently of the intersection scan."""
    trees = {}

    def region(obj, part):
        if (obj, part) not in trees:
            shell = layers[obj]
            if part is None:
                ids = range(len(shell.f))
                faces = shell.f
            elif isinstance(shell, RegionShell):
                ids = shell.indices(part)
                faces = shell.f[ids]
            else:
                j = shell.names.index(part)
                start = int(shell.ends[j - 1]) if j else 0
                stop = int(shell.ends[j])
                ids = range(start, stop)
                faces = shell.f[start:stop]
            trees[obj, part] = (Tree(shell.p[faces]), ids)
        return trees[obj, part]

    rows = []
    for pair, probes in plan.probes.items():
        for p, q, key in probes:
            (left, i), (right, j) = region(pair[0], p), region(pair[1], q)
            result = measure(left, right)
            a, b = result["面序"]
            gap = result["间距mm"]
            lo, hi = plan.bands[key]
            ok = lo <= gap and (hi is None or gap <= hi)
            if ok:
                contacts[key] += 1
            rows.append(
                dict(
                    名称=key,
                    对象=list(pair),
                    零件=[p, q],
                    范围mm=[lo, hi],
                    间距mm=gap,
                    达标=ok,
                    三角形对=[int(i[a]), int(j[b])],
                    最近点mm=result["最近点mm"],
                )
            )
    return rows


class Inspection:
    """Supply named groups for part-level rules. Ungrouped objects use whole-mesh rules."""

    def __init__(self, c, objects, spec, *, groups=None):
        self.c = c
        check(type(objects) is dict and c.mode == "OBJECT", "请显式指定物体模式下的网格表")
        layer = c.view_layer.objects
        seen = set()
        for ob in objects.values():
            check(
                ob is not None and ob.type == "MESH" and layer.get(ob.name) == ob and ob not in seen,
                "需要当前视图层中互不重复的网格",
            )
            seen.add(ob)
        self.objects = objects.copy()
        self.groups = groups or {}
        spec = deepcopy(spec)
        sections = {k: g.parts for k, g in self.groups.items()}
        self.plan = Plan(
            objects, spec, sections=sections, vertex_groups={k: o.vertex_groups for k, o in objects.items()}
        )
        self.regions = regions(self.plan, self.groups)
        self.island_ids = {}
        self.unit = c.scene.unit_settings.scale_length * 1000.0
        self.header = dict(
            配方=spec,
            范围=self.plan.digest,
            对象={k: objects[k].name for k in self.plan.keys},
            单位=self.unit,
            场景=c.scene.name,
            视图层=c.view_layer.name,
        )
        self.ordered = np.array([[self.plan.nodes.index(k) for k in pair] for pair in self.plan.pairs])

    def frame(self, t):
        return self._measure(t)[0]

    def _measure(self, t):
        c = self.c
        check(
            c.mode == "OBJECT"
            and c.scene.name == self.header["场景"]
            and c.view_layer.name == self.header["视图层"]
            and self.unit == 1000.0 * c.scene.unit_settings.scale_length
            and all(c.view_layer.objects.get(self.header["对象"][k]) == o for k, o in self.objects.items()),
            "当前场景、物件、单位或视图层已经改变",
        )
        i, frac = split(t)
        c.scene.frame_set(i, subframe=frac)
        check(c.scene.frame_current == i and c.scene.frame_subframe == frac, "无法定位指定帧")
        dg = c.evaluated_depsgraph_get()
        plan = self.plan
        box = np.array([bounds(self.objects[k].evaluated_get(dg), self.unit) for k in plan.nodes])
        a, b = box[self.ordered.T]
        # Padding covers rounding of local float bounds. It does not count as clearance.
        sel = np.flatnonzero(((a[:, 1] + 0.001 >= b[:, 0]) & (b[:, 1] + 0.001 >= a[:, 0])).all(1))
        # Near-contact rules also need witnesses when the bounds don't touch.
        pairs = sorted({plan.pairs[j] for j in sel} | plan.probes.keys())
        use = Counter(k for pair in pairs for k in pair)
        layers = {}
        hashes = [digest(box)]
        for k in sorted(set(use) | self.regions.keys()):
            ob = self.objects[k]
            v, f = evaluated(ob, dg, self.unit)
            if k in self.regions:
                rules = self.regions[k]
                slots, owner = ownership(ob.evaluated_get(dg), f, rules)
                if any("连通点" in rule for rule in rules.values()):
                    islands = digest(owner)
                    check(self.island_ids.setdefault(k, islands) == islands, "连通片点号归属发生变化 " + k)
                hashes.append((k, digest(slots), digest(owner)))
                shape = RegionShell(v, f, rules, slots)
            else:
                shape = Shell(v, f, self.groups.get(k))
            layers[k] = shape
            hashes.append((k, digest(shape.p), digest(shape.f)))
            if len(f) >= 12000 and use[k] > 3:
                shape.build()
        issues = []
        contacts = Counter()
        for pair in pairs:
            issues.extend(hit_rows(plan, pair, layers[pair[0]], layers[pair[1]], contacts))
        probes = probe_rows(plan, layers, contacts) if plan.probes else []
        issues.sort(key=lambda row: (-row["严格相穿对"], -row["候选对"], row["对象"], row["三角形对"]))
        return dict(
            时刻=t,
            窄相检查数=len(pairs),
            求值=stamp(hashes),
            装配=dict(contacts),
            失联=sorted(plan.required - contacts.keys()),
            异常组合数=len(issues),
            异常对数=sum(v["候选对"] for v in issues),
            严格相穿对=sum(v["严格相穿对"] for v in issues),
            未细分对=sum(v["未细分对"] for v in issues),
            位置=issues[:16],
            **({"近接": probes} if probes else {}),
        ), issues

    def inspect(self, *, progress=None):
        stream = self.steps()
        try:
            while True:
                try:
                    n, row = next(stream)
                except StopIteration as done:
                    return done.value
                if progress:
                    progress(n, row)
        finally:
            stream.close()

    def steps(self):
        """Yield one read-only step. Closing early (including UI cancellation) resets the clock."""
        sc = self.c.scene
        time = sc.frame_current, sc.frame_subframe
        try:
            rows = []
            for j, t in enumerate(self.plan.times, 1):
                row = self.frame(t)
                rows.append(row)
                yield j, row
            status = summarize(self.plan, rows)
            digest = stamp([self.header, status])
            return dict(**deepcopy(self.header), 统计=status, 逐帧=rows, 校验=digest)
        finally:
            sc.frame_set(time[0], subframe=time[1])

    def replay(self, report, t=None, *, stay=False, details=False, member=None):
        """Recheck time, geometry and contact identities before leaving the scene on an event."""
        check(all(report.get(k) == v for k, v in self.header.items()), "场景、表或网格名称已变化")
        rows = report["逐帧"]
        status = summarize(self.plan, rows)
        check(report["统计"] == status and stamp([self.header, status]) == report["校验"], "碰撞记录变化")
        moment = status["峰帧"] if t is None else t
        check(type(moment) in (int, float) and moment in self.plan.times, "请选择表中有记录的时刻")
        sc = self.c.scene
        time = sc.frame_current, sc.frame_subframe
        keep = False
        try:
            row, issues = self._measure(self.plan.times[self.plan.times.index(moment)])
            check(row == rows[self.plan.times.index(moment)], "所选时刻的几何或接触变化，请重新复查")
            if details or member is not None:
                row["详列"] = expand(self.plan, row, issues, member)
            keep = stay
            return row
        finally:
            if not keep:
                sc.frame_set(time[0], subframe=time[1])


def native(c, objects, spec):
    """Resolve named assemblies and explicitly requested mesh regions."""
    from . import json_io as json

    from .orn_mesh import OWNER, SOURCE
    from .ornament import Assembly

    groups = {
        k: Assembly(json.loads(o[SOURCE]))
        for k, o in objects.items()
        if o is not None and o.get("生成器") == OWNER and SOURCE in o
    }
    return Inspection(c, objects, spec, groups=groups)


def replay(c, report, t=None, *, stay=False, details=False, member=None):
    objects = report.get("对象")
    check(type(objects) is dict and 2 <= len(objects) <= 128, "碰撞报告缺少明确对象")
    nodes = {k: c.view_layer.objects.get(v) for k, v in objects.items()}
    return native(c, nodes, report["配方"]).replay(report, t, stay=stay, details=details, member=member)
