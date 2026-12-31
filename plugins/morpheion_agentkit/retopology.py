# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Portable topology transactions. Every step derives its correspondence from the source polygons."""

from copy import deepcopy
import numpy as np

from .atelier import component, samples
from .cage import direct
from .core import check
from .function_mesh import check_quads
from .loft import build
from .pose import stamp, plan, sparse, expansion
from .refine import refine
from .rewire import rewire
from .series import Stack
from .stencil import Transfer
from .topology import Surface, distinct


def edit(net, ops, *, names=(), anchors=(), budget=250000):
    check(type(ops) is list and 1 <= len(ops) <= 16, "拓扑操作需给 1–16 步的数组")
    path = Transfer(net.n)
    rows = []
    pins = set(anchors)
    parent = np.arange(len(net.faces))
    for i, op in enumerate(ops, 1):
        try:
            check(type(op) is dict and type(op.get("操作")) is str, "拓扑操作需要方式")
            req = op.copy()
            pins.update(map(int, distinct(req.pop("保护", []), net.n, "保护点")))
            lock = sorted(pins)
            mode = req["操作"]
            if mode in ("环切", "局部环切", "切边", "细分"):
                current, origin, step, row = refine(net, req, names, lock, budget)
            else:
                check(mode in ("改线", "三角化", "并面", "优化"), "未知拓扑操作")
                current, origin, step, row = rewire(net, req, names, lock)
            check(np.array_equal(current.p[lock], net.p[lock]), "保护点已移动")
            check(
                len(current.faces) <= 500000 and len(current.a) - 2 * len(current.faces) <= 500000,
                "剖分会超过 50 万个求值三角面",
            )
            path.append(step)
            parent = parent[origin]
            rows.append(dict(步=i, 保护点数=len(pins), **row))
            net = current
        except ValueError as exc:
            raise ValueError(f"拓扑第 {i} 步失败，{exc}") from exc
    return net, parent, path, rows


def validate(net, p):
    check(p.shape == net.p.shape and np.isfinite(p).all() and abs(p).max() <= 1.0e5, "迁移坐标无效")
    check(len(np.unique((p / 1000).astype("f"), axis=0)) == net.n, "迁移后有点在 Blender 精度下重合")
    check_quads(p, net.a[net.start[net.size == 4, None] + np.arange(4)])
    normals = net.geometry(p)[0]
    check((np.einsum("ij,ij->i", normals, net.normal) > 0).all(), "迁移导致翻面或垂直面")


def apply_fields(program, source, target, name, transfer):
    """Transport primary and polynomial corrective displacements with exactly the same weights."""
    plan(source, program)
    updated = deepcopy(program)
    updated["来源"] = stamp(target)
    peak = 0.0
    terms = 0

    def convert(data):
        nonlocal peak, terms
        ids, delta = expansion(data, transfer.n)
        original = np.zeros((transfer.n, 3))
        original[ids] = delta
        mapped = transfer.apply(original)
        packed = sparse(np.zeros_like(mapped), mapped)
        k, d = expansion(packed, len(mapped))
        mapped[k] -= d
        peak = max(peak, float(np.linalg.norm(mapped, axis=1).max()))
        terms += 1
        return packed

    for d in updated["形态"].values():
        if name in d:
            d[name] = convert(d[name])
    for corrective in updated.get("弧线补形", []):
        if corrective["部件"] == name:
            corrective["系数"] = [None if item is None else convert(item) for item in corrective["系数"]]
    audit = {}
    plan(target, updated, audit=audit)
    return updated, dict(
        迁移位移场=terms,
        补形项=audit["补形项"],
        存储峰差mm=round(peak, 10),
        未指定作用域=audit["未指定作用域"],
    )


def bind(doc, name, p, net, groups, origin):
    validate(net, p)
    raw = deepcopy(doc)
    old = next(i for i in raw["部件"] if i["名称"] == name)
    smooth = old.get("光滑", old["形体"]["函数面"]["类型"] != "直建")
    spec = direct(p, net.faces, source=origin, uv=net.uv)
    old.update(形体=dict(函数面=spec), 光滑=smooth)
    if groups:
        old["面组"] = groups
    return raw


def opaque(doc):
    return doc if "部件" in doc else dict(部件=[dict(名称="放样", 形体=doc)])


class Draft:
    def __init__(self, source, name=None):
        self.source = source
        item = component(source, name)
        check(
            "函数面" in item["形体"]
            and not item["厚度"]
            and "立耳" not in item["形体"]
            and not item["形体"]["函数面"].get("封口"),
            "请指定未加厚、无平封的函数面",
        )
        self.name = item["名称"]
        self.mesh = None
        self.budget = 250000
        self.anchors = set()
        for spec, m, r in samples(source):
            if spec["名称"] == self.name:
                self.mesh = m
                history = r.get("修形", [])
                for row in history if isinstance(history, list) else [history]:
                    self.anchors.update(row.get("保护点", []))
                    self.anchors.update(v["点"] for v in row.get("控点", []))
            else:
                self.budget -= len(m["v"])
        self.groups = item["面组"]
        m = self.mesh
        tags = np.full(len(m["faces"]), -1, int)
        for i, (a, b, _, _) in enumerate(self.groups):
            tags[a:b] = i
        self.original = Surface(m["v"], m["faces"], m["uv"], tags)
        self.key = stamp(source)

    def run(self, ops, pens=None, program=None):
        a = self.original
        anchors = set(self.anchors)
        p = a.p
        self.pens = None
        self.before = self.source
        self.program = program
        self.prior_control = program
        if program is not None:
            plan(self.source, program)
        if pens is not None:
            stack = Stack(self.mesh).apply(pens)
            for r in stack.effective:
                anchors.update(r["anchors"])
            check(stack.effective, "没有要迁移的留笔")
            self.pens = [r["pen"] for r in stack.effective]
            p = stack.mesh["v"]
            self.before = bind(
                opaque(self.source), self.name, p, a, self.groups, stamp([self.key, self.pens])
            )
            if program is not None:
                self.prior_control = dict(program, 来源=stamp(self.before))
                plan(self.before, self.prior_control)
        b, parent, path, rows = edit(
            a, ops, names=[g[2] for g in self.groups], anchors=anchors, budget=self.budget
        )
        self.net = b
        self.parent = parent
        self.transfer = path
        self.steps = rows
        self.ops = ops
        check(not path.movable()[sorted(anchors)].any(), "迁移移动了原笔控制或保护点")
        q = path.apply(p)
        self.coarse = p
        self.fine = q
        check(np.array_equal(q[sorted(anchors)], p[sorted(anchors)]), "迁移锚点失效")
        starts = np.searchsorted(parent, np.arange(len(a.faces) + 1))
        groups = [[int(starts[x]), int(starts[y]), k, m] for x, y, k, m in self.groups]
        check(all(x < y for x, y, _, _ in groups), "重布线删除了整个面组")
        self.mapping = stamp([a.stamp(), b.stamp(), [row["权重摘要"] for row in rows]])
        self.after = bind(
            opaque(self.source), self.name, q, b, groups, stamp([self.key, self.mapping, self.pens])
        )
        self.control = None
        self.migration = dict(
            原点数=a.n,
            新增点数=b.n - a.n,
            锚点数=len(anchors),
            锚点峰移mm=0.0,
            旧点峰移mm=round(float(np.linalg.norm(q[: a.n] - p, axis=1).max()), 9),
        )
        if self.pens:
            delta = path.apply(p - a.p)
            self.migration.update(
                留笔=len(self.pens),
                迁移笔峰差mm=round(float(np.linalg.norm(q - b.p - delta, axis=1).max()), 12),
                新点带笔数=int(np.sum((delta[a.n :] != 0).any(1))),
            )
        if program is not None:
            self.control, info = apply_fields(program, self.source, self.after, self.name, path)
            self.migration.update(info)
        return self

    def back(self, fine, *, trace=None):
        """Allow only an edit stack on this exact dense output, never a guessed point matching."""
        old = component(self.after, self.name)["形体"]
        shape = component(fine, self.name)["形体"]
        check(
            set(shape) == {"函数面", "修形"} and shape["函数面"] == old["函数面"],
            "回传需要在本次密网配方上追加修形",
        )
        pure = deepcopy(fine)
        component(pure, self.name)["形体"].pop("修形")
        check(pure == self.after, "密网的其他部件、面组或参数已变")
        mesh, stats = build(shape)
        q = mesh["v"]
        delta, gap, it = self.transfer.restrict(q - self.fine)
        edits = stats.get("修形", [])
        pins = sorted(
            {i for row in (edits if type(edits) is list else [edits]) for i in row.get("保护点", [])}
        )
        if trace is not None:
            trace.update(gap=gap, pins=pins, p=q, residual=(q - self.fine) - self.transfer.apply(delta))
        p = self.coarse + delta
        result = bind(
            opaque(self.source), self.name, p, self.original, self.groups, stamp([self.key, stamp(fine)])
        )
        return result, dict(
            重投影峰差mm=float(gap.max()),
            保护点重投影峰差mm=float(gap[pins].max(initial=0.0)),
            峰点=int(gap.argmax()),
            迭代次数=it,
            均方根mm=round(float(np.sqrt(np.mean(gap**2))), 10),
            粗网峰移mm=round(float(np.linalg.norm(delta, axis=1).max()), 9),
        )
