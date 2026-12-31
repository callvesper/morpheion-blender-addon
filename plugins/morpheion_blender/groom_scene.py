# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit 5.7 lock layers. Preview never edits source mesh, UV, guides, or existing lattice animation."""

from . import json_io as json

import numpy as np

from . import groom_drive as drive
from . import interpose_delta as delta
from . import lock_mesh
from .core import check
from .groom import Plan, layout
from .groom_probe import peaks, sample, structure
from .live import array
from .lock_guard import evaluated, inspected
from .locks import describe
from .pose import stamp
from .routes import canonical

ATTR = "造型台发束梳理"


def source(obj, guide, unit):
    spec = json.loads(obj[lock_mesh.SOURCE])
    layers = describe(spec)
    key = obj["层"]
    check(list(layers) == [key], "每层需有一份相符的原始发束表")
    locks = layers[key]
    data = obj.data
    p, index, sizes, uv = lock_mesh.buffers(locks)
    coords = array(data.vertices, "co", 3)
    check(
        np.array_equal((p / unit).astype("f"), coords)
        and np.array_equal(index, array(data.loops, "vertex_index", 1, "i").ravel())
        and np.array_equal(sizes, array(data.polygons, "loop_total", 1, "i").ravel()),
        "点、环序或面与原配方不同，请先保留手改",
    )
    if any("实测环" in lock.spec for lock in locks):
        layer = data.uv_layers.get(lock_mesh.UV)
        check(
            layer and np.array_equal(uv.astype("f"), array(layer.uv, "vector", 2)),
            "实测环 UV 已改，请保留手改",
        )
    controls = []
    check(len(guide.data.splines) == len(locks), "引导曲线数不同")
    for curve, lock in zip(guide.data.splines, locks, strict=True):
        check(curve.type == "POLY" and not curve.use_cyclic_u, "请保留开放折线")
        rows = lock_mesh.take(curve)
        check(np.array_equal(rows, lock_mesh.enc(lock.keys, unit)), "折线已有尚未应用的改动 " + lock.name)
        controls.append(rows[:, :3])
    return spec, locks, coords, np.vstack(controls)


def plan_layer(plan, obj, guide, unit, supplied=None):
    spec, locks, vertices, ctrl = supplied if supplied is not None else source(obj, guide, unit)
    ranges, handles = layout(spec)
    check(set(plan.members) & ranges.keys(), "多余发层 " + obj.name)
    p = vertices.astype(float) * unit
    change, report = plan.offsets(ranges, p)
    shift, ctrl_report = plan.offsets(handles, ctrl.astype(float) * unit)
    mesh_shift = (change / unit).astype("f")
    ctrl_shift = (shift / unit).astype("f")
    check(np.any(mesh_shift), "这一层没有可见位移 " + obj.name)
    post = (vertices + mesh_shift).astype(float) * unit
    faces = array(obj.data.loop_triangles, "vertices", 3, "i")
    report.update(plan.measure(p, post, faces))
    bad = inspected(locks, post, faces)
    check(not bad, "梳理产生束内自穿 " + str(list(bad)[:4]))
    report.update(
        移动引导点=ctrl_report["移动点数"], 选束数=len(set(plan.members) & ranges.keys()), 束内自穿数=0
    )
    return (mesh_shift, ctrl_shift), report, ranges


def given(c, objects, plan):
    check(
        c.mode == "OBJECT"
        and type(objects) is list
        and 1 <= len(objects) <= 128
        and len(set(objects)) == len(objects)
        and all(o and o.type == "MESH" for o in objects),
        "需要明确、不重复的发层网格",
    )
    unit = 1000.0 * c.scene.unit_settings.scale_length
    check(1.0e-6 <= unit <= 1.0e9, "场景单位异常")
    mapping = {}
    entries = []
    supplied = {}
    for obj in sorted(objects, key=lambda v: v.name):
        guide, identity = drive.paired(c, obj, unit, False)
        check(ATTR not in obj and ATTR not in guide, "已有梳理，请核对或整批撤回")
        supplied[obj] = (guide, identity, source(obj, guide, unit))
    if plan.paths:
        frames = {
            l.name: np.asarray(o.matrix_world) for o, (_, _, packet) in supplied.items() for l in packet[1]
        }
        plan.bind([l for _, _, packet in supplied.values() for l in packet[1]])
        for path in plan.paths:
            check(
                all(
                    np.allclose(frames[k], frames[path.anchors[0]], atol=2e-7, rtol=0) for k in path.follow
                ),
                "沿束主束和随束应处于同一局部坐标系",
            )
    for obj, (guide, identity, packet) in supplied.items():
        shifts, snap, locations = plan_layer(plan, obj, guide, unit, packet)
        check(not set(locations) & mapping.keys(), "跨层出现重复束名")
        mapping.update(locations)
        entries.append(((obj, guide), identity, shifts, snap))
    missing = plan.members.keys() - mapping.keys()
    check(not missing, "缺少指定发束 " + str(sorted(missing)[:4]))
    check(len({pair[1] for pair, *_ in entries}) == len(entries), "不能复用引导")
    return unit, entries


def existing(c, item):
    check(c.mode == "OBJECT" and item and ATTR in item, "请选中已梳理的发层或引导")
    encoded = item[ATTR]
    box = json.loads(encoded)
    payload = box["记录"]
    unit = c.scene.unit_settings.scale_length * 1000.0
    check(stamp(payload) == box["校验"] and unit == payload["单位"], "梳理记录或单位已改变")
    resources = []
    for row in payload["逐层"]:
        obj = c.view_layer.objects.get(row["网格"])
        check(obj and len(obj.modifiers) > 0, "找不到原层或修改器")
        guide, identity = drive.paired(c, obj, unit, True)
        check(identity == row["原层"], "原层、引导或既有格架已经改变")
        for o, known in zip((obj, guide), row["节点"], strict=True):
            check(o.get(ATTR) == encoded, "缺少同批发层或引导")
            fresh, r = drive.installed(o)
            check(fresh == known, "梳理节点或位移已手改")
            resources.append(r)
    items = [r[0] for r in resources]
    check(item in items and len(set(items)) == len(items) > 0, "成员记录不完整")
    return payload, resources


def verify(c, item):
    return existing(c, item)[0]["测量"]


def inspect(c, item):
    data, resources = existing(c, item)
    objects = [r[0] for r in resources if r[0].type == "MESH"]
    return sample(c, objects, data["配方"].get("层次", []))


def revoke(c, item):
    data, resources = existing(c, item)
    for r in resources:
        del r[0][ATTR]
        delta.clear(*r)
    c.view_layer.update()
    return dict(撤回层数=len(resources) // 2, 批次=data["测量"]["批次"])


def evaluate(c, objects, recipe, *, install=False, expected=None, validator=None):
    plan = Plan(recipe)
    unit, entries = given(c, objects, plan)
    c.view_layer.update()
    t = [c.scene.frame_current, c.scene.frame_subframe]
    early = sample(c, objects, plan.sensors)
    token = stamp([plan.digest, unit, [identity for _, identity, *_ in entries], t, early])
    check(expected is None or expected == token, "发层、引导或配方已改，请重算")
    stats = {pair[0].name: stat for pair, _, _, stat in entries}
    result = dict(名称=plan.name, 批次=token, 组数=len(plan.groups), 指定束数=len(plan.members), 分层=stats)
    rows = []
    resources = []
    marked = []
    keep = False
    clock = c.scene.frame_current, c.scene.frame_subframe
    try:
        for pair, original, shifts, _ in entries:
            markers = []
            for o, shift in zip(pair, shifts, strict=True):
                signature, data = drive.create(o, shift)
                resources.append(data)
                markers.append(signature)
            rows.append(dict(网格=pair[0].name, 原层=original, 节点=markers))
        c.view_layer.update()
        late = sample(c, objects, plan.sensors, enforce=True)
        result.update(时刻=t, 梳理前=early, 梳理后=late)
        payload = dict(单位=unit, 配方=recipe, 逐层=rows, 测量=result)
        encoded = canonical(dict(记录=payload, 校验=stamp(payload)))
        for resource in resources:
            o = resource[0]
            o[ATTR] = encoded
            marked.append(o)
        c.view_layer.update()
        out = dict(**result, 写入=install)
        if validator is not None:
            out["联查"] = validator(c, objects, plan)
            check(out["联查"] is not False, "梳理后联查未过")
        c.scene.frame_set(clock[0], subframe=clock[1])
        verify(c, objects[0])
        keep = install
        return out
    finally:
        if not keep:
            for o in marked:
                del o[ATTR]
            for r in reversed(resources):
                delta.clear(*r)
            c.scene.frame_set(clock[0], subframe=clock[1])
            for pair, identity, *_ in entries:
                check(drive.paired(c, pair[0], unit, False)[1] == identity, "试算没有复原 " + pair[0].name)


def diagnose(c, objects, rows=()):
    """Read-only, evaluated topology and shape are independent of edit permissions."""
    check(
        objects and all(o and o.type == "MESH" for o in objects) and len(set(objects)) == len(objects),
        "请明确选择不重复的发层网格",
    )
    dg = c.evaluated_depsgraph_get()
    unit = c.scene.unit_settings.scale_length * 1000
    result = {}
    valid = []
    for o in objects:
        guide = o.get(lock_mesh.GUIDE)
        active = ATTR in o
        d = result[o.name] = dict(
            配方=lock_mesh.SOURCE in o,
            引导=getattr(guide, "name", None),
            形态键=bool(o.data.shape_keys),
            格架=[m.name for m in o.modifiers if m.type == "LATTICE"],
            已梳理=active,
            可试算=False,
        )
        mesh = o.evaluated_get(dg).data
        try:
            spec = json.loads(o[lock_mesh.SOURCE]) if d["配方"] else None
            structure(mesh, spec, d)
            if spec:
                valid.append(o)
                points = evaluated(o, dg, unit)[0]
                ranges = layout(spec)[0]
                d["截面峰值"] = {}
                for row in spec["束组"]:
                    k = row["名称"]
                    i, j, _ = ranges[k]
                    ribbon = row.get("类型") == "片"
                    cols = row.get("横点", 5 if ribbon else 12)
                    d["截面峰值"][k] = peaks(points[i:j].reshape(-1, cols, 3), ribbon)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            d.setdefault("环序", "未通过")
            d["结构提示"] = str(exc)
        try:
            check(d["配方"] and d["引导"], "缺少配方或引导，仅可检查结构")
            check(not d["形态键"], "已有形态键，保留原层")
            g, _ = drive.paired(c, o, unit, active)
            source(o, g, unit)
            if active:
                verify(c, o)
                d["限制"] = "已有梳理，先核对或整批撤回"
            else:
                d["可试算"] = d.get("环序") == "一致" and "结构提示" not in d
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            d["限制"] = str(exc)
    return dict(
        分层=result,
        遮挡=sample(c, valid, list(rows)) if rows else None,
        帧=c.scene.frame_current,
        子帧=c.scene.frame_subframe,
    )
