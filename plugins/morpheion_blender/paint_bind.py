# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Transactional object-linked material sets: the source mesh and its materials stay intact."""

from . import json_io as json
from collections import Counter

import bpy

from . import band_scene
from .core import check
from .locks import count, label
from .paint_native import OWNER, TAG, build, rest_bounds
from .pigment import recipe
from .pose import stamp
from .routes import canonical
from .workbench import fingerprint

ATTR = "造型台材质层"


def _value(obj):
    value = getattr(obj, "default_value", None)
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    return list(value)


def signature(mat):
    """Read editable shader state. Node positions and selection are intentionally free."""
    tree = mat.node_tree
    check(
        mat.use_nodes
        and tree
        and not mat.library
        and not mat.animation_data
        and not tree.animation_data
        and not mat.use_fake_user
        and not mat.asset_data
        and TAG in mat,
        "材质有动画、外部引用或资产修改",
    )
    props = (
        "operation",
        "rotation_type",
        "invert",
        "use_clamp",
        "interpolation_type",
        "blend_type",
        "data_type",
        "use_alpha",
        "clamp",
        "target",
        "is_active_output",
        "uv_map",
        "noise_dimensions",
        "noise_type",
        "voronoi_dimensions",
        "feature",
        "distance",
        "normalize",
        "samples",
        "inside",
        "only_local",
        "vector_type",
        "space",
        "from_instancer",
        "use_from_instancer",
        "use_custom_color",
        "mute",
    )
    nodes = {}
    for n in tree.nodes:
        check(
            n.bl_idname.startswith("ShaderNode")
            and not getattr(n, "object", None)
            and not getattr(n, "node_tree", None)
            and not getattr(n, "image", None)
            and not n.keys(),
            "请保留已手改或引用外部数据的节点",
        )
        options = {k: getattr(n, k) for k in props if hasattr(n, k)}
        if n.bl_idname == "ShaderNodeBsdfGlass":
            options.update(distribution=n.distribution)
        if n.bl_idname == "ShaderNodeTangent":
            options.update(direction_type=n.direction_type, axis=n.axis)
        values = [[(_value(x), x.identifier) for x in group] for group in (n.inputs, n.outputs)]
        nodes[n.name] = [n.bl_idname, n.label, options, values]
    links = sorted(
        [x.from_node.name, x.from_socket.identifier, x.to_node.name, x.to_socket.identifier, x.is_muted]
        for x in tree.links
    )
    attrs = [
        "surface_render_method",
        "use_transparency_overlap",
        "use_backface_culling",
        "use_transparent_shadow",
        "use_raytrace_refraction",
        "use_backface_culling_shadow",
        "metallic",
        "roughness",
        "pass_index",
        "blend_method",
        "use_screen_refraction",
        "use_thickness_from_shadow",
        "use_sss_translucency",
    ]
    check(set(mat.keys()) == {TAG} and not tree.keys(), "材质或节点树新增了自定义数据")
    return stamp(
        [
            mat.name,
            mat[TAG],
            list(mat.diffuse_color),
            {k: getattr(mat, k) for k in attrs if hasattr(mat, k)},
            nodes,
            links,
        ]
    )


def originals(obj):
    return [mat.name if mat else None for mat in obj.data.materials]


def eligible(c, name):
    obj = c.scene.objects.get(name) if type(name) is str else None
    check(
        obj
        and obj.type == "MESH"
        and obj.mode == "OBJECT"
        and not obj.library
        and not obj.override_library
        and not obj.data.library
        and not obj.data.override_library,
        "需要本地对象模式网格",
    )
    return obj


def prepare(c, plan):
    check(
        type(plan) is dict
        and set(plan) == {"材质", "指派"}
        and type(plan["材质"]) is dict
        and 1 <= len(plan["材质"]) <= 160
        and type(plan["指派"]) is list
        and 1 <= len(plan["指派"]) <= 4000,
        "需要材质表与明确的槽位清单",
    )
    unit = c.scene.unit_settings.scale_length * 1000.0
    specs = {label(k): recipe(v) for k, v in plan["材质"].items()}
    rows = {}
    jobs = {}
    for row in plan["指派"]:
        check(
            type(row) is dict
            and set(row) == {"对象", "槽", "原材质", "使用"}
            and type(row["使用"]) is str
            and row["使用"] in specs,
            "需要对象、槽号、原材质名与使用的配色",
        )
        k = row["对象"]
        ob = eligible(c, k)
        if k not in rows:
            check(
                ATTR not in ob and all(m.link == "DATA" for m in ob.material_slots),
                "已有材质层或对象级覆盖 " + k,
            )
            rows[k] = dict(数据=ob.data.name, 网格=fingerprint(ob.data), 原件=originals(ob), 覆盖={})
        i = count(row["槽"], 0, len(ob.material_slots) - 1, "材质槽")
        orig = rows[k]["原件"][i]
        check(orig == row["原材质"] and str(i) not in rows[k]["覆盖"], "原材质或槽位不符 " + k)
        title = row["使用"]
        spec = specs[title]
        uv = spec["UV"]
        check(not uv or uv in ob.data.uv_layers, "缺少纹理坐标 " + uv)
        bd = rest_bounds(ob, unit) if spec["色层"] or spec["样式"] == "虹膜" else None
        item = (title, spec, bd)
        if title in jobs:
            check(jobs[title] == item, "同一随形材质不能跨不同纹理空间，请拆成两个名称")
        jobs[title] = item
        rows[k]["覆盖"][str(i)] = title
    check(len(rows) <= 512 and set(jobs) == set(specs), "绑定表未用完或对象超过 512 件")
    request = dict(材质=specs, 指派=sorted(plan["指派"], key=lambda x: (x["对象"], x["槽"])))
    return request, rows, jobs


def _row(c, ob, state, mats):
    band_scene.inspect(c, ob, state)
    check(
        ob.data.name == state["数据"]
        and originals(ob) == state["原件"]
        and fingerprint(ob.data) == state["网格"],
        "原始网格、UV 或材质槽已改动 " + ob.name,
    )
    bind = state["覆盖"]
    uses = Counter()
    for i, slot in enumerate(ob.material_slots):
        if str(i) in bind:
            title = bind[str(i)]
            data = mats[title]
            check(
                slot.link == "OBJECT" and slot.material and slot.material.name == data["名称"],
                "对象覆盖已改动 " + ob.name,
            )
            if data["边界"] is not None:
                check(
                    rest_bounds(ob, c.scene.unit_settings.scale_length * 1000.0) == data["边界"],
                    "纹理空间或场景单位变化",
                )
            uses[title] += 1
        else:
            check(slot.link == "DATA", "未选槽被改动 " + ob.name)
    check(sum(uses.values()) == len(bind), "槽位数量改变")
    return uses


def _load(c, ob):
    check(ob and ATTR in ob and type(ob[ATTR]) is str, "没有可核对的造型台材质层")
    head = json.loads(ob[ATTR])
    check(
        type(head) is dict and head.get("类型") == OWNER and head.get("对象") == ob.name,
        "对象名、记录或所有权不符",
    )
    root = eligible(c, head.get("首件"))
    check(ATTR in root, "批次首件缺失")
    rec = json.loads(root[ATTR])
    check(
        type(rec) is dict
        and rec.get("类型") == OWNER
        and rec.get("首件") == root.name
        and "清单" in rec
        and head["摘要"] == rec["摘要"] == stamp(rec["清单"]),
        "批次记录不一致",
    )
    pack = rec["清单"]
    check(
        ob.name in pack["对象"] and root.name in pack["对象"] and set(pack) == {"对象", "材质", "配方"},
        "批次参与者不完整",
    )
    return root, pack, head["摘要"]


def verify(c, ob):
    root, pack, code = _load(c, ob)
    uses = Counter()
    for k, v in pack["对象"].items():
        obj = eligible(c, k)
        tag = dict(对象=k, 类型=OWNER, 摘要=code, 首件=root.name)
        if obj == root:
            tag["清单"] = pack
        check(obj.get(ATTR) == canonical(tag), "对象批次有变 " + k)
        uses.update(_row(c, obj, v, pack["材质"]))
    check(set(uses) == set(pack["材质"]), "存在未指派的材质")
    bounded = set()
    for alias, entry in pack["材质"].items():
        m = bpy.data.materials.get(entry["名称"])
        check(
            m and m.users == uses[alias] and signature(m) == entry["指纹"],
            "保留已编辑或另有使用者的材质 " + alias,
        )
        optical = json.loads(m[TAG])["材料"].get("透光")
        if (
            optical
            and optical["加密轴"] == "静止高度"
            and (optical["加密"][2] or optical.get("收边", [0, 0, 0])[2])
        ):
            bounded.add(alias)
    if bounded:
        for name, data in pack["对象"].items():
            if bounded.intersection(data["覆盖"].values()):
                obj = c.scene.objects[name]
                check(
                    obj.data.use_auto_texspace
                    and obj.data.texco_mesh is None
                    and obj.data.texspace_size.z > 0,
                    "静止高度需要原网格自动纹理空间 " + name,
                )
    return pack


def _restore(entries):
    for obj, i in reversed(entries):
        slot = obj.material_slots[i]
        slot.material = None
        slot.link = "DATA"


def _discard(items):
    for mat in items:
        if mat.users == 0:
            bpy.data.materials.remove(mat)


def apply(c, plan):
    request, rows, jobs = prepare(c, plan)
    mats = {}
    slots = []
    tagged = []
    installed = []
    try:
        band_scene.install(c, rows, jobs, installed)
        for alias, item in jobs.items():
            mats[alias] = build(*item)
        records = {
            name: dict(名称=mat.name, 指纹=signature(mat), 边界=jobs[name][2]) for name, mat in mats.items()
        }
        pack = dict(对象=rows, 材质=records, 配方=stamp(request))
        check(len(canonical(pack).encode()) < 4 * 1024**2, "材质层记录过大")
        root = min(rows)
        code = stamp(pack)
        for key, state in rows.items():
            ob = c.scene.objects[key]
            for i, name in state["覆盖"].items():
                slot = ob.material_slots[int(i)]
                slot.link = "OBJECT"
                slots.append((ob, int(i)))
                slot.material = mats[name]
            info = dict(对象=key, 类型=OWNER, 首件=root, 摘要=code)
            if key == root:
                info["清单"] = pack
            ob[ATTR] = canonical(info)
            tagged.append(ob)
        check(verify(c, c.scene.objects[root]) == pack, "材质层无法读回")
        return dict(
            配方=pack["配方"],
            批次=code,
            材质数=len(jobs),
            槽数=len(slots),
            对象数=len(rows),
            节点数=sum(len(m.node_tree.nodes) for m in mats.values()),
            首件=root,
            纹路={k: v["纹路"]["量测"] for k, v in rows.items() if "纹路" in v},
        )
    except Exception:
        for ob in tagged:
            del ob[ATTR]
        _restore(slots)
        _discard(mats.values())
        band_scene.remove(installed)
        raise


def revoke(c, ob):
    from . import grade_scene

    root = _load(c, ob)[0]
    check(
        grade_scene.ATTR not in root and grade_scene.HISTORY not in root and not grade_scene.names(root),
        "请先撤回调色，保留已存原材料",
    )
    pack = verify(c, ob)
    entries = [(c.scene.objects[k], int(i)) for k, v in pack["对象"].items() for i in v["覆盖"]]
    added = band_scene.items(c, pack["对象"])
    _restore(entries)
    band_scene.remove(added)
    for name in pack["对象"]:
        del c.scene.objects[name][ATTR]
    _discard([bpy.data.materials[v["名称"]] for v in pack["材质"].values()])
    return dict(恢复对象数=len(pack["对象"]), 恢复槽数=len(entries), 原配方=pack["配方"])
