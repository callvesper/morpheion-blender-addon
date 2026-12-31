# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Build Blender objects for independent section studies. No file or scene loading."""

from hashlib import sha256

import bpy
import numpy as np

from .atelier import FABRICS, ornaments, samples
from .core import check
from .live import array
from .routes import canonical

OWNER = "formkit.loft.v1"


def material(name, direction):
    colour, rough, metal, sheen = FABRICS[name]
    m = bpy.data.materials.new("放样 · " + name)
    m["生成器"] = OWNER
    m.diffuse_color = (*colour, 1)
    m.use_nodes = True
    bs = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for label, x in (
        ("Base Color", (*colour, 1)),
        ("Roughness", rough),
        ("Metallic", metal),
        ("Sheen Weight", sheen),
    ):
        bs.inputs[label].default_value = x
    if name in ("墨缎", "紫缎", "丝绒"):
        # A soft warp irregularity breaks up broad strip-light reflections.
        tree = m.node_tree
        tex = tree.nodes.new("ShaderNodeTexCoord")
        weave = tree.nodes.new("ShaderNodeTexNoise")
        weave.inputs["Scale"].default_value = 190
        weave.inputs["Detail"].default_value = 1.5
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.23
        bump.inputs["Distance"].default_value = 0.000048
        tree.links.new(tex.outputs["UV"], weave.inputs["Vector"])
        tree.links.new(weave.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
        bs.inputs["Specular IOR Level"].default_value = 0.29
        tex.location = (-860, -200)
        weave.location = (-650, -200)
        bump.location = (-380, -200)
    if sheen:
        bs.inputs["Sheen Tint"].default_value = (*np.sqrt(colour), 1)
        bs.inputs["Sheen Roughness"].default_value = 0.46
    if name in ("眼白", "瞳心", "虹膜灰", "虹膜缘"):
        bs.inputs["Coat Weight"].default_value = 0.46
        bs.inputs["Coat Roughness"].default_value = 0.085
        # Generated coordinates follow the globe through rigid camera turns.
        if name != "眼白":
            tree = m.node_tree
            coords = tree.nodes.new("ShaderNodeTexCoord")
            separate = tree.nodes.new("ShaderNodeSeparateXYZ")
            ramp = tree.nodes.new("ShaderNodeValToRGB")
            lo, hi = ramp.color_ramp.elements
            lo.position = 0.393
            hi.position = 0.57
            ramp.color_ramp.interpolation = "EASE"
            lo.color = (*np.multiply(colour, 1.46), 1)
            hi.color = (*np.multiply(colour, 0.26), 1)
            tree.links.new(coords.outputs["Generated"], separate.inputs[0])
            tree.links.new(separate.outputs["Z"], ramp.inputs[0])
            tree.links.new(ramp.outputs[0], bs.inputs["Base Color"])
    if name == "紫釉":
        bs.inputs["Coat Weight"].default_value = 0.24
        bs.inputs["Coat Roughness"].default_value = 0.23
        bs.inputs["Specular IOR Level"].default_value = 0.27
    if name in ("紫晶", "珍珠", "素瓷"):
        bs.inputs["Coat Weight"].default_value = 0.46
        bs.inputs["Coat Roughness"].default_value = 0.19
    if name in ("墨缎", "紫缎", "绣线"):
        if "Anisotropic" in bs.inputs:
            bs.inputs["Anisotropic"].default_value = 0.38
    if name in ("墨缎", "紫缎") and direction != "自动":
        tangent = m.node_tree.nodes.new("ShaderNodeTangent")
        tangent.direction_type = "UV_MAP"
        tangent.uv_map = "放样展开"
        tangent.location = (-370, 180)
        m.node_tree.links.new(tangent.outputs["Tangent"], bs.inputs["Tangent"])
        bs.inputs["Anisotropic Rotation"].default_value = 0.25 if direction == "纵向" else 0.0
    return m


def fingerprint(data):
    """Detect manual edits before a user-requested in-place recipe change."""
    h = sha256()

    def update(values):
        h.update(np.ascontiguousarray(values))

    if isinstance(data, bpy.types.Curve):
        h.update(
            repr(
                (
                    data.dimensions,
                    data.bevel_depth,
                    data.bevel_resolution,
                    data.bevel_mode,
                    data.use_fill_caps,
                    data.extrude,
                    data.offset,
                    data.twist_mode,
                )
            ).encode()
        )
        for spline in data.splines:
            h.update(repr((spline.type, spline.use_cyclic_u, spline.material_index)).encode())
            update(array(spline.points, "co", 4))
            update(array(spline.points, "radius"))
            update(array(spline.points, "tilt"))
    else:
        update(array(data.vertices, "co", 3))
        update(array(data.edges, "vertices", 2, "i"))
        update(array(data.loops, "vertex_index", 1, "i"))
        update(array(data.polygons, "loop_total", 1, "i"))
        update(array(data.polygons, "material_index", 1, "i"))
        update(array(data.polygons, "use_smooth", 1, "?"))
        update(array(data.edges, "use_seam", 1, "?"))
        update(array(data.edges, "use_edge_sharp", 1, "?"))
        # Exclude transient Blender selection state. Protect added or edited point attributes.
        for attr in data.attributes:
            if attr.name.startswith((".select_", ".vs.", ".es.")):
                continue
            h.update(repr((attr.name, attr.domain, attr.data_type)).encode())
            if attr.name in ("纵环", "周向") and attr.data_type == "INT":
                update(array(attr.data, "value", 1, "i"))
        for layer in data.uv_layers:
            h.update(layer.name.encode())
            update(array(layer.uv, "vector", 2))
    if data.shape_keys:
        for k in data.shape_keys.key_blocks:
            h.update(
                repr(
                    (
                        k.name,
                        k.interpolation,
                        k.mute,
                        k.vertex_group,
                        k.slider_min,
                        k.slider_max,
                        k.relative_key.name,
                    )
                ).encode()
            )
            # Mesh keys expose a contiguous point buffer. Keep the exact
            # coordinate order and fallback for curves or older RNA types.
            fast = getattr(k, "points", ())
            update(array(fast if len(fast) == len(k.data) and len(fast) else k.data, "co", 3))
    return h.hexdigest()


def material_grid(mesh):
    if "函数网格" in mesh:
        spec = mesh["函数网格"]
        return spec["行数"], spec["列数"]
    return len(mesh["轴"]), mesh["环点"]


def function_uv(data, mesh, rows, n):
    info = mesh["函数网格"]
    uv = mesh["uv"].astype("f")
    check(len(data.loops) == len(uv), "函数面 UV 数量不符")
    actual = array(data.loops, "vertex_index", 1, "i").ravel()
    expected = np.fromiter((v for f in mesh["faces"] for v in f), dtype="i")
    check(np.array_equal(actual, expected), "Blender 改动了函数面接线")
    layer = data.uv_layers.new(name="放样展开").uv
    layer.foreach_set("vector", uv.ravel())
    check(np.array_equal(uv, array(layer, "vector", 2)), "函数面 UV 回读不符")
    a, b = array(data.edges, "vertices", 2, "i").T
    if info.get("耳廓"):
        lo = np.full((len(data.vertices), 2), np.inf)
        hi = np.full_like(lo, -np.inf)
        np.minimum.at(lo, actual, uv)
        np.maximum.at(hi, actual, uv)
        split = (hi - lo > 1.0e-6).any(1)
        seam = split[a] & split[b]
    elif info.get("角点UV"):
        from .topology import Corners

        layout = Corners(len(data.vertices), mesh["faces"], uv)
        seam = layout.seam[layout.edge_ids(np.column_stack((a,b)).astype(np.int64))]
    elif info["类型"] == "直建":
        seam = np.ones(len(a), dtype=bool)
    else:
        seam = np.zeros(len(a), dtype=bool)
        if info["闭合U"]:
            seam |= (a % n == 0) & (b % n == 0) & (a < rows * n) & (b < rows * n)
        if info["闭合V"]:
            seam |= (a < n) & (b < n)
        if info["类型"] == "球面":
            seam |= (a >= rows * n) | (b >= rows * n)
        if info["封口"]:
            seam |= ((a < n) & (b < n)) | ((a // n == rows - 1) & (b // n == rows - 1))
    data.edges.foreach_set("use_seam", seam)
    return int(seam.sum())


def label_grid(data, rows, n, polar=False):
    ids = np.arange(len(data.vertices), dtype="i")
    for name, values in (("纵环", ids // n), ("周向", ids % n)):
        if not polar:
            values[rows * n :] = -1
        data.attributes.new(name, "INT", "POINT").data.foreach_set("value", values)


def unwrap(data, mesh):
    """Per-corner UVs have a real 0/1 split at the first column, including cap islands."""
    rows, n = len(mesh["轴"]), mesh["环点"]
    edges = mesh["中心"]
    dist = np.r_[0, np.linalg.norm(np.diff(edges, axis=0), axis=1).cumsum()]
    v = dist / dist[-1]
    closed = len(mesh["v"]) > rows * n
    if closed:
        v = v * 0.74
    y, x = np.indices((rows - 1, n)).reshape(2, -1)
    loops = np.stack(
        [np.column_stack((i / n, v[j])) for i, j in ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))],
        axis=1,
    ).reshape(-1, 2)
    if closed:
        a = np.arange(n + 1) * 2 * np.pi / n
        rim = 0.12 * np.column_stack((np.cos(a), np.sin(a)))
        caps = []
        for i in range(n):
            caps.append(np.array([[0, 0], rim[i + 1], rim[i]]) * [1, -1] + [0.25, 0.87])
            caps.append(np.array([[0, 0], rim[i], rim[i + 1]]) + [0.75, 0.87])
        loops = np.vstack([loops, np.vstack(caps)])
    check(len(loops) == len(data.loops), "UV 与面角数量不符")
    data.uv_layers.new(name="放样展开").uv.foreach_set("vector", loops.astype("f").ravel())
    edge = array(data.edges, "vertices", 2, "i")
    a, b = edge.T
    seam = (a % n == 0) & (b % n == 0) & (a < rows * n) & (b < rows * n)
    if closed:
        seam |= ((a < n) & (b < n)) | (((a // n) == rows - 1) & ((b // n) == rows - 1))
    data.edges.foreach_set("use_seam", seam)
    label_grid(data, rows, n)


class Assembly:
    """Own only the generated blocks. Can be linked to a temporary scene or explicitly retained."""

    def __init__(self, scene, collection=None, render=False, gray=False):
        self.scene = scene
        self.collection = collection or scene.collection
        self.unit = 1000 * scene.unit_settings.scale_length
        check(self.unit > 0, "单位无效")
        self.render = render
        self.gray = gray
        self.objects = []
        self.blocks = []
        self.materials = {}
        self.parts = {}
        self.details = {}
        self.outputs = {}

    def mat(self, name, direction="自动"):
        if self.gray:
            name = "灰模"
        key = (name, direction if name in ("墨缎", "紫缎") else "自动")
        if key not in self.materials:
            self.materials[key] = material(*key)
        return self.materials[key]

    def block(self, registry, name, *args):
        data = registry.new(name, *args)
        self.blocks.append((registry, data))
        return data

    def attach(self, data, mat, direction="自动"):
        obj = bpy.data.objects.new(data.name, data)
        self.objects.append(obj)
        obj["造型台试样"] = True
        obj["生成器"] = OWNER
        obj.hide_render = not self.render
        obj.show_wire = False
        data.materials.append(self.mat(mat, direction))
        self.collection.objects.link(obj)
        return obj

    def body(self, spec, mesh, raw):
        data = self.block(bpy.data.meshes, "试样 · " + spec["名称"])
        p = (mesh["v"] / self.unit).astype("f")
        data.from_pydata(p.tolist(), [], mesh["faces"])
        data.update()
        check(not data.validate() and len(data.polygons) == len(mesh["faces"]), "放样回装拓扑发生变化")
        check(np.array_equal(array(data.vertices, "co", 3), p), "放样回装点位发生变化")
        if "函数网格" in mesh:
            rows, n = material_grid(mesh)
            mesh["UV缝边"] = function_uv(data, mesh, rows, n)
            label_grid(data, rows, n, mesh["函数网格"]["类型"] == "球面")
            side_count = int(np.prod(mesh["函数网格"].get("格数", [0, 0])))
            if mesh["函数网格"].get("耳廓") or spec.get("光滑"):
                side_count = len(data.polygons)
        else:
            unwrap(data, mesh)
            side_count = (len(mesh["轴"]) - 1) * mesh["环点"]
        smooth = np.arange(len(data.polygons)) < side_count
        if smooth.all():
            # BMesh drops empty sharp_face flags. Remove them before hashing so a selection
            # round trip stays identical, while an actual shading change remains protected.
            data.shade_smooth()
        else:
            data.polygons.foreach_set("use_smooth", smooth)
        obj = self.attach(data, spec["材质"], spec["布纹"])
        if spec.get("面组"):
            slots = np.zeros(len(data.polygons), dtype="i")
            names = [spec["材质"]]
            tags = {}
            for a, b, tag, mat in spec["面组"]:
                if not self.gray:
                    if mat not in names:
                        names.append(mat)
                        data.materials.append(self.mat(mat, spec["布纹"]))
                    slots[a:b] = names.index(mat)
                group = tags.get(tag)
                if group is None:
                    group = tags[tag] = obj.vertex_groups.new(name=tag)
                ids = sorted({k for face in mesh["faces"][a:b] for k in face})
                group.add(ids, 1.0, "REPLACE")
            data.polygons.foreach_set("material_index", slots)
        if spec["分色"] and not self.gray:
            side = (len(mesh["轴"]) - 1) * mesh["环点"]
            slots = np.zeros(len(data.polygons), dtype="i")
            names = [spec["材质"]]
            for section, mat in spec["分色"]:
                if mat not in names:
                    names.append(mat)
                    data.materials.append(self.mat(mat, spec["布纹"]))
                slots[round(section * mesh["步数"]) * mesh["环点"] : side] = names.index(mat)
            slots[side + 1 :: 2] = slots[side - 1]
            data.polygons.foreach_set("material_index", slots)
        obj["放样配方"] = canonical(raw)
        obj["部件"] = spec["名称"]
        obj["组合放样"] = "部件" in raw
        obj["部件数"] = len(raw["部件"]) if "部件" in raw else 1
        obj["装饰数"] = len(mesh["装饰"])
        if spec["厚度"]:
            mod = obj.modifiers.new("放样 · 内厚", "SOLIDIFY")
            mod.thickness = spec["厚度"] / self.unit
            mod.offset = -1
            mod.use_even_offset = True
            mod.use_quality_normals = True
        if "original" in mesh:
            obj.shape_key_add(name="修后", from_mix=False)
            key = obj.shape_key_add(name="修前", from_mix=False)
            key.data.foreach_set("co", (mesh["original"] / self.unit).astype("f").ravel())
            key.value = 0
        data.update()
        obj["放样网格指纹"] = fingerprint(data)
        obj["放样单位"] = self.unit
        self.parts[spec["名称"]] = obj
        return obj

    def decorate(self, ob, info, original):
        name = ob.name + " · " + info["类型"]
        unit = self.unit
        if info["类型"] == "饰线":
            data = self.block(bpy.data.curves, name, "CURVE")
            data.dimensions = "3D"
            data.bevel_depth = info["半径"] / unit
            data.bevel_resolution = 2
            data.use_fill_caps = True
            for pts in info["坐标"]:
                spline = data.splines.new("POLY")
                spline.points.add(len(pts) - 1)
                spline.points.foreach_set(
                    "co", np.column_stack([pts / unit, np.ones(len(pts))]).astype("f").ravel()
                )
                spline.use_cyclic_u = info["闭合"]
        else:
            import bmesh

            data = self.block(bpy.data.meshes, name)
            bm = bmesh.new()
            try:
                bmesh.ops.create_icosphere(bm, subdivisions=2, radius=info["半径"] / unit)
                bm.verts.index_update()
                vertices = np.array([v.co[:] for v in bm.verts])
                triangles = np.array([[v.index for v in f.verts] for f in bm.faces])
            finally:
                bm.free()
            centers = np.vstack(info["坐标"])
            xyz = (centers[:, None, :] / unit + vertices).reshape(-1, 3)
            faces = (triangles + np.arange(len(centers))[:, None, None] * len(vertices)).reshape(-1, 3)
            data.from_pydata(xyz.tolist(), [], faces.tolist())
            if original:
                shift = np.repeat((np.vstack(original["坐标"]) - centers) / unit, len(vertices), axis=0)
            data.polygons.foreach_set("use_smooth", np.full(len(data.polygons), info["材质"] != "紫晶"))
            data.update()
        detail = self.attach(data, info["材质"])
        detail.parent = ob
        detail["装饰"] = info["类型"]
        self.details[detail] = info
        if original is not None:
            detail.shape_key_add(name="修后", from_mix=False)
            key = detail.shape_key_add(name="修前", from_mix=False)
            initial = (
                np.vstack(original["坐标"]) / unit
                if info["类型"] == "饰线"
                else array(data.vertices, "co", 3).astype(float) + shift
            )
            check(len(key.data) == len(initial), "装饰对照拓扑不符")
            key.data.foreach_set("co", initial.astype("f").ravel())
            driver = key.driver_add("value").driver
            driver.type = "AVERAGE"
            v = driver.variables.new()
            v.type = "SINGLE_PROP"
            # Reference the owner first. A naked Key ID may be traversed before its mesh
            # during Blender's partial library write, losing the owner link on import.
            v.targets[0].id_type = "MESH"
            v.targets[0].id = ob.data
            v.targets[0].data_path = 'shape_keys.key_blocks["修前"].value'
            data.update_tag()
        detail["放样网格指纹"] = fingerprint(data)
        return detail

    def populate(self, raw):
        for spec, mesh, info in samples(raw):
            obj = self.body(spec, mesh, raw)
            if "函数网格" in mesh:
                p = array(obj.data.vertices, "co", 3).astype(float) * self.unit
                error = np.linalg.norm(p - mesh["v"], axis=1)
                info["回装点位最大误差mm"] = round(float(error.max()), 10)
                info["UV缝边"] = mesh["UV缝边"]
            if spec.get("面组"):
                info["面组"] = spec["面组"]
            self.outputs[spec["名称"]] = info
            before = (
                ornaments(dict(mesh, v=mesh["original"]), spec)
                if "original" in mesh and mesh["装饰"]
                else [None] * len(mesh["装饰"])
            )
            for i, (trim, old) in enumerate(zip(mesh["装饰"], before, strict=True)):
                detail = self.decorate(obj, trim, old)
                detail["装饰序"] = i
        return self

    def clear(self):
        for ob in reversed(self.objects):
            if bpy.data.objects.get(ob.name) == ob:
                bpy.data.objects.remove(ob, do_unlink=True)
        for registry, block in reversed(self.blocks):
            if block.users == 0:
                registry.remove(block)
        for m in self.materials.values():
            if not m.users:
                bpy.data.materials.remove(m)
        self.objects.clear()
        self.blocks.clear()
        self.materials.clear()
        self.details.clear()


def create(c, raw):
    assembly = Assembly(c.scene, c.collection)
    try:
        assembly.populate(raw)
        return assembly
    except Exception:
        assembly.clear()
        raise


def matches_face_groups(obj, sections):
    """Allow only the exact unit weights created by Assembly.body, including shared boundaries."""
    if not sections:
        return not obj.vertex_groups
    groups = obj.vertex_groups
    tags = list(dict.fromkeys(name for _, _, name, _ in sections))
    if tags != [g.name for g in groups] or any(g.lock_weight for g in groups):
        return False
    data = obj.data
    starts = np.r_[array(data.polygons, "loop_start", 1, "i").ravel(), len(data.loops)]
    indices = array(data.loops, "vertex_index", 1, "i").ravel()
    expected = {name: set() for name in tags}
    for a, b, name, _ in sections:
        if not 0 <= a < b < len(starts):
            return False
        expected[name].update(indices[starts[a]:starts[b]].tolist())
    members = list(expected.values())
    for vertex in data.vertices:
        for weight in vertex.groups:
            if (weight.weight != 1 or not 0 <= weight.group < len(groups)
                    or vertex.index not in members[weight.group]):
                return False
            members[weight.group].remove(vertex.index)
    return not any(members)


def unchanged(obj, parent, usage, sections=()):
    before = obj.data
    check(
        obj.get("生成器") == OWNER
        and before.users == 1
        and not obj.library
        and not before.library
        and not obj.animation_data
        and not before.animation_data
        and not before.use_fake_user
        and not before.keys()
        and matches_face_groups(obj, sections)
        and not obj.constraints
        and not obj.override_library
        and all(slot.link == "DATA" for slot in obj.material_slots),
        "含外部引用、绑定或自定义数据，已保留。请另建试样",
    )
    check(obj.type != "MESH" or not before.has_custom_normals, "网格有手工法线，已保留")
    if parent:
        check(
            not obj.children
            and obj.parent == parent
            and not obj.modifiers
            and obj.parent_type == "OBJECT"
            and obj.matrix_basis.is_identity
            and obj.matrix_parent_inverse.is_identity,
            "装饰另有挂件或变换，请另建试样",
        )
    key = before.shape_keys
    allowed = {obj, key}
    if not parent:
        allowed.update(detail.data.shape_keys for detail in obj.children)
    check(usage.get(before, set()) <= allowed, "有其他对象引用试样数据，请另建试样")
    if key:
        # Blender drivers use weak ID pointers. The number of users need not include them.
        users = usage.get(key, set())
        owners = {before}
        if not parent:
            owners.update(detail.data.shape_keys for detail in obj.children)
        check(
            key.use_relative and not key.keys() and not key.use_fake_user and users <= owners,
            "形态键共享或含自定义数据，请另建试样",
        )
        anim = key.animation_data
        if parent:
            check(
                anim and not anim.action and not anim.nla_tracks and len(anim.drivers) == 1,
                "装饰有自定义动画，请另建试样",
            )
            fc = anim.drivers[0]
            dr = fc.driver
            check(
                not fc.mute
                and dr.type == "AVERAGE"
                and len(dr.variables) == 1
                and dr.variables[0].type == "SINGLE_PROP"
                and dr.variables[0].targets[0].id == parent.data
                and fc.data_path == 'key_blocks["修前"].value'
                and dr.variables[0].targets[0].data_path == 'shape_keys.key_blocks["修前"].value',
                "装饰驱动已变化，已保留。请另建试样",
            )
        else:
            check(not anim, "形态键带动画，请另建试样")
    check(
        obj.get("放样网格指纹") == fingerprint(before), "网格、曲线或形态键有手工改动，已保留。请另建试样"
    )


def update(c, ob, raw):
    """Atomically replace generated geometry, retaining object identities and material edits."""
    from . import json_io as json

    from .atelier import component

    check(
        ob and ob.type == "MESH" and ob.get("生成器") == OWNER and ob.get("放样配方"),
        "请先选单件放样试样",
    )
    check(c.mode == "OBJECT" and not ob.parent and ob.get("部件数") == 1, "请选单件、未绑定的试样")
    check(c.scene.unit_settings.scale_length * 1000 == ob.get("放样单位"), "场景单位已改变")
    old = ob["放样配方"]
    check(old != canonical(raw), "配方未变化")
    source = component(json.loads(old))
    target = component(raw)
    check(
        {k: v for k, v in source.items() if k != "形体"} == {k: v for k, v in target.items() if k != "形体"}
        and ("部件" in raw) == ob.get("组合放样"),
        "原位只替换单件形体，改材质、厚度或装饰布局请另建",
    )
    check(
        len(ob.modifiers) == int(bool(source["厚度"]))
        and (
            not ob.modifiers
            or (
                ob.modifiers[0].type == "SOLIDIFY"
                and ob.modifiers[0].offset == -1
                and abs(ob.modifiers[0].thickness * ob["放样单位"] - source["厚度"]) < 1e-5
            )
        ),
        "修改器已变化，请另建试样",
    )
    children = sorted(ob.children, key=lambda x: x.get("装饰序", -1))
    check(
        len(children) == ob["装饰数"] and [x.get("装饰序") for x in children] == list(range(len(children))),
        "挂件已增删，请另建试样",
    )
    objects = [ob, *children]
    sections = source["面组"]
    if sections:
        check(source["形体"].get("函数面") == target["形体"].get("函数面"),
              "带面组的单件仅原位更新同一底面上的修形")
    check(all(x.type in {"MESH", "CURVE"} for x in children), "出现非放样挂件，请另建试样")
    key_ids = {x.data.shape_keys for x in objects if x.data.shape_keys}
    usage = bpy.data.user_map(subset=key_ids | {x.data for x in objects})
    for obj in objects:
        unchanged(obj, None if obj == ob else ob, usage, sections if obj == ob else ())
    fresh = create(c, raw)
    swaps = []
    previous = ob.get("上次放样配方")
    try:
        check(len(objects) == len(fresh.objects), "新配方改变了挂件结构")
        for obj, candidate in zip(objects, fresh.objects):
            check(obj.type == candidate.type and obj.get("装饰") == candidate.get("装饰"), "装饰类型不一致")
            new, before = candidate.data, obj.data
            if obj == ob and sections:
                check(matches_face_groups(candidate, sections), "新配方面组或权重变化")
                candidate.vertex_groups.active_index = obj.vertex_groups.active_index
            check(len(before.materials) == len(new.materials), "原材质槽已变动，已保留")
            for i, mat in enumerate(before.materials):
                new.materials[i] = mat
            swaps.append(
                (obj, before, new, obj.active_shape_key_index, obj["放样网格指纹"], fingerprint(new))
            )
        try:
            for obj, before, new, _, _, stamp in swaps:
                obj.data = new
                obj.active_shape_key_index = 0
                obj["放样网格指纹"] = stamp
            ob["上次放样配方"] = old
            ob["放样配方"] = canonical(raw)
        except Exception:
            for obj, before, new, active, old_stamp, _ in swaps:
                obj.data = before
                obj.active_shape_key_index = active
                obj["放样网格指纹"] = old_stamp
            ob["放样配方"] = old
            if previous is None:
                if "上次放样配方" in ob:
                    del ob["上次放样配方"]
            else:
                ob["上次放样配方"] = previous
            raise
    finally:
        fresh.clear()
    for obj, before, new, *_ in reversed(swaps):
        if not before.users:
            name = before.name
            registry = bpy.data.curves if obj.type == "CURVE" else bpy.data.meshes
            registry.remove(before)
            new.name = name
    return ob


def read_cage(c):
    from . import json_io as json

    import bmesh

    from .atelier import component
    from .loft import build

    ob = c.active_object
    check(
        c.mode == "EDIT_MESH"
        and ob
        and ob.get("生成器") == OWNER
        and ob.get("放样配方")
        and len(c.objects_in_mode) == 1,
        "请只编辑一个放样主体",
    )
    check(
        ob.active_shape_key_index == 0
        and (not ob.data.shape_keys or all(k.value == 0 for k in list(ob.data.shape_keys.key_blocks)[1:])),
        "请回到修后基形，关闭对照",
    )
    check(c.scene.unit_settings.scale_length * 1000 == ob.get("放样单位"), "场景单位已改变")
    raw = json.loads(ob["放样配方"])
    name = ob["部件"]
    mesh, _ = build(component(raw, name)["形体"])
    bm = bmesh.from_edit_mesh(ob.data)
    rows, n = material_grid(mesh)
    labelled = len(bm.verts) if mesh.get("函数网格", {}).get("类型") == "球面" else rows * n
    layers = [bm.verts.layers.int.get(a) for a in ("纵环", "周向")]
    check(
        all(layers) and len(bm.verts) == len(mesh["v"]) and len(bm.faces) == len(mesh["faces"]),
        "材料属性或拓扑已变，无法回收选点",
    )
    check(
        all((v[layers[0]], v[layers[1]]) == divmod(i, n) for i, v in enumerate(bm.verts) if i < labelled),
        "材料点序已变，请从配方新建",
    )
    check(
        all([v.index for v in face.verts] == expected for face, expected in zip(bm.faces, mesh["faces"])),
        "网格接线已变，不能按原配方重放",
    )
    p = np.asarray([v.co[:] for v in bm.verts], dtype=float) * ob["放样单位"]
    changed = set(np.flatnonzero(np.linalg.norm(p - mesh["v"], axis=1) > 1e-4))
    return ob, raw, name, mesh, bm, p, changed


def select_report(c, report):
    """Resolve the whole report before changing selection, including shape identity and point order."""
    import bmesh

    from .atelier import component, shape_id
    from .loft import anchor

    check(type(report) is dict, "请粘贴取点或图点结果")
    ob, raw, name, mesh, bm, p, changed = read_cage(c)
    check(not changed, "已有手动移点，请先回收或撤回")
    rows = report.get("图点", [report])
    check(type(rows) is list and 1 <= len(rows) <= 64, "请粘贴 1–64 项图点或单份取点")
    stamp = shape_id(component(raw, name)["形体"])
    ids = []
    for item in rows:
        check(type(item) is dict and item.get("命中", "主体") == "主体", "选点仅支持主体，不能含背景或挂饰")
        check(
            item.get("部件") == name and item.get("形体签名") == stamp,
            "报告与当前部件或配方不符，请重新取点",
        )
        position = item.get("吸附材料点", item.get("定位"))
        info = mesh.get("函数网格", {})
        if info.get("类型") == "直建":
            check(type(position) is int and 0 <= position < len(bm.verts), "直建报告缺有效点号")
        else:
            check(
                type(position) is dict and set(position) == ({"UV"} if info else {"截面", "角度"}),
                "报告缺材料位置",
            )
        index = anchor(mesh, position)
        check(type(item.get("点")) is int and index == item["点"], "点序变化，已保留原选区")
        ids.append(index)
    bm.verts.ensure_lookup_table()
    check(all(not bm.verts[i].hide for i in ids), "目标有隐藏点，先取消隐藏")
    for seq in (bm.faces, bm.edges, bm.verts):
        for e in seq:
            e.select = False
    bm.select_history.clear()
    bm.select_mode = {"VERT"}
    c.tool_settings.mesh_select_mode = (True, False, False)
    for i in dict.fromkeys(ids):
        bm.verts[i].select_set(True)
        bm.select_history.add(bm.verts[i])
    bmesh.update_edit_mesh(ob.data, loop_triangles=False, destructive=False)
    return len(set(ids))


def picked_recipe(c, offset, radius, capture):
    """Read edit-mode controls without switching mode or writing to the source cage."""
    from .atelier import change, component
    from .loft import build, material_point

    ob, raw, name, mesh, bm, p, changed = read_cage(c)
    selected = [v for v in bm.verts if v.select and not v.hide]
    check(1 <= len(selected) <= 16, "请只选 1–16 个控制点")
    if capture:
        check(
            changed and changed.issubset({v.index for v in selected}),
            "回收手调只记录选中的移点，请选中所有手动移动的点",
        )
    else:
        check(not changed, "已手调的点请选择回收手调，以免遗漏")
    controls = []
    for v in selected:
        i = v.index
        pos = material_point(mesh, i)
        controls.append(
            dict(定位=pos, 目标=p[i].round(7).tolist()) if capture else dict(定位=pos, 法向=offset)
        )
    pen = dict(控点=controls, 半径=radius)
    result = change(raw, name, [("加笔", pen)])
    _, log = build(component(result, name)["形体"])
    return result, log["修形"][-1]
