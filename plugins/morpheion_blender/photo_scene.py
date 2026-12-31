# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A lighting-only duplicate scene. Share the supplied geometry, keep the source rig and camera alive."""

from . import json_io as json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .core import check
from .paint_bind import signature
from .photo_recipe import matrix, recipe
from .photo_sky import compositor, set_sky, sky
from .pose import stamp
from .routes import canonical
from .swatch import color
from .workbench import fingerprint

ATTR = "造型台摄影场景"
OWNER = "morpheion_agentkit.photo.1"


def _isolate(source, scene, created):
    # Only clone the branches that contain old photographic equipment.
    def affected(group):
        return any(x.type in ("LIGHT", "CAMERA") for x in group.all_objects)

    copied = {}

    def convert(group):
        for x in list(group.objects):
            if x.type in ("LIGHT", "CAMERA"):
                group.objects.unlink(x)
        for child in list(group.children):
            if not affected(child):
                continue
            if child not in copied:
                new = child.copy()
                copied[child] = new
                created.append(new)
                new.name = "分灯 · " + child.name
                convert(new)
            group.children.unlink(child)
            group.children.link(copied[child])

    convert(scene.collection)
    check(
        set(scene.objects) == {x for x in source.objects if x.type not in ("LIGHT", "CAMERA")},
        "灯光隔离后对象集有变化",
    )
    return list(copied.values())


def _add(scene, rows, name, data):
    obj = bpy.data.objects.new(name, data)
    rows.append(obj)
    scene.collection.objects.link(obj)
    return obj


def _new(c, doc, st, created):
    src = c.scene
    copied = _isolate(src, st, created["branches"])
    st.name = doc["名称"]
    st.render.engine = "BLENDER_EEVEE_NEXT"
    st.render.resolution_percentage = 100
    st.render.pixel_aspect_x = 1.0
    st.render.pixel_aspect_y = 1.0
    st.render.use_border = False
    st.render.use_sequencer = False
    st.render.use_single_layer = True
    st.render.film_transparent = False
    st.render.dither_intensity = 0.5
    st.render.image_settings.file_format = "PNG"
    st.render.image_settings.color_mode = "RGB"
    st.render.image_settings.color_depth = "8"
    st.view_settings.view_transform = "Standard"
    st.view_settings.look = "None"
    st.view_settings.gamma = 1.0
    st.view_settings.use_curve_mapping = False
    st.eevee.taa_render_samples = doc["采样"]
    st.eevee.shadow_ray_count = 3
    st.eevee.shadow_step_count = 8
    st.eevee.use_shadows = True
    st.eevee.use_raytracing = False
    if any(s["辉光"] > 0 for s in doc["灯组"]):
        compositor(st, src, c.view_layer.name)
    else:
        st.use_nodes = False
    items = created["objects"]
    w = bpy.data.worlds.new("摄影 · 环境")
    created["world"] = w
    st.world = w
    w.use_nodes = True
    w.node_tree.nodes.clear()
    a = w.node_tree.nodes.new("ShaderNodeBackground")
    a.name = "环境色"
    b = w.node_tree.nodes.new("ShaderNodeOutputWorld")
    b.location = (275, 0)
    w.node_tree.links.new(a.outputs[0], b.inputs["Surface"])
    lens = _add(st, items, "摄影 · 取景器", bpy.data.cameras.new("摄影 · 机位"))
    lens.data.sensor_fit = "HORIZONTAL"
    lens.data.sensor_width = 36
    st.camera = lens
    lamps = []
    for j in range(max(len(x["灯"]) for x in doc["灯组"])):
        tag = f"摄影 · 光源 {j + 1:02}"
        lamp = _add(st, items, tag, bpy.data.lights.new(tag, "SUN"))
        lamps.append(lamp.name)
    plane = _add(st, items, "摄影 · 背景", bpy.data.meshes.new("摄影 · 幕布"))
    plane.parent = lens
    plane.hide_select = True
    plane.visible_shadow = False
    plane.display_type = "WIRE"
    mesh = plane.data
    mesh.from_pydata(
        [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)], [], [(0, 1, 2, 3)]
    )
    mesh.update()
    uv = mesh.uv_layers.new(name="摄影坐标")
    uv.uv.foreach_set("vector", np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], "f"))
    material = sky("摄影 · 幕色")
    created["card"] = material
    mesh.materials.append(material)
    return dict(
        类型=OWNER,
        原场景=src.name,
        视图层=c.view_layer.name,
        摄影=st.name,
        取景器=lens.name,
        灯=lamps,
        幕布=plane.name,
        环境=w.name,
        支路=[x.name for x in copied],
        配方=doc,
        原灯数=sum(x.type == "LIGHT" for x in src.objects),
    )


def _install(c, reel, index, level):
    st = c.scene
    doc = reel["配方"]
    check(
        type(index) is int
        and 0 <= index < len(doc["机位"])
        and type(level) is int
        and 0 <= level < len(doc["灯组"]),
        "指定的机位或灯组超出范围",
    )
    spec = doc["机位"][index]
    photo = doc["灯组"][level]
    unit = st.unit_settings.scale_length * 1000.0
    cam = st.objects[reel["取景器"]]
    plate = st.objects[reel["幕布"]]
    width, height = spec["尺寸"]
    st.render.resolution_x, st.render.resolution_y = width, height
    distance = spec["视距mm"]
    span = spec["画宽mm"]
    back = distance + max(span * 2, 3200.0)
    ortho = spec["镜头"] == "正交"
    cam.matrix_world = Matrix(matrix(spec, unit).tolist())
    cam.data.type = "ORTHO" if ortho else "PERSP"
    cam.data.ortho_scale = span / unit
    cam.data.lens = 50.0 if ortho else 36.0 * distance / span
    cam.data.clip_start = max(0.001, distance * 0.002 / unit)
    cam.data.clip_end = back * 1.8 / unit
    cam.data.display_size = span * 0.1 / unit
    dx, dy = spec.get("镜移", (0, 0))
    cam.data.shift_x, cam.data.shift_y = dx, dy
    extent = span / unit * (1.0 if ortho else back / distance)
    plate.location = (dx * extent, dy * extent, -back / unit)
    sx = extent * 1.002
    plate.scale = (sx, sx * height / width, 1.0)
    set_sky(plate.data.materials[0], photo["背景"], width / height)
    st.world.node_tree.nodes["环境色"].inputs[0].default_value = (*color(photo["环境"]), 1.0)
    st.view_settings.exposure = photo["曝光"]
    if st.use_nodes:
        g = st.node_tree.nodes["漫射辉光"]
        g.inputs["Strength"].default_value = photo["辉光"]
        g.mute = photo["辉光"] <= 0
    st.render.use_compositing = photo["辉光"] > 0
    for n, key in enumerate(reel["灯"]):
        lamp = st.objects[key]
        lamp.hide_viewport = lamp.hide_render = n >= len(photo["灯"])
        if n >= len(photo["灯"]):
            lamp.data.energy = 0.0
            lamp.location = (0.0, 0.0, 0.0)
            lamp.rotation_euler = (0.0, 0.0, 0.0)
            lamp.data.color = (1.0, 1.0, 1.0)
            lamp.data.angle = 0.0
            lamp.data.use_shadow = False
            continue
        d = photo["灯"][n]
        direction = Vector(d["方向"]).normalized()
        lamp.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
        lamp.location = Vector(spec["中心mm"]) / unit + direction * span / unit
        lamp.data.energy = d["能量"]
        lamp.data.color = color(d["色号"])
        lamp.data.use_shadow = d["投影"]
        lamp.data.angle = math.radians(d["角宽度"])
    reel["当前"] = [index, level]
    c.view_layer.update()
    check(st.camera == cam and st.render.engine == "BLENDER_EEVEE_NEXT", "摄影机位或引擎改变")
    _project(st, spec)
    return dict(机位=spec["名称"], 灯组=photo["名称"], 画幅=spec["尺寸"])


def _project(st, spec):
    from bpy_extras.object_utils import world_to_camera_view

    unit = st.unit_settings.scale_length * 1000.0
    transform = matrix(spec, unit)
    mid = np.asarray(spec["中心mm"]) / unit
    w, h = spec["尺寸"]
    residual = []
    dx, dy = spec.get("镜移", (0, 0))
    for u, v in ((0.5, 0.5), (1.0, 0.5), (0.5, 1.0), (0.12, 0.08)):
        local = np.array([u - 0.5 + dx, (v - 0.5) * h / w + dy, 0.0]) * spec["画宽mm"] / unit
        pt = Vector(mid + transform[:3, :3] @ local)
        x, y, z = world_to_camera_view(st, st.camera, pt)
        check(z > st.camera.data.clip_start and z < st.camera.data.clip_end, "机位基准点被裁切")
        residual.extend([abs(x - u) * w, abs(y - v) * h])
    check(max(residual) < 0.12, f"焦平面定位差 {max(residual):.4f} 像素")
    return max(residual)


def _fields(o, names):
    def value(k):
        v = getattr(o, k)
        if v is None or isinstance(v, (str, int, float, bool)):
            return v
        if hasattr(v, "name"):
            return v.name
        return list(v)

    return {k: value(k) for k in names.split() if hasattr(o, k)}


def _nodes(tree):
    if not tree:
        return None
    check(not tree.animation_data, "保留节点动画")

    def inputs(n):
        return [_fields(x, "identifier default_value") for x in n.inputs]

    return [
        sorted(
            (
                n.name,
                n.bl_idname,
                inputs(n),
                _fields(n, "label mute glare_type quality scene layer is_active_output"),
            )
            for n in tree.nodes
        ),
        sorted(
            [x.from_node.name, x.from_socket.identifier, x.to_node.name, x.to_socket.identifier, x.is_muted]
            for x in tree.links
        ),
    ]


def _camera_mirror(data):
    # Blender serializes a legacy Cycles panorama group even on a new
    # orthographic EEVEE camera. Only allow the exact mirror of the signed camera fields.
    fields = [
        "panorama_type",
        "fisheye_fov",
        "fisheye_lens",
        "latitude_min",
        "latitude_max",
        "longitude_min",
        "longitude_max",
        *[f"fisheye_polynomial_k{k}" for k in range(5)],
    ]
    if set(data.keys()) - {"cycles"}:
        return False
    props = data.bl_rna.properties
    expected = {}
    for k in fields:
        value = getattr(data, k)
        expected[k] = props[k].enum_items[value].value if k == "panorama_type" else value
    legacy = data.get("cycles")
    return legacy is None or (hasattr(legacy, "to_dict") and legacy.to_dict() == expected)


def _device(ob):
    check(
        not ob.constraints
        and not ob.modifiers
        and not ob.animation_data
        and not ob.data.animation_data
        and ob.mode == "OBJECT"
        and not ob.keys()
        and (_camera_mirror(ob.data) if ob.type == "CAMERA" else not ob.data.keys()),
        "设备已被编辑或添加动画",
    )
    values = _fields(
        ob,
        "name data location rotation_mode rotation_euler scale delta_location delta_rotation_euler delta_scale parent hide_viewport hide_render visible_shadow hide_select",
    )
    info = _fields(
        ob.data,
        "name type energy color angle use_shadow use_nodes lens ortho_scale sensor_width sensor_fit clip_start clip_end shift_x shift_y",
    )
    values["父变换"] = [list(row) for row in ob.matrix_parent_inverse]
    if ob.type == "MESH":
        check(len(ob.material_slots) == 1 and ob.material_slots[0].link == "DATA", "背景材质槽变更")
        info.update(画板=fingerprint(ob.data), 背景=signature(ob.data.materials[0]))
    if ob.type == "CAMERA":
        info.update(
            景深=_fields(ob.data.dof, "use_dof focus_object focus_distance aperture_fstop"),
            镜面=_fields(
                ob.data,
                "panorama_type fisheye_fov fisheye_lens latitude_min latitude_max longitude_min longitude_max fisheye_polynomial_k0 fisheye_polynomial_k1 fisheye_polynomial_k2 fisheye_polynomial_k3 fisheye_polynomial_k4",
            ),
        )
    return [values, info]


def children(group):
    return [group.name, sorted(x.name for x in group.objects), sorted(x.name for x in group.children)]


def _devices(st, state):
    return [st.objects[n] for n in (state["取景器"], state["幕布"], *state["灯"])]


def _guard(st, state, *, without=None):
    check(
        st.name == state["摄影"]
        and st.camera
        and st.camera.name == state["取景器"]
        and st.world
        and st.world.name == state["环境"]
        and not st.world.animation_data
        and not st.world.keys()
        and not st.animation_data
        and not (st.sequence_editor and st.sequence_editor.strips),
        "机位或环境已被手改",
    )
    source = bpy.data.scenes[state["原场景"]]
    group = children(st.collection)
    details = [children(bpy.data.collections[n]) for n in state["支路"]]
    props = [
        _fields(st, "name use_nodes frame_start frame_end frame_step"),
        st.unit_settings.scale_length,
        _fields(st.view_settings, "view_transform look exposure gamma use_curve_mapping"),
        _fields(
            st.render,
            "resolution_x resolution_y resolution_percentage engine pixel_aspect_x pixel_aspect_y use_border use_compositing use_sequencer film_transparent use_single_layer",
        ),
        _fields(
            st.eevee, "taa_render_samples use_shadows shadow_ray_count shadow_step_count use_raytracing"
        ),
        _fields(st.render.image_settings, "file_format color_mode color_depth"),
        sorted((m.name, m.frame, m.camera.name if m.camera else "") for m in st.timeline_markers),
        [[v.name, v.use, v.material_override.name if v.material_override else ""] for v in st.view_layers],
    ]
    links = sorted(o.name for o in st.objects)
    shared = [o for o in source.objects if o.type not in ("LIGHT", "CAMERA")]
    own = _devices(st, state)
    check(set(st.objects) == set(own) | set(shared), "摄影中添加或移动了物件，请保留修改")
    if without is not None:
        check(st.collection.children.get(without.name)==without and source.collection.children.get(without.name)==without,"要求两个场景共享指定集合")
        group[2].remove(without.name)
        hidden=set(without.objects)
        links=sorted(o.name for o in st.objects if o not in hidden)
    return stamp(
        [
            props,
            group,
            details,
            links,
            [_device(x) for x in own],
            _nodes(st.world.node_tree),
            _nodes(st.node_tree),
        ]
    )


def _components(st, info):
    group = _devices(st, info)
    return dict(
        objects=group,
        branches=[bpy.data.collections[n] for n in info["支路"]],
        world=st.world,
        card=group[1].data.materials[0],
    )


def _delete(c, src, st, parts):
    if c.window.scene == st:
        pane = c.view_layer.name
        c.window.scene = src
        if pane in src.view_layers:
            c.window.view_layer = src.view_layers[pane]
    bpy.data.scenes.remove(st)
    for obj in reversed(parts["objects"]):
        data, kind = obj.data, obj.type
        bpy.data.objects.remove(obj, do_unlink=True)
        if not data.users:
            target = {"LIGHT": bpy.data.lights, "MESH": bpy.data.meshes, "CAMERA": bpy.data.cameras}[kind]
            target.remove(data)
    remaining = list(parts["branches"])
    while remaining:
        free = [col for col in remaining if not col.users]
        if not free:
            break
        for col in free:
            remaining.remove(col)
            bpy.data.collections.remove(col)
    if parts.get("card") and not parts["card"].users:
        bpy.data.materials.remove(parts["card"])
    if parts.get("world") and not parts["world"].users:
        bpy.data.worlds.remove(parts["world"])
    c.view_layer.update()


def _save(st, r):
    r["校验"] = _guard(st, r)
    _save_original(st,r)


def _save_original(st,r):
    st[ATTR] = canonical(dict(记录=r, 摘要=stamp(r)))


def verify(c):
    st = c.scene
    check(
        c.window and c.window.scene == st and st and ATTR in st and c.mode == "OBJECT",
        "在物体模式选择摄影场景",
    )
    record = json.loads(st[ATTR])
    r = record["记录"]
    check(
        r["类型"] == OWNER
        and record["摘要"] == stamp(r)
        and c.view_layer.name == r["视图层"]
        and st.name == r["摄影"]
        and r["原场景"] in bpy.data.scenes
        and st != bpy.data.scenes[r["原场景"]],
        "原场景或摄影清单已改变",
    )
    check(r["校验"] == _guard(st, r), "摄影机、灯光、画幅或节点已改变，保留手改")
    if "配套物件" in r:
        from .photo_mount import validate
        validate(st,r)
    parts = _components(st, r)
    ids = [
        *parts["objects"],
        *(o.data for o in parts["objects"]),
        *parts["branches"],
        st.world,
        parts["card"],
    ]
    allowed = {st, st.collection, *ids}
    check(
        not st.use_fake_user
        and not st.asset_data
        and bpy.data.user_map(subset={st})[st] <= {st, c.window_manager}
        and all(w.scene != st or w == c.window for w in c.window_manager.windows),
        "摄影场景已被其他窗口或工程引用",
    )
    uses = bpy.data.user_map(subset=set(ids))
    for item in ids:
        check(
            not item.use_fake_user and not item.asset_data and uses[item] <= allowed,
            "摄影设备另有使用者 " + item.name,
        )
    return r


def _instance_lit(objects):
    visited = set()

    def scan(items):
        for item in items:
            if item.instance_type != "COLLECTION" or not item.instance_collection:
                continue
            group = item.instance_collection
            if group in visited:
                continue
            visited.add(group)
            if any(o.type == "LIGHT" for o in group.all_objects) or scan(group.all_objects):
                return True
        return False

    return scan(objects)


def create(c, spec):
    doc = recipe(spec)
    source = c.scene
    check(
        c.mode == "OBJECT"
        and c.window
        and source
        and c.window.scene == source
        and ATTR not in source
        and not source.library
        and not source.override_library,
        "请从本地原场景创建摄影场景",
    )
    check(
        not source.animation_data
        and not (source.sequence_editor and source.sequence_editor.strips)
        and not _instance_lit(source.objects),
        "摄影分场暂不支持场景动画、视频序列或实例内的潜在光源",
    )
    current = c.active_object
    hidden = [
        o
        for o in source.objects
        if o.type not in ("LIGHT", "CAMERA") and o.name in c.view_layer.objects and o.hide_get()
    ]
    pane = c.view_layer.name
    st = source.copy()
    parts = dict(objects=[], branches=[])
    try:
        for marker in st.timeline_markers:
            if marker.camera:
                marker.camera = None
        r = _new(c, doc, st, parts)
        c.window.scene = st
        c.window.view_layer = st.view_layers[pane]
        c.view_layer.update()
        for o in hidden:
            if o.name in c.view_layer.objects:
                o.hide_set(True)
        if current and current.name in c.view_layer.objects:
            c.view_layer.objects.active = current
        shot = _install(c, r, 0, 0)
        _save(st, r)
        check(verify(c) == r, "新摄影场景无法读回")
        return dict(
            shot,
            场景=st.name,
            原灯数=r["原灯数"],
            机位数=len(doc["机位"]),
            灯组数=len(doc["灯组"]),
            设备数=len(parts["objects"]),
        )
    except Exception:
        _delete(c, source, st, parts)
        raise


def switch(c, index, level):
    r = verify(c)
    old = r["当前"]
    try:
        info = _install(c, r, index, level)
        _save(c.scene, r)
        check(verify(c) == r, "切换后复查失败")
        return info
    except Exception:
        _install(c, r, *old)
        _save(c.scene, r)
        raise


def revoke(c):
    r = verify(c)
    check(not r.get("配套物件"),"请先撤去摄影场景中的配套物件")
    src = bpy.data.scenes[r["原场景"]]
    _delete(c, src, c.scene, _components(c.scene, r))
    return dict(原场景=src.name, 撤回=True)
