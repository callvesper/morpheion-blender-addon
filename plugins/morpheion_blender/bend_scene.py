# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Read a selected, linear skinned mesh. Keep the timeline, drivers and pose locks intact."""

from hashlib import sha256

import numpy as np

from . import bend_keys, rig_clock, rig_presets
from .bend import Bend, matrix
from .core import check
from .live import Frame, array, fingerprint
from .pose import stamp
from .recall_pose import signatures
from .routes import canonical
from .workbench import fingerprint as mesh_id

LOFT = "放样网格指纹"
OWNER = "morpheion_agentkit.bend.scene.1"


def points(obj, unit):
    mat = np.asarray(obj.matrix_world)
    return (array(obj.data.vertices, "co", 3) @ mat[:3, :3].T + mat[:3, 3]) * unit


def transforms(rig, names, unit):
    """Rigid rest-world -> posed-world, translation in mm, columns act on world points."""
    world = np.asarray(rig.matrix_world)
    inv = np.linalg.inv(world)
    out = {}
    for name in names:
        b = rig.pose.bones[name]
        m = world @ np.asarray(b.matrix) @ np.linalg.inv(np.asarray(b.bone.matrix_local)) @ inv
        m[:3, 3] *= unit
        out[name] = matrix(m)
    return out


def group_arrays(obj, names):
    ids = {g.index: i for i, name in enumerate(names) if (g := obj.vertex_groups.get(name))}
    out = np.zeros((len(obj.data.vertices), len(names)), dtype="f")
    for v in obj.data.vertices:
        for link in v.groups:
            j = ids.get(link.group)
            if j is not None:
                out[v.index, j] = link.weight
    return out


def axis(rig, distal, unit):
    child = rig.data.bones.get(distal)
    check(child and child.use_deform, "请选择参与蒙皮的远端骨")
    parent = child.parent
    while parent and not parent.use_deform:
        parent = parent.parent
    check(parent, "远端骨缺少参与蒙皮的父骨")
    origin = np.asarray(rig.matrix_world @ child.head_local) * unit
    tip = np.asarray(rig.matrix_world @ child.tail_local) * unit
    return parent.name, origin, tip - origin


def source(c, *, carrier=None):
    obj = c.active_object
    check(
        obj
        and obj.type == "MESH"
        and c.mode == "OBJECT"
        and obj.select_get()
        and len(obj.modifiers) == (1 if carrier is None else 2)
        and obj.modifiers[0].type == "ARMATURE"
        and (carrier is None or (obj.modifiers[1] == carrier and carrier.type == "NODES")),
        "物体模式选中只有一个骨架修改器的网格",
    )
    mod = obj.modifiers[0]
    rig = mod.object
    check(
        rig
        and rig.type == "ARMATURE"
        and rig.data.pose_position == "POSE"
        and mod.use_vertex_groups
        and not mod.use_deform_preserve_volume
        and not mod.use_bone_envelopes
        and not mod.vertex_group
        and mod.show_viewport
        and mod.show_render
        and not mod.use_multi_modifier,
        "需要未遮罩的线性骨架和顶点组。请检查姿势位置、体积保持、包络及可见性",
    )
    return obj, rig


def source_check(obj, t):
    ad = obj and obj.animation_data
    if not ad:
        return
    check(not ad.nla_tracks, "普通骨架暂不扫描 NLA 叠加")
    if ad.action:
        check(
            len(ad.action.slots) == 1
            and len(ad.action.layers) == 1
            and ad.action_blend_type == "REPLACE"
            and ad.action_influence == 1.0,
            "普通骨架需要单一替换动作",
        )
        for curve in ad.action.fcurves:
            if curve.mute or (curve.group and curve.group.mute):
                continue
            v = obj.path_resolve(curve.data_path)
            actual = v[curve.array_index] if hasattr(v, "__len__") else v
            check(abs(actual - curve.evaluate(t)) < 1.0e-5, "当前帧有未登记的手改曲线值")


class Surface:
    def __init__(self, c, *, extra=(), carrier=None):
        self.c = c
        self.scene = scene = c.scene
        obj, rig = source(c, carrier=carrier)
        self.obj = obj
        self.rig = rig
        self.unit = unit = 1000.0 * scene.unit_settings.scale_length
        self.tick = scene.frame_current
        self.frames = range(scene.frame_start, scene.frame_end + 1)
        check(
            unit > 0.0
            and scene.frame_subframe == 0.0
            and self.tick in self.frames
            and 1 <= len(self.frames) <= 1201,
            "时间轴需在 1 至 1201 个整数帧内",
        )
        self.world = np.array(obj.matrix_world)
        self.arm_world = np.array(rig.matrix_world)
        check(
            np.linalg.det(self.world[:3, :3]) > 0.0 and np.linalg.det(self.arm_world[:3, :3]) > 0.0,
            "模型或骨架反射、缩放不合要求",
        )
        bones = [k for k in rig.data.bones if k.use_deform]
        check(bones and all(k.bbone_segments == 1 for k in bones), "不支持多段柔性骨")
        self.names = names = [b.name for b in bones]
        n = len(obj.data.vertices)
        check(n >= 3 and n * len(names) <= 80_000_000, "权重表过大或网格为空")
        groups = sorted(set(extra) - {""} - set(names))
        check(all(k in obj.vertex_groups for k in groups), "影响或保护组不存在")
        table = group_arrays(obj, names + groups)
        self.weights = table[:, : len(names)]
        self.groups = {name: table[:, i] for i, name in enumerate(names + groups)}
        self.rest = points(obj, unit)
        self.tri = array(obj.data.loop_triangles, "vertices", 3, "i")
        self.loops = array(obj.data.loops, "vertex_index", 1, "i")
        self.polygons = array(obj.data.polygons, "loop_total", 1, "i")
        self.binding = stamp(
            [
                unit,
                fingerprint(self.world),
                fingerprint(self.arm_world),
                names,
                fingerprint(table),
                groups,
                [
                    [
                        b.name,
                        b.parent.name if b.parent else None,
                        list(b.head_local),
                        list(b.tail_local),
                        np.asarray(b.matrix_local).tolist(),
                    ]
                    for b in rig.data.bones
                ],
            ]
        )
        self.log = Ledger(self)
        self.current = self.capture()
        self.initial = self.signature(self.current)

    def patch(self, raw):
        check(
            type(raw) is dict
            and "远端骨" in raw
            and "参数" in raw
            and raw.keys() <= {"远端骨", "参数", "影响组", "保护组"}
            and type(raw["参数"]) is dict,
            "关节需要远端骨、参数，可给影响组和保护组",
        )
        distal = raw["远端骨"]
        parent, center, shaft = axis(self.rig, distal, self.unit)
        spec = dict(raw["参数"])
        spec.setdefault("中心mm", center.tolist())
        spec.setdefault("骨向", shaft.tolist())
        use = raw.get("影响组", "")
        protect = raw.get("保护组", "")
        if use:
            check(use in self.groups, "影响组不存在")
            w = self.groups[use].astype(float)
        else:
            a, b = [self.names.index(k) for k in (parent, distal)]
            joint = self.weights[:, a] + self.weights[:, b]
            w = np.divide(joint, self.weights.sum(1), out=np.zeros(len(joint)), where=joint > 0.0).clip(
                0.0, 1.0
            )
        if protect:
            check(protect in self.groups, "保护组不存在")
            w[self.groups[protect] > 0] = 0.0
        return Bend(self.rest, np.arange(len(w)), spec, influence=w), parent, distal

    def capture(self):
        live = Frame(self.c)
        mesh = live.surface(self.obj.name)
        check(
            np.array_equal(self.world, self.obj.matrix_world)
            and np.array_equal(self.arm_world, self.rig.matrix_world)
            and mesh["v"].shape == self.rest.shape,
            "网格或骨架物体运动，或点数变化",
        )
        # A quad can change its tessellation as it flexes. Preserve polygon identity and
        # use current triangulation for contact, fixed material triangles for strain.
        self.live_tri = mesh["f"]
        if not np.array_equal(self.live_tri, self.tri):
            data = live.evaluated(self.obj.name).data
            check(
                np.array_equal(self.loops, array(data.loops, "vertex_index", 1, "i"))
                and np.array_equal(self.polygons, array(data.polygons, "loop_total", 1, "i")),
                "求值回读多边形面序变化",
            )
        mats = transforms(self.rig, self.names, self.unit)
        return mesh["v"], mats

    @staticmethod
    def signature(row):
        v, trans = row
        return fingerprint(v), fingerprint(np.array(list(trans.values())))

    def check_pose(self):
        """Reject visible edits before changing the playhead, including for partial sampling."""
        self.log.read(self.tick)
        if not self.log.live:
            for ob in (self.obj, self.rig, self.obj.data.shape_keys):
                source_check(ob, self.tick)

    def before(self):
        """Repeat the current frame after checking the visible state, to detect unsaved interaction."""
        self.check_pose()
        try:
            self.scene.frame_set(self.tick)
            check(self.signature(self.capture()) == self.initial, "当前姿势有未入帧手改")
            for frame in self.frames:
                self.scene.frame_set(frame)
                points, bones = self.capture()
                self.log.read(frame, points=points)
                yield frame, points, bones
        finally:
            self.scene.frame_set(self.tick)


class Ledger:
    """Preserve supported rig-preset jump checks. Certify only after a full source and target replay."""

    def __init__(self, surface):
        self.s = surface
        obj = surface.obj
        self.live = rig_clock.ATTR in obj or rig_presets.ATTR in obj
        self.old = {k: obj[k] for k in (LOFT, rig_clock.ATTR, rig_presets.ATTR) if k in obj}
        if LOFT in obj and bend_keys.ATTR not in obj:
            check(mesh_id(obj.data) == obj[LOFT], "网格手改，保留原件")
        self.checked = []
        self.replayed = []
        if self.live:
            self.rows, master, rig, self.parts = rig_presets.context(surface.c)
            check(surface.rig == rig and master == obj, "主体与骨架不符")
            self.presets = rig_presets.data(obj)
            clock = rig_clock.data(obj)
            self.states = clock["状态"]
            self.gap = clock["帧距"]
            check(
                len(self.rows) * self.gap + 1 == len(self.states)
                and surface.frames == range(1, len(self.states) + 1),
                "时间轴和验证姿势不同",
            )
            self.channels = {}
            self.revised = []

    def read(self, frame, *, target=False, points=None):
        if self.live:
            s = self.s
            control = rig_clock.channels(s.obj, s.rig, self.parts, self.rows[0])
            if points is None:
                geo = signatures(s.c, self.parts)
            else:
                # Same signed world surface as recall_pose.signatures, already read for this frame.
                digest = sha256(np.ascontiguousarray(points))
                digest.update(np.ascontiguousarray(s.live_tri))
                geo = signatures(s.c, {k: o for k, o in self.parts.items() if o != s.obj})
                geo[self.presets["主件"]] = digest.hexdigest()
            pos = frame - 1
            slot = pos // self.gap
            state = stamp([control, geo])
            if not target:
                check(state == self.states[pos], f"第 {frame} 帧有未登记修改")
                if pos % self.gap == 0:
                    check(self.rows[slot % len(self.rows)]["求值"] == geo, "验证姿势求值不符")
                self.channels[frame] = control, geo
            else:
                old, stamp_geo = self.channels[frame]
                check(
                    old == control
                    and all(k == self.presets["主件"] or geo[k] == stamp_geo[k] for k in geo),
                    "控制、骨、转轴或其他部件发生变化",
                )
                if pos % self.gap == 0:
                    if slot < len(self.rows):
                        self.presets["分档"][slot]["求值"] = geo
                    else:
                        check(geo == self.presets["分档"][0]["求值"], "补形未回到首帧")
                self.revised.append(state)
        (self.replayed if target else self.checked).append(frame)

    def write(self):
        s = self.s
        check(self.checked[-len(s.frames) :] == self.replayed == list(s.frames), "缺少逐帧回读")
        if self.live:
            s.obj[rig_presets.ATTR] = canonical(self.presets)
            rig_clock.remember(s.obj, self.gap, self.revised)
        if LOFT in self.old:
            s.obj[LOFT] = mesh_id(s.obj.data)


def rollback(c):
    obj, _ = source(c)
    record = bend_keys.verify(obj, frame=c.scene.frame_current)
    meta = record["参数"]
    check(meta.get("调用方") == OWNER, "请从创建补形的工程入口撤回")
    s = Surface(c, extra=meta["附加组"])
    check(
        s.binding == meta["绑定"] and [s.frames.start, s.frames.stop - 1] == record["起止"],
        "绑定关系或时间轴已变",
    )
    check(
        (LOFT not in obj or obj[LOFT] == mesh_id(obj.data)) and s.log.old.keys() == meta["旧记录"].keys(),
        "工程元数据已变",
    )
    check(stamp(s.log.old) == obj.get("压缩登记"), "姿势或时间轴记录已修改")
    # Revalidate the live motion as well as the generated curves before removing anything.
    samples = []
    for _, v, t in s.before():
        samples.append(s.signature((v, t)))
    check(stamp(samples) == meta["回放"], "姿势已手改，保留补形")
    item = bend_keys.revoke(c, obj, owner=OWNER)
    for k, v in meta["旧记录"].items():
        obj[k] = v
    del obj["压缩登记"]
    return item
