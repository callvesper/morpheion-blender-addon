# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""A reversible, disjoint control layer for an explicitly selected linear rig.

The source action (including quaternion channels), weights and bone structure stay
in place. A split root carries a second local frame for selected limbs. Its local
skin contribution is supplied by the additive surface track so that an upstream
parent can keep its full, original world trajectory for other branches.
"""

import bpy
import numpy as np
from mathutils import Matrix

from .bend import matrix
from .bend_scene import transforms
from .core import check
from .flex_link import Transfer, check_path, unpack
from .live import fingerprint
from .pose import stamp

TITLE = "造型台 · 关节轨"
TAG = "造型台独立运动骨"
OWNER = "morpheion_agentkit.flex.drive.1"


def mm(m, unit):
    a = np.asarray(m, dtype=float).copy()
    a[:3, 3] *= unit
    return matrix(a)


def _axes(s, keys):
    return {k: mm(s.arm_world @ np.asarray(s.rig.data.bones[k].matrix_local), s.unit) for k in keys}


def _ends(s, keys):
    x = s.arm_world

    def pos(b):
        e = np.array([b.head_local, b.tail_local], float)
        return (e @ x[:3, :3].T + x[:3, 3]) * s.unit

    return {k: pos(s.rig.data.bones[k]) for k in keys}


class Motion:
    def __init__(self, s, doc, additional):
        self.s = s
        self.doc = doc
        self.active = doc["接管骨"]
        self.root = doc["分流骨"]
        self.names = list(doc["变换"])
        self.input = unpack(doc)
        self.times = doc["时刻"]
        self.row = {t: i for i, t in enumerate(self.times)}
        self.full = {}
        self.old = {}
        self.rest = _ends(s, self.names) if set(self.names) <= set(s.names) else {}
        check(
            self.rest and all({x["近端骨"], x["远端骨"]} <= set(self.names) for x in doc["连接"]),
            "运动轨、连接骨需要在已声明的蒙皮骨内",
        )
        check(self.times[0] in s.frames and self.times[-1] in s.frames, "运动时刻超出工程范围")
        self.axes = _axes(s, self.names)
        self.transfer = Transfer(s.names, s.weights, self.names, additional)
        self.ids = self.transfer.ids
        self.maximum = 0.0
        self.result = check_path(self.times, self.input, self.rest, doc)
        self.ticks = sorted(set(s.frames) | set(self.times))
        self.half = []
        self.input_rows = []
        rig = s.rig
        check(rig.is_editable and not rig.library and not rig.override_library, "需要本地可编辑骨架")
        for k in self.active:
            b = rig.pose.bones[k]
            check(
                not b.constraints
                and not any(
                    child.name not in self.active and child.bone.use_deform
                    for child in b.children_recursive
                ),
                "已有约束或漏列受连带的子骨，请保留原约束并明确接管整条分支 " + k,
            )
        ad = rig.animation_data
        check(
            not ad
            or not any(
                ".constraints[" in f.data_path
                for f in [*ad.drivers, *(ad.action.fcurves if ad.action else [])]
            ),
            "已有骨约束驱动或动作，请保留原约束",
        )
        for t, i in self.row.items():
            self.full[t] = {k: a[i] for k, a in self.input.items()}

    def pose(self, i, p, m):
        self.old[i] = m
        if i not in self.full:
            # A copied linear track cannot reproduce arbitrary Bezier interpolation
            # outside a partial sample window. Only allow a constant extension.
            edge = self.times[0] if i < self.times[0] else self.times[-1]
            for k in self.names:
                check(
                    np.max(abs(self.full[edge][k] - m[k])) < 0.001,
                    "运动轨外还有动作，请提供完整时刻 " + k,
                )
            self.full[float(i)] = {k: m[k] for k in self.names}
            return p, p, m
        # A rest marker rounded when serialising a rigid transform must hit
        # exactly the same control and surface entries as the original loop seam.
        if max(np.max(abs(self.full[i][k] - m[k])) for k in self.names) < 1.0e-10:
            self.full[i] = {k: m[k] for k in self.names}
            return p, p, m
        u = dict(m)
        for k in self.active:
            u[k] = self.full[i][k]
        v = u if not self.root else dict(u, **{self.root: self.full[i][self.root]})
        native, effective = self.transfer.pair(p, m, u, v)
        return native, effective, v

    def summary(self):
        return dict(
            **self.result,
            接管骨=self.active,
            分流骨=self.root,
            控制数=len(self.names),
            作用点数=int(len(self.transfer.skin)),
            来源=self.doc["来源"],
        )

    def remember(self, t, p, q, m, tape):
        # Save no fractional metadata on the source object itself. Verify it again
        # on dry undo, including edits that lie between integer keys only.
        self.input_rows.append([t, self.s.signature((p, m))])
        if tape:
            self.half.append(
                (t, p[self.ids].astype("f"), q[self.ids].astype("f"), fingerprint(p[tape.tape.frozen]))
            )

    def fractional(self, tape, bundle, bound):
        from .bend_replay import Contact

        check(len(self.half) == len(self.input_rows), "缺少运动中间帧")
        rows = []
        s = self.s
        peak = 0.0
        try:
            for t, before, expected, frozen in self.half:
                s.scene.frame_set(int(t), subframe=0.5)
                p, m = s.capture()
                check(fingerprint(p[tape.tape.frozen]) == frozen, f"第 {t} 帧保护点变化")
                q = p.copy()
                q[self.ids] = before
                check(
                    tape.tape.window.read(p, prior=q)["相对原姿翻面数"] == 0, f"第 {t} 帧运动补量翻面"
                )
                error = float(np.linalg.norm(p[self.ids] - expected, axis=1).max())
                check(error <= bound, f"第 {t} 帧运动补量回装偏差 {error:.6f} mm")
                peak = max(peak, error)
                effective = bundle.effective(m)
                for k, raw in m.items():
                    if k not in self.active:
                        check(np.array_equal(self.old[t][k], raw), f"第 {t} 帧未接管骨联动 {k}")
                for k, goal in self.full[t].items():
                    d = effective[k] - goal
                    x = self.rest[k]
                    check(
                        abs(d[:3, :3]).max() < 5.0e-6
                        and np.linalg.norm(x @ d[:3, :3].T + d[:3, 3], axis=1).max() <= 0.002,
                        f"第 {t} 帧接管骨超差 " + k,
                    )
                test = (
                    tape.tape.contact
                    if np.array_equal(s.tri, s.live_tri)
                    else Contact(s.live_tri, len(p), self.ids)
                )
                hits = test.find(p)
                check(not hits, f"第 {t} 帧运动区自穿 {hits}")
                rows.append([t, s.signature((p, m))])
        finally:
            s.scene.frame_set(s.tick)
        return dict(
            时刻=[x[0] for x in rows], 原摘要=stamp(self.input_rows), 回放=stamp(rows), 回装峰差mm=peak
        )

    def readback(self, tape, bundle):
        """Check the full expected rigid frames before recording the exact native digest."""
        s = self.s
        old = tape.tape.timeline
        pos_error = ang_error = 0.0
        try:
            for idx, t in enumerate(s.frames):
                s.scene.frame_set(t)
                now = transforms(s.rig, s.names, s.unit)
                for k in s.names:
                    if k not in self.active:
                        check(np.array_equal(self.old[t][k], now[k]), f"第 {t} 帧未接管骨变化 " + k)
                actual = bundle.effective(now)
                for k, expected in self.full[t].items():
                    x = self.rest[k]
                    diff = actual[k] - expected
                    pos_error = max(
                        pos_error, float(np.linalg.norm(x @ diff[:3, :3].T + diff[:3, 3], axis=1).max())
                    )
                    ang_error = max(ang_error, float(abs(diff[:3, :3]).max()))
                    check(pos_error <= 0.002 and ang_error <= 5.0e-6, f"第 {t} 帧关节轨偏差过大 " + k)
                # Body targets and frozen-vertex hashes are still from the original replay.
                old[idx] = (*old[idx][:3], fingerprint(np.array(list(now.values()))))
        finally:
            s.scene.frame_set(s.tick)
        return dict(骨端峰差mm=pos_error, 旋转阵元峰差=ang_error)


def _key(obj, times, world):
    ob = bpy.data.actions.new(TITLE + " · " + obj.name)
    try:
        quats = [Matrix(m).to_quaternion() for m in world]
        for a, b in zip(quats, quats[1:]):
            if a.dot(b) < 0.0:
                b.negate()
        obj.rotation_mode = "QUATERNION"
        for path, values in [("location", world[:, :3, 3]), ("rotation_quaternion", np.asarray(quats))]:
            for i, x in enumerate(values.T):
                curve = ob.fcurves.new(path, index=i)
                curve.extrapolation = "CONSTANT"
                points = curve.keyframe_points
                points.add(len(times))
                points.foreach_set("co", np.column_stack([times, x]).astype("f").ravel())
                for p in points:
                    p.interpolation = "LINEAR"
                curve.update()
        obj.animation_data_create().action = ob
        check(obj.animation_data.action_slot, "控制轨没有动作槽位")
    except BaseException:
        if not ob.users:
            bpy.data.actions.remove(ob)
        raise


def _curves(obj, tick):
    ad = obj.animation_data
    check(
        ad
        and ad.action
        and ad.action_slot
        and not ad.action.library
        and not ad.action.use_fake_user
        and len(ad.action.slots) == len(ad.action.layers) == ad.action.users == 1
        and not ad.use_tweak_mode
        and not ad.drivers
        and not ad.nla_tracks
        and ad.action_blend_type == "REPLACE"
        and ad.action_extrapolation == "HOLD"
        and ad.action_influence == 1.0,
        "独立骨控制动作已更改",
    )
    curves = []
    axes = set()
    for f in ad.action.fcurves:
        check(
            f.data_path in {"location", "rotation_quaternion"}
            and not f.mute
            and not f.modifiers
            and not f.group
            and not f.lock
            and f.extrapolation == "CONSTANT"
            and not f.sampled_points
            and all(p.interpolation == "LINEAR" for p in f.keyframe_points),
            "控制轨必须保留七条线性位移和四元数曲线",
        )
        coords = np.empty(len(f.keyframe_points) * 2, dtype="f")
        f.keyframe_points.foreach_get("co", coords)
        axes.add((f.data_path, f.array_index))
        original = f.evaluate(tick)
        current = obj.path_resolve(f.data_path)[f.array_index]
        check(abs(current - original) < 1.0e-5, "独立控制的当前姿势有手改")
        curves.append([f.data_path, f.array_index, fingerprint(coords)])
    expected = {
        (path, i) for path, n in (("location", 3), ("rotation_quaternion", 4)) for i in range(n)
    }
    check(len(curves) == 7 and axes == expected, "控制曲线数量不符")
    return [ad.action.name, stamp(curves)]


class Bundle:
    def __init__(self, s, active, root):
        self.s = s
        self.active = active
        self.root = root
        self.rig = s.rig
        self.objects = {}
        self.controls = {}
        self.collection = None
        self.axis = _axes(s, [root])[root] if root else None

    def attach(self):
        for k in self.active:
            p = self.rig.pose.bones[k]
            check(not p.constraints, "接管骨已有约束 " + k)
            c = p.constraints.new("COPY_TRANSFORMS")
            self.controls[k] = c
            c.name = TITLE
            c.target = self.objects[k]
            c.owner_space = c.target_space = "WORLD"
        self.s.c.view_layer.update()

    def detach(self):
        for k, c in self.controls.items():
            self.rig.pose.bones[k].constraints.remove(c)
        self.controls.clear()
        self.s.c.view_layer.update()

    def clear(self):
        if self.controls:
            self.detach()
        for k in [*self.active, *([self.root] if self.root else [])]:
            o = self.objects.get(k)
            if o is None:
                continue
            act = o.animation_data.action if o.animation_data else None
            bpy.data.objects.remove(o, do_unlink=True)
            if act and not act.users:
                bpy.data.actions.remove(act)
        if self.collection:
            bpy.data.collections.remove(self.collection, do_unlink=True)
        self.objects.clear()
        self.collection = None

    def effective(self, m):
        if not self.root:
            return m
        a = mm(self.objects[self.root].matrix_world, self.s.unit)
        return dict(m, **{self.root: a @ np.linalg.inv(self.axis)})

    def create(self, motion):
        s = self.s
        try:
            self.collection = bpy.data.collections.new(TITLE)
            self.collection.use_fake_user = True
            ticks = np.array(sorted(motion.full))
            poses = {
                k: np.stack([motion.full[t][k] @ motion.axes[k] for t in ticks]) for k in motion.names
            }
            rootinv = np.linalg.inv(poses[self.root]) if self.root else None
            for k in [*([self.root] if self.root else []), *self.active]:
                obj = bpy.data.objects.new(TITLE + " · " + k, None)
                self.objects[k] = obj
                self.collection.objects.link(obj)
                obj[TAG] = k
                obj.hide_render = True
                obj.empty_display_type = "PLAIN_AXES"
                obj.empty_display_size = 0.045
                poses_k = poses[k].copy()
                if self.root and k != self.root:
                    obj.parent = self.objects[self.root]
                    poses_k = rootinv @ poses_k
                poses_k[:, :3, 3] /= s.unit
                _key(obj, ticks, poses_k)
            self.attach()
            s.scene.frame_set(s.tick)
            return self.state()
        except BaseException:
            self.clear()
            s.scene.frame_set(s.tick)
            raise

    def state(self):
        col = self.collection
        s = self.s
        check(
            col
            and not col.library
            and not col.children
            and col.use_fake_user
            and col.name not in s.scene.collection.children
            and set(col.objects) == set(self.objects.values())
            and col.users == 1,
            "独立骨层的集合已被引用或改动",
        )
        controls = {}
        for k, o in self.objects.items():
            root = k == self.root
            parent = self.objects[self.root] if self.root and not root else None
            check(
                o
                and o.type == "EMPTY"
                and not o.library
                and not o.use_fake_user
                and o.hide_render
                and o.parent == parent
                and o.get(TAG) == k
                and o.is_editable
                and not o.constraints
                and tuple(o.users_collection) == (col,)
                and o.rotation_mode == "QUATERNION"
                and np.array_equal(o.matrix_parent_inverse, np.eye(4))
                and tuple(o.scale) == tuple(o.delta_scale) == (1.0, 1.0, 1.0)
                and tuple(o.delta_location) == (0.0, 0.0, 0.0)
                and tuple(o.delta_rotation_quaternion) == (1.0, 0.0, 0.0, 0.0)
                and not o.instance_collection
                and not o.asset_data
                and set(o.keys()) == {TAG},
                "控制物体已有修改，请保留当前工程 " + k,
            )
            if not root:
                c = self.controls[k]
                p = self.rig.pose.bones[k]
                check(
                    len(p.constraints) == 1
                    and c == p.constraints[0]
                    and c.name == TITLE
                    and c.type == "COPY_TRANSFORMS"
                    and c.target == o
                    and not c.subtarget
                    and not c.mute
                    and c.owner_space == c.target_space == "WORLD"
                    and c.influence == 1.0
                    and c.mix_mode == "REPLACE"
                    and not c.remove_target_shear,
                    "接管约束已改动 " + k,
                )
            controls[k] = [o.name, o.users, *_curves(o, s.scene.frame_current + s.scene.frame_subframe)]
        # Do not unlink a helper reused by another object, rig, action or collection.
        owned = {col, self.rig, self.s.scene, *self.objects.values()}
        for o, users in bpy.data.user_map(subset=set(self.objects.values())).items():
            check(users <= owned and s.scene.camera != o, "控制物体已有外部使用者 " + o.name)
        return dict(
            格式=OWNER,
            骨架=self.rig.name,
            集合=col.name,
            控制=controls,
            接管骨=self.active,
            分流骨=self.root,
        )


def check_fractional(s, item, *, original=False):
    data = item.get("中间帧")
    if not data:
        return
    rows = []
    try:
        for t in data["时刻"]:
            check(t % 1.0 == 0.5 and int(t) in s.frames and int(t) + 1 in s.frames, "中间帧的登记超界")
            s.scene.frame_set(int(t), subframe=0.5)
            rows.append([t, s.signature(s.capture())])
    finally:
        s.scene.frame_set(s.tick)
    check(stamp(rows) == data["原摘要" if original else "回放"], "动作中间帧有手改，保留当前工程")


def recover(s, item):
    if not item:
        return None
    check(item.get("格式") == OWNER and item.get("骨架") == s.rig.name, "独立骨层不匹配")
    k = Bundle(s, item["接管骨"], item["分流骨"])
    k.collection = bpy.data.collections.get(item["集合"])
    for name, (obj, *_) in item["控制"].items():
        k.objects[name] = bpy.data.objects.get(obj)
    for name in k.active:
        p = s.rig.pose.bones.get(name)
        check(p and len(p.constraints) == 1, "接管约束已删改 " + name)
        k.controls[name] = p.constraints[0]
    check(k.state() == item, "接管动作已有手改")
    return k
