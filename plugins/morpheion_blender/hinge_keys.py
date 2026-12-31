# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Append one verified native correction to a certified bend action, or install on clean skin.

The old action, old keys, driver curves, rig and object remain in place.
The prior receipt is embedded in the new receipt for one-step removal.
"""

from copy import deepcopy

import numpy as np

from . import bend_keys
from .bend_pack import lengths
from .bend_replay import Contact, Replay
from .bend_scene import LOFT, OWNER, Surface, group_arrays, rollback, source
from .core import check
from .live import array, fingerprint
from .pose import stamp
from .routes import canonical, number
from .workbench import fingerprint as mesh_id

OWNER_HINGE = "morpheion_agentkit.hinge.1"


def _groups(obj, names):
    check(set(names) <= {x.name for x in obj.vertex_groups}, "控制或保护组缺失")
    return fingerprint(group_arrays(obj, names)) if names else ""


def _registered(s, item):
    meta = item["参数"]
    check(
        s.binding == meta["绑定"]
        and [s.frames.start, s.frames.stop - 1] == item["起止"]
        and s.log.old.keys() == meta["旧记录"].keys()
        and (LOFT not in s.obj or s.obj[LOFT] == mesh_id(s.obj.data))
        and stamp(s.log.old) == s.obj.get("压缩登记"),
        "原骨架、曲线或登记已改动，请保留人工修改",
    )


def open_layer(c, *, extra=(), owners=(OWNER,)):
    """Read a clean mesh or a previous, explicitly supported owner. Never guesses the source."""
    obj, _ = source(c)
    groups = sorted(set(extra) - {""})
    if bend_keys.ATTR not in obj:
        bend_keys.ready(obj)
        check("压缩登记" not in obj, "压缩登记缺少对应的形态层")
        return Surface(c, extra=groups), None
    item = bend_keys.verify(obj, frame=c.scene.frame_current)
    meta = item["参数"]
    check(
        meta.get("调用方") in owners
        and meta.get("调用方") != OWNER_HINGE
        and meta.get("参数", {}).get("折角类型") != OWNER_HINGE,
        "已有折角增量或非受支持形态，请先撤回或保留原工程",
    )
    s = Surface(c, extra=meta["附加组"])
    _registered(s, item)
    _groups(obj, groups)
    return s, item


def _snapshot(s, item, extra, labels):
    obj = s.obj
    action = obj.data.shape_keys.animation_data.action
    check(not set(labels).intersection(action.groups.keys()), "已有同名曲线组")
    return dict(
        原层=item,
        原登记=s.log.old,
        原曲线组=list(action.groups.keys()),
        原曲线数=len(action.fcurves),
        原活动=obj.active_shape_key_index,
        名称=labels,
        控制组=extra,
        控制摘要=_groups(obj, extra),
    )


def _append(s, layers):
    obj = s.obj
    keys = obj.data.shape_keys
    action = keys.animation_data.action
    base = array(keys.reference_key.data, "co", 3)
    check(np.array_equal(base, array(obj.data.vertices, "co", 3)), "基础形态不同")
    inv = np.linalg.inv(s.world[:3, :3]) / s.unit
    names = []
    for layer in layers:
        for i, (target, values) in enumerate(zip(layer.targets, layer.values.T, strict=True), 1):
            name = f"弯曲·{layer.name}·{i:02d}"
            check(
                name not in keys.key_blocks and len(name.encode()) <= 63, "折角补形与已有键重名或名称过长"
            )
            k = obj.shape_key_add(name=name, from_mix=False)
            check(k.name == name and k.relative_key == keys.reference_key, "形态命名或参考层不符")
            data = base.copy()
            data[layer.ids] += target @ inv.T
            check(np.isfinite(data).all(), "形态数据异常")
            k.data.foreach_set("co", data.ravel())
            k.slider_min = -1.0
            k.slider_max = 1.0
            path = k.path_from_id("value")
            check(not any(x.data_path == path for x in keys.animation_data.drivers), "存在同名驱动")
            f = action.fcurves.new(path, action_group=layer.name)
            f.keyframe_points.add(count=len(s.frames))
            points = np.column_stack([np.asarray(s.frames), values]).astype("f")
            f.keyframe_points.foreach_set("co", points.ravel())
            for p in f.keyframe_points:
                p.interpolation = "LINEAR"
            f.update()
            names.append(name)
    obj.data.update()
    return names


def _restore(s, prior):
    obj = s.obj
    item = prior["原层"]
    keys = obj.data.shape_keys
    action = keys.animation_data.action
    labels = prior["名称"]
    for f in list(action.fcurves):
        if f.group and f.group.name in labels:
            action.fcurves.remove(f)
    for group in list(action.groups):
        if group.name in labels:
            action.groups.remove(group)
    check(
        len(action.fcurves) == prior["原曲线数"] and list(action.groups.keys()) == prior["原曲线组"],
        "原曲线组变化",
    )
    count = item["原键数"] + len(item["键"])
    while len(keys.key_blocks) > count:
        obj.shape_key_remove(keys.key_blocks[-1])
    obj.active_shape_key_index = prior["原活动"]
    obj.data.update()
    for k, v in prior["原登记"].items():
        obj[k] = v
    obj[bend_keys.ATTR] = canonical(item)
    obj["压缩登记"] = stamp(prior["原登记"])
    s.scene.frame_set(s.tick)
    bend_keys.verify(obj, frame=s.tick)


def replay_signature(s, progress=None):
    signatures = []
    for i, v, t in s.before():
        signatures.append(s.signature((v, t)))
        if progress:
            progress("核验", i)
    return stamp(signatures)


class Overlay:
    """Keep material targets for all frames, verify native read-back before writing a receipt."""

    def __init__(self, s, previous, ids, *, extra=()):
        self.s = s
        self.extra = sorted(set(extra) - {""})
        self.prior = previous
        self.tape = Replay(s, ids)
        self.original = []
        if previous:
            _registered(s, previous)
            check(previous == bend_keys.verify(s.obj, frame=s.tick), "基准清单与当前工程不同")
        else:
            bend_keys.ready(s.obj)
        self.groups_id = _groups(s.obj, self.extra)

    def keep(self, i, v, t, delta):
        self.tape.keep(i, v, t, delta)
        self.original.append(self.s.signature((v, t)))

    def _check(self, layers):
        s = self.s
        labels = [k.name for k in layers]
        count = sum(len(x.targets) for x in layers)
        n = count + (len(self.prior["键"]) if self.prior else 0)
        check(
            labels
            and all(type(k) is str and 1 <= len(k.encode()) <= 45 for k in labels)
            and len(set(labels)) == len(labels)
            and 0 < count
            and n <= 128
            and n * len(s.rest) <= 40_000_000,
            "请使用不重复的补形组名称，合计不超过 128 键及容量限制",
        )
        check(
            len(self.original) == len(s.frames)
            and _groups(s.obj, self.extra) == self.groups_id
            and s.scene.frame_current == s.tick
            and s.signature(s.capture()) == s.initial,
            "采样、控制组或当前姿势有变化",
        )
        for layer in layers:
            check(
                layer.targets.shape == (len(layer.targets), len(layer.ids), 3)
                and len(layer.targets) > 0
                and layer.values.shape == (len(s.frames), len(layer.targets))
                and np.isfinite(layer.targets).all()
                and np.all(abs(layer.values) <= 1.0)
                and np.all(np.isin(layer.ids, self.tape.ids))
                and np.all(np.diff(layer.ids.astype(np.int64)) > 0),
                "增量补形的点号、坐标或控制值不符",
            )
        return labels

    def _inspect(self, bound, audit):
        s = self.s
        tape = self.tape
        records = []
        touched = []
        errors = []
        for k, i in enumerate(s.frames):
            s.scene.frame_set(i)
            q, m = s.capture()
            sig = s.signature((q, m))
            ref, prior, protected, bones = tape.timeline[k]
            check(
                bones == sig[1] and fingerprint(q[tape.frozen]) == protected, f"第 {i} 帧保护点或骨矩阵变化"
            )
            error = float(lengths(q[tape.ids] - ref).max())
            check(error <= bound, f"第 {i} 帧增量回装超差 {error:.6f} mm")
            errors.append(error)
            if sig != self.original[k]:
                touched.append(i)
                original = q.copy()
                original[tape.ids] = prior
                check(tape.window.read(q, prior=original)["相对原姿翻面数"] == 0, f"第 {i} 帧存在相对翻面")
                test = (
                    tape.contact
                    if np.array_equal(s.tri, s.live_tri)
                    else Contact(s.live_tri, len(q), tape.ids)
                )
                hits = test.find(q)
                check(not hits, f"第 {i} 帧补形区自穿 {hits}")
            s.log.read(i, target=True, points=q)
            if audit:
                audit(i, q, m)
            records.append(sig)
        check(touched, "增量没有产生可测的运动变化")
        return dict(
            逐帧摘要=stamp(records),
            回装峰差mm=max(errors),
            保护点数=int(tape.frozen.sum()),
            涉及相穿对=0,
            变化帧=touched,
        )

    def commit(self, layers, settings, *, budget=0.005, audit=None):
        s = self.s
        labels = self._check(layers)
        bound = number(budget, 0.0001, 1.0, "世界误差mm")
        check(type(settings) is dict and len(canonical(settings)) < 1024 * 1024, "增量参数异常")
        cfg = dict(settings, 折角类型=OWNER_HINGE)
        if not self.prior:
            return self.tape.commit(layers, cfg, budget=bound, extra=self.extra, audit=audit)
        obj = s.obj
        item = self.prior
        check(
            stamp(self.original) == item["参数"]["回放"] and item == bend_keys.verify(obj, frame=s.tick),
            "原动作或形态手改，保留当前工程",
        )
        _registered(s, item)
        prior = _snapshot(s, item, self.extra, labels)
        try:
            names = _append(s, layers)
            obj.active_shape_key_index = prior["原活动"]
            s.scene.frame_set(s.tick)
            proof = self._inspect(bound, audit)
            s.scene.frame_set(s.tick)
            s.log.write()
            new = deepcopy(item)
            new["键"] += names
            new["材料"] += [k.summary() for k in layers]
            new["参数"].update(调用方=OWNER_HINGE, 回放=proof["逐帧摘要"], 叠层=prior, 折角参数=cfg)
            new["核对"] = bend_keys.seal(obj, new)
            obj[bend_keys.ATTR] = canonical(new)
            obj["压缩登记"] = stamp({k: obj[k] for k in s.log.old})
            bend_keys.verify(obj, frame=s.tick)
            return proof
        except BaseException:
            _restore(s, prior)
            raise


def inspect_layer(c, *, label=None):
    obj, _ = source(c)
    item = bend_keys.verify(obj, frame=c.scene.frame_current)
    meta = item["参数"]
    check(meta["调用方"] in (OWNER_HINGE, OWNER), "未选择折角补形")
    cfg = meta["折角参数"] if meta["调用方"] == OWNER_HINGE else meta["参数"]
    check(
        cfg.get("折角类型") == OWNER_HINGE and cfg.get("工程入口") == label, "请选择对应入口创建的折角补形"
    )
    s = Surface(c, extra=meta["附加组"])
    _registered(s, item)
    if meta["调用方"] == OWNER_HINGE:
        prior = meta["叠层"]
        count = len(prior["原层"]["键"])
        check(
            item["键"][:count] == prior["原层"]["键"]
            and len(item["键"]) > count
            and _groups(obj, prior["控制组"]) == prior["控制摘要"],
            "控制组或旧层发生变化",
        )
    return s, item, cfg


def revoke(c, *, label=None, progress=None):
    """Refuse user edits, replay the prior action with new keys muted, then remove these keys only."""
    s, item, _ = inspect_layer(c, label=label)
    meta = item["参数"]
    if meta["调用方"] == OWNER:
        rollback(c)
        return None
    check(replay_signature(s, progress) == meta["回放"], "姿势已改动，保留折角层")
    prior = meta["叠层"]
    old = prior["原层"]
    keys = s.obj.data.shape_keys.key_blocks
    extra = [keys[k] for k in item["键"][len(old["键"]) :]]
    check(all(not b.mute for b in extra), "存在手动静音")
    try:
        for b in extra:
            b.mute = True
        s.obj.data.update()
        stamps = []
        for i in s.frames:
            s.scene.frame_set(i)
            stamps.append(s.signature(s.capture()))
            if progress:
                progress("底层", i)
        check(stamp(stamps) == old["参数"]["回放"], "停用折角层后无法还原原动作")
    finally:
        for b in extra:
            b.mute = False
        s.obj.data.update()
        s.scene.frame_set(s.tick)
    bend_keys.verify(s.obj, frame=s.tick)
    _restore(s, prior)
    restored = Surface(c, extra=old["参数"]["附加组"])
    _registered(restored, old)
    check(replay_signature(restored, progress) == old["参数"]["回放"], "恢复原层后逐帧核验有差异")
    return old
