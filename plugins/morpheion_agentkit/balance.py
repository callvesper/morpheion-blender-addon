# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Sampled inverse dynamics on a horizontal plane. No implicit skeleton, assets or mass table."""

import numpy as np

from .core import check, smootherstep
from .inertia import loads, values
from .locks import count
from .routes import number
from .support import capacity, closest_shift, halfspaces, hull, margin, reaction


def timing(doc):
    frames = values(doc["frames"], "frames")
    fps = number(doc["fps"], 0.01, 10000, "fps")
    stride = count(doc.get("stride", 1), 1, 64, "stride")
    check(frames.ndim == 1 and 2 * stride < len(frames) <= 100000, "至少一个完整差分窗口，最多十万时刻")
    step = frames[1] - frames[0]
    check(
        step > 0 and np.allclose(np.diff(frames), step, atol=1e-10, rtol=1e-9), "时间必须等步长递增，分段单独求解"
    )
    ends = doc.get("ends", "trim")
    check(ends == "trim" or (stride == 1 and ends == "rest"), "端点用 trim，只有完整单时钟可用 rest")
    return (
        frames,
        float(step * stride / fps),
        stride,
        range(len(frames)) if ends == "rest" else range(stride, len(frames) - stride),
    )


def schedule(spec, frames):
    n = len(frames)
    active = np.asarray(spec.get("active", np.ones(n, dtype=bool)))
    check(active.shape == (n,) and active.dtype.kind == "b", "active 需要逐时刻布尔值")
    if "share_keys" in spec:
        keys = values(spec["share_keys"], "share_keys")
        check(
            "share" not in spec
            and keys.ndim == 2
            and keys.shape[1] == 2
            and len(keys) >= 2
            and (np.diff(keys[:, 0]) > 0).all()
            and keys[0, 0] <= frames[0]
            and keys[-1, 0] >= frames[-1]
            and (keys[:, 1] >= 0).all()
            and (keys[:, 1] <= 1).all(),
            "换重键给覆盖全段的递增 [帧,份额]，与 share 二选一",
        )
        j = np.clip(keys[:, 0].searchsorted(frames) - 1, 0, len(keys) - 2)
        u = smootherstep((frames - keys[j, 0]) / (keys[j + 1, 0] - keys[j, 0]))
        share = (1 - u) * keys[j, 1] + u * keys[j + 1, 1]
        return active, np.column_stack([share, share])
    bounds = values(spec.get("share", [0, 1]), "share")
    if bounds.shape == (2,):
        bounds = np.broadcast_to(bounds, (n, 2))
    check(
        bounds.shape == (n, 2)
        and (bounds[:, 0] >= 0).all()
        and (bounds[:, 1] <= 1).all()
        and (bounds[:, 0] <= bounds[:, 1]).all(),
        "share 需要 [下限,上限] 或逐时刻区间",
    )
    return active, bounds


class Patch:
    def __init__(self, name, spec, frames):
        n = len(frames)
        check(
            type(spec) is dict
            and "points_mm" in spec
            and set(spec) <= {"points_mm", "ids", "share", "share_keys", "active"},
            "支撑面字段有误 " + name,
        )
        self.active, self.bounds = schedule(spec, frames)
        self.required = "active" in spec
        self.data = spec["points_mm"]
        self.ids = spec.get("ids")
        self.name = name
        self.last = None
        self.loaded = None
        check(len(self.data) == n and (self.ids is None or len(self.ids) == n), "支撑时刻有缺失")

    def sample(self, i, floor, band):
        p = values(self.data[i], "points_mm")
        if not p.size:
            p = np.empty((0, 3))
        check(p.ndim == 2 and p.shape[1] == 3, "支撑点需要三维坐标")
        idx = np.arange(len(p)) if self.ids is None else np.asarray(self.ids[i])
        check(
            idx.shape == (len(p),)
            and (not len(p) or (idx.dtype.kind in "iu" and idx.min() >= 0 and len(np.unique(idx)) == len(idx))),
            "同帧材料点编号必须唯一",
        )
        z = p[:, 2] - floor
        near = (z <= band) & self.active[i]
        low = float(z.min()) if len(z) else None
        slip = roll = None
        if self.last is not None:
            before, old, m = self.last
            check(self.ids is not None or m == len(p), "变长支撑采样要给 ids")
            _, j, k = np.intersect1d(before, idx[near], assume_unique=True, return_indices=True)
            if len(j):
                common = p[near][k]
                delta = common[:, :2] - old[j, :2]
                slip = float(np.linalg.norm(delta, axis=1).max())
                pivot = int(np.argmin(common[:, 2] + old[j, 2]))
                roll = (-delta[pivot]).tolist()
        self.last = idx[near], p[near], len(p)
        xy = p[near, :2]
        h = hull(xy) if len(xy) else []
        note = dict(
            low_mm=low,
            points=len(xy),
            active=bool(self.active[i]) if self.required else bool(len(xy)),
            slip_mm=slip,
            cancel_xy_mm=roll,
        )
        return xy[h], idx[near][h], note

    def carry(self, ids, normal, rec):
        """Continuous material tracks reset at liftoff or an unverified wrench."""
        if normal is None or normal.sum() <= 0.01:
            self.loaded = None
            return
        labels, p, _ = self.last
        xy = p[:, :2]
        origin = xy.copy()
        path = np.zeros(len(p))
        if self.loaded is not None:
            before, old, start, distance = self.loaded
            common, j, k = np.intersect1d(before, labels, assume_unique=True, return_indices=True)
            if len(k):
                origin[k] = start[j]
                path[k] = distance[j] + np.linalg.norm(xy[k] - old[j], axis=1)
                rec.update(
                    drift_mm=float(np.linalg.norm(xy[k] - origin[k], axis=1).max()),
                    path_mm=float(path.max()),
                    tracked_fraction=float(normal[np.isin(ids, common)].sum() / normal.sum()),
                )
        self.loaded = labels, xy, origin, path


def solve(doc, detail=False):
    required = {"fps", "frames", "mu", "band_mm", "bodies", "supports"}
    check(
        type(doc) is dict
        and required
        <= doc.keys()
        <= required
        | {
            "floor_mm",
            "gravity",
            "rays",
            "stride",
            "ends",
            "min_margin_mm",
            "max_sink_mm",
            "max_slip_mm",
            "max_drift_mm",
            "refine_mm",
            "shift",
            "capacity",
        },
        "检查受力输入字段",
    )
    frames, dt, stride, indices = timing(doc)
    for key in ("bodies", "supports"):
        table = doc[key]
        check(
            type(table) is dict
            and 1 <= len(table) <= (256 if key == "bodies" else 32)
            and all(type(k) is str and k.strip() for k in table),
            key + " 需给非空命名表",
        )
    floor = number(doc.get("floor_mm", 0), -1e7, 1e7, "floor_mm")
    gravity = number(doc.get("gravity", 9.81), 1e-6, 1e4, "gravity")
    mu = number(doc["mu"], 0, 10, "mu")
    rays = count(doc.get("rays", 16), 4, 64, "rays")
    band = number(doc["band_mm"], 0, 1e5, "band_mm")
    sink = number(doc.get("max_sink_mm", 0), 0, 1e5, "max_sink_mm")
    safe = number(doc.get("min_margin_mm", 0), 0, 1e5, "min_margin_mm")
    refine = number(doc.get("refine_mm", safe), safe, 1e6, "refine_mm")
    max_slip = None if "max_slip_mm" not in doc else number(doc["max_slip_mm"], 0, 1e6, "max_slip_mm")
    max_drift = None if "max_drift_mm" not in doc else number(doc["max_drift_mm"], 0, 1e6, "max_drift_mm")
    selected, constraints = [], []
    if "shift" in doc:
        trial = doc["shift"]
        check(type(trial) is dict and set(trial) == {"groups", "limit_mm"}, "平移试算需给 groups、limit_mm")
        selected = trial["groups"]
        check(
            type(selected) is list
            and selected
            and all(type(s) is str and s in doc["bodies"] for s in selected)
            and len(set(selected)) == len(selected),
            "给出不重复的受调质量组名",
        )
        limit = number(trial["limit_mm"], 1e-6, 1e6, "limit_mm")
    parts = {} if "capacity" in doc else None
    planes = []
    kg, com, force, moment, groups, modes, normal = loads(
        doc["bodies"],
        len(frames),
        dt,
        floor,
        gravity,
        stride,
        selected=selected,
        directions=parts,
        trim=doc.get("ends", "trim") == "trim",
    )
    com *= 1000
    com[:, 2] += floor
    patches = [Patch(k, v, frames) for k, v in doc["supports"].items()]
    names = list(doc["supports"])
    failures, events, rows = {}, set(), []
    worst = peak_slip = peak_drift = prior = None
    solved = 0
    peaks = {}
    for i in indices:
        frame = float(frames[i])
        f, torque = force[i], moment[i]
        reasons = []
        points, owners, ids, shares, notes = [], [], [], {}, {}
        for j, patch in enumerate(patches):
            key = patch.name
            xy, labels, rec = patch.sample(i, floor, band)
            notes[key] = rec
            shares[j] = patch.bounds[i]
            if rec["low_mm"] is not None and rec["low_mm"] < -sink - 1e-9:
                reasons.append("sink:" + key)
            if not len(xy) and (rec["active"] or shares[j][0] > 0):
                reasons.append("no_contact:" + key)
            slip = rec["slip_mm"]
            if slip is not None and (peak_slip is None or slip > peak_slip["mm"]):
                peak_slip = dict(frame=frame, support=key, mm=slip)
            if max_slip is not None and prior is not None and prior[j] and len(xy):
                if slip is None or slip > max_slip:
                    reasons.append(("untracked:" if slip is None else "slip:") + key)
            points.append(xy)
            owners.extend([j] * len(xy))
            ids.extend(labels)
        current = [bool(len(x)) for x in points]
        if prior is not None and current != prior:
            events.update([float(frames[i - 1]), frame])
        prior = current
        xy = np.vstack(points)
        owner = np.asarray(owners, int)
        poly = xy[hull(xy)] if len(xy) else xy
        if parts is not None and len(poly) >= 3:
            normals, bound = halfspaces(poly, safe)
            H = np.vstack([np.column_stack([normals, -bound]), [0, 0, -1]])
            value = H @ [-1000 * torque[1], 1000 * torque[0], f[2]]
            value[-1] += 1e-9
            planes.append((frame, i, value, H))
        cop = reserve = proof = None
        if not len(xy):
            reasons.append("unsupported")
        if f[2] <= 1e-9:
            reasons.append("nonpositive_normal")
        else:
            cop = np.array([-torque[1], torque[0]]) * (1000 / f[2])
            if len(xy):
                reserve = margin(poly, cop)
                if selected:
                    constraints.append((poly, cop, normal[i] / f[2], safe))
                if worst is None or reserve < worst["mm"]:
                    worst = dict(frame=frame, mm=reserve)
                if reserve < safe - 1e-8:
                    reasons.append("margin")
                if reserve <= refine:
                    events.add(frame)
                if reserve >= -1e-8:
                    proof = reaction(xy, owner, f, torque, cop, mu, rays, shares)
                    if proof is None:
                        reasons.append("no_witness")
        if proof is not None:
            solved += 1
            forces, residual = proof
            for k, v in residual.items():
                peaks[k] = max(peaks.get(k, 0.0), v)
        for j, patch in enumerate(patches):
            part = owner == j
            rec = notes[patch.name]
            continuing = patch.loaded is not None
            patch.carry(np.asarray(ids)[part], None if proof is None else forces[part, 2], rec)
            if "drift_mm" in rec and (peak_drift is None or rec["drift_mm"] > peak_drift["mm"]):
                peak_drift = dict(frame=frame, support=patch.name, mm=rec["drift_mm"])
            if continuing and patch.loaded is not None and max_drift is not None:
                if "drift_mm" not in rec:
                    reasons.append("lost_track:" + patch.name)
                elif rec["drift_mm"] > max_drift:
                    reasons.append("drift:" + patch.name)
        for key in reasons:
            record = failures.setdefault(key, dict(count=0, first=frame))
            record["count"] += 1
            events.add(frame)
        if detail:
            row = dict(
                frame=frame,
                com_mm=com[i].tolist(),
                F_N=f.tolist(),
                M_Nm=torque.tolist(),
                cop_mm=None if cop is None else cop.tolist(),
                margin_mm=reserve,
                supports=notes,
                issues=reasons,
            )
            if proof is not None:
                for j, key in enumerate(names):
                    part = owner == j
                    group = forces[part].sum(0)
                    notes[key].update(
                        F_N=group.tolist(),
                        share=float(group[2] / f[2]),
                        cop_mm=(forces[part, 2] @ xy[part] / group[2]).tolist() if group[2] > 1e-8 else None,
                    )
                row.update(
                    **residual,
                    reactions=[
                        [names[owner[k]], int(ids[k]), *xy[k].tolist(), *forces[k].tolist()]
                        for k in np.flatnonzero(forces[:, 2] > 0)
                    ],
                )
            rows.append(row)
    stats = dict(
        ok=not failures and solved == len(indices),
        samples=len(indices),
        witnesses=solved,
        lowest_margin=worst,
        max_step_slip=peak_slip,
        max_loaded_drift=peak_drift,
        issues=failures,
        **peaks,
    )
    result = dict(
        stats=stats,
        kg=kg,
        groups=groups,
        mu=mu,
        rays=rays,
        floor_mm=floor,
        band_mm=band,
        gravity=gravity,
        stencil_s=dt,
        ends=doc.get("ends", "trim"),
        refine_frames=sorted(events),
        modes={k: v.tolist() for k, v in modes.items()},
    )
    if detail:
        result["rows"] = rows
    if parts is not None:
        result["cop_only"] = capacity(doc["capacity"], parts, planes if len(planes) == len(indices) else [])
    if selected:
        # Constant horizontal shift, so acceleration and spin are unchanged.
        # Re-solve including yaw, friction and share rather than trusting COP alone.
        delta = closest_shift(constraints, limit) if len(constraints) == len(indices) else None
        result["shift"] = dict(groups=selected, limit_mm=limit, xy_mm=None)
        if delta is not None:
            adjusted = dict(doc)
            del adjusted["shift"]
            adjusted.pop("capacity", None)
            adjusted["bodies"] = dict(doc["bodies"])
            for key in selected:
                part = doc["bodies"][key]
                adjusted["bodies"][key] = dict(part, center_mm=np.asarray(part["center_mm"]) + np.r_[delta, 0.0])
            result["shift"].update(xy_mm=delta.tolist(), trial=solve(adjusted)["stats"])
    return result
