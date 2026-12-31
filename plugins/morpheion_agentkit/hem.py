# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Drape a free hem in moving panel coordinates. No body, scale or action names are implicit."""

import numpy as np

from .bend_probe import Window
from .cloth import field, normals
from .cloth_pattern import pleat
from .core import check
from .groom import Profile
from .groom_along import carry
from .interpose import reduce_samples
from .locks import count, label
from .pose import stamp
from .response import ramp, spring
from .routes import number, vec
from .sweep import normalized


def axes(q):
    # Use a single moving frame per row so wrinkles are not amplified by face normals.
    centre = q.mean(1)
    diff = np.diff(centre, axis=0)
    along = normalized(diff, "行心有重叠")
    along = normalized(np.vstack([along[0], along[:-1] + along[1:], along[-1]]), "行心轨迹原地折返")
    lateral = q[:, -1] - q[:, 0]
    normal = normalized(np.cross(along, lateral), "幅面太窄、封闭或边线重叠")
    cross = np.cross(normal, along)
    return centre, cross, normal, along


def profiles(rows, limits, title):
    check(type(rows) is list and 2 <= len(rows) <= 128, "需要 2 至 128 个" + title)
    x = np.array([vec(row, len(limits) + 1, 5000, title) for row in rows])
    check(x[0, 0] == 0 and x[-1, 0] == 1, title + "须从 0 到 1")
    return [Profile(x[:, [0, i]].tolist(), span) for i, span in enumerate(limits, 1)]


class Plan:
    def __init__(self, spec):
        fields = {"名称", "裁片", "保护行", "纵向站", "限移mm", "主伸缩范围"}
        check(
            type(spec) is dict
            and fields <= set(spec) <= fields | {"摆缘", "褶形", "时段", "随动", "留键容差mm", "强度"},
            "改摆需要裁片名、保护行、纵向站、限移和主伸缩范围",
        )
        self.name = label(spec["名称"])
        self.panel = label(spec["裁片"])
        self.keep = count(spec["保护行"], 1, 10000, "保护行")
        self.gain = number(spec.get("强度", 1.0), 0.001, 3.0, "强度")
        self.limit = number(spec["限移mm"], 0.0001, 5000.0, "限移mm")
        self.lo, self.hi = vec(spec["主伸缩范围"], 2, 20.0, "主伸缩范围")
        check(0.02 <= self.lo < 1 < self.hi, "主伸缩范围要包含 1")
        self.cost = number(spec.get("留键容差mm", 0.01), 0.0, 1.0, "留键容差mm")
        span = (-2000.0, 2000.0)
        self.path = profiles(
            spec["纵向站"], [(0.05, 5.0), span, span, span], "纵向站 [段位,宽比,横移,外移,下垂]"
        )
        check(
            [p.x[0] for p in self.path] == [1.0, 0.0, 0.0, 0.0]
            and 1.0 + self.gain * (self.path[0].x.min() - 1) > 0.03,
            "首站应为原幅且无位移，强度不能造成负宽",
        )
        edge = spec.get("摆缘", dict(起点=0.5, 站=[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
        check(type(edge) is dict and set(edge) == {"起点", "站"}, "摆缘需给出起点和横向站")
        self.tip = number(edge["起点"], 0.0, 0.999, "摆缘起点")
        self.edge = profiles(edge["站"], [span] * 3, "摆缘站 [幅位,横移,外移,下垂]")
        self.pleats = spec.get("褶形", [])
        check(type(self.pleats) is list, "褶形应为列表")
        self.times = None
        if "时段" in spec:
            time = spec["时段"]
            check(
                type(time) is list and len(time) == 3 and all(type(v) is int for v in time),
                "时段 [首帧,末帧,每帧分段]",
            )
            start, end, division = time
            check(
                -1048574 <= start < end <= 1048574
                and division in (1, 2, 4, 8)
                and 2 <= (end - start) * division <= 4000,
                "需要 3 至 4001 个整数或二等分时刻",
            )
            self.times = [start + j / division for j in range((end - start) * division + 1)]
            self.division = division
        self.inertia = None
        if "随动" in spec:
            r = spec["随动"]
            check(
                self.times
                and type(r) is dict
                and {"频率Hz", "阻尼比", "响应", "限幅mm"}
                <= set(r)
                <= {"频率Hz", "阻尼比", "响应", "限幅mm", "收束帧"},
                "随动需要时段、频率、阻尼、幅向和面向响应、限幅",
            )
            freq = number(r["频率Hz"], 0.01, 480.0, "频率Hz")
            damping = number(r["阻尼比"], 0.0, 8.0, "阻尼比")
            cap = number(r["限幅mm"], 0.001, 1000.0, "随动限幅")
            amp = vec(r["响应"], 2, 3.0, "随动响应")
            fade = number(r.get("收束帧", 0.0), 0.0, self.times[-1] - self.times[0], "收束帧")
            check(any(amp), "随动响应不能全为零")
            self.inertia = freq, damping, np.array(amp), cap, fade
        self.digest = stamp(spec)

    def bind(self, cloth):
        return Bound(self, cloth)


class Bound:
    def __init__(self, plan, cloth):
        self.plan, self.cloth = plan, cloth
        check(plan.panel in cloth.idx, "没有指定裁片")
        ids = cloth.idx[plan.panel]
        check(2 <= ids.shape[1] and 1 <= plan.keep <= len(ids) - 2, "保护行后至少保留两行活动区域")
        self.idx = ids
        self.inner = cloth.n
        self.active = ids[plan.keep :].ravel()
        check(
            np.all(np.bincount(cloth.mapping, minlength=cloth.n)[self.active] == 1)
            and not cloth.pin[self.active].any(),
            "改摆不能进入缝合边或固定点",
        )
        self.mask = np.zeros(len(cloth.skin), bool)
        self.mask[self.active] = True
        if cloth.thickness:
            self.mask[self.active + cloth.n] = True
        self.faces = cloth.q[self.mask[cloth.q].any(1)]
        self.rim = cloth.faces[self.mask[cloth.faces].any(1)]
        self.tri = self.rim[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
        r0 = plan.keep - 1
        rest = cloth.rest[ids]
        dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rest[r0:], axis=0), axis=-1).mean(1))]
        check(np.min(np.diff(dist)) > 1.0e-6, "纵向材料距离退化")
        v = np.r_[np.zeros(r0), dist / dist[-1]][:, None]
        u = np.linspace(0.0, 1.0, ids.shape[1])[None, :]
        self.v = v
        self.u = u
        self.half = ramp(v) ** 1.4
        edge = ramp((v - plan.tip) / (1.0 - plan.tip))
        self.width = plan.path[0](v) - 1.0
        self.du, self.dn, self.dv = [
            k(v) + edge * b(u) for k, b in zip(plan.path[1:], plan.edge, strict=True)
        ]
        self.dn += ramp(v) * pleat(plan.pleats, *np.broadcast_arrays(u, v))
        self.rot = None
        if cloth.thickness:
            # All incident quads participate in the transported thickness field.
            i = np.unique(self.faces)
            lookup = np.full(cloth.n, -1, dtype=int)
            lookup[i] = np.arange(len(i))
            self.rot = i, lookup[self.faces], lookup[self.active]
        check(
            (not plan.times or len(plan.times) * len(cloth.skin) <= 12000000), "时段与点数乘积过大，请分片"
        )

    def follow(self, p, fps):
        if not self.plan.inertia:
            return np.zeros((len(p), 1, 2))
        freq, damp, amp, cap, fade = self.plan.inertia
        target = p[:, self.idx[-1]].mean(1)
        filtered = np.stack([spring(a, fps * self.plan.division, freq, damp) for a in target.T], axis=1)
        vector = filtered - target
        if fade:
            vector *= ramp((self.plan.times[-1] - np.asarray(self.plan.times)) / fade)[:, None]
        result = []
        for j in range(len(p)):
            _, x, n, _ = axes(p[j, self.idx])
            along = np.array([x @ vector[j], n @ vector[j]]).T * amp
            result.append(along / np.sqrt(1.0 + (np.linalg.norm(along, axis=1, keepdims=True) / cap) ** 2))
        return np.array(result)

    def change(self, p, lag):
        sheet = p[self.idx]
        center, x, n, v = axes(sheet)
        width = ((sheet - center[:, None]) * x[:, None]).sum(2)
        across = self.width * width + self.du + self.half * lag[:, 0, None]
        outward = self.dn + self.half * lag[:, 1, None]
        shift = self.plan.gain * (
            across[:, :, None] * x[:, None]
            + outward[:, :, None] * n[:, None]
            + self.dv[:, :, None] * v[:, None]
        )
        out = p.copy()
        ids = self.active
        out[ids] += shift[self.plan.keep :].reshape(-1, 3)
        if self.rot:
            i, f, sel = self.rot

            def frame(q):
                xy = q[i]
                return normals(xy, f, field(xy, f, "改摆受力面"))[sel]

            w = p[ids + self.inner] - p[ids]
            old = frame(p)
            new = frame(out)
            out[ids + self.inner] = out[ids] + carry(old, new, w)
        return out

    def measure(self, p, q):
        check(p.shape == q.shape == self.cloth.skin.shape and np.isfinite(q).all(), "改摆求值点表异常")
        check(np.array_equal(p[~self.mask], q[~self.mask]), "保护区发生变化")
        field(q, self.rim, "改摆后", field(p, self.rim, "原衣"))
        test = Window(p, self.tri)
        lo, hi, area, face = test.values(q)
        cos = (test.reference[3] * face).sum(1)
        d = np.linalg.norm(q - p, axis=1)
        low = int(lo.argmin())
        high = int(hi.argmax())
        i = int(d.argmax())
        plan = self.plan
        check(d[i] <= plan.limit + 1.0e-8, f"点 {i} 峰移 {d[i]:.4f} mm 超过限移")
        check(
            lo[low] >= plan.lo and hi[high] <= plan.hi,
            f"主伸缩 {lo[low]:.5f}–{hi[high]:.5f} 超出范围，三角面点号 {self.tri[low].tolist()} 与 {self.tri[high].tolist()}",
        )
        check(cos.min() > 0.0, "改摆后有翻面")
        return dict(
            峰移mm=float(d[i]),
            峰点=i,
            主伸缩下界=float(lo[low]),
            主伸缩上界=float(hi[high]),
            下界点号=self.tri[low].tolist(),
            上界点号=self.tri[high].tolist(),
            最小法向余弦=float(cos.min()),
            最小面积比=float(area.min()),
        )

    def series(self, raw, fps):
        p = np.asarray(raw, dtype=float)
        times = self.plan.times or [1.0]
        check(
            p.shape == (len(times), *self.cloth.skin.shape) and np.isfinite(p).all(),
            "读取时段和网格尺寸不符",
        )
        lag = self.follow(p, fps)
        corrections = np.empty_like(p)
        for j, t in enumerate(times):
            try:
                corrections[j] = self.change(p[j], lag[j]) - p[j]
            except ValueError as e:
                raise ValueError(f"时刻 {t:g} · {e}") from e
        keep = [0]
        if len(times) > 1:
            idx, _ = reduce_samples(times, corrections, self.plan.cost)
            keep += idx + [len(times) - 1]
        knots = np.asarray(times)
        weights = corrections[keep]
        skip = 0.0
        check(len(keep) <= 2048, "留键超过 2048 个，请提高留键容差或降低分段数")
        for i, j in zip(keep, keep[1:]):
            for k in range(i + 1, j):
                f = (knots[k] - knots[i]) / (knots[j] - knots[i])
                blend = (1.0 - f) * corrections[i] + f * corrections[j]
                skip = max(skip, float(np.linalg.norm(blend - corrections[k], axis=1).max()))
                corrections[k] = blend
        check(skip <= self.plan.cost + 1e-8, "删键后超出容差")
        samples = []
        for j, t in enumerate(times):
            try:
                samples.append(dict(时刻=t, **self.measure(p[j], p[j] + corrections[j])))
            except ValueError as e:
                raise ValueError(f"时刻 {t:g} · {e}") from e
        peak = max(samples, key=lambda x: x["峰移mm"])
        check(peak["峰移mm"] > 1e-5, "改摆没有有效位移")
        report = dict(
            时刻=len(times),
            留键=knots[keep].tolist(),
            留键数=len(keep),
            留键误差mm=skip,
            保护点数=int((~self.mask).sum()),
            活动点数=int(self.mask.sum()),
            保护行=self.plan.keep,
            三角面=len(self.tri),
            随动峰值mm=float(np.linalg.norm(lag, axis=-1).max()) * self.plan.gain,
            峰移mm=peak["峰移mm"],
            峰点=peak["峰点"],
            峰帧=peak["时刻"],
            最低=min(samples, key=lambda x: x["主伸缩下界"]),
            最高=max(samples, key=lambda x: x["主伸缩上界"]),
            最小法向余弦=min(x["最小法向余弦"] for x in samples),
            采样=stamp(samples),
        )
        return corrections, weights, report
