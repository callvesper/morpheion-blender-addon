# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Material patch tracks. Pelvis coordinates with forward = -Y, Z up."""

import hashlib, zipfile
import numpy as np
from .guide import require, number
from .hip import validate, weights


def load(path):
    with zipfile.ZipFile(path) as archive:
        require(
            len(archive.namelist()) < 32
            and sum(i.file_size for i in archive.infolist()) <= 128 * 1024**2,
            "轨迹过大",
        )
    with np.load(path, allow_pickle=False) as data:
        fields = "v f ids t angle model".split()
        require(set(fields) <= set(data.files), "缺少轨迹字段")
        a = {k: data[k] for k in fields}
    v, f, ids, t, ang, model = a.values()
    require(
        t.ndim == ids.ndim == 1
        and len(t) > 0
        and len(ids) > 2
        and v.shape == (len(t), len(ids), 3)
        and ang.shape == (len(t), 2)
        and model.ndim == 0
        and str(model),
        "轨迹维度错误",
    )
    require(
        all(q.dtype.kind in "iuf" and np.isfinite(q).all() for q in (v, t, ang))
        and np.all(t[1:] > t[:-1])
        and abs(ang).max() <= 180,
        "轨迹时刻或坐标异常",
    )
    require(
        ids.dtype.kind in "iu"
        and ids.min() >= 0
        and len(set(ids)) == len(ids)
        and f.dtype.kind in "iu"
        and f.ndim == 2
        and f.shape[1] == 3
        and f.size
        and f.min() >= 0
        and f.max() < len(ids),
        "点号或面索引无效",
    )
    return a


def topology(a):
    h = hashlib.sha256()
    for k in ("ids", "f"):
        q = a[k].astype("<i8")
        h.update(str(q.shape).encode())
        h.update(q.tobytes())
    return h.hexdigest()


def deform(a, p, binding, volume=1, fold=1):
    validate(p)
    require(
        type(binding) == dict
        and set(binding) == {"模型", "拓扑", "位移"}
        and binding["模型"] == str(a["model"])
        and binding["拓扑"] == topology(a),
        "映射与模型或拓扑不符",
    )
    require(all(number(x) and 0 <= x <= 1 for x in (volume, fold)), "强度应在 0 至 1")
    rows = binding["位移"]
    require(type(rows) == list and 0 < len(rows) <= len(a["ids"]), "位移表为空或过长")
    idx = {int(k): i for i, k in enumerate(a["ids"])}
    picks = []
    for r in rows:
        require(
            type(r) == list
            and len(r) == 10
            and type(r[0]) == int
            and r[0] in idx
            and all(map(number, r[1:])),
            "需点号和九个位移分量",
        )
        picks.append(idx[r[0]])
    require(len(set(picks)) == len(picks), "重复位移点")
    co = np.asarray([r[1:] for r in rows], float)
    # Capture convention is negative flexion. The public weight API is positive.
    w = np.array([weights(p, -float(l), -float(r)) for l, r in a["angle"]])
    v = a["v"].astype(float, copy=True)
    v[:, picks, 1] += volume * (w[:, :5] @ co[:, :5].T)
    v[:, picks, :2] += fold * np.einsum(
        "ts,nsd->tnd", w[:, 5:], co[:, 5:].reshape(-1, 2, 2)
    )
    # Check every triangle incident to an edited point.
    f = a["f"][np.isin(a["f"], picks).any(1)]
    require(len(f) > 0 and set(picks) <= set(f.ravel()), "存在未接面的位移点")
    for old, new in zip(a["v"], v):

        def normals(x):
            u = x[f]
            return np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])

        require(np.all((normals(old) * normals(new)).sum(1) > 0), "修形导致退化或翻面")
    return {
        **a,
        "v": v,
        "model": np.array("preview:" + hashlib.sha256(v.tobytes()).hexdigest()),
    }


def _spans(ends, x):
    """Join monotone segments only at a shared material edge or vertex.

    A fold can have two outgoing segments but no incoming segment. Neither
    that fold nor a non-manifold junction is a single-valued depth graph.
    """
    outgoing, incoming = {}, {}
    for i, (a, b) in enumerate(ends.tolist()):
        if x[i, 0] == x[i, 1]:
            continue
        if x[i, 1] < x[i, 0]:
            a, b = b, a
        outgoing.setdefault(a, []).append(i)
        incoming.setdefault(b, []).append(i)
    label = np.arange(len(ends))
    for point, right in outgoing.items():
        left = incoming.get(point, ())
        if len(left) == len(right) == 1:
            label[right[0]] = left[0]
    while not np.array_equal(label[label], label):
        label = label[label]
    return label


def cut(v, f, origin, axis, offset, half, *, trace=False):
    along = 2 - axis
    h = origin[axis] + offset
    t = v[f]
    mask = (t[:, :, axis].min(1) <= h) & (t[:, :, axis].max(1) > h)
    t = t[mask]
    j, k = np.where((t[:, :, axis] <= h) != (np.roll(t[:, :, axis], -1, axis=1) <= h))
    # Interpolate shared edges in the same direction on both incident triangles.
    a, b = t[j, k], t[j, (k + 1) % 3]
    flip = (a[:, axis] > b[:, axis])[:, None]
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    s = (a + (b - a) * ((h - a[:, axis]) / (b[:, axis] - a[:, axis]))[:, None]).reshape(
        -1, 2, 3
    )
    x = s[:, :, along] - origin[along]
    u = np.linspace(-half, half, 73)
    y = -s[:, :, 1]
    lo, hi = x.min(1), x.max(1)
    hit = (lo[:, None] <= u) & (hi[:, None] >= u) & (hi[:, None] > lo[:, None])
    if not hit.any(0).all():
        return None
    val = y[:, 0, None] + (u - x[:, 0, None]) * (y[:, 1] - y[:, 0])[:, None] / np.where(
        hit, (x[:, 1] - x[:, 0])[:, None], 1.0
    )
    samples = np.where(hit, val, -np.inf)
    depth = samples.max(0)
    if not trace:
        return depth
    tri = f[mask].astype(np.int64, copy=False)
    src, dst = tri[j, k], tri[j, (k + 1) % 3]
    src, dst = np.where(flip[:, 0], dst, src), np.where(flip[:, 0], src, dst)
    # Shared edges always run from low to high along the cutting axis.
    # If the plane contains the low vertex, use its vertex identity alone.
    endpoints = src * len(v) + np.where(a[:, axis] == h, src, dst)
    labels = _spans(endpoints.reshape(-1, 2), x)
    owners = labels[samples.argmax(0)]
    switch = np.r_[0, (owners[1:] != owners[:-1]).cumsum()]
    multiple = (depth - np.where(hit, val, np.inf).min(0)) > 1.e-8
    return depth, switch, int(multiple.sum())


def audit(a, p, pivot, length=None, detail=False):
    validate(p)
    require(type(pivot) == int and pivot in a["ids"], "须指定轨迹中的中心点号")
    i = a["ids"].tolist().index(pivot)
    length = p["股骨长"] if length is None else length
    require(number(length) and length > 0, "股骨长无效")
    half = p["半幅"] * length / p["股骨长"]
    records = []
    missing = []
    transitions = []
    for t, v in zip(a["t"], a["v"]):
        row = {"帧": float(t)}
        for axis, key in [(2, "横"), (0, "纵")]:
            depths, continuous = [], []
            for off in [-5, -2, 0, 2.5, 5] if axis == 2 else [-3, 0, 3]:
                sample = cut(v, a["f"], v[i], axis, off * half / 9, half, trace=True)
                if sample is None:
                    missing.append([float(t), key, off * half / 9])
                    continue
                y, switches, multilayer = sample
                dip = (y[:-24] + y[24:]) / 2 - y[12:-12]
                valid = switches[:-24] == switches[24:]
                if multilayer or switches[-1]:
                    transitions.append(dict(帧=float(t), 方向=key, 偏移=off * half / 9,
                                            多深度采样点=multilayer, 换段数=int(switches[-1]),
                                            跨段弦数=int((~valid).sum())))
                if valid.any():
                    j = int(np.where(valid, dip, -np.inf).argmax())
                    continuous.append([float(dip[j]), off * half / 9, (j - 24) * half / 36])
                depths.append(
                    [
                        float(dip.max()),
                        off * half / 9,
                        (int(dip.argmax()) - 24) * half / 36,
                    ]
                )
                if key == "横" and off == 2.5:
                    row["中央凸高"] = float(y[36] - (y[0] + y[-1]) / 2)
                    if not switches[-1]:
                        row["同段中央凸高"] = row["中央凸高"]
            if depths:
                row[key] = max(depths)
            if continuous:
                row["同段" + key] = max(continuous)
        records.append(row)
    out = dict(
        模型=str(a["model"]),
        拓扑=topology(a),
        样本=len(records),
        缺测数=len(missing),
        缺测=missing if detail else missing[:3],
        半幅=half,
        多层或换段截线数=len(transitions),
        跨段弦数=sum(r["跨段弦数"] for r in transitions),
        多层或换段截线=transitions if detail else transitions[:3],
    )
    for key in ("横", "纵", "同段横", "同段纵"):
        q = [(r[key][0], r["帧"], *r[key][1:]) for r in records if key in r]
        out[key + "向最大凹深"] = list(max(q)) if q else None
    h = [r["中央凸高"] for r in records if "中央凸高" in r]
    out["中央最小凸高"] = min(h) if h else None
    heights = [r["同段中央凸高"] for r in records if "同段中央凸高" in r]
    out["同段中央最小凸高"] = min(heights) if heights else None
    out["中央可同段比较帧数"] = len(heights)
    if detail:
        out["记录"] = records
    return out


def fit(a, b, p, epsilon=0.0002):
    """Fit a sparse response from paired observations, without inventing unobserved sides."""
    validate(p)
    require(
        all(np.array_equal(a[k], b[k]) for k in ("ids", "f", "t", "angle")),
        "拟合需要同一拓扑、时刻和屈髋角",
    )
    delta = b["v"].astype(float) - a["v"]
    require(
        abs(delta[:, :, 2]).max() <= epsilon, "目标包含高度变化，超出前后和横向修形范围"
    )
    idx = np.where(np.linalg.norm(delta, axis=2).max(0) > epsilon)[0]
    require(len(idx) > 0, "没有可拟合的变化点")
    w = np.array([weights(p, -float(l), -float(r)) for l, r in a["angle"]])
    x, _, _, _ = np.linalg.lstsq(w[:, 5:], delta[:, idx, 0], rcond=1e-7)
    y, _, rank, _ = np.linalg.lstsq(w, delta[:, idx, 1], rcond=1e-7)
    coef = np.column_stack([y[:5].T, x[0], y[5], x[1], y[6]])
    rows = [[int(a["ids"][i]), *row.tolist()] for i, row in zip(idx, coef)]
    binding = dict(模型=str(a["model"]), 拓扑=topology(a), 位移=rows)
    pred = deform(a, p, binding)
    err = np.linalg.norm(pred["v"] - b["v"], axis=2)
    return binding, dict(
        拟合点数=len(idx),
        独立通道=int(rank),
        总通道=7,
        未激活=[
            k
            for k, v in zip("静态 随动 左深屈 右深屈 边缘 左展褶 右展褶".split(), w.T)
            if not v.any()
        ],
        最大误差=float(err.max()),
        均方根误差=float(np.sqrt(np.mean(err[:, idx] ** 2))),
    )
