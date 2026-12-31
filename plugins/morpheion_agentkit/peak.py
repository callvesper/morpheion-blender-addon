# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Local, bounded review data measured on the two actual evaluated meshes."""

import base64
import zlib
import numpy as np

from .core import check
from .density import compare_facets
from .packet import surface_id
from .routes import number, vec

METRICS = ("法向", "形差", "映射")
MAX_ITEMS = 32000


def score(row, kind):
    if kind == "法向":
        return max(row["旧点法向差度"], row["新点法向差度"])
    return row["双向峰差mm" if kind == "形差" else "映射峰差mm"]


def request(options):
    check(
        type(options) is dict
        and set(options) == {"项目", "半径", "档位"}
        and options["项目"] in (*METRICS, "全部"),
        "未知峰值项目",
    )
    pick = options["档位"]
    check(
        pick is None or (type(pick) is str and pick.isprintable() and 0 < len(pick) <= 48), "指定档名无效"
    )
    number(options["半径"], 0.05, 80, "窗口半径")
    return METRICS if options["项目"] == "全部" else (options["项目"],)


def pack(a, index=False):
    check(len(a) <= MAX_ITEMS, "窗口点线过多，请缩小半径")
    return [
        len(a),
        base64.b64encode(
            zlib.compress(np.ascontiguousarray(a, dtype="<i4" if index else "<f8"), 4)
        ).decode("ascii"),
    ]


def unpack(value, width, index=False):
    check(
        type(value) is list
        and len(value) == 2
        and type(value[0]) is int
        and 0 <= value[0] <= MAX_ITEMS
        and type(value[1]) is str,
        "复查数组长度无效",
    )
    n, s = value
    size = n * width * (4 if index else 8)
    check(len(s) <= 2 * size + 128, "复查数组过大")
    stream = zlib.decompressobj()
    try:
        b = stream.decompress(base64.b64decode(s, validate=True), size + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError("复查数组损坏") from exc
    check(
        len(b) == size and stream.eof and not stream.unused_data and not stream.unconsumed_tail,
        "复查数组截断或尾部多余",
    )
    a = np.frombuffer(b, dtype="<i4" if index else "<f8").reshape(n, width)
    check(np.isfinite(a).all() and (a > -1e6).all() and (a < 1e6).all(), "复查数据非有限或越界")
    return a


def neighborhood(p, edges, center, radius, seed):
    """Grow inside the spherical crop, keeping only the seed's connected sheet."""
    from .core import component_labels

    near = np.linalg.norm(p - center, axis=1) <= radius
    check(near[seed], "峰位与定位点超出同一窗口，请增大半径")
    adj = edges[near[edges].all(1)]
    check(len(adj) > 0, "峰值附近未找到整条边，请增大半径")
    check(len(adj) <= MAX_ITEMS * 4, "窗口连边过多，请缩小半径")
    # Label only vertices inside the crop. A very fine mesh may have
    # several close components, so choose by material ancestry, not size.
    ids = np.flatnonzero(near)
    local = np.searchsorted(ids, adj)
    labels = component_labels(np.ones(len(ids), bool), local)
    use = ids[labels == labels[np.searchsorted(ids, seed)]]
    check(len(use) >= 2, "窗口小于原网边长，请增大半径")
    allowed = np.zeros(len(p), bool)
    allowed[use] = True
    lines = adj[allowed[adj].all(1)]
    return allowed, [pack(p[use]), pack(np.searchsorted(use, lines), True)]


def scalar_layer(points, values):
    data = np.column_stack((points, values))
    return pack(data), float(values.max(initial=0))


def build_layer(frame, edges, path, kind, radius):
    row = frame["row"]
    p, f = frame["old"]
    q, g = frame["new"]
    clouds = []
    got = compare_facets(p, f, q, g, samples_out=clouds)
    check(got["双向峰差mm"] == row["双向峰差mm"], "表面采样复算不一致")
    seed = int(row["法向峰点" if kind == "法向" else "映射峰点"])
    center = q[seed]
    if kind == "形差" and clouds and got["双向峰差mm"] > 0:
        pts, values, parents = max(clouds, key=lambda c: float(c[1].max()))
        pos = values.argmax()
        center = pts[pos]
        seed = int(parents[pos])
    weights = path.describe(seed)
    original = min(weights, key=lambda item: (np.linalg.norm(p[item[0]] - center), -item[1]))[0]
    mask_a, old_lines = neighborhood(p, edges["原"], center, radius, original)
    mask_b, new_lines = neighborhood(q, edges["新"], center, radius, seed)
    # A sampled distance belongs to its emitting surface. Retain both
    # directions, including edge midpoints and facet centroids.
    clouds_in = []
    for (pts, v, corner), mask in zip(clouds, (mask_a, mask_b)):
        select = mask[corner] & (np.linalg.norm(pts - center, axis=1) <= radius)
        clouds_in.append(np.column_stack((pts[select], v[select])))
    cloud = np.vstack(clouds_in) if clouds_in else np.empty((0, 4))
    valid = mask_b & frame["valid"]
    normals = scalar_layer(q[valid], frame["angles"][valid])
    mapping = scalar_layer(q[mask_b], frame["error"][mask_b])
    distance = scalar_layer(cloud[:, :3], cloud[:, 3])
    layers = {"法向": normals, "映射": mapping, "形差": distance}
    measured = layers[kind][1]
    check(
        (round(measured, 6) if kind == "法向" else measured) == score(row, kind), "峰值未被局部窗口覆盖"
    )
    return dict(
        项目=kind,
        档位=row["名称"],
        形态=frame["weights"],
        旋转度=frame["rotation"],
        指纹={"原网": surface_id(p, f), "密网": surface_id(q, g)},
        峰位mm=center.tolist(),
        半径mm=radius,
        原网点=int(original),
        密网点=seed,
        原点权重=weights,
        原线=old_lines,
        新线=new_lines,
        标量={k: val[0] for k, val in layers.items()},
        窗内峰值={k: val[1] for k, val in layers.items()},
        法向缺测=int(np.sum(mask_b & ~frame["valid"])),
        全档读数=row,
        形差分向样本数=[len(c) for c in clouds_in],
    )


def layer(raw, mesh):
    check(
        raw["类型"] == "峰值" and raw.get("项目") in METRICS and type(raw.get("指纹")) is dict,
        "峰值复查数据无效",
    )
    key = surface_id(mesh["v"], mesh["f"])
    from .review_data import edge_stamp

    es = edge_stamp(mesh["e"])
    side = next(
        (s for s in ("密网", "原网") if raw["指纹"].get(s) == key and raw["连边摘要"].get(s) == es), None
    )
    check(side is not None, "网格或姿势已过期，请复现报告档位后再载入")
    center = np.array(vec(raw.get("峰位mm"), 3, 1e6, "峰位"))
    radius = number(raw.get("半径mm"), 0.05, 80, "半径")
    data = {}
    for name in ("原线", "新线"):
        block = raw.get(name)
        check(type(block) is list and len(block) == 2, "布线数据损坏")
        p, e = unpack(block[0], 3), unpack(block[1], 2, True)
        check(
            len(p) >= 2 and len(e) and e.min() >= 0 and e.max() < len(p) and (e[:, 0] != e[:, 1]).all(),
            "布线索引无效",
        )
        data[name] = (p, e)
    for name in METRICS:
        arr = unpack(raw["标量"][name], 4)
        check(
            (arr[:, 3] >= 0).all() and arr[:, 3].max(initial=0) == raw["窗内峰值"][name], "标量峰值错误"
        )
        data[name] = arr
    k = raw[side + "点"]
    check(type(k) is int and 0 <= k < len(mesh["v"]), "复查定位点号无效")
    check(
        type(raw.get("档位")) is str and raw["档位"].isprintable() and len(raw["档位"]) <= 48,
        "档位名称无效",
    )
    return dict(
        side=side, peak=k, data=data, center=center, radius=radius, ids={"动作峰点": np.array([k])}
    )
