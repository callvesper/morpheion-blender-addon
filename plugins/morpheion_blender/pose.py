# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Passive sparse morph targets and pivot locations, tied to one exact recipe."""

import base64, hashlib
import numpy as np
from .core import check
from .routes import canonical, number, vec
from .function_mesh import unpack


def stamp(recipe):
    return hashlib.sha256(canonical(recipe).encode()).hexdigest()


def sparse(before, after):
    p = np.asarray(before, float)
    q = np.asarray(after, float)
    check(
        q.shape == p.shape
        and q.ndim == 2
        and q.shape[1] == 3
        and np.isfinite(q).all()
        and np.isfinite(p).all(),
        "形态点数或坐标无效",
    )
    ids = np.flatnonzero(np.linalg.norm(q - p, axis=1) > 1.0e-6)
    check(len(ids) > 0, "形态没有位移")
    check(np.max(abs(q[ids] - p[ids])) <= 1.0e4, "位移越界")
    data = ids.astype("<u4").tobytes() + (q[ids] - p[ids]).astype("<f4").tobytes()
    return dict(
        移动点=len(ids), 数据=base64.b64encode(data).decode("ascii"), 摘要=hashlib.sha256(data).hexdigest()
    )


def expansion(data, count):
    check(type(data) is dict and set(data) == {"移动点", "数据", "摘要"}, "形态需要点数、内容和摘要")
    n = data["移动点"]
    check(
        type(n) is int
        and 0 < n <= count
        and type(data["数据"]) is str
        and len(data["数据"]) == 4 * ((16 * n + 2) // 3),
        "形态长度或点数异常",
    )
    raw = base64.b64decode(data["数据"], validate=True)
    check(len(raw) == 16 * n and data["摘要"] == hashlib.sha256(raw).hexdigest(), "形态内容已变")
    ids = np.frombuffer(raw, dtype="<u4", count=n).astype(int)
    shift = np.frombuffer(raw, dtype="<f4", offset=4 * n).reshape(n, 3).astype(float)
    check(ids[-1] < count and np.all(np.diff(ids) > 0), "形态点号错误")
    check(
        np.isfinite(shift).all() and np.max(abs(shift)) <= 1e4 and np.all(np.linalg.norm(shift, axis=1) > 0),
        "位移非有限、越界或为零",
    )
    return ids, shift


def matrices(angles):
    q = np.radians(angles)
    c, s = np.cos(q), np.sin(q)
    result = np.eye(3)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        result[[a, b]] = [[c[i], -s[i]], [s[i], c[i]]] @ result[[a, b]]
    return result


def protected_points(item, p, tab, rule):
    """Classify material points on the unposed source. Protected faces own shared seams."""
    check(type(rule) is dict and rule and set(rule) <= {"面组", "避让盒"}, "作用域需要面组或避让盒")
    protected = np.zeros(len(p), dtype=bool)
    if "面组" in rule:
        names = rule["面组"]
        check(
            type(names) is list
            and names
            and all(type(k) is str and k for k in names)
            and len(names) == len(set(names)),
            "作用面组应为不重复的分区名",
        )
        rows = item.get("面组", [])
        check(type(rows) is list and 0 < len(rows) <= 128, "作用域要求源件有面组")
        allowed = np.zeros(len(tab), dtype=bool)
        seen = set()
        end = 0
        for row in rows:
            check(type(row) is list and len(row) == 4, "无效的作用域面组")
            a, b, tag, _ = row
            check(
                type(a) is int and type(b) is int and end <= a < b <= len(tab) and type(tag) is str,
                "作用域面组重叠或越界",
            )
            if tag in names:
                allowed[a:b] = True
                seen.add(tag)
            end = b
        check(seen == set(names), "未知作用面组 " + "、".join(sorted(set(names) - seen)))
        outside = tab[~allowed]
        # The fourth column of a triangle is padding.
        protected[outside[:, 1:4]] = True
        protected[outside[outside[:, 0] == 4, 4]] = True
    if "避让盒" in rule:
        boxes = rule["避让盒"]
        check(type(boxes) is list and 1 <= len(boxes) <= 16, "避让盒需要1–16组")
        for row in boxes:
            values = np.asarray(vec(row, 6, 1e5, "避让盒"))
            lo, hi = values[:3], values[3:]
            check(np.all(lo < hi), "避让盒按XYZ最小角和最大角给出")
            inside = np.all((p >= lo) & (p <= hi), axis=1)
            check(inside.any(), "避让盒未覆盖任何点，请检查基准姿势和单位")
            protected |= inside
    return protected


def check_domains(spec, domains, edits, leaks=None):
    """Reject leaks when the program declares a scope, including controls not sampled."""
    check(type(domains) is dict and set(domains) <= set(edits), "作用域引用未知形态")
    items = {item["名称"]: item for item in spec}
    tables = {}
    report = {}
    for action, parts in domains.items():
        check(
            type(parts) is dict and parts and set(parts) == set(edits[action]),
            "作用域应覆盖当前形态的所有移动部件",
        )
        report[action] = {}
        for name, rule in parts.items():
            obj = items[name]
            if name not in tables:
                tables[name] = unpack(obj["形体"]["函数面"])[1:]
            p, tab = tables[name]
            mask = protected_points(obj, p, tab, rule)
            ids, delta = edits[action][name]
            leaked = mask[ids]
            if leaked.any():
                peak = np.linalg.norm(delta[leaked], axis=1)
                point = ids[leaked][peak.argmax()]
                if leaks is None:
                    raise ValueError(
                        f"{action} 越出 {name} 作用域，误动 {int(leaked.sum())} 点，"
                        f"峰移 {peak.max():.6f} mm，点号 {point}"
                    )
                # Only the no-output, transient comparison may inspect a
                # violating program. The normal export path always raises.
                order = np.argsort(-peak, kind="stable")[:128]
                leaks.append(
                    dict(
                        形态=action,
                        部件=name,
                        超差点=len(peak),
                        峰移mm=float(peak.max()),
                        点号=ids[leaked][order].tolist(),
                        省略=len(peak) - len(order),
                    )
                )
            report[action][name] = dict(保护点=int(mask.sum()), 移动点=len(ids), 越界点=int(leaked.sum()))
    return report


class Morphs(dict):
    """Public controls plus derived terms. Derived terms are never user controls."""

    def __init__(self):
        super().__init__()
        self.curves = []


def plan(recipe, program, *, audit=None, leaks=None):
    from .blend_curves import decode

    needed = {"来源", "主件", "转轴", "形态", "复测"}
    check(
        type(program) is dict
        and needed <= set(program) <= needed | {"作用域", "弧线补形", "局部原点"}
        and program["来源"] == stamp(recipe),
        "动作与配方版本不匹配",
    )
    spec = recipe.get("部件", [])
    check(type(spec) is list and 0 < len(spec) <= 12, "动作只处理独立组合件")
    counts = {}
    for item in spec:
        shape = item.get("形体", {})
        check(
            set(shape) == {"函数面"} and shape["函数面"]["类型"] == "直建" and not item.get("厚度"),
            "动作用未加厚的直建部件",
        )
        counts[item["名称"]] = shape["函数面"]["点数"]
    check(len(counts) == len(spec) and program["主件"] in counts, "动作主件不明")
    centers = program["转轴"]
    check(type(centers) is dict and set(centers) <= set(counts), "无效转轴对象")
    centers = {k: np.array(vec(v, 3, 1.0e5, "球心或转轴")) for k, v in centers.items()}
    offsets = program.get("局部原点", {})
    check(
        type(offsets) is dict and set(offsets) <= set(counts) - set(centers),
        "局部原点只用于未指定转轴的已知部件",
    )
    for v in offsets.values():
        vec(v, 3, 1.0e5, "局部原点")
    morphs = program["形态"]
    check(type(morphs) is dict and len(morphs) <= 24 and bool(morphs or centers), "须有1–24个形态或指定转轴")
    decoded = Morphs()
    for name, edits in morphs.items():
        check(
            type(name) is str
            and name.isidentifier()
            and len(name.encode()) < 51
            and name not in ("Basis", "基础", "修前", "修后"),
            "形态名需使用简短的中文、字母、数字和下划线",
        )
        check(type(edits) is dict and edits and set(edits) <= set(counts), "形态引用未知部件")
        decoded[name] = {k: expansion(v, counts[k]) for k, v in edits.items()}
    checked = check_domains(spec, program.get("作用域", {}), decoded, leaks)
    decoded.curves = decode(program.get("弧线补形", []), decoded, counts)
    if audit is not None:
        audit.update(
            作用域=checked,
            未指定作用域=sorted(set(decoded) - set(checked)),
            补形项=len(decoded.curves),
            局部原点=offsets,
        )
    steps = program["复测"]
    check(type(steps) is list and 1 <= len(steps) <= 48, "复测给1–48档")
    cases = []
    seen = {"静止"}
    for case in steps:
        check(
            type(case) is dict and {"名称"} <= set(case) <= {"名称", "形态", "旋转度"},
            "每档指定名称和形态值或旋转度",
        )
        title = case["名称"]
        check(
            type(title) is str and title.isprintable() and 0 < len(title) <= 48 and title not in seen,
            "姿势名称无效或重复",
        )
        seen.add(title)
        controls, rotation = case.get("形态", {}), case.get("旋转度", {})
        check(
            type(controls) is dict
            and type(rotation) is dict
            and set(controls) <= set(decoded)
            and set(rotation) <= set(centers),
            "未知控制或转轴",
        )
        weights = {k: number(v, 0, 1, "形态强度") for k, v in controls.items()}
        rot = {k: vec(v, 3, 180, "XYZ旋转度") for k, v in rotation.items()}
        check(any(weights.values()) or any(any(r) for r in rot.values()), "姿势至少有一处变化")
        cases.append((title, weights, rot))
    return centers, decoded, [("静止", {}, {})] + cases


def morph(original, edits, controls):
    from .blend_curves import value

    points = {k: p.copy() for k, p in original.items()}
    terms = [(gain, edits[key]) for key, gain in controls.items()]
    terms.extend((value(inputs, poly, controls), changes) for inputs, poly, changes in edits.curves)
    for gain, changes in terms:
        if not gain:
            continue
        for name, (idx, delta) in changes.items():
            if name in points:
                points[name][idx] += delta * gain
    return points


def projected(original, centers, edits, controls, rotation):
    points = morph(original, edits, controls)
    for name, degrees in rotation.items():
        z = centers[name]
        points[name] = (points[name] - z) @ matrices(degrees).T + z
    return points


def from_pair(a, b):
    """Derive a sparse action only for an identical per-polygon vertex order."""
    check(a["名称"] == b["名称"], "形态件名不一致")
    _, p, f = unpack(a["形体"]["函数面"])
    _, q, g = unpack(b["形体"]["函数面"])
    check(np.array_equal(f, g) and len(p) == len(q) and len(f) > 0, "新旧件拓扑或点号改变，请重建落点")
    return sparse(p, q)
