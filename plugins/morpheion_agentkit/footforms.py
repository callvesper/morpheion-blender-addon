# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
import numpy as np
from .core import check, edge_key,groups
def smooth(x):
    t=np.clip(x,0.,1.)
    return t*t*(3-2*t)

def edges(f, n):
    side = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    keys = np.unique(edge_key(*side.T, n))
    return np.stack((keys // n, keys % n), 1).astype("i")


def part(v, faces, labels, openings, uv=None):
    """Validate winding, manifold edges, connectedness and the intended open rims."""
    p = np.asarray(v, dtype=float)
    check(np.isfinite(p).all() and len(faces) == len(labels) and len(faces), "试样面或坐标无效")
    tris = []
    lines = []
    for face in faces:
        check(len(face) in (3, 4) and len(set(face)) == len(face), "试样面内重复点")
        lines.extend(zip(face, face[1:] + face[:1]))
        tris.append(face[:3])
        if len(face) == 4:
            tris.append([face[0], face[2], face[3]])
    tri = np.asarray(tris, "i")
    e = np.array(lines, "i")
    count = len(p)
    check(e.min() >= 0 and e.max() < count, "试样点号越界")
    a, b = e.T.astype("int64")
    check(len(np.unique(a * count + b)) == len(e), "试样面重叠或绕序不一致")
    code, degree = np.unique(edge_key(a, b, count), return_counts=True)
    border = code[degree == 1]
    E = np.stack((code // count, code % count), axis=1).astype("i")
    rings = 0
    if len(border):
        B = E[degree == 1]
        ids, counts = np.unique(B, return_counts=True)
        check((counts == 2).all(), "试样边界分叉")
        mask = np.zeros(count, bool)
        mask[ids] = True
        rings = len(groups(mask, B))
    check(rings == openings and len(groups(np.ones(count, bool), E)) == 1, "试样孔数异常或零件未连通")
    a, b, c = p[tri].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    check(areas.min() > 1e-8, "试样三角面退化")
    return dict(
        v=p,
        f=tri,
        e=E,
        faces=faces,
        labels=labels,
        uv=uv,
        topo=dict(点数=count, 面数=len(faces), 开口数=rings, 最小面mm2=round(float(areas.min()), 7)),
    )
