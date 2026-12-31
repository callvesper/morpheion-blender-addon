# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Select source polygons for an independently removable layer, keeping corner UV order."""

import numpy as np

from .contact_plan import clock, name
from .core import check
from .locks import count, label
from .pigment import recipe
from .pose import stamp
from .routes import number

LINK = "承载点号"
OTHER = "对面点号"
UV = "覆层坐标"


class Plan:
    def __init__(self, doc):
        required = {"名称", "方式", "离面mm", "材料"}
        optional = {"面段", "原坐标", "时段", "邻件"}
        check(
            type(doc) is dict and required <= doc.keys() <= required | optional,
            "覆层需名称、方式、离面距离和材料",
        )
        self.title = label(doc["名称"])
        check(len(self.title.encode()) <= 42, "覆层名称过长")
        self.mode = doc["方式"]
        check(self.mode in ("法线", "内面", "外面"), "方式为法线或厚片内面、外面")
        self.offset = number(doc["离面mm"], 0.005, 500.0, "离面mm")
        self.uv = name(doc["原坐标"]) if "原坐标" in doc else None
        self.times = clock(doc.get("时段", [[1, 1, 1]]))
        group = doc.get("邻件", [])
        check(
            type(group) is list
            and len(group) <= 64
            and all(name(k) == k for k in group)
            and len(group) == len(set(group)),
            "邻件请列出不同的网格名",
        )
        self.others = list(group)
        raw = doc["材料"]
        check(
            type(raw) is dict
            and raw.get("样式") in ("织物", "轻纱")
            and "UV" not in raw
            and not raw.get("纹路")
            and not raw.get("色层"),
            "织物或轻纱沿承载坐标取样，请省去 UV、沿线纹路与随形色层",
        )
        self.material = recipe(dict(raw, UV=UV))
        self.ranges = []
        if "面段" in doc:
            rows = doc["面段"]
            check(type(rows) is list and 1 <= len(rows) <= 10000, "请选择一组非空面段")
            last = 0
            for item in rows:
                check(type(item) is list and len(item) == 2, "面段为 [起点,终点之外]")
                a = count(item[0], last, 20000000, "面段起点")
                last = count(item[1], a + 1, 20000001, "面段终点")
                self.ranges.append((a, last))
        self.digest = stamp(doc)
        self.object = "覆层 · " + self.title
        self.group = "随面 · " + self.title

    def select(self, counts, indices, uv, *, cloth=None):
        counts = np.asarray(counts)
        indices = np.asarray(indices)
        uv = np.asarray(uv)
        check(
            counts.ndim == 1
            and counts.dtype.kind in "iu"
            and len(counts)
            and np.min(counts) >= 3
            and indices.shape == (counts.sum(),)
            and indices.dtype.kind in "iu"
            and np.min(indices) >= 0
            and uv.shape == (len(indices), 2)
            and np.isfinite(uv).all(),
            "承载的面、点序或 UV 变化",
        )
        normal = self.mode == "法线"
        if normal:
            length = len(counts)
            start = 0
        else:
            check(
                cloth is not None
                and cloth.thickness > 0
                and np.all(counts == 4)
                and np.array_equal(indices, cloth.faces.ravel()),
                "内外侧要求造型台厚裁片及原有点面顺序",
            )
            length = len(cloth.q)
            start = length if self.mode == "内面" else 0
        ranges = self.ranges or [(0, length)]
        check(ranges[-1][1] <= length, "面号超过承载范围")
        count_faces = sum(b - a for a, b in ranges)
        check(count_faces <= 400000, "选择范围过大，请按片取用")
        face_ids = np.concatenate([np.arange(a + start, b + start) for a, b in ranges])
        sizes = counts[face_ids].astype(np.int64)
        check(sizes.max() <= 4, "只处理三角面和四边面")
        starts = (np.cumsum(counts) - counts)[face_ids]
        corners = np.arange(4)[None, :] + starts[:, None]
        if self.mode == "内面":
            corners = corners[:, [0, 3, 2, 1]]
        corners = corners[np.arange(4)[None, :] < sizes[:, None]]
        selected = indices[corners]
        ids, inv = np.unique(selected, return_inverse=True)
        check(len(ids) * len(self.times) <= 120000000, "时刻和点数过多")
        face = inv.ravel().astype(np.int32)
        mixed = uv[corners].astype("f")
        end = np.cumsum(sizes)
        nxt = np.arange(len(face)) + 1
        nxt[end - 1] = end - sizes
        check(not (face == face[nxt]).any(), "面中有重复点")
        edges = face.astype(np.int64) * len(ids) + face[nxt]
        check(len(np.unique(edges)) == len(edges), "网格有重叠有向边")
        self.source = ids.astype(np.int32)
        self.faces = face
        self.counts = sizes.astype(np.int32)
        self.coordinates = mixed
        self.paired = None if normal else self.source + (cloth.n if self.mode == "内面" else -cloth.n)
        self.ids = face_ids
        return self

    def place(self, points, normals=None):
        points = np.asarray(points, float)
        check(
            points.ndim == 2
            and points.shape[1] == 3
            and len(points) > self.source[-1]
            and np.isfinite(points).all(),
            "承载点表无效",
        )
        center = points[self.source]
        if self.paired is not None:
            check(self.paired.max() < len(points), "双面承载点表不完整")
            n = center - points[self.paired]
        else:
            check(normals is not None and np.shape(normals) == points.shape, "缺少原生点法线")
            n = np.asarray(normals, float)[self.source]
        size = np.linalg.norm(n, axis=1)
        check(np.isfinite(size).all() and size.min() > 1.0e-7, "承载双面重合或法向量退化")
        return center + n * (self.offset / size[:, None])
