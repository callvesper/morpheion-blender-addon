# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Noncontiguous regions on evaluated meshes. Preserve original triangle numbers."""

import numpy as np

from .contact_plan import name
from .core import check, components
from .locks import count
from .orn_probe import Shell
from .routes import number


def regions(plan, assemblies):
    """Ordinary mesh endpoints can name a vertex group directly, or an explicit region."""
    configured = plan.spec.get("分区", {})
    result = {}
    for key, entries in configured.items():
        check(
            key not in assemblies and type(entries) is dict and 1 <= len(entries) <= 1024,
            "分区需要普通网格和非空零件表",
        )
        result[key] = {}
        for label, rule in entries.items():
            name(label)
            check(type(rule) is dict, "请用点组或连通点指定分区")
            if set(rule) == {"连通点"}:
                count(rule["连通点"], 0, 2**31 - 1, "求值网格连通点")
            else:
                check("点组" in rule and set(rule) <= {"点组", "权重下限"}, "分区需要点组或连通点")
                name(rule["点组"])
                number(rule.get("权重下限", 0), 0, 1, "权重下限")
            result[key][label] = rule
    for key, names in plan.parts.items():
        if names and key not in assemblies and key not in configured:
            result[key] = {part: {"点组": part} for part in names}
    return result


def ownership(obj, faces, rules):
    """A triangle belongs only when all three vertices have a unique matching label."""
    n = len(obj.data.vertices)
    idx = {}
    islands = {}
    for j, (label, rule) in enumerate(sorted(rules.items())):
        if "点组" in rule:
            group = obj.vertex_groups.get(rule["点组"])
            check(group is not None and group.index not in idx, "缺失或重复点组 " + rule["点组"])
            idx[group.index] = (j, rule.get("权重下限", 0))
        else:
            seed = count(rule["连通点"], 0, n - 1, "连通点")
            check(seed not in islands, "重复连通点")
            islands[seed] = j
    owner = np.full(n, -1, np.int32)
    if islands:
        ids = components(n, faces.ravel(), faces[:, [1, 2, 0]].ravel())
        mapping = np.full(n, -1, np.int32)
        for seed, slot in islands.items():
            check(mapping[ids[seed]] == -1, "两个连通点属于同一片")
            mapping[ids[seed]] = slot
        owner = mapping[ids]
    if idx:
        for v in obj.data.vertices:
            for weight in v.groups:
                spec = idx.get(weight.group)
                if spec and weight.weight > spec[1]:
                    owner[v.index] = spec[0] if owner[v.index] == -1 else -2
    labels = owner[faces]
    mixed = (labels != labels[:, :1]).any(1) | (labels < -1).any(1)
    slots = np.where(mixed, -2, labels[:, 0])
    sizes = np.bincount(slots[slots >= 0], minlength=len(rules))
    for label, size in zip(sorted(rules), sizes, strict=True):
        check(size > 0, "分区没有归属明确的三角面 " + label)
    return slots, owner


class RegionShell(Shell):
    def __init__(self, points, faces, rules, slots):
        super().__init__(points, faces)
        self.names = sorted(rules)
        self.slots = slots

    def part(self, face):
        slot = self.slots[face]
        return self.names[slot] if slot >= 0 else None

    def indices(self, label):
        return np.flatnonzero(self.slots == self.names.index(label))

    def reason(self, face):
        return {-1: "未分区", -2: "归属不清"}.get(int(self.slots[face]))
