# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Per-sample maxima, scoped to one input mesh. Never relax the hard budgets."""

import numpy as np

from .core import check
from .lod_distance import sample
from .lod_patterns import decode
from .patch_lod import batch, length, observed_fields, patches

# Only for comparing two runs of the same formula in different batch sizes.
ROUND_OFF = 1.0e-10


def exceed(value, limit):
    return ~np.isfinite(value) | (value > limit + ROUND_OFF)


class Measure:
    def __init__(self, data, ceiling=None):
        self.ceiling = ceiling
        self.values = {name: np.zeros(data.count) for name in data.limits}
        self.previous = {}
        self.rejected = set()
        if data.times is not None:
            self.values["velocity"] = np.zeros(data.count)
            for _, (times, ordered) in data.tracks:
                for a, b in zip(ordered, ordered[1:]):
                    self.previous[b] = a, times[b] - times[a]

    def add(self, name, t, owners, values, order):
        if self.ceiling is None:
            self.values[name][t] = max(self.values[name][t], float(values.max()))
        else:
            bad = exceed(values, self.ceiling[name][t])
            self.block[order[owners[bad]]] = True

    def run(self, data, changes, mesh=None, actual=None):
        observed = None
        bad_corners = np.zeros(data.size, bool)
        if actual is not None:
            observed, _ = observed_fields(data, mesh, actual)
        if observed is not None:
            ids = mesh["ids"]
            for t, frame in enumerate(actual["normals"]):
                diff = length(frame.astype(float) - data.fields["normals"][t, ids])
                if self.ceiling is not None:
                    bad_corners[ids[exceed(diff, self.ceiling["normals"][t])]] = True
                else:
                    self.values["normals"][t] = float(diff.max())
        for rows, codes, template in patches(data, changes):
            self.block = bad_corners[rows[:, 1:]].any(1)
            valid, _ = batch(
                data,
                rows,
                range(data.count),
                self.ceiling is not None,
                observed,
                replacement=template,
                meter=self,
            )
            if self.ceiling is not None:
                ok = np.zeros(len(rows), bool)
                ok[valid] = True
                for i in np.flatnonzero(self.block | ~ok):
                    self.rejected.add((int(rows[i, 0]), int(codes[i])))
            else:
                check(len(valid) == len(rows), "逐姿参考网格失效")
        # batch computes static fields only once. Report their actual
        # value at every sample, including a later frame chosen for review.
        for name in ("attributes", "corner_uv"):
            if name in data.fields and data.fields[name].strides[0] == 0:
                self.values[name].fill(self.values[name][0])
        return self


def envelope(data, mesh, actual=None):
    changes = decode(mesh)
    result = Measure(data).run(data, changes, mesh, actual).values
    result["surface"] = sample(data, changes)[0]
    check(np.isfinite(result["surface"]).all(), "双向抽样区域退化")
    return result


def violations(data, ceiling, changes, mesh=None, actual=None):
    failed = Measure(data, ceiling).run(data, changes, mesh, actual).rejected
    remaining = [(v, a) for v, a in changes if (v, a) not in failed]
    return failed | sample(data, remaining, ceiling["surface"] + ROUND_OFF)[1]
