# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Multi-pose, bounded weight solve on the original material triangles."""
from .activity import measured
import numpy as np

from .coupled import activation, fold_gradient, points, turn, vertex_normals, wrapped
from .core import check
from .stretch_relay import derivative


def parameters(raw=None):
    specs = {
        'upper': (1.5, 1.001, 4.),
        'lower': (.6, .02, 1.),
        'area': (.6, .02, 1.),
        'bend': (18., .1, 170.),
        'added': (2., .1, 90.),
        'move': (2., .001, 500.),
        'normal': (.6, .001, 500.),
        'margin': (.006, 0., .12),
        'smooth': (.003, 0., 5.),
        'fair': (.01, 0., 10.),
        'jump': (0., 0., 1.),
        'hold': (.0001, 1.e-9, 1.),
    }
    raw = {} if raw is None else raw
    check(type(raw) is dict and set(raw) <= set(specs) | {'steps', 'rings'}, "未知的双轴求解参数")
    settings = {}
    for k, (d, lo, hi) in specs.items():
        x = raw.get(k, d)
        check(type(x) in (int, float) and lo <= x <= hi, f"{k} 不在允许范围内")
        settings[k] = float(x)
    for k, default, hi in [('steps', 16, 100), ('rings', 7, 60)]:
        n = raw.get(k, default)
        check(type(n) is int and 0 <= n <= hi, "步数或向外扩展环数不合法")
        settings[k] = n
    check(settings['margin'] < settings['upper'] - 1., "预留量不能超过许可伸长量")
    return settings


class Rows:
    """Short Jacobian stencils. NumPy PCG works in stock Blender, sparse factorization is optional."""

    def __init__(self, n):
        self.n = n
        self.blocks = []

    def add(self, index, coef, target, factor):
        if len(index) == 0:
            return
        c = np.where(index >= 0, coef, 0.)
        s = np.broadcast_to(np.sqrt(factor), (len(index),))
        good = (s > 0) & (c != 0.).any(1)
        if np.any(good):
            self.blocks.append((np.maximum(index[good], 0).astype(np.int32), c[good] * s[good, None],
                                np.broadcast_to(target, (len(index),))[good] * s[good]))

    def gradient(self):
        rhs = np.zeros(self.n)
        diag = np.zeros(self.n)
        for ids, c, d in self.blocks:
            rhs += np.bincount(ids.ravel(), (c * d[:, None]).ravel(), minlength=self.n)
            diag += np.bincount(ids.ravel(), (c * c).ravel(), minlength=self.n)
        return rhs, diag

    def pcg(self, rhs, diag, free, fixed, steps=240):
        def product(x):
            out = np.zeros(self.n)
            for ids, c, _ in self.blocks:
                r = np.einsum('ij,ij->i', x[ids], c)
                out += np.bincount(ids.ravel(), (c * r[:, None]).ravel(), minlength=self.n)
            return out
        x = fixed.copy()
        r = (rhs - product(x)) * free
        z = r / diag
        p = z.copy()
        rr = initial = r @ z
        for _ in range(steps):
            if rr <= max(1.e-24, initial * 1.e-14):
                break
            a = product(p) * free
            h = rr / (p @ a)
            x += h * p
            r -= h * a
            z = r / diag
            old, rr = rr, r @ z
            p = z + (rr / old) * p
        return x

    def sparse(self):
        from scipy.sparse import csr_matrix, vstack
        blocks = []
        for i, a, _ in self.blocks:
            matrix = csr_matrix((a.ravel(), i.ravel(), np.arange(len(i) + 1) * i.shape[1]),
                                shape=(len(i), self.n))
            matrix.eliminate_zeros()
            blocks.append(matrix)
        design = vstack(blocks, format='csr')
        return (design.T @ design).tocsc()

    def solve(self, backend, project):
        """Bounded re-solve. A saturated variable must not leave its neighbours unbalanced."""
        rhs, diag = self.gradient()
        check(np.all(diag > 0) and np.isfinite(rhs).all(), "权重方程无约束或含非有限值")
        free = np.ones(self.n, bool)
        fixed = np.zeros(self.n)
        if backend == 'scipy':
            from scipy.sparse.linalg import spsolve
            gram = self.sparse()
        for _ in range(6):
            if backend == 'numpy':
                trial = self.pcg(rhs, diag, free, fixed)
            else:
                trial = fixed.copy()
                trial[free] = spsolve(gram[:, free][free, :], (rhs - gram @ fixed)[free])
            feasible = project(trial)
            hit = free & (abs(trial - feasible) > 1.e-9)
            if not hit.any():
                return feasible
            free[hit] = False
            if not free.any():
                return feasible
            fixed[~free] = feasible[~free]
        return feasible


class Sample:
    def __init__(self, pair, q, angles, cfg):
        self.rig = pair
        self.input = points(q, len(pair.rest))
        self.amp = activation(pair.channels, angles)
        check(self.amp.ndim == 1, "需要一对控制角度")
        self.angles = np.array(angles, dtype=float)
        self.bind = turn(pair.rest, pair.w, pair.axes, pair.centers, self.angles)
        self.theta = pair.folds(self.input)
        self.reference = pair.window.values(self.input)
        self.normals = vertex_normals(self.input, pair.faces)
        self.settings = cfg

    def evaluate(self, delta, *, partials=False):
        m = self.rig
        values = np.einsum('i,ijk->jk', self.amp, delta)
        weights = m.w + values[:, :2]
        result = turn(m.rest, weights, m.axes, m.centers, self.angles, jacobian=partials)
        shift = values[:, 2, None] * m.axis if m.slide else 0.
        if partials:
            jac = result[1]
            if m.slide:
                axis = np.broadcast_to(m.axis[None, :, None], (len(m.w), 3, 1))
                jac = np.concatenate([jac, axis], axis=2)
            return self.input + (result[0] - self.bind) + shift, jac
        return self.input + (result - self.bind) + shift

    def read(self, v):
        p, cfg = self.rig, self.settings
        low, high, ratio, normal = p.window.values(v)
        lo, hi, ar, ref = self.reference
        theta = p.folds(v)
        displacement = v - self.input
        change = abs(wrapped(theta - p.theta))
        previous = abs(wrapped(self.theta - p.theta))
        excess = high > cfg['upper']
        new = excess & (hi <= cfg['upper'])
        short = low < cfg['lower']
        original = p.area[lo < cfg['lower']].sum()
        jumps = {}
        for label, previous_values, current_values in [('major', hi, high), ('minor', lo, low), ('area', ar, ratio)]:
            a = abs(previous_values[p.left] - previous_values[p.right])
            b = abs(current_values[p.left] - current_values[p.right])
            jumps[label] = (float(a.max(initial=0.)), float(b.max(initial=0.)), float((b-a).max(initial=0.)))
        # A single peak does not capture compression spreading into neighbours.
        deficit = p.area @ (np.maximum(cfg['lower'] - low, 0.) - np.maximum(cfg['lower'] - lo, 0.))
        along = abs((self.normals * displacement).sum(1))
        movement = np.linalg.norm(displacement, axis=1)
        added = (abs(theta) - abs(self.theta)).max(initial=0.)
        peak = change.max(initial=0.)
        raw = previous.max(initial=0.)
        out = dict(
            angles=self.angles.tolist(), peak=float(high.max()), minimum=float(low.min()),
            area=float(ratio.min()), over=int(excess.sum()), new=int(new.sum()),
            exposure=float(p.area[excess].sum()), short_area=float(p.area[short].sum()),
            peak_ids=p.faces[high.argmax()].tolist(),
            move=float(movement.max()), normal=float(along.max()),
            bend=float(np.rad2deg(peak)), added=float(np.rad2deg(added)),
            flipped=int(np.sum((normal * ref).sum(1) <= 0.)),
            jumps=jumps,
        )
        # Keep existing warnings visible. No worsening a pre-existing deficit.
        limits = dict(
            peak=max(cfg['upper'], float(hi.max())), move=cfg['move'], normal=cfg['normal'],
            bend=max(cfg['bend'], float(np.rad2deg(raw))), added=cfg['added'],
        )
        bad = [k for k, limit in limits.items() if out[k] > limit + 1.e-8]
        for k, limit in [('minimum', min(cfg['lower'], float(lo.min()))),
                         ('area', min(cfg['area'], float(ar.min())))]:
            if out[k] < limit - 1.e-8:
                bad.append(k)
        if out['flipped']:
            bad.append('flipped')
        if out['new']:
            bad.append('new')
        if cfg['jump']:
            bad.extend('jump_' + k for k, values in jumps.items() if values[2] > cfg['jump'] + 1.e-8)
        if deficit > max(1.e-8, 1.e-10 * p.area.sum()):
            bad.append('compression')
        out.update(guard=bad, short_area_delta=float(out['short_area'] - original),
                   compression_delta=float(deficit))
        return out


def score(rows):
    return dict(
        poses=len(rows), failed=sum(bool(r['guard']) for r in rows),
        exceeded=sum(r['over'] > 0 for r in rows), events=sum(r['over'] for r in rows),
        new=sum(r['new'] for r in rows), exposure=sum(r['exposure'] for r in rows),
        peak=max(r['peak'] for r in rows), minimum=min(r['minimum'] for r in rows),
        area=min(r['area'] for r in rows), move=max(r['move'] for r in rows),
        normal=max(r['normal'] for r in rows), bend=max(r['bend'] for r in rows),
        added=max(r['added'] for r in rows), short_area_delta=sum(r['short_area_delta'] for r in rows),
        compression_delta=sum(r['compression_delta'] for r in rows),
        jump_increase={k: max(r['jumps'][k][2] for r in rows) for k in ('major', 'minor', 'area')},
    )


def support(pair, samples, cfg):
    """One movable set per channel. Conditions are still checked on the entire material."""
    pick = np.zeros(pair.shape[:2], bool)
    for sample in samples:
        hot = sample.reference[1] > cfg['upper'] - cfg['margin']
        for j in np.flatnonzero(sample.amp):
            pick[j, pair.faces[hot].ravel()] = True
    for _ in range(cfg['rings']):
        for row in pick:
            row[pair.faces[row[pair.faces].any(1)].ravel()] = True
    pick[:, pair.locked] = False
    return pick


class Fit:
    def __init__(self, pair, poses, angles, options=None, *, backend='numpy'):
        check(backend in ('numpy', 'scipy'), "未知矩阵后端")
        self.backend = backend
        self.rig = pair
        self.cfg = parameters(options)
        check(len(poses) == len(angles) > 0, "控制角与实测姿势需要一一对应")
        self.frames = [Sample(pair, q, a, self.cfg) for q, a in zip(poses, angles)]
        self.active = support(pair, self.frames, self.cfg)
        self.free = np.broadcast_to(self.active[:, :, None], pair.shape).copy()
        # Leave zero-weight influences unbound. Existing rigid fields are not new joints.
        self.free[:, :, :2] &= (pair.w > 0.) & (pair.w < 1.)
        self.free &= self.free[:, :, :2].any(2)[:, :, None]
        self.n = int(self.free.sum())
        self.key = np.full(pair.shape, -1, np.int32)
        self.key[self.free] = np.arange(self.n)
        v = pair.rest[:, None, :] - pair.centers
        r = np.linalg.norm(np.cross(pair.axes, v), axis=2)
        self.scale = np.maximum(r, max(float(r.max()) * .05, .001))
        if pair.slide:
            self.scale = np.column_stack((self.scale, np.ones(len(r))))
        self.edges = np.unique(np.sort(np.vstack((pair.edges, pair.border)), axis=1), axis=0)
        self.edges = self.edges[self.active.any(0)[self.edges].any(1)]
        mass = np.bincount(pair.faces.ravel(), np.repeat(pair.area / 3., 3), minlength=len(pair.rest))
        self.mass = np.clip(mass / np.median(mass[mass > 0]), .1, 10.)
        self.pressure = np.clip(pair.area / np.median(pair.area), .5, 2.)

    def read(self, fields):
        data = self.rig.check(fields)
        return [f.read(f.evaluate(data)) for f in self.frames]

    def regularize(self, rows, z, strength):
        cfg = self.cfg
        target = -z[self.free]
        w = np.broadcast_to(self.mass[None, :, None], self.free.shape)[self.free]
        rows.add(np.arange(self.n)[:, None], np.ones((self.n, 1)), target, cfg['hold'] * w)
        if cfg['smooth'] and len(self.edges):
            for k in range(len(z)):
                for j in range(self.rig.shape[2]):
                    a = self.key[k, self.edges, j]
                    r = z[k, self.edges, j]
                    rows.add(a, np.broadcast_to([1., -1.], a.shape), r[:, 1] - r[:, 0], cfg['smooth'])
        if cfg['fair']:
            # Penalize the change of material slope of the displacement
            # coefficients, never the rest positions or the native creases.
            v, h = self.rig.neighbours, self.rig.slope
            for k, mask in enumerate(self.active):
                select = mask[v].any(1)
                corners, gradients = v[select], h[select]
                for j in range(self.rig.shape[2]):
                    goal = -np.sum(gradients * z[k, corners, j], axis=1)
                    rows.add(self.key[k, corners, j], gradients, goal, cfg['fair'] * np.sqrt(strength))

    def system(self, delta, strength, *, local=False):
        rig = self.rig
        rows = Rows(self.n)
        # Near feasibility, minimize motion *from this iterate* instead of
        # undoing the redistribution already required on the rest of the mesh.
        self.regularize(rows, (np.zeros_like(delta) if local else delta) * self.scale, strength)
        for frame in self.frames:
            if frame.amp.any():
                self.linearize(rows, frame, delta, strength, local=local)
        return rows

    def linearize(self, rows, frame, fields, strength, *, local=False):
        m, cfg = self.rig, self.cfg
        q, dx = frame.evaluate(fields, partials=True)
        jac = dx / self.scale[:, None, :]
        gates = np.flatnonzero(frame.amp)

        def add(ids, gradient, goal, cost):
            if not len(ids):
                return
            c = np.einsum('nki,nkij->nkj', gradient, jac[ids])
            values = np.concatenate([c * frame.amp[g] for g in gates], axis=1)
            slots = np.concatenate([self.key[g, ids] for g in gates], axis=1)
            rows.add(slots.reshape(len(ids), -1), values.reshape(len(ids), -1), goal, cost)

        low, high, area, _ = m.window.values(q)
        before, _, reference, _ = frame.reference
        margin = cfg['margin']
        target = cfg['upper'] - margin
        # Safeguards include triangles abutting unmodified vertices.
        lower = np.minimum(cfg['lower'] + .5 * margin, before + margin)
        floor = min(cfg['area'] + margin, reference.min())
        if local:
            target = cfg['upper'] - .45 * margin
            lower = np.minimum(lower, low)
            floor = np.minimum(floor, area)
        for error, sign, gain, mode in (
            (high - target, -1., 1., {'upper': True}),
            (lower - low, 1., 2.5, {}),
            (floor - area, 1., 3., {'area': True}),
        ):
            # The last active set includes neighbours with a small positive
            # reserve. Their linearized constraints ask for zero change.
            limit = -margin if local else 0.
            k = np.flatnonzero(error > limit)
            if len(k):
                ids = m.faces[k]
                grad = derivative(q[ids], m.inverse[k], **mode)
                cost = gain * strength * self.pressure[k]
                if mode.get('upper'):
                    # Keep a reserve band around the limit. Persistent peaks
                    # must not be averaged away by a large near-limit region.
                    relative = error[k] / max(margin, .001)
                    cost *= 1. + np.minimum(20., 3. * np.maximum(0., relative - .5)**2)
                if local:
                    # Once the broad redistribution has converged, prioritize
                    # actually active limits over the reserve on neighbouring faces.
                    cost *= np.where(error[k] > 0., 5. if mode.get('upper') else 1., .012)
                add(ids, grad, sign * np.maximum(error[k], 0.), cost)

        if cfg['jump'] and len(m.edges):
            left, right = m.left, m.right
            # The three principal measures can change independently. Guard
            # the largest discontinuity and the increase on every shared edge.
            for old, values, mode in ((frame.reference[1], high, {'upper': True}),
                                      (before, low, {}), (reference, area, {'area': True})):
                old_gap = abs(old[left] - old[right])
                ceiling = max(.5 * cfg['jump'], old_gap.max() - margin)
                bound = np.minimum(old_gap + (.70 if local else .50) * cfg['jump'], ceiling)
                gap = values[left] - values[right]
                error = abs(gap) - bound
                k = np.flatnonzero(error > (-margin if local else 0.))
                if len(k):
                    l, r = left[k], right[k]
                    ids = np.column_stack((m.faces[l], m.faces[r]))
                    a = derivative(q[m.faces[l]], m.inverse[l], **mode)
                    b = derivative(q[m.faces[r]], m.inverse[r], **mode)
                    jacobian = np.concatenate((a, -b), axis=1)
                    cost = np.where(abs(gap[k]) > ceiling, 1., .20)
                    add(ids, jacobian, -np.sign(gap[k]) * np.maximum(error[k], 0.), strength * cost)

        theta = m.folds(q)
        swing = wrapped(theta - m.theta)
        current = wrapped(theta - frame.theta)
        limit = max(np.deg2rad(cfg['bend'] * .975), float(abs(wrapped(frame.theta - m.theta)).max(initial=0.)))
        err = abs(swing) - limit
        added = abs(theta) - abs(frame.theta) - np.deg2rad(cfg['added'] * .80)
        if local:
            current = np.zeros_like(current)
            err = np.minimum(err, 0.)
            added = np.minimum(added, 0.)
        edge_limit = -np.deg2rad(.2) if local else 0.
        k = np.flatnonzero((err > edge_limit) | (added > edge_limit) | (abs(current) > 1.e-6))
        if len(k):
            u, g = fold_gradient(q, m.faces, m.edges[k], m.left[k], m.right[k])
            if cfg['smooth']:
                add(u, g, -current[k], cfg['smooth'] * 10.)
            for difference, sign in ((err, swing), (added, theta)):
                keep = difference[k] > edge_limit
                add(u[keep], g[keep], -np.sign(sign[k][keep]) * np.maximum(0., difference[k][keep]), strength * 2.)

        step = q - frame.input
        h = (step * frame.normals).sum(1)
        distance = np.linalg.norm(step, axis=1)
        normal = step / np.maximum(distance[:, None], 1.e-20)
        for value, grad, limit in ((h, frame.normals, cfg['normal']), (distance, normal, cfg['move'])):
            err = abs(value) - .94 * limit
            k = np.flatnonzero(err > 0.)
            # A point on an active travel limit must be able to move inward
            # while nearby material redistributes. Leave margin for round-off.
            goal = np.maximum(abs(value[k]) - .975 * limit, 0.) if local else err[k]
            target = -np.sign(value[k]) * goal
            add(k[:, None], grad[k, None], target, strength * .17)

    def increment(self, delta, strength, *, local=False):
        def project(trial):
            d = np.zeros_like(delta)
            d[self.free] = trial
            constrained = self.rig.project(delta + d / self.scale)
            return ((constrained - delta) * self.scale)[self.free]
        step = self.system(delta, strength, local=local).solve(self.backend, project)
        check(np.isfinite(step).all(), "权重求解发散")
        change = np.zeros_like(delta)
        change[self.free] = step
        return change / self.scale

    @measured
    def solve(self, progress=None, *, inspect_trial=None):
        delta = np.zeros(self.rig.shape)
        baseline = self.read(delta)
        best = delta.copy()
        records = [score(baseline)]

        def rank(row):
            return (bool(row['failed']), row['exceeded'], row['exposure'],
                    max(0., row['peak'] - self.cfg['upper'] + self.cfg['margin'] * .2), row['move'])

        best_index = 0
        if self.n and records[0]['events']:
            local = False
            retries = 0
            for j in range(self.cfg['steps']):
                if best_index and records[best_index]['peak'] < self.cfg['upper'] + self.cfg['margin']:
                    # Use a short non-monotone window so a newly active inequality
                    # can be solved on the next linearization. Only the best
                    # guarded step may leave the solver.
                    if not local or retries % 3 == 0:
                        delta = best
                    local = True
                    if retries >= 12:
                        break
                strength = 14. if local else min(48., 1.55**j)
                change = self.increment(delta, strength, local=local)
                rate = .8 * .5**(retries // 3) if local else max(.15, .56 * .88**j)
                delta = self.rig.project(delta + rate * change)
                readings = self.read(delta)
                info = score(readings)
                info['local'] = local
                info['blocked'] = [(r['angles'], r['guard']) for r in readings if r['guard']]
                if inspect_trial:
                    inspect_trial(j + 1, delta.copy(), readings)
                records.append(info)
                if progress:
                    progress(j + 1, info)
                if rank(info) < rank(records[best_index]):
                    best, best_index = delta.copy(), j + 1
                    retries = 0
                elif local:
                    retries += 1
                if not info['failed'] and info['peak'] <= self.cfg['upper'] - .2 * self.cfg['margin']:
                    break
        return best, dict(baseline=baseline, path=records, selected=best_index, variables=self.n)
