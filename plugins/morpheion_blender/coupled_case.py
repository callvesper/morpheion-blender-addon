# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Portable, scene-independent calibration and holdout checks for coupled rotations."""
from itertools import product
import numpy as np

from .core import check
from .coupled import Pair, activation, turn
from .coupled_fit import Fit, Sample, parameters, score


def strip(tilted=False):
    """An open curved band, with two opposed angular transitions and immobile ends."""
    n, m = 25, 9
    x, arc = np.meshgrid(np.linspace(-12., 12., n), np.linspace(-.50, .50, m))
    v = np.c_[x.ravel(), 10 * np.sin(arc.ravel()), 10 * np.cos(arc.ravel())]
    a = np.arange(n * m).reshape(m, n)[:-1, :-1].ravel()
    f = np.vstack([np.c_[a, a + 1, a + n], np.c_[a + 1, a + n + 1, a + n]])
    offset = .089 * np.tanh(v[:, 0] / 3)
    weights = np.c_[.3 + offset, .3 - offset]
    axes = np.array([[1., 0, 0], [1., 0, 0]])
    centers = np.array([[-2., 0, 0], [2., 0, 0]])
    if tilted:
        axes[:, 1:] = [[.095, -.03], [-.07, .09]]
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        centers[:, 1:] = [[.6, .1], [-.5, .2]]
        v[:, 2] += .02 * v[:, 1] * v[:, 0]
    channels = [[[[55., 90.], [-55., -90.]]], [[[-55., -90.], [55., 90.]]]]
    locked = np.flatnonzero(np.abs(v[:, 0]) == 12.)
    samples = [-90., -89., -86., -74., -60., -30., 0., 30., 60., 74., 86., 89., 90.]
    angles = np.array(list(product(samples, repeat=2)))
    train = np.all(abs(angles) == 90., axis=1) & (angles.prod(1) < 0.)
    poses = np.array([turn(v, weights, axes, centers, ab) for ab in angles])
    data = dict(v=v, f=f, axes=axes, centers=centers, weights=weights,
                angles=angles, poses=poses, train=train, locked=locked)
    return dict(通道=channels, 权重限改=.04, 求解=dict(bend=22., added=3., normal=.3, smooth=.002)), data


def material(recipe, data):
    keys = {'v', 'f', 'axes', 'centers', 'weights', 'angles', 'poses', 'train'}
    check(type(recipe) is dict and '通道' in recipe and set(recipe) <= {'通道', '权重限改', '滑移mm', '求解', '数据'},
          "双轴配方需通道，可选权重限改、滑移mm、求解和数据")
    check(keys <= set(data) <= keys | {'locked'}, "双轴数据字段不符")
    rig = Pair(data['v'], data['f'], data['axes'], data['centers'], data['weights'], recipe['通道'],
               bound=recipe.get('权重限改', .04), locked=data.get('locked', ()), slide=recipe.get('滑移mm', 0.))
    a, mask, q = data['angles'], data['train'], data['poses']
    check(a.ndim == 2 and a.shape[1] == 2 and len(a) > 0, "需要双轴角度表")
    activation(rig.channels, a)
    check(len(np.unique(a, axis=0)) == len(a), "同一控制角度对不能重复")
    check(mask.shape == (len(a),) and mask.dtype.kind == 'b' and mask.any(), "校准标记需非空布尔列")
    check(q.shape == (len(a), len(rig.rest), 3) and q.dtype.kind in 'fiu' and
          np.isfinite(q).all(), "姿势坐标应为有限的 帧×点×3 数组")
    return rig


def inspect(rig, data, fields, cfg):
    """Use original poses once each. Holdouts never enter the linearization or the line search."""
    entries, interactions = [], []
    angles, poses = data['angles'], data['poses']
    indices = {tuple(ab): i for i, ab in enumerate(angles)}
    delta = rig.check(fields)
    for i, (ab, original) in enumerate(zip(angles, poses)):
        sample = Sample(rig, original, ab, cfg)
        before = sample.read(original)
        predicted = sample.evaluate(delta)
        after = sample.read(predicted)
        if not ab.all() or not sample.amp.any():
            check(np.array_equal(original, predicted), "零响应区发生变化")
        if len(rig.locked):
            check(np.array_equal(original[rig.locked], predicted[rig.locked]), "锁点发生变化")
        entries.append(dict(index=i, training=bool(data['train'][i]), before=before, after=after))
        if before['over'] and ab.all():
            x, y = ab
            row = dict(angles=ab.tolist(), count=before['over'])
            keys = ((x, 0.), (0., y), (0., 0.))
            if all(k in indices for k in keys) and np.array_equal(poses[indices[0., 0.]], rig.rest):
                q = rig.attribution(poses[indices[x, 0.]], poses[indices[0., y]], original, cfg['upper'])
                effect = q['stretch'][:, 3] - q['stretch'][:, 2]
                row.update(single=q['single_count'], independent=q['independent_count'],
                           peak_motion=float(np.linalg.norm(q['interaction'], axis=1).max()),
                           stretch_difference=[float(effect.min()), float(effect.max())],
                           elements=q['triangles'].tolist())
            else:
                row['unavailable'] = '需要相同材料的零位和两组单轴实测'
            interactions.append(row)

    def summarize(rows):
        return {k: score([r[k] for r in rows]) for k in ('before', 'after')} if rows else None

    totals = summarize(entries)
    guard = totals['after']
    state = 'guard' if guard['failed'] else 'over' if guard['exceeded'] else 'measured'
    return dict(state=state, all=totals, training=summarize([r for r in entries if r['training']]),
                holdout=summarize([r for r in entries if not r['training']]),
                observations=entries, attribution=interactions)


def run(recipe, data, *, backend='numpy', replay=None, progress=None):
    rig = material(recipe, data)
    mask = data['train']
    settings = parameters(recipe.get('求解'))
    if replay is None:
        model = Fit(rig, data['poses'][mask], data['angles'][mask], settings, backend=backend)
        fields, log = model.solve(progress=progress)
    else:
        fields = rig.check(replay)
        log = None
    results = inspect(rig, data, fields, settings)
    results.update(solve=log, settings=settings, changed=int(np.any(fields != 0., axis=(0, 2)).sum()),
                   max_weight_change=float(np.max(abs(fields[..., :2]))),
                   max_slide_mm=float(np.max(abs(fields[..., 2]))) if rig.slide else 0.)
    return fields, results
