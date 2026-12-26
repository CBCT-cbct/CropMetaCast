"""Locked batteries, with preprocessing refitted on each training set.

This module contains no executable fit entry point.  All calls which fit models
must be made by the locked node003 worker, after its G1 check.  No source module
from an earlier analysis is imported: their algebra is copied here so importing an
older runtime cannot create files or change thread limits.

``train_predict`` accepts either one outcome or an n_lines x n_targets matrix.
The latter shares every label-independent decomposition while retaining separate
tuning and stacking for each target.  ``label_fn`` optionally supplies training
and validation responses transformed using only the supplied training rows.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from typing import Callable

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls
from sklearn.model_selection import KFold


AMP_T_ALPHAS = np.array([.0001, .001, .003, .01, .03, .1, .3, 1., 10.])
AMP_G_ALPHAS = 10. ** np.linspace(-7., 3., 41)
AMP_H = (.25, .5, 1., 2., 4.)
R17_FRACS = 10. ** np.round(np.arange(-7., 3.0001, .25), 2)
R17_WIDE = 10. ** np.round(np.arange(-11., 7.0001, .25), 2)
R17_DELTA = np.round(np.linspace(-3., 3., 121), 10)
STACK_MIN_REL_SD = 1e-4
CONSTANT_RESPONSE_SD = 1e-12
FEATURE_CHUNK = 2048


def _nbytes(obj):
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(_nbytes(x) for x in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_nbytes(x) for x in obj)
    return 0


class BoundedKernelCache:
    """LRU label-independent arrays; limits apply to cached NumPy payloads."""

    def __init__(self, max_bytes=512 * 1024 ** 2, max_entries=128):
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0
        self._items = OrderedDict()

    def get(self, key, factory):
        if key in self._items:
            self.hits += 1
            value, size = self._items.pop(key)
            self._items[key] = (value, size)
            return value
        self.misses += 1
        value = factory()
        size = _nbytes(value)
        if size <= self.max_bytes:
            while self._items and (self.bytes + size > self.max_bytes or len(self._items) >= self.max_entries):
                _, (_, removed) = self._items.popitem(last=False)
                self.bytes -= removed
                self.evictions += 1
            self._items[key] = (value, size)
            self.bytes += size
        return value

    def stats(self):
        return dict(entries=len(self._items), bytes=self.bytes, hits=self.hits,
                    misses=self.misses, evictions=self.evictions,
                    max_bytes=self.max_bytes, max_entries=self.max_entries)

    def clear(self):
        self._items.clear()
        self.bytes = 0


def _matrix(value):
    return value['values'] if isinstance(value, dict) else value


def _t_kind(T, dataset):
    if isinstance(T, dict) and 'kind' in T:
        return T['kind']
    return {'AMP': 'amp_fpkm', 'canola': 'canola_rpkm',
            'WiDiv': 'widiv_log1p_tpm'}[dataset]


def _mean_impute(x):
    finite = np.isfinite(x)
    count = finite.sum(0)
    mean = np.divide(np.where(finite, x, 0.).sum(0), count,
                     out=np.zeros(x.shape[1], dtype=float), where=count > 0)
    return np.where(finite, x, mean), mean, count


def _center_trace(k, cross):
    mean, grand = k.mean(0), float(k.mean())
    centered = k - mean[None, :] - mean[:, None] + grand
    scale = float(np.trace(centered) / len(k))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError('Degenerate centered training kernel')
    return centered / scale, (cross - cross.mean(1, keepdims=True) - mean[None, :] + grand) / scale


def _block_from_dot(k, cross):
    # Dividing by mean row energy before center_trace is algebraically
    # identical; keep the explicit operations of the inherited block_kernel.
    energy = float(np.trace(k) / len(k))
    if not np.isfinite(energy) or energy <= 1e-12:
        raise ValueError('Degenerate feature energy')
    return _center_trace(k / energy, cross / energy)


def _genotype_kernel(G, tr, dataset):
    """Inherited cubic_core empirical-SD GRM, trained on ``tr`` only.

    Missing calls are mean-imputed; fixed MAF/call filters use observed training
    calls. Canola D-SNP3 additionally excludes training-monomorphic markers.
    For the other panels, constant retained markers use SD=1 as inherited.
    Column chunks bound working memory independently of the marker count.
    """
    n, p = G.shape
    cross = np.zeros((n, len(tr)), dtype=np.float64)
    diagonal = np.zeros(n, dtype=np.float64)
    retained = 0
    for c0 in range(0, p, FEATURE_CHUNK):
        c1 = min(p, c0 + FEATURE_CHUNK)
        raw = np.asarray(G[tr, c0:c1], dtype=np.float64)
        ztr, mean, count = _mean_impute(raw)
        freq = mean / 2.
        keep = (count / len(tr) >= .9) & (np.minimum(freq, 1. - freq) >= .05)
        sd = ztr.std(0)
        if dataset == 'canola':
            keep &= sd > 1e-12
        if not keep.any():
            continue
        sd[sd < 1e-12] = 1.
        ztr = (ztr[:, keep] - mean[keep]) / sd[keep]
        all_raw = np.asarray(G[:, c0:c1], dtype=np.float64)[:, keep]
        zall = (np.where(np.isfinite(all_raw), all_raw, mean[keep]) - mean[keep]) / sd[keep]
        cross += zall @ ztr.T
        diagonal += np.sum(zall * zall, axis=1)
        retained += int(keep.sum())
    if retained == 0:
        raise ValueError('No genotype marker passes training MAF/call filters')
    cross /= retained
    diagonal /= retained
    k = (cross[tr] + cross[tr].T) * .5
    # trace(P K P)/(n-1), using the exact identity for the centering projector.
    gower = float((np.trace(k) - k.sum() / len(tr)) / (len(tr) - 1))
    if not np.isfinite(gower) or gower <= 1e-12:
        raise ValueError('Degenerate training GRM')
    k /= gower
    cross /= gower
    diagonal /= gower
    cross[tr] = k
    return k, cross, diagonal, dict(markers_retained=retained, gower_scale=gower,
                                    marker_scale='empirical population SD after training mean imputation')


def _expression_kernel(T, tr, kind):
    T = _matrix(T)
    n, p = T.shape
    cross = np.zeros((n, len(tr)), dtype=np.float64)
    retained = prefiltered = 0
    for c0 in range(0, p, FEATURE_CHUNK):
        c1 = min(p, c0 + FEATURE_CHUNK)
        raw = np.asarray(T[tr, c0:c1], dtype=np.float64)
        if kind in ('amp_fpkm', 'canola_rpkm'):
            if np.any(raw[np.isfinite(raw)] < 0):
                raise ValueError('Negative raw expression')
            pre = ((raw >= 1.).mean(0) >= .1) if kind == 'amp_fpkm' else ((raw > 0.).mean(0) >= .5)
        elif kind == 'widiv_log1p_tpm':
            pre = np.ones(c1 - c0, dtype=bool)
        else:
            raise ValueError(f'Unknown expression representation: {kind}')
        prefiltered += int(pre.sum())
        if not pre.any():
            continue
        xtr = raw[:, pre]
        if kind in ('amp_fpkm', 'canola_rpkm'):
            xtr = np.log2(xtr + 1.)
        ztr, mean, count = _mean_impute(xtr)
        sd = ztr.std(0)
        keep = (sd > 1e-6) & (count > 0)
        if kind in ('amp_fpkm', 'widiv_log1p_tpm'):
            # AMP calls inherited FeatureTransform('T') after its log2 step;
            # therefore its additional cutoff is literally log1p(0.1).
            keep &= (ztr > np.log1p(.1)).mean(0) >= .5
        if not keep.any():
            continue
        xall = np.asarray(T[:, c0:c1], dtype=np.float64)[:, pre][:, keep]
        if kind in ('amp_fpkm', 'canola_rpkm'):
            xall = np.log2(xall + 1.)
        zall = (np.where(np.isfinite(xall), xall, mean[keep]) - mean[keep]) / sd[keep]
        ztr = (ztr[:, keep] - mean[keep]) / sd[keep]
        cross += zall @ ztr.T
        retained += int(keep.sum())
    if retained == 0:
        raise ValueError('No expression feature passes training filters')
    k = (cross[tr] + cross[tr].T) * .5
    k, cross = _block_from_dot(k, cross)
    return k, cross, dict(genes_prefiltered=prefiltered, genes_retained=retained, expression_kind=kind)


def _eigen(k):
    d, U = eigh(k, check_finite=False)
    tol = 1e-9 * max(1., float(np.max(np.abs(d))))
    if d.min() < -tol:
        raise ValueError(f'Materially indefinite training kernel: {d.min()}')
    return np.maximum(d, 0.), U


def _krr_state(k, cross):
    # KRR centers again, matching masked_ridge/ridge_multi even for a kernel
    # which was already centered and trace-scaled by block_kernel.
    mean, grand = k.mean(0), float(k.mean())
    centered = k - mean[None, :] - mean[:, None] + grand
    c = cross - cross.mean(1, keepdims=True) - mean[None, :] + grand
    d, U = _eigen(centered)
    return dict(d=d, U=U, cU=c @ U, N=len(k))


def _prepare_level(G, T, tr, dataset):
    kG, cG, diagG, gi = _genotype_kernel(G, tr, dataset)
    kT, cT, ti = _expression_kernel(T, tr, _t_kind(T, dataset))
    dg, Ug = _eigen(kG)
    top = np.argsort(dg)[::-1][:min(5, len(tr) - 1)]
    positive = dg[top] > 1e-12 * max(1., float(dg.max()))
    top = top[positive]
    if not len(top):
        raise ValueError('No nondegenerate genotype PC')
    pcs_all = cG @ (Ug[:, top] / np.sqrt(dg[top])[None, :])
    pm, ps = pcs_all[tr].mean(0), pcs_all[tr].std(0)
    pcs_all = (pcs_all - pm) / ps
    pc_cross = pcs_all @ pcs_all[tr].T
    kPC, cPC = _block_from_dot(pc_cross[tr], pc_cross)
    result = dict(T=_krr_state(kT, cT), PC=_krr_state(kPC, cPC),
                  info=dict(**gi, **ti, n_genotype_PCs=len(top), n_training=len(tr)))
    if dataset == 'AMP':
        g_states = []
        kg, cg = _center_trace(kG, cG)
        g_states.append(_krr_state(kg, cg))
        dtr = np.maximum(diagG[tr, None] + diagG[None, tr] - 2. * kG, 0.)
        dtr = (dtr + dtr.T) * .5
        np.fill_diagonal(dtr, 0.)
        dall = np.maximum(diagG[:, None] + diagG[None, tr] - 2. * cG, 0.)
        med = float(np.median(dtr[np.triu_indices(len(tr), 1)]))
        if not np.isfinite(med) or med <= 1e-12:
            raise ValueError('Degenerate median training GRM distance')
        for h in AMP_H:
            kr, cr = _center_trace(np.exp(-h * dtr / med), np.exp(-h * dall / med))
            g_states.append(_krr_state(kr, cr))
        result['G'] = g_states
        result['info']['RKHS_training_median_distance'] = med
    else:
        # REML is fitted to the inherited Gower GRM, with a GLS intercept.
        result['G'] = dict(d=dg, U=Ug, cross=cG)
    return result


def _level(G, T, tr, dataset, cache):
    key = ('level', id(G), id(_matrix(T)), dataset, _t_kind(T, dataset),
           np.asarray(tr, dtype='<i8').tobytes())
    return cache.get(key, lambda: _prepare_level(G, T, np.asarray(tr, int), dataset))


def _as2d(y):
    y = np.asarray(y, dtype=np.float64)
    return y[:, None] if y.ndim == 1 else y


def _ridge_path(st, y, ev, alphas):
    y = _as2d(y)
    if not np.isfinite(y).all():
        raise ValueError('train_predict requires target-eligible finite response rows')
    mu = y.mean(0)
    constant = y.std(0) <= CONSTANT_RESPONSE_SD
    if st is None:
        if np.any(y.std(0) > CONSTANT_RESPONSE_SD):
            raise ValueError('Missing kernel for nonconstant response')
        return np.broadcast_to(mu, (len(alphas), len(ev), len(mu))).copy()
    uy = st['U'].T @ (y - mu)
    uy[:, constant] = 0.
    # Return alpha x evaluation row x target; all targets share decompositions.
    return np.stack([mu + st['cU'][ev] @ (uy / (st['d'][:, None] + st['N'] * f))
                     for f in alphas])


def _argmin_tie_large(loss, grid):
    minimum = np.nanmin(loss)
    candidate = np.flatnonzero(loss <= minimum + 1e-12 * max(1., abs(minimum)))
    return int(candidate[np.argmax(grid[candidate])])


def _segment_tune(loss):
    indices = np.flatnonzero((np.log10(R17_WIDE) >= -7.00001) & (np.log10(R17_WIDE) <= 3.00001))
    extensions = 0
    while extensions < 2:
        j = _argmin_tie_large(loss[indices], R17_WIDE[indices])
        if 0 < j < len(indices) - 1:
            break
        new = np.arange(indices[0] - 8, indices[0]) if j == 0 else np.arange(indices[-1] + 1, indices[-1] + 9)
        indices = np.r_[new, indices] if j == 0 else np.r_[indices, new]
        extensions += 1
    j = _argmin_tie_large(loss[indices], R17_WIDE[indices])
    selected = int(indices[j])
    return selected, dict(fraction=float(R17_WIDE[selected]), log10_fraction=float(np.log10(R17_WIDE[selected])),
                          n_extensions=extensions, at_edge=bool(j in (0, len(indices) - 1)),
                          inner_mse=float(loss[selected]), grid_size=len(indices))


def _ridge_cv(levels, responses, train, ev, tag, dataset):
    alphas = AMP_T_ALPHAS if tag == 'T' and dataset == 'AMP' else R17_WIDE
    nt = responses[-1][0].shape[1]
    loss = np.zeros((len(alphas), nt), float)
    oof_path = np.empty((len(alphas), len(train), nt), float)
    pos = {int(r): j for j, r in enumerate(train)}
    count = 0
    for level, (tr, va), (ytr, yva) in zip(levels[:-1], responses['parts'], responses['labels']):
        p = _ridge_path(None if level is None else level[tag], ytr, va, alphas)
        scale = ytr.std(0) if tag == 'T' and dataset == 'AMP' else np.ones(nt)
        scale[scale < 1e-8] = 1.
        loss += np.sum(((p - yva[None, :, :]) / scale[None, None, :]) ** 2, axis=1)
        oof_path[:, [pos[int(r)] for r in va], :] = p
        count += len(va)
    loss /= count
    chosen, infos = [], []
    for j in range(nt):
        if tag == 'T' and dataset == 'AMP':
            ii = int(np.argmin(loss[:, j]))
            infos.append(dict(alpha=float(alphas[ii]), inner_standardized_mse=float(loss[ii, j])))
        else:
            ii, info = _segment_tune(loss[:, j])
            infos.append(info)
        chosen.append(ii)
    youter = responses[-1][0]
    oof = np.column_stack([oof_path[chosen[j], :, j] for j in range(nt)])
    pred = np.empty((len(ev), nt), float)
    for index in sorted(set(chosen)):
        pp = _ridge_path(levels[-1][tag], youter, ev, [alphas[index]])[0]
        cols = [j for j, ii in enumerate(chosen) if ii == index]
        pred[:, cols] = pp[:, cols]
    return pred, oof, infos


def _nnls(Z, y, guard=False):
    if float(np.std(y)) <= CONSTANT_RESPONSE_SD:
        return float(y.mean()), np.zeros(Z.shape[1]), dict(
            intercept=float(y.mean()), weights=[0.] * Z.shape[1],
            dropped_components=list(range(Z.shape[1])), relative_sd=None,
            intercept_only=True, reason='constant_training_response')
    keep = np.ones(Z.shape[1], dtype=bool)
    relative = None
    if guard:
        sd_y = float(np.std(y))
        relative = Z.std(0) / sd_y if sd_y > 0 else np.zeros(Z.shape[1])
        keep = relative > STACK_MIN_REL_SD
    w = np.zeros(Z.shape[1], float)
    b = float(y.mean())
    if keep.any():
        z = Z[:, keep]
        zm = z.mean(0)
        wk, _ = nnls(z - zm, y - y.mean())
        w[keep] = wk
        b = float(y.mean() - zm @ wk)
    return b, w, dict(intercept=b, weights=w.tolist(),
                       dropped_components=np.flatnonzero(~keep).tolist(),
                       relative_sd=None if relative is None else relative.tolist())


def _amp_g_cv(levels, responses, train, ev):
    nt = responses[-1][0].shape[1]
    path = np.empty((6, len(AMP_G_ALPHAS), len(train), nt), float)
    loss = np.zeros((6, len(AMP_G_ALPHAS), nt), float)
    pos = {int(r): j for j, r in enumerate(train)}
    count = 0
    for level, (tr, va), (ytr, yva) in zip(levels[:-1], responses['parts'], responses['labels']):
        for ci, st in enumerate([None] * 6 if level is None else level['G']):
            p = _ridge_path(st, ytr, va, AMP_G_ALPHAS)
            path[ci, :, [pos[int(r)] for r in va], :] = np.swapaxes(p, 0, 1)
            loss[ci] += np.sum((p - yva[None, :, :]) ** 2, axis=1)
        count += len(va)
    loss /= count
    base_oof = np.empty((len(train), nt, 2), float)
    base_pred = np.empty((len(ev), nt, 2), float)
    selection = []
    youter = responses[-1][0]
    for j in range(nt):
        target_info = []
        for family, candidates, fi in [('GBLUP', [0], 0), ('RKHS', range(1, 6), 1)]:
            best = min((float(loss[c, a, j]), -float(AMP_G_ALPHAS[a]), 0. if c == 0 else AMP_H[c - 1], c, a)
                       for c in candidates for a in range(len(AMP_G_ALPHAS)))
            mse, _, h, c, a = best
            base_oof[:, j, fi] = path[c, a, :, j]
            base_pred[:, j, fi] = _ridge_path(levels[-1]['G'][c], youter[:, j], ev, [AMP_G_ALPHAS[a]])[0, :, 0]
            target_info.append(dict(family=family, alpha=float(AMP_G_ALPHAS[a]), h=float(h),
                                    inner_mse=mse, alpha_at_grid_edge=bool(a in (0, len(AMP_G_ALPHAS) - 1))))
        selection.append(target_info)
    pred = np.empty((len(ev), nt), float)
    oof = np.empty((len(train), nt), float)
    stack_info = []
    for j in range(nt):
        b, w, info = _nnls(base_oof[:, j, :], youter[:, j])
        pred[:, j] = b + base_pred[:, j, :] @ w
        crossfit = []
        for (tr, va), (inner_ytr, _) in zip(responses['parts'], responses['labels']):
            itr, iva = [pos[int(r)] for r in tr], [pos[int(r)] for r in va]
            # Response decision supersedes earlier outer-normalisation reuse:
            # this inner meta fit uses its own actual training response rows.
            bi, wi, inf = _nnls(base_oof[itr, j, :], inner_ytr[:, j])
            oof[iva, j] = bi + base_oof[iva, j, :] @ wi
            crossfit.append(inf)
        info['crossfit_weights'] = crossfit
        info['base_selections'] = selection[j]
        stack_info.append(info)
    return pred, oof, stack_info


def _reml_predict(st, y, ev):
    """Vectorised targets; exact per-target grid/edge-extension REMLX scan."""
    y = _as2d(y)
    if st is None:
        if np.any(y.std(0) > CONSTANT_RESPONSE_SD):
            raise ValueError('Missing GRM for nonconstant response')
        return np.broadcast_to(y.mean(0), (len(ev), y.shape[1])).copy(), [
            dict(intercept_only=True, reason='constant_training_response',
                 intercept=float(y[:, j].mean()), log_delta=None, n_extensions=0, edge=False)
            for j in range(y.shape[1])]
    d, U = st['d'], st['U']
    yt, one = U.T @ y, U.T @ np.ones(len(y))
    pred = np.empty((len(ev), y.shape[1]), float)
    infos = []
    for j in range(y.shape[1]):
        if float(y[:, j].std()) <= CONSTANT_RESPONSE_SD:
            pred[:, j] = y[:, j].mean()
            infos.append(dict(intercept_only=True, reason='constant_training_response',
                              intercept=float(y[:, j].mean()), log_delta=None, n_extensions=0, edge=False))
            continue
        grid = R17_DELTA.copy()
        extensions = 0
        def scan(g):
            w = 1. / (d[None, :] + 10. ** g[:, None])
            A = np.sum(w * one[None, :] ** 2, axis=1)
            beta = np.sum(w * one[None, :] * yt[:, j][None, :], axis=1) / A
            residual = yt[:, j][None, :] - beta[:, None] * one[None, :]
            Q = np.sum(w * residual ** 2, axis=1)
            nq = len(y) - 1
            ll = -.5 * (nq * np.log(Q / nq) + np.sum(np.log(d[None, :] + 10. ** g[:, None]), axis=1)
                        + np.log(A) + nq * (1. + np.log(2. * np.pi)))
            return ll, beta, w, residual
        while True:
            ll, beta, w, residual = scan(grid)
            best = int(np.argmax(ll))
            if extensions >= 2 or 0 < best < len(grid) - 1:
                break
            new = np.round(grid[0] - .05 * np.arange(40, 0, -1), 10) if best == 0 else np.round(grid[-1] + .05 * np.arange(1, 41), 10)
            grid = np.r_[new, grid] if best == 0 else np.r_[grid, new]
            extensions += 1
        alpha = U @ (w[best] * residual[best])
        pred[:, j] = beta[best] + st['cross'][ev] @ alpha
        infos.append(dict(log_delta=float(grid[best]), edge=bool(best in (0, len(grid) - 1)), n_extensions=extensions))
    return pred, infos


def _segment_g_cv(levels, responses, train, ev):
    nt = responses[-1][0].shape[1]
    oof = np.empty((len(train), nt), float)
    pos = {int(r): j for j, r in enumerate(train)}
    inner_info = []
    for level, (tr, va), (ytr, _) in zip(levels[:-1], responses['parts'], responses['labels']):
        p, info = _reml_predict(None if level is None else level['G'], ytr, va)
        oof[[pos[int(r)] for r in va]] = p
        inner_info.append(info)
    pred, outer = _reml_predict(levels[-1]['G'], responses[-1][0], ev)
    for j, info in enumerate(outer):
        info['inner'] = [ii[j] for ii in inner_info]
    return pred, oof, outer


def make_inner(train, seed, dataset):
    train = np.asarray(train, dtype=int)
    if dataset == 'AMP':
        splits = KFold(3, shuffle=True, random_state=int(seed)).split(train)
        return [(train[a], train[b]) for a, b in splits]
    permutation = np.random.default_rng(int(seed)).permutation(len(train))
    folds = np.array_split(permutation, 3)
    return [(np.sort(train[np.concatenate([v for j, v in enumerate(folds) if j != i])]), np.sort(train[folds[i]]))
            for i in range(3)]


def train_predict(G, T, train, eval_rows, y=None, *, dataset, seed,
                  cache=None, label_fn: Callable | None = None, inner=None):
    """Fit exact AMP batteries on node003 after the caller's G1 check.

    Inputs G/T are global arrays with identical row order. ``y`` is a global
    finite outcome array (1D or 2D), or ``label_fn(a,b)`` returns responses for
    exactly those actual training/evaluation rows. Inner splits, if supplied,
    contain global row IDs. Cache entries depend on no labels.
    """
    if dataset.lower() == 'canola':
        dataset = 'canola'
    if dataset not in ('AMP', 'WiDiv', 'canola'):
        raise ValueError(f'Unknown dataset: {dataset}')
    G = _matrix(G)
    tr, ev = np.asarray(train, dtype=int), np.asarray(eval_rows, dtype=int)
    if len(tr) < 4 or len(np.unique(tr)) != len(tr) or np.intersect1d(tr, ev).size:
        raise ValueError('Training rows must be unique, disjoint from evaluation, and number >=4')
    if G.shape[0] != _matrix(T).shape[0]:
        raise ValueError('G/T row count mismatch')
    if cache is None:
        cache = BoundedKernelCache()
    parts = make_inner(tr, seed, dataset) if inner is None else [(np.asarray(a, int), np.asarray(b, int)) for a, b in inner]
    if sorted(np.concatenate([b for _, b in parts]).tolist()) != sorted(tr.tolist()):
        raise ValueError('Inner validation folds must partition outer training rows')
    for a, b in parts:
        if set(a) | set(b) != set(tr) or np.intersect1d(a, b).size:
            raise ValueError('Invalid inner training/validation split')
    scalar = y is not None and np.asarray(y).ndim == 1
    def labels(a, b):
        if label_fn is not None:
            ya, yb = label_fn(a, b)
        else:
            if y is None:
                raise ValueError('Provide y or label_fn')
            ya, yb = np.asarray(y)[a], np.asarray(y)[b]
        ya, yb = _as2d(ya), _as2d(yb)
        if not np.isfinite(ya).all() or not np.isfinite(yb).all():
            raise ValueError('Response rows must be target-eligible and finite')
        return ya, yb
    outer_labels = labels(tr, ev)
    constant = outer_labels[0].std(0) <= CONSTANT_RESPONSE_SD
    if constant.any():
        nt = outer_labels[0].shape[1]
        active = np.flatnonzero(~constant)
        means = outer_labels[0].mean(0)
        intercept_info = [dict(intercept_only=True, reason='constant_training_response',
                               intercept=float(m), weights=[0., 0.]) for m in means]
        if len(active):
            def active_labels(a, b):
                ya, yb = labels(a, b)
                return ya[:, active], yb[:, active]
            fitted = train_predict(G, T, tr, ev, dataset=dataset, seed=seed,
                                   cache=cache, label_fn=active_labels, inner=parts)
            metadata = fitted['metadata']
            counts = fitted['counts']
            for tag in ('T', 'G', 'GT', 'PC'):
                details = [dict(info) for info in intercept_info]
                for ai, target_index in enumerate(active):
                    details[int(target_index)] = metadata[tag][ai]
                metadata[tag] = details
            output = {}
            for tag in ('G', 'T', 'GT', 'PC'):
                prediction = np.broadcast_to(means, (len(ev), nt)).copy()
                prediction[:, active] = fitted[tag]
                output[tag] = prediction
        else:
            output = {tag: np.broadcast_to(means, (len(ev), nt)).copy() for tag in ('G', 'T', 'GT', 'PC')}
            metadata = dict(dataset=dataset, seed=int(seed), train=tr.tolist(), evaluation=ev.tolist(),
                            inner=[], features=[], T=[dict(i) for i in intercept_info],
                            G=[dict(i) for i in intercept_info], GT=[dict(i) for i in intercept_info],
                            PC=[dict(i) for i in intercept_info], cache=cache.stats())
            counts = dict(n_targets=nt, outer_training_sets=0, inner_training_sets=0,
                          layer_refits=0, meta_fits=0)
        metadata['constant_training_targets'] = np.flatnonzero(constant).tolist()
        metadata['constant_response_sd_threshold'] = CONSTANT_RESPONSE_SD
        counts['n_targets'] = nt
        counts['intercept_only_target_fits'] = int(constant.sum()) * 4
        output['metadata'], output['counts'] = metadata, counts
        if scalar:
            for tag in ('G', 'T', 'GT', 'PC'):
                output[tag] = output[tag][:, 0]
        return output
    responses = {'parts': parts, 'labels': [labels(a, b) for a, b in parts], -1: outer_labels}
    levels = [None if np.all(yy[0].std(0) <= CONSTANT_RESPONSE_SD) else _level(G, T, a, dataset, cache)
              for (a, _), yy in zip(parts, responses['labels'])] + [_level(G, T, tr, dataset, cache)]
    Tpred, Toof, Tinfo = _ridge_cv(levels, responses, tr, ev, 'T', dataset)
    PCpred, _, PCinfo = _ridge_cv(levels, responses, tr, ev, 'PC', dataset)
    if dataset == 'AMP':
        Gpred, Goof, Ginfo = _amp_g_cv(levels, responses, tr, ev)
    else:
        Gpred, Goof, Ginfo = _segment_g_cv(levels, responses, tr, ev)
    nt = outer_labels[0].shape[1]
    GTpred = np.empty((len(ev), nt), float)
    GTinfo = []
    for j in range(nt):
        b, w, info = _nnls(np.column_stack([Toof[:, j], Goof[:, j]]), outer_labels[0][:, j], guard=dataset != 'AMP')
        GTpred[:, j] = b + Tpred[:, j] * w[0] + Gpred[:, j] * w[1]
        GTinfo.append(info)
    output = dict(G=Gpred, T=Tpred, GT=GTpred, PC=PCpred,
                  metadata=dict(dataset=dataset, seed=int(seed), train=tr.tolist(), evaluation=ev.tolist(),
                                inner=[dict(train=a.tolist(), validation=b.tolist()) for a, b in parts],
                                features=[v['info'] if v is not None else dict(
                                    preprocessing_skipped=True, reason='constant_training_responses') for v in levels],
                                T=Tinfo, G=Ginfo, GT=GTinfo,
                                PC=PCinfo, cache=cache.stats()),
                  counts=dict(n_targets=nt, outer_training_sets=1, inner_training_sets=len(parts),
                              layer_refits=nt * (len(parts) + 1) * 3,
                              meta_fits=nt * (5 if dataset == 'AMP' else 1)))
    for name in ('G', 'T', 'GT', 'PC'):
        if not np.isfinite(output[name]).all():
            raise FloatingPointError(f'Nonfinite {name} predictions')
        if scalar:
            output[name] = output[name][:, 0]
    return output


train_predict_many = train_predict
