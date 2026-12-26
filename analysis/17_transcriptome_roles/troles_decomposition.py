"""Training-only, outcome-independent A feature decomposition.

The native expression filter/scale comes from troles_runtime.  REML below batches
genes using the unchanged REMLX grid, intercept algebra and edge-extension
decisions.  All downstream ridge fitting stays in the fixed model adapter.
No data are opened or fitted at import time.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

from troles_runtime import (OUT, np, rc, feature_state, feature_values, Genetics,
                        regenerate_inner, require_node)


VERSION = 'A_native_scale_nested_crossfit_v1'


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def _save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + f'.{os.getpid()}.partial.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def _scan_many(eig, Y, grid):
    """The intercept-only REMLX likelihood for a matrix of expression genes."""
    yt = eig.U.T @ Y
    xt = eig.U.T @ np.ones(eig.n)
    delta = 10. ** np.asarray(grid, float)
    w = 1. / (eig.d[None, :] + delta[:, None])
    A = w @ (xt * xt)
    numerator = (w * xt) @ yt
    beta = numerator / A[:, None]
    # Expanded weighted residual sum is algebraically identical to _scan.
    # Centering first avoids cancellation when expression has a large mean.
    mean = Y.mean(axis=0)
    yc = eig.U.T @ (Y - mean)
    nc = (w * xt) @ yc
    bc = nc / A[:, None]
    Q = w @ (yc * yc) - nc * bc
    nq = eig.n - 1
    ll = -.5 * (nq * np.log(Q / nq)
                 + np.log(eig.d[None, :] + delta[:, None]).sum(axis=1)[:, None]
                 + np.log(A)[:, None] + nq * (1. + np.log(2. * np.pi)))
    return ll, beta, yt, xt


def reml_many(eig, Y, cross, Kdiag_mean):
    """Predict all genes with one shared K eigendecomposition.

    Each gene follows REMLX.fit's independent grid and at most two edge
    extensions.  Exactly constant cross-fitting responses have an identifiable
    intercept only; they are recorded and do not receive invented variance.
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    ng = Y.shape[1]
    mean = Y.mean(axis=0)
    sd = Y.std(axis=0)
    constant = (~np.isfinite(sd)) | (sd <= 1e-12)
    P = np.broadcast_to(mean, (len(cross), ng)).copy()
    log_delta = np.full(ng, np.nan)
    h2 = np.full(ng, np.nan)
    edge = np.zeros(ng, bool)
    extensions = np.zeros(ng, np.int16)
    genes = np.flatnonzero(~constant)
    if not len(genes):
        return P, dict(log_delta=log_delta, h2=h2, edge=edge,
                       extensions=extensions, constant=constant)
    values = Y[:, genes]
    base = np.asarray(rc.LOG_DELTA, float)
    step = float(np.round(base[1] - base[0], 10))
    extra = int(rc.DELTA_EXT_STEPS * rc.DELTA_EXT_MAX)
    grid = np.r_[np.round(base[0] - step * np.arange(extra, 0, -1), 10),
                 base,
                 np.round(base[-1] + step * np.arange(1, extra + 1), 10)]
    ll, beta, yt, xt = _scan_many(eig, values, grid)
    lo = np.full(len(genes), extra, int)
    hi = np.full(len(genes), extra + len(base), int)
    ext = np.zeros(len(genes), np.int16)
    jj = np.zeros(len(genes), int)
    for iteration in range(int(rc.DELTA_EXT_MAX) + 1):
        for j in range(len(genes)):
            jj[j] = lo[j] + int(np.argmax(ll[lo[j]:hi[j], j]))
        if iteration == int(rc.DELTA_EXT_MAX):
            break
        left = jj == lo
        right = jj == hi - 1
        if not (left | right).any():
            break
        lo[left] -= int(rc.DELTA_EXT_STEPS)
        hi[right] += int(rc.DELTA_EXT_STEPS)
        ext[left | right] += 1
    ld = grid[jj]
    b = beta[jj, np.arange(len(genes))]
    weights = 1. / (eig.d[:, None] + 10. ** ld[None, :])
    alpha = eig.U @ (weights * (yt - xt[:, None] * b))
    P[:, genes] = b + cross @ alpha
    log_delta[genes] = ld
    # sigma_g cancels from REMLX's published K-diagonal h2 definition.
    h2[genes] = Kdiag_mean / (Kdiag_mean + 10. ** ld)
    edge[genes] = (jj == lo) | (jj == hi - 1)
    extensions[genes] = ext
    # At a nearly flat likelihood maximum, last-bit changes in batched BLAS
    # could change the selected grid value.  Defer those genes to the exact
    # fixed scalar implementation, including its first-maximum convention.
    for local, gene in enumerate(genes):
        scores = ll[lo[local]:hi[local], local]
        best_two = np.partition(scores, -2)[-2:]
        if np.max(best_two) - np.min(best_two) <= 1e-8:
            fit = eig.fit(Y[:, gene], np.ones((eig.n, 1)))
            P[:, gene] = fit['beta'][0] + cross @ fit['alpha']
            log_delta[gene] = fit['log_delta']
            h2[gene] = Kdiag_mean / (Kdiag_mean + 10. ** fit['log_delta'])
            edge[gene] = fit['edge']
            extensions[gene] = fit['n_extensions']
    return P, dict(log_delta=log_delta, h2=h2, edge=edge,
                   extensions=extensions, constant=constant)


def synthetic_selfcheck():
    """Run on node003 only, before real feature decomposition or null fitting."""
    require_node()
    rng = np.random.default_rng(20261115)
    Z = rng.normal(size=(57, 19))
    K = Z @ Z.T / Z.shape[1]
    rows, ev = np.arange(43), np.arange(43, 57)
    eig = rc.REMLX(K[np.ix_(rows, rows)])
    cross = K[np.ix_(ev, rows)]
    Y = rng.normal(size=(len(rows), 8))
    Y[:, 0] = 7. + Z[rows, 0] * 2 + rng.normal(size=len(rows)) * .1
    Y[:, 1] += 1000.
    Y[:, 2] = rng.normal(size=len(rows)) * 1e-4
    P, state = reml_many(eig, Y, cross, np.diag(K)[rows].mean())
    errors = []
    ld_errors = []
    for j in range(Y.shape[1]):
        fit = eig.fit(Y[:, j], np.ones((len(rows), 1)))
        ref = fit['beta'][0] + cross @ fit['alpha']
        errors.append(float(np.max(np.abs(P[:, j] - ref))))
        ld_errors.append(float(abs(state['log_delta'][j] - fit['log_delta'])))
        if not np.allclose(P[:, j], ref, atol=1e-7, rtol=1e-7):
            raise AssertionError('Batched A REML differs from fixed REMLX')
        if ld_errors[-1] > 1e-8:
            raise AssertionError('Batched A REML chose a different grid value')
    result = dict(status='PASS', synthetic_only=True, genes=Y.shape[1],
                  max_prediction_abs_error=max(errors),
                  max_log_delta_abs_error=max(ld_errors), version=VERSION)
    _write(OUT / 'audit/A_decomposition/synthetic_equivalence.json', result)
    return result


def _imputed_values(D, rows, cols, means):
    x = feature_values(D, rows, cols)
    return np.where(np.isfinite(x), x, means)


def _center_accumulated(k, c):
    energy = float(np.trace(k) / len(k))
    if not energy > 1e-12:
        raise ValueError('A derived feature arm has degenerate energy')
    return rc.center_trace(k / energy, c / energy)


def _one_level(D, train, test, crossfit, G, folder, level, chunk=512):
    """Build two signed-feature kernels without retaining the full transcriptome."""
    train, test = np.asarray(train, int), np.asarray(test, int)
    state = feature_state(D, train)
    cols = np.flatnonzero(state['keep'])
    means = np.asarray(state['mean'])[cols]
    n, ne = len(train), len(test)
    lookup = {int(row): i for i, row in enumerate(train)}
    fits = []
    membership = []
    for a, b in crossfit:
        a, b = np.asarray(a, int), np.asarray(b, int)
        assert not np.intersect1d(a, b).size
        assert np.array_equal(np.union1d(a, b), np.sort(train))
        astate = feature_state(D, a)
        eig, K = G.eigen(a)
        fits.append((a, b, astate, eig, K[np.ix_(b, a)],
                     float(np.mean(np.diag(K)[a]))))
        membership.append(dict(train=a.tolist(), test=b.tolist()))
    assert np.array_equal(np.sort(np.concatenate([b for a, b in crossfit])),
                          np.sort(train))
    eig, K = G.eigen(train)
    cross = K[np.ix_(test, train)]
    Kdiag_mean = float(np.mean(np.diag(K)[train]))
    kernels = {arm: [np.zeros((n, n)), np.zeros((ne, n))]
               for arm in ('TG', 'TR')}
    kept = dict(TG=0, TR=0)
    records = {k: [] for k in ('gene', 'log_delta', 'h2', 'edge', 'extensions')}
    constant_crossfits, missing_train, missing_test = 0, 0, 0
    for start in range(0, len(cols), chunk):
        end = min(start + chunk, len(cols))
        gc = cols[start:end]
        mu = means[start:end]
        raw_train, raw_test = feature_values(D, train, gc), feature_values(D, test, gc)
        missing_train += int((~np.isfinite(raw_train)).sum())
        missing_test += int((~np.isfinite(raw_test)).sum())
        X = np.where(np.isfinite(raw_train), raw_train, mu)
        Xe = np.where(np.isfinite(raw_test), raw_test, mu)
        TGev, full = reml_many(eig, X, cross, Kdiag_mean)
        TG = np.full_like(X, np.nan)
        for a, b, ast, aeig, ac, ad in fits:
            amean = np.asarray(ast['mean'])[gc]
            Ya = _imputed_values(D, a, gc, amean)
            Pb, sub = reml_many(aeig, Ya, ac, ad)
            TG[[lookup[int(row)] for row in b]] = Pb
            constant_crossfits += int(sub['constant'].sum())
        if not np.isfinite(TG).all():
            raise ValueError('Nonfinite A cross-fitted expression')
        for arm, A, B in (('TG', TG, TGev), ('TR', X - TG, Xe - TGev)):
            st = rc.feature_fit(A, 'array')
            take = st['keep']
            kept[arm] += int(take.sum())
            if not take.any():
                continue
            Aa, Bb = rc.feature_apply(A, st), rc.feature_apply(B, st)
            kernels[arm][0] += Aa @ Aa.T
            kernels[arm][1] += Bb @ Aa.T
        records['gene'].extend(gc.tolist())
        for key in ('log_delta', 'h2', 'edge', 'extensions'):
            records[key].extend(full[key].tolist())
        _write(folder / f'level_{level}_progress.json',
               dict(level=level, genes_completed=end, genes_total=len(cols),
                    updated_unix=time.time()))
    answer = {arm: _center_accumulated(*kernels[arm]) for arm in kernels}
    _save(folder / f'level_{level}_h2.npz',
          **{key: np.asarray(value) for key, value in records.items()})
    _write(folder / f'level_{level}_qc.json',
           dict(version=VERSION, level=level, train=train.tolist(), test=test.tolist(),
                crossfit=crossfit_to_json(crossfit), native_genes=len(cols),
                downstream_nonconstant_genes=kept,
                crossfit_constant_gene_responses=constant_crossfits,
                expression_missing_training=missing_train,
                expression_missing_evaluation=missing_test,
                missing_rule='Native transformed-scale training means; split-specific means for cross-fitting.',
                signed_components='Training mean/scale and nonconstant checks only; no native detection or second log.'))
    return answer


def crossfit_to_json(parts):
    return [dict(train=np.asarray(a, int).tolist(), test=np.asarray(b, int).tolist())
            for a, b in parts]


def get_kernels(D, p, scheme, fold):
    """Return {'TG': [(k,c),...], 'TR': [(k,c),...]} in fixed levels order."""
    require_node()
    levels = p['inner'] + [(p['train'], p['test'])]
    folder = OUT / 'checkpoints/A_features' / D['name'] / scheme / str(fold)
    folder.mkdir(parents=True, exist_ok=True)
    G = Genetics(D)
    result = dict(TG=[], TR=[])
    for level, (a, b) in enumerate(levels):
        path = folder / f'level_{level}_kernels.npz'
        cf = (p['inner'] if level == len(levels) - 1
              else regenerate_inner(np.asarray(a, int), int(D['atlas_seed'])))
        membership = dict(version=VERSION, train=np.asarray(a, int).tolist(),
                          test=np.asarray(b, int).tolist(), atlas_seed=int(D['atlas_seed']),
                          crossfit=crossfit_to_json(cf))
        fingerprint = hashlib.sha256(json.dumps(membership, sort_keys=True).encode()).hexdigest()
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if str(saved['fingerprint']) != fingerprint:
                    raise RuntimeError('A feature-cache membership/version mismatch')
                got = {arm: (saved[arm + '_k'].copy(), saved[arm + '_c'].copy())
                       for arm in ('TG', 'TR')}
        else:
            # Full outer training values use its exact fixed three inner folds.
            # The smaller ridge-inner training set has no fixed sub-inner design.
            got = _one_level(D, a, b, cf, G, folder, level)
            _save(path, fingerprint=np.asarray(fingerprint),
                  **{arm + '_' + suffix: got[arm][i]
                     for arm in ('TG', 'TR')
                     for i, suffix in enumerate(('k', 'c'))})
        for arm in ('TG', 'TR'):
            result[arm].append(got[arm])
    return result
