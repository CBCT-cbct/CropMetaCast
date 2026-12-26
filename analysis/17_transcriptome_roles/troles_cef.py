"""Node003-only supplementary C/E/F workers; importing opens no input files.

All model fitting is delegated to the locked definitions exposed by
troles_runtime.  Supplementary choices are recorded before the corresponding fits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, cholesky, solve_triangular
from scipy.stats import t as student_t

SEED = 20261115
BOOT = 10000


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        return _clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return str(x) if isinstance(x, Path) else x


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2,
                              allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def _save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        _write(path.with_suffix('.json'), {'status': 'NOT_EVALUABLE', 'rows': []})
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix('.partial.csv')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _clean(v) for k, v in row.items()})
    temp.replace(path)


def _metric(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 50:
        return dict(r2=np.nan, r=np.nan, n=len(y), status='NOT_EVALUABLE_LT50')
    if np.std(y) <= 1e-12 or np.std(p) <= 1e-12:
        return dict(r2=np.nan, r=np.nan, n=len(y), status='NOT_EVALUABLE_CONSTANT')
    return dict(r2=float(1 - np.sum((y-p)**2)/np.sum((y-y.mean())**2)),
                r=float(np.corrcoef(y, p)[0, 1]), n=len(y), status='EVALUABLE')


def _ci_metric(y, p, B=BOOT, seed=SEED):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    result = _metric(y, p)
    if not result['status'] == 'EVALUABLE':
        return dict(result, r2_low=np.nan, r2_high=np.nan, r_low=np.nan, r_high=np.nan)
    rng = np.random.default_rng(seed)
    values = np.full((B, 2), np.nan)
    for start in range(0, B, 250):
        ix = rng.integers(0, len(y), (min(250, B-start), len(y)))
        yy, pp = y[ix], p[ix]
        yc, pc = yy-yy.mean(1)[:, None], pp-pp.mean(1)[:, None]
        ss, ps = np.sum(yc*yc, 1), np.sum(pc*pc, 1)
        good = (ss > 1e-20) & (ps > 1e-20)
        v = values[start:start+len(ix)]
        v[good, 0] = 1-np.sum((yy[good]-pp[good])**2, 1)/ss[good]
        v[good, 1] = np.sum(yc[good]*pc[good], 1)/np.sqrt(ss[good]*ps[good])
    lo, hi = np.nanquantile(values, [.025, .975], axis=0)
    return dict(result, r2_low=lo[0], r2_high=hi[0], r_low=lo[1], r_high=hi[1])


def _model(rt):
    return getattr(rt, 'model', rt)


def _levels(rt, D, train, test, inner=None):
    if inner is None:
        inner = rt.regenerate_inner(np.asarray(train, int), D['atlas_seed'])
    return [(np.asarray(a, int), np.asarray(b, int)) for a, b in inner] + [
        (np.asarray(train, int), np.asarray(test, int))]


def _kernel_pcs(k, c, number=50):
    """Training-centred GRM PCs and its fixed out-of-sample projection."""
    k, c = np.asarray(k, float), np.asarray(c, float)
    mean, grand = k.mean(0), float(k.mean())
    ka = k-mean[:, None]-mean[None, :]+grand
    cb = c-mean[None, :]-c.mean(1)[:, None]+grand
    val, vec = eigh(ka, check_finite=False,
                   subset_by_index=(max(0, len(ka)-number), len(ka)-1))
    take = val > max(float(val.max()), 1.)*1e-12
    val, vec = val[take][::-1], vec[:, take][:, ::-1]
    if not len(val):
        raise ValueError('No nonconstant principal component')
    return vec*np.sqrt(val), (cb@vec)/np.sqrt(val), val


def _standard_pair(a, b):
    mean, sd = a.mean(0), a.std(0)
    keep = np.isfinite(sd) & (sd > 1e-12)
    if not keep.any():
        raise ValueError('No nonconstant derived feature')
    return (a[:, keep]-mean[keep])/sd[keep], (b[:, keep]-mean[keep])/sd[keep]


def _projection(rt, D, source_a, source_b, response_a, train, test, inner):
    """Alpha per response PC, training cross-fits, fixed ridge implementation."""
    model = _model(rt)
    pos = {int(row): i for i, row in enumerate(train)}
    levels = _levels(rt, D, train, test, inner)
    arrays = []
    for a, b in levels[:-1]:
        ia = np.asarray([pos[int(row)] for row in a])
        ib = np.asarray([pos[int(row)] for row in b])
        arrays.append((ia, ib))
    cache = {}
    def factory(li, mask):
        key = (li, mask.tobytes())
        if key not in cache:
            if li == len(levels)-1:
                xa, xb = source_a, source_b
            else:
                ia, ib = arrays[li]
                xa, xb = source_a[ia], source_a[ib]
            cache[key] = model.FastRidge(xa, xb, mask)
        return cache[key]
    cross = np.full_like(response_a, np.nan)
    pred = np.full((len(test), response_a.shape[1]), np.nan)
    infos = []
    for j in range(response_a.shape[1]):
        def lf(a, b):
            ya = response_a[[pos[int(row)] for row in a], j]
            yb = response_a[[pos[int(row)] for row in b], j] if all(
                int(row) in pos for row in b) else np.full(len(b), np.nan)
            return ya, yb
        result = model.tune_predict(D, levels, lf, factory, want_oof=True)
        cross[:, j], pred[:, j] = result['oof'], result['pred']
        infos.append(result['info'])
    return cross, pred, infos


def _E_components(rt, D, genetic, a, b, inner):
    _, K = genetic.eigen(a)
    ga, gb, gv = _kernel_pcs(K[np.ix_(a, a)], K[np.ix_(b, a)])
    xa, xb = rt.native_features(D, a, b)
    ta, tb, tv = _kernel_pcs(xa@xa.T, xb@xa.T)
    sa, sb, gs = _projection(rt, D, ga, gb, ta, a, b, inner)
    gpred_a, gpred_b, ts = _projection(rt, D, ta, tb, ga, a, b, inner)
    values = {'S': (sa, sb), 'U_T': (ta-sa, tb-sb),
              'U_G': (ga-gpred_a, gb-gpred_b)}
    values = {arm: _standard_pair(*pair) for arm, pair in values.items()}
    return values, dict(train=a, test=b, inner=inner, G_PC_eigenvalues=gv,
                        T_PC_eigenvalues=tv, G_to_T_tuning=gs, T_to_G_tuning=ts)


def run_E(ds):
    import troles_runtime as rt
    rt.require_node()
    D, model = rt.load(ds), _model(rt)
    if not D.get('has_T'):
        return {'status': 'NOT_APPLICABLE', 'dataset': ds}
    dest = rt.OUT/'results/E'/f'{ds}.npz'
    table = rt.OUT/'tables'/f'E_{ds}.csv'
    if not dest.exists():
        _write(rt.OUT/'audit'/f'E_{ds}_choices.json', dict(
            analysis='E', descriptive_only=True, top_PCs=50,
            PC_rule='positive-eigenvalue PCs up to 50; centered training GRM and native-standardized T',
            projection='per-PC fixed ridge alpha; fixed 3 inner folds; training crossfits',
            nested_tuning='refit PCA/projections within every downstream inner training split',
            intervals='percentile paired line bootstrap, B=10000, seed=20261115'))
        genetic = rt.Genetics(D)
        pred = {arm: np.full((len(D['targets']), D['n']), np.nan)
                for arm in ['S', 'U_T', 'U_G']}
        truth = np.full_like(pred['S'], np.nan)
        for fold, part in enumerate(D['parts']['random']):
            checkpoint = rt.OUT/'results/E'/f'{ds}_fold{fold}.npz'
            if checkpoint.exists():
                saved = np.load(checkpoint)
                for arm in pred:
                    pred[arm][:, part['test']] = saved[arm]
                truth[:, part['test']] = saved['y']
                continue
            levels = _levels(rt, D, part['train'], part['test'], part['inner'])
            features, audits = [], []
            for li, (a, b) in enumerate(levels):
                inner = part['inner'] if li == len(levels)-1 else rt.regenerate_inner(a, D['atlas_seed'])
                _write(rt.OUT/'audit'/f'E_{ds}_fold{fold}_level{li}_memberships.json',
                       dict(train=a, test=b, projection_inner=inner))
                values, audit = _E_components(rt, D, genetic, a, b, inner)
                features.append(values)
                audits.append(audit)
            _write(rt.OUT/'audit'/f'E_{ds}_fold{fold}_memberships.json', audits)
            caches = {}
            def factory(arm, li, mask):
                key = (arm, li, mask.tobytes())
                if key not in caches:
                    caches[key] = model.FastRidge(*features[li][arm], mask)
                return caches[key]
            for j in range(len(D['targets'])):
                lf = rt.labels(D, j)
                for arm in pred:
                    try:
                        result = model.tune_predict(D, levels, lf,
                            lambda li, mask, arm=arm: factory(arm, li, mask))
                        pred[arm][j, part['test']] = result['pred']
                        truth[j, part['test']] = result['yev']
                    except ValueError as error:
                        _write(rt.OUT/'audit'/f'E_{ds}_{fold}_{j}_{arm}_not_evaluable.json',
                               dict(reason=str(error), dataset=ds, target=D['targets'][j]))
            _save(checkpoint, y=truth[:, part['test']],
                  **{arm: p[:, part['test']] for arm, p in pred.items()})
        _save(dest, y=truth, targets=np.asarray(D['targets']), **pred)
    saved = np.load(dest)
    rows = [dict(analysis='E', dataset=ds, target=target, arm=arm,
                 **_ci_metric(saved['y'][j], saved[arm][j]))
            for j, target in enumerate(D['targets']) for arm in ['S', 'U_T', 'U_G']]
    _csv(table, rows)
    _plot_E(rt.OUT/'figures'/f'E_{ds}.png', rows, ds)
    _write(dest.with_suffix('.json'), dict(status='COMPLETE', dataset=ds,
           analysis='E', descriptive_only=True, table=table, checkpoint=dest))
    return dict(status='COMPLETE', table=table, checkpoint=dest)


def _plot_E(path, rows, ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    data = [[row['r2'] for row in rows if row['arm'] == arm and
             np.isfinite(row['r2'])] for arm in ['S', 'U_T', 'U_G']]
    ax.boxplot(data, tick_labels=['S', 'U_T', 'U_G'], showfliers=False)
    ax.axhline(0, color='grey', linewidth=.8)
    ax.set(ylabel='Pooled out-of-fold R²', title=ds+' shared / unique PCs')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _C_fit(rt, D, genetic, train, test, use_t, feature_D=None):
    model = _model(rt)
    levels = _levels(rt, D, train, test)
    feature_D = D if feature_D is None else feature_D
    features = [rt.native_features(feature_D, a, b) for a, b in levels] if use_t else []
    caches = {}
    def factory(li, mask):
        key = (li, mask.tobytes())
        if key not in caches:
            caches[key] = model.FastRidge(*features[li], mask)
        return caches[key]
    pred_g = np.full((len(D['targets']), len(test)), np.nan)
    pred_gt, truth = np.full_like(pred_g, np.nan), np.full_like(pred_g, np.nan)
    for j in range(len(D['targets'])):
        lf = rt.labels(D, j)
        ya, yb = lf(train, test)
        truth[j] = yb
        ok = np.isfinite(ya)
        if ok.sum() < 3 or np.std(ya[ok]) <= 1e-12:
            continue
        try:
            pg = genetic.fit(train[ok], ya[ok], test)[0]
            pred_g[j] = pg
            if use_t:
                pos = {int(row): i for i, row in enumerate(train)}
                oof = np.full(len(train), np.nan)
                for a, b in levels[:-1]:
                    yy, _ = lf(a, b)
                    ma = np.isfinite(yy)
                    oof[[pos[int(row)] for row in b]] = genetic.fit(a[ma], yy[ma], b)[0]
                result_t = model.tune_predict(feature_D, levels, lf, factory, want_oof=True)
                result_g = dict(pred=pg, oof=oof, ytr=ya)
                pred_gt[j] = rt.rl.stack(result_t, result_g)[0]
        except ValueError:
            continue
    return dict(y=truth, G=pred_g, GT=pred_gt)


def _C_endpoint(rt, tissue, only_draw=None, only_sub=None, aggregate=True):
    if only_draw is not None:
        assert 0 <= int(only_draw) < 5
    if only_sub is not None:
        assert 0 <= int(only_sub) < 5
    tag = tissue+('' if only_draw is None else f'_draw{only_draw}')+(
        '' if only_sub is None else f'_sub{only_sub}')
    leaf = rt.load('CUBIC_leaf')
    D = leaf if tissue == 'leaf' else rt.load('CUBIC_kernel')
    if tissue == 'kernel':
        lx = {line: i for i, line in enumerate(leaf['ids'])}
        common = np.asarray([i for i, line in enumerate(D['ids']) if line in lx], int)
        x = np.full((D['n'], leaf['X'].shape[1]), np.nan)
        x[common] = leaf['X'][[lx[D['ids'][i]] for i in common]]
        D = dict(D, X=x, has_T=True, x_kind=leaf['x_kind'],
                 gene_names=leaf['gene_names'],
                 # CUBIC leaf's T feature filter and tuning grid must be used
                 # while kernel labels preserve their own fixed cleaning.
                 expression_name='CUBIC_leaf')
    else:
        common = np.arange(D['n'])
    # Native feature transformation is selected by name in fixed source code.
    # A temporary feature-only D is supplied below; labels and G retain D.
    genetic = rt.Genetics(D)
    rows, memberships = [], []
    # Missingness is inspected on node003 only. Each target's test population
    # must have both T and that target; identical observed masks share all work.
    # Training n counts assayed lines; missing training labels remain subject
    # to the fixed model's observed-label mask, rather than shrinking n's pool.
    maskgroups = {}
    for j in range(len(D['targets'])):
        mask = np.isfinite(np.asarray(D['Y'][:, j], float))
        maskgroups.setdefault(mask.tobytes(), []).append(j)
    for maskkey, js in maskgroups.items():
        finite = np.frombuffer(maskkey, dtype=np.bool_)
        pool = common[finite[common]]
        observed_pool = np.flatnonzero(finite)
        full_pool = np.arange(D['n'])
        group = hashlib.sha256(maskkey).hexdigest()[:12]
        grouped = dict(D, Y=np.asarray(D['Y'][:, js]),
                       targets=[D['targets'][j] for j in js],
                       compounds=[D['compounds'][j] for j in js])
        feature_D = dict(grouped, name='CUBIC_leaf')
        _write(rt.OUT/'audit'/f'C_{tissue}_{group}_target_cohort.json', dict(
            targets=grouped['targets'], observed_target_rows=observed_pool,
            test_eligible_T_and_target_rows=pool,
            training_pool_G_rows=full_pool, training_pool_GT_rows=common,
            grouping='identical finite Y mask',
            training_n_definition='assayed lines; fixed observed-label masks inside each fit'))
        if int(np.ceil(.2*len(pool))) < 50:
            rows.extend(dict(analysis='C', dataset='CUBIC_'+tissue, tissue=tissue,
                cohort='matched', draw=draw, subsample=sub, n=0, target=target,
                arm=arm, r2=np.nan, r=np.nan, status='NOT_EVALUABLE_LT50_TEST_LINES')
                for target in grouped['targets'] for arm in ['G', 'GT']
                for draw in range(5) if only_draw is None or draw == only_draw
                for sub in range(5) if only_sub is None or sub == only_sub)
            continue
        rng_test = np.random.default_rng(SEED)
        for draw in range(5):
            test = np.sort(rng_test.choice(pool, size=int(np.ceil(.2*len(pool))), replace=False))
            # Always advance the complete test-draw stream before skipping.
            if only_draw is not None and draw != only_draw:
                continue
            common_train = np.setdiff1d(common, test)
            full_train = np.setdiff1d(full_pool, test)
            for sub in range(5):
                if only_sub is not None and sub != only_sub:
                    continue
                rng = np.random.default_rng([SEED, draw, sub, 1 if tissue == 'kernel' else 0])
                order_common = rng.permutation(common_train)
                order_full = rng.permutation(full_train)
                specs = [('matched', order_common, [50, 100, 150, 200, 250, len(order_common)], True)]
                if tissue == 'kernel':
                    specs.insert(0, ('all_G', order_full,
                                    [50, 100, 200, 300, 500, 750, 1000, len(order_full)], False))
                for cohort, order, sizes, use_t in specs:
                    for n in sorted(set(v for v in sizes if v <= len(order))):
                        train = np.sort(order[:n])
                        name = f'C_{tissue}_{group}_{cohort}_draw{draw}_sub{sub}_n{n}'
                        checkpoint = rt.OUT/'results/C'/(name+'.npz')
                        inner = rt.regenerate_inner(train, D['atlas_seed'])
                        membership = dict(checkpoint=name, targets=grouped['targets'],
                                          train=train, test=test, inner=inner)
                        memberships.append(membership)
                        _write(checkpoint.with_suffix('.memberships.json'), membership)
                        if not checkpoint.exists():
                            saved = _C_fit(rt, grouped, genetic, train, test, use_t, feature_D)
                            _save(checkpoint, train=train, test=test,
                                  targets=np.asarray(grouped['targets']), **saved)
                        saved = np.load(checkpoint)
                        for arm in (['G', 'GT'] if use_t else ['G']):
                            for j, target in enumerate(grouped['targets']):
                                measurement = _metric(saved['y'][j], saved[arm][j])
                                measurement['test_n'] = measurement.pop('n')
                                rows.append(dict(analysis='C', dataset='CUBIC_'+tissue,
                                    tissue=tissue, cohort=cohort, draw=draw, subsample=sub,
                                    n=n, target=target, arm=arm, target_mask_group=group,
                                    test_eligible_lines=len(pool),
                                    observed_training_labels=int(np.isfinite(grouped['Y'][train, j]).sum()),
                                    **measurement))
                        _write(rt.OUT/'results/C/progress'/f'{tag}.json',
                               dict(status='RUNNING', current=name, draws=5, subsamples=5))
    _write(rt.OUT/'audit'/f'C_{tag}_memberships.json', memberships)
    if not aggregate:
        result = dict(status='COMPLETE', analysis='C', tissue=tissue,
                      draw=only_draw, subsample=only_sub,
                      replicate_rows=len(rows), checkpoints=len(memberships), aggregate=False)
        _write(rt.OUT/'results/C/units'/f'{tag}_complete.json', result)
        return result
    _csv(rt.OUT/'tables'/f'C_{tissue}_replicates.csv', rows)
    curve, budget = _C_summaries(rows, tissue)
    _csv(rt.OUT/'tables'/f'C_{tissue}_curves.csv', curve)
    _csv(rt.OUT/'tables'/f'C_{tissue}_equal_budget.csv', budget)
    _plot_C(rt.OUT/'figures'/f'C_{tissue}.png', curve, tissue)
    result = dict(status='COMPLETE', tissue=tissue, analysis='C',
                  test_draws=5, subsamples=5, matched_lines=len(common),
                  replicate_rows=len(rows), curve_rows=len(curve), budget_rows=len(budget))
    _write(rt.OUT/'results/C'/f'{tissue}_complete.json', result)
    return result


def _C_summaries(rows, tissue):
    from sklearn.isotonic import IsotonicRegression
    groups = {}
    for row in rows:
        key = (row['cohort'], row['arm'], row['n'], row['target'])
        groups.setdefault(key, np.full((5, 5), np.nan))[row['draw'], row['subsample']] = row['r2']
    # Median across the fixed target set within each replicate is a separate
    # descriptive summary; compounds themselves are not resampled here.
    bases = sorted(set((r['cohort'], r['arm'], r['n']) for r in rows))
    for cohort, arm, n in bases:
        stack = [v for (c, a, nn, target), v in groups.items()
                 if c == cohort and a == arm and nn == n and target != '__median_targets__']
        groups[cohort, arm, n, '__median_targets__'] = np.nanmedian(stack, axis=0)
    curves, iso = [], {}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 5, (BOOT, 5))
    subs = rng.integers(0, 5, (BOOT, 5, 5))
    for (cohort, arm, n, target), values in sorted(groups.items()):
        if not np.isfinite(values).any():
            mean, low, high = np.nan, np.nan, np.nan
        else:
            mean = float(np.nanmean(values))
            bs = np.nanmean(values[draws[:, :, None], subs], axis=(1, 2))
            low, high = np.nanquantile(bs, [.025, .975])
        curves.append(dict(analysis='C', dataset='CUBIC_'+tissue, tissue=tissue,
            cohort=cohort, arm=arm, n=n, target=target, r2=mean,
            r2_low=low, r2_high=high, status='EVALUABLE' if np.isfinite(mean) else 'NOT_EVALUABLE'))
        if np.isfinite(mean):
            iso.setdefault((cohort, arm, target), []).append((n, mean, low, high))
    fits = {}
    for key, points in iso.items():
        points = np.asarray(sorted(points), float)
        if len(points) >= 2:
            model = IsotonicRegression(increasing=True, out_of_bounds='nan')
            fits[key] = (points[:, 0], model.fit_transform(points[:, 0], points[:, 1]))
    budgets = []
    targets = sorted(set(row['target'] for row in curves))
    g_cohort = 'all_G' if tissue == 'kernel' else 'matched'
    for target in targets:
        if (g_cohort, 'G', target) not in fits or ('matched', 'GT', target) not in fits:
            continue
        ng, pg = fits[g_cohort, 'G', target]
        nt, pt = fits['matched', 'GT', target]
        for ratio in [2, 5, 10]:
            low, high = max(ng.min(), nt.min()*(1+ratio)), min(ng.max(), nt.max()*(1+ratio))
            if high < low:
                continue
            grid = np.unique(np.r_[low, high, ng[(ng >= low) & (ng <= high)],
                                  nt[(nt*(1+ratio) >= low) & (nt*(1+ratio) <= high)]*(1+ratio)])
            for budget in grid:
                g, gt = np.interp(budget, ng, pg), np.interp(budget/(1+ratio), nt, pt)
                # Bands reflect the same draw/subsample resampling as curves;
                # interpolation is descriptive and adds no hypothesis test.
                original_g = iso[g_cohort, 'G', target]
                original_t = iso['matched', 'GT', target]
                gl = np.interp(budget, ng, [p[2] for p in sorted(original_g)])
                gh = np.interp(budget, ng, [p[3] for p in sorted(original_g)])
                tl = np.interp(budget/(1+ratio), nt, [p[2] for p in sorted(original_t)])
                th = np.interp(budget/(1+ratio), nt, [p[3] for p in sorted(original_t)])
                budgets.append(dict(analysis='C', dataset='CUBIC_'+tissue, target=target,
                    assumed_cT_over_cG=ratio, budget_cG=budget, n_G=budget, n_GT=budget/(1+ratio),
                    G_r2=g, GT_r2=gt, G_r2_low=gl, G_r2_high=gh,
                    GT_r2_low=tl, GT_r2_high=th,
                    interval_method='interpolation of pointwise hierarchical-bootstrap curve limits',
                    extrapolated=False, hypothesis_test='none'))
    return curves, budgets


def _plot_C(path, rows, tissue):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    keys = sorted(set((r['cohort'], r['arm']) for r in rows))
    for cohort, arm in keys:
        selected = sorted([r for r in rows if r['cohort'] == cohort and r['arm'] == arm
                           and r['target'] == '__median_targets__'], key=lambda r: r['n'])
        xx = np.asarray([r['n'] for r in selected])
        yy = np.asarray([r['r2'] for r in selected])
        line = ax.plot(xx, yy, marker='o', label=cohort+' '+arm)[0]
        ax.fill_between(xx, [r['r2_low'] for r in selected],
                        [r['r2_high'] for r in selected], alpha=.15, color=line.get_color())
    ax.axhline(0, color='grey', linewidth=.8)
    ax.set(xlabel='Training lines', ylabel='Median target test R²',
           title='CUBIC '+tissue+'; hierarchical bootstrap 95% bands')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _C_choices(rt):
    _write(rt.OUT/'audit/C_choices.json', dict(analysis='C', descriptive_only=True,
        seed=SEED, test_fraction=.2, test_rounding='ceil', draws=5, subsamples=5,
        endpoint_sets=['leaf', 'kernel'],
        kernel_test_pool='per target: lines among the 369 matched T/kernel-M IDs with finite target; hold out same test lines from full G and matched GT',
        missing_targets='group by identical finite-label masks; test requires observed target; training pools retain all assayed lines and fixed fits mask missing labels',
        nesting='one permutation per draw/subsample/cohort, prefixes shared across sample sizes',
        inner='fixed make_partitions algorithm with atlas seed and 3 folds',
        cost_ratios=[2, 5, 10], budget_support='intersection only; no extrapolation',
        bands='hierarchical bootstrap test draws then subsamples, B=10000; targets fixed',
        kernel_T='leaf native filter/scale and fine alpha grid; kernel label cleaning retained',
        GT='unchanged fixed atlas stacking of separately tuned T and G'))


def run_C():
    import troles_runtime as rt
    rt.require_node()
    _C_choices(rt)
    results = [_C_endpoint(rt, tissue) for tissue in ['leaf', 'kernel']]
    _write(rt.OUT/'results/C/complete.json', dict(status='COMPLETE', results=results))
    return results


def run_C_unit(tissue, draw, sub):
    """One of 50 independent draw/subsample units for the lane controller."""
    import troles_runtime as rt
    rt.require_node()
    assert tissue in ('leaf', 'kernel')
    _C_choices(rt)
    return _C_endpoint(rt, tissue, only_draw=int(draw), only_sub=int(sub), aggregate=False)


def _scan_lead(genetic, rows, y, fit, eig):
    """P7 rotated-intercept EMMAX algebra, with marker p values."""
    n, m = len(rows), genetic.raw.shape[1]
    w = 1./(eig.d+10.**fit['log_delta'])
    yt, it = eig.U.T@y, eig.U.T@np.ones(n)
    ii, yi = float(np.sum(w*it*it)), float(np.sum(w*yt*it))
    yy = float(np.sum(w*yt*yt)-yi*yi/ii)
    best_p, best_j, best_share = 1., -1, np.nan
    if n < 3 or yy <= 1e-20:
        return dict(marker_index=-1, p=np.nan, share=np.nan, n=n)
    for start in range(0, m, 1024):
        index = np.arange(start, min(start+1024, m))
        x = np.asarray(genetic.raw[np.ix_(genetic.grows[rows], index)], float)
        count = np.isfinite(x).sum(0)
        mean = np.divide(np.nansum(x, 0), count, out=np.zeros(len(index)), where=count > 0)
        freq = mean/2
        keep = (count/n >= .9) & (np.minimum(freq, 1-freq) >= .05)
        x = np.where(np.isfinite(x), x, mean)
        sd = x.std(0)
        keep &= sd > 1e-12
        x = (x-mean)/np.where(sd > 1e-12, sd, 1)
        x[:, ~keep] = 0
        z = eig.U.T@x
        zi, zy = z.T@(w*it), z.T@(w*yt)
        zz = np.einsum('ij,i,ij->j', z, w, z)-zi*zi/ii
        zy = zy-zi*yi/ii
        share = np.divide(zy*zy, zz*yy, out=np.zeros_like(zz), where=zz > 1e-12)
        share = np.clip(share, 0, 1)
        stat = np.sqrt(np.maximum(0., (n-2)*share/np.maximum(1-share, 1e-300)))
        p = 2*student_t.sf(stat, n-2)
        p[~keep] = 1.
        k = int(np.argmin(p))
        if p[k] < best_p:
            best_p, best_j, best_share = float(p[k]), int(index[k]), float(share[k])
    return dict(marker_index=best_j, p=best_p, share=best_share, n=n)


def _mapping(rt, ds, marker_count):
    path = rt.OUT/'inputs'/f'F_mapping_{ds}.json'
    if not path.exists():
        return None
    mapping = json.loads(path.read_text(encoding='utf-8-sig'))
    assert len(mapping['markers']) == marker_count
    return mapping


def _candidates(mapping, marker, genes, ds):
    if mapping is None:
        return [], 'POSITION_MAPPING_UNAVAILABLE'
    record = mapping['markers'][marker]
    output = []
    by_gene = {g['id']: g for g in mapping['genes']}
    for j, name in enumerate(genes):
        gene = by_gene.get(name)
        if gene is None and '_T' in name:
            gene = by_gene.get(name.rsplit('_T', 1)[0])
        if gene is None:
            continue
        same_cds = bool(record.get('cds') and gene.get('cds') == record['cds'])
        same_region = bool(record.get('region') and gene.get('region') == record['region']
                           and record.get('chr') == gene.get('chr'))
        if ds == 'Canola_RIPR':
            hit = same_cds or same_region
        else:
            pos = record.get('position')
            hit = (pos is not None and record.get('chr') is not None and
                   record.get('chr') == gene.get('chr') and
                   gene.get('start') is not None and gene.get('end') is not None and
                   gene['start']-100000 <= pos <= gene['end']+100000)
        if hit:
            output.append(j)
    return output, 'MAPPED' if output else 'NO_EXPRESSED_GENE_IN_REGION'


def _mediation_estimate(K, delta, marker, expression, y):
    covariance = (K+K.T)*.5 + np.eye(len(K))*delta
    L = cholesky(covariance, lower=True, check_finite=False)
    values = solve_triangular(L, np.column_stack([np.ones(len(y)), marker, expression, y]),
                              lower=True, check_finite=False)
    intercept, g, x, yy = values.T
    design_a = np.column_stack([intercept, g])
    design_b = np.column_stack([intercept, g, x])
    if np.linalg.matrix_rank(design_b) < 3:
        return np.full(6, np.nan)
    a = float(np.linalg.lstsq(design_a, x, rcond=None)[0][1])
    coeff = np.linalg.lstsq(design_b, yy, rcond=None)[0]
    direct, b = float(coeff[1]), float(coeff[2])
    total = float(np.linalg.lstsq(design_a, yy, rcond=None)[0][1])
    indirect = a*b
    proportion = indirect/total if abs(total) > 1e-12 else np.nan
    return np.asarray([a, b, direct, total, indirect, proportion])


def _mediation(rt, D, genetic, target_j, marker_j, gene_j):
    all_rows = np.arange(D['n'])
    lf = rt.labels(D, target_j)
    y, _ = lf(all_rows, all_rows)
    g = np.asarray(genetic.raw[genetic.grows, marker_j], float)
    # Expression is transformed on its fixed native scale; inference uses a
    # single candidate gene, so the scale is stated explicitly in every row.
    raw_x = np.asarray(D['X'][:, gene_j], float)
    x = np.log2(raw_x+1) if D.get('x_kind') == 'amp_fpkm' else raw_x
    keep = np.isfinite(y) & np.isfinite(x)
    rows = all_rows[keep]
    if (len(rows) < 50 or np.std(x[keep]) <= 1e-12 or
            np.std(y[keep]) <= 1e-12 or np.isfinite(g[keep]).sum() < 3):
        return dict(status='NOT_EVALUABLE', n=len(rows))
    y, x, g = y[keep], x[keep], g[keep]
    mean = np.nanmean(g)
    g = np.where(np.isfinite(g), g, mean)
    if np.std(g) <= 1e-12:
        return dict(status='NOT_EVALUABLE_CONSTANT_MARKER', n=len(rows))
    _, fit, _ = genetic.fit(rows, y, rows)
    _, K = genetic.eigen(rows)
    K = np.asarray(K[np.ix_(rows, rows)], float)
    delta = 10.**fit['log_delta']
    try:
        point = _mediation_estimate(K, delta, g, x, y)
    except (np.linalg.LinAlgError, ValueError) as error:
        return dict(status='NOT_EVALUABLE_WHITENING', n=len(rows), reason=str(error))
    if not np.isfinite(point[:5]).all():
        return dict(status='NOT_EVALUABLE_DEGENERATE_DESIGN', n=len(rows))
    rng = np.random.default_rng(SEED)
    boot = np.full((2000, len(point)), np.nan)
    for i in range(2000):
        ix = rng.integers(0, len(rows), len(rows))
        try:
            boot[i] = _mediation_estimate(K[np.ix_(ix, ix)], delta, g[ix], x[ix], y[ix])
        except (np.linalg.LinAlgError, ValueError):
            continue
    if not np.isfinite(boot[:, 4]).any():
        return dict(status='NOT_EVALUABLE_BOOTSTRAP', n=len(rows), bootstrap=2000,
                    bootstrap_valid_effects=0, reason='No nondegenerate whitened line resample')
    lo, hi = np.nanquantile(boot, [.025, .975], axis=0)
    result = dict(status='EVALUABLE', n=len(rows), null_log_delta=fit['log_delta'],
                  bootstrap=2000, bootstrap_valid_effects=int(np.isfinite(boot[:, 4]).sum()),
                  expression_scale=D.get('x_kind'),
                  variance_components='full-data null REML plug-in, held fixed for bootstrap',
                  locus_selection='same data; optimistic; not causal')
    for name, value, lower, upper in zip(['a', 'b', 'direct', 'total', 'indirect',
                                        'proportion_mediated'], point, lo, hi):
        result.update({name: value, name+'_low': lower, name+'_high': upper})
    return result


def run_F(ds):
    import troles_runtime as rt
    rt.require_node()
    assert ds in ['CUBIC_leaf', 'Canola_RIPR']
    D, records = rt.load(ds), []
    genetic = rt.Genetics(D)
    mapping = _mapping(rt, ds, genetic.raw.shape[1])
    _write(rt.OUT/'audit'/f'F_{ds}_choices.json', dict(
        analysis='F', descriptive_only=True, primary_statistics_affected=False,
        scan='unchanged P7 rotated-intercept null-REML EMMAX algebra',
        p_value='two-sided Student t of partial correlation, n-2 degrees of freedom',
        lead_rule='lowest p marker per target and fold; identical marker at p<1e-6 in >=3 folds',
        ranking='median -log10(p) among significant recurrent folds; max10 loci per dataset',
        locus_deduplication='same marker selected for multiple targets counts as one locus',
        mediation_whitening='target null-REML covariance for marker/expression/outcome models',
        bootstrap='paired raw line resampling and kinship submatrix; B=2000; null variance components held fixed',
        mapping_available=mapping is not None, causal_claim=False,
        optimistic_effects_due_to_same_data_selection=True))
    for fold, part in enumerate(D['parts']['random']):
        path = rt.OUT/'results/F'/f'{ds}_gwas_fold{fold}.json'
        if path.exists():
            records.extend(json.loads(path.read_text(encoding='utf-8')))
            continue
        fold_rows = []
        for j, target in enumerate(D['targets']):
            train = part['train']
            y, _ = rt.labels(D, j)(train, part['test'])
            keep = np.isfinite(y)
            if keep.sum() < 3 or np.std(y[keep]) <= 1e-12:
                lead = dict(marker_index=-1, p=np.nan, share=np.nan, n=int(keep.sum()))
            else:
                _, fit, eig = genetic.fit(train[keep], y[keep], part['test'])
                lead = _scan_lead(genetic, train[keep], y[keep], fit, eig)
            fold_rows.append(dict(dataset=ds, fold=fold, target=target, target_index=j, **lead))
        _write(path, fold_rows)
        records.extend(fold_rows)
    _csv(rt.OUT/'tables'/f'F_{ds}_fold_leads.csv', records)
    recurrent = {}
    for row in records:
        if row['p'] is not None and row['p'] < 1e-6 and row['marker_index'] >= 0:
            recurrent.setdefault((row['target_index'], row['marker_index']), []).append(row)
    eligible = []
    for (j, marker), hits in recurrent.items():
        if len(hits) >= 3:
            eligible.append(dict(dataset=ds, target=D['targets'][j], target_index=j,
                marker_index=marker, recurring_folds=len(hits),
                median_neg_log10_p=float(np.median([-np.log10(max(row['p'], 1e-300)) for row in hits]))))
    selected_markers = []
    for item in sorted(eligible, key=lambda x: (-x['median_neg_log10_p'], x['marker_index'], x['target_index'])):
        if item['marker_index'] not in selected_markers:
            selected_markers.append(item['marker_index'])
        if len(selected_markers) == 10:
            break
    selected = [r for r in eligible if r['marker_index'] in selected_markers]
    mediation = []
    for locus in selected:
        marker, j = locus['marker_index'], locus['target_index']
        marker_record = mapping['markers'][marker] if mapping else {}
        locus.update(marker_id=marker_record.get('id', str(marker)))
        candidates, reason = _candidates(mapping, marker, D['gene_names'], ds)
        if candidates:
            expression_state = rt.feature_state(D, np.arange(D['n']))
            candidates = [i for i in candidates if expression_state['keep'][i]]
            if not candidates:
                reason = 'NO_GENE_PASSES_FROZEN_NATIVE_EXPRESSION_FILTER'
        if not candidates:
            mediation.append(dict(analysis='F', **locus, status='NOT_EVALUABLE', reason=reason))
        for gene_j in candidates:
            path = rt.OUT/'results/F'/f'{ds}_t{j}_m{marker}_g{gene_j}.json'
            if path.exists():
                result = json.loads(path.read_text(encoding='utf-8'))
            else:
                result = dict(analysis='F', **locus, gene=D['gene_names'][gene_j],
                              **_mediation(rt, D, genetic, j, marker, gene_j))
                _write(path, result)
            mediation.append(result)
    _csv(rt.OUT/'tables'/f'F_{ds}_selected_loci.csv', selected)
    _csv(rt.OUT/'tables'/f'F_{ds}_mediation.csv', mediation)
    _plot_F(rt.OUT/'figures'/f'F_{ds}.png', mediation, ds)
    result = dict(status='COMPLETE', analysis='F', dataset=ds,
                  selected_loci=len(selected_markers), selected_target_locus_pairs=len(selected),
                  mediation_rows=len(mediation), mapping_available=mapping is not None,
                  not_causal=True, effects_optimistic=True)
    _write(rt.OUT/'results/F'/f'{ds}_complete.json', result)
    return result


def _plot_F(path, rows, ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = [r for r in rows if all(r.get(key) is not None and np.isfinite(r[key])
                for key in ['indirect', 'indirect_low', 'indirect_high'])]
    fig, ax = plt.subplots(figsize=(8, max(3, .25*len(selected)+1)))
    if selected:
        ix = np.arange(len(selected))
        means = np.asarray([r['indirect'] for r in selected])
        ax.errorbar(means, ix,
                    xerr=[np.maximum(0, means-[r['indirect_low'] for r in selected]),
                          np.maximum(0, np.asarray([r['indirect_high'] for r in selected])-means)],
                    fmt='o', capsize=2)
        ax.set_yticks(ix, [r['target']+': '+r['gene'] for r in selected])
        ax.axvline(0, color='grey', linewidth=.8)
        ax.set_xlabel('Indirect effect a × b; paired-line bootstrap 95% CI')
    else:
        ax.text(.5, .5, 'No evaluable recurrent-locus mediation examples',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title(ds+'; descriptive, selected in same data, not causal')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'C':
        run_C()
    elif sys.argv[1] == 'C_unit':
        run_C_unit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == 'E':
        run_E(sys.argv[2])
    elif sys.argv[1] == 'F':
        run_F(sys.argv[2])
    else:
        raise ValueError('Expected C, E dataset, or F dataset')
