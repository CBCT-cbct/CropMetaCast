"""Pre-specified A/B calibration and real-statistic helpers, node003 only."""
from __future__ import annotations
import os
import time
from functools import lru_cache
import numpy as np
import troles_runtime as rt

INFERENCE_VERSION = 'E-AG1_E-AG3_paired_lines_v1'
MIN_VALID_FRACTION = .99

@lru_cache(maxsize=1)
def cohort(ds, analysis):
    if analysis == 'B': return rt.matched_B(ds)
    return (rt.load(ds),)

@lru_cache(maxsize=5)
def fold_engine(ds, analysis, scheme, fold):
    D = cohort(ds, analysis)[0]
    p = D['parts'][scheme][fold]
    if analysis == 'A':
        from troles_decomposition import get_kernels
        kernels = get_kernels(D, p, scheme, fold)
    else:
        kernels = dict(T=rt.native_kernels(D, p, 'B', fold))
    return rt.FoldFit(D, p, kernels)

def scores(y, pred):
    return [rt.metrics(a, b) for a, b in zip(y, pred)]


def _weighted_variance(W, values, valid, count, first_moment):
    """Fast weighted moments with stable recomputation near cancellation.

    A binary prediction can be nonconstant in the observed cohort yet exactly
    constant in a bootstrap draw. Subtracting its weighted moments may leave a
    tiny positive residual. Recompute suspect entries on the actual selected
    support, anchored to a selected value so exact constants have zero spread.
    """
    second_moment = W @ (values*values).T
    mean_term = first_moment*first_moment / np.maximum(count, 1)
    variance = second_moment-mean_term
    cancellation = 32*np.finfo(float).eps*(np.abs(second_moment)+np.abs(mean_term))
    suspect = (count >= 50) & ((variance <= cancellation) | ~np.isfinite(variance))
    for draw, target in zip(*np.nonzero(suspect)):
        selected = (W[draw] > 0) & valid[target]
        multiplicity = W[draw, selected]
        x = values[target, selected]
        anchored = x-x[0]
        centre = np.dot(multiplicity, anchored)/multiplicity.sum()
        variance[draw, target] = np.dot(multiplicity, (anchored-centre)**2)
    return variance


def _weighted_r2(W, y, pred):
    """Literal resampled-row pooled R2, including rt.metrics eligibility."""
    valid = np.isfinite(y) & np.isfinite(pred)
    # Centre before weighted moment subtraction to preserve numerical stability
    # for targets with a large location offset. This does not alter pooled R2.
    count = valid.sum(axis=1, keepdims=True)
    ymean = np.divide(np.where(valid, y, 0.).sum(axis=1, keepdims=True), count,
                      out=np.zeros_like(count, dtype=float), where=count > 0)
    pmean = np.divide(np.where(valid, pred, 0.).sum(axis=1, keepdims=True), count,
                      out=np.zeros_like(count, dtype=float), where=count > 0)
    z = np.where(valid, y-ymean, 0.)
    p = np.where(valid, pred-pmean, 0.)
    err = np.where(valid, (y-pred)**2, 0.)
    n = W @ valid.T
    sy = W @ z.T
    sp = W @ p.T
    variance = _weighted_variance(W, z, valid, n, sy)
    prediction_variance = _weighted_variance(W, p, valid, n, sp)
    good = (n >= 50) & (variance > 0) & (prediction_variance > n*1e-24)
    return 1 - np.divide(W @ err.T, variance, out=np.full_like(variance, np.nan), where=good)


def _request(arrays, numerator, reference=None, ratio=False, paired=False, eligible=None):
    """Freeze the observed target eligibility before any line resampling."""
    keys = ('y', numerator) + (() if reference is None else (reference,))
    values = {key: np.asarray(arrays[key], float) for key in keys}
    if paired:
        mask = np.logical_and.reduce([np.isfinite(values[key]) for key in keys])
        values = {key: np.where(mask, value, np.nan) for key, value in values.items()}
    good = np.array([rt.metrics(y, a)['status'] == 'OK' for y, a in zip(values['y'], values[numerator])], dtype=bool)
    if reference is not None:
        good &= np.array([rt.metrics(y, a)['status'] == 'OK' for y, a in zip(values['y'], values[reference])], dtype=bool)
    if eligible is not None: good &= np.asarray(eligible, bool)
    values = {key: value[good] for key, value in values.items()}
    point = np.array([rt.metrics(y, a)['R2'] for y, a in zip(values['y'], values[numerator])])
    if reference is not None:
        baseline = np.array([rt.metrics(y, a)['R2'] for y, a in zip(values['y'], values[reference])])
        if ratio:
            point = np.divide(point, baseline, out=np.full_like(point, np.nan), where=baseline != 0)
        else: point -= baseline
    return dict(values=values, numerator=numerator, reference=reference, ratio=ratio,
                n_targets=int(good.sum()), theta=float(np.median(point)) if len(point) else None)


def _line_bootstrap(requests, B):
    """One shared row draw for every fixed target, arm, and tissue group."""
    n = requests[0]['values']['y'].shape[1]
    assert all(request['values']['y'].shape[1] == n for request in requests)
    rng = np.random.default_rng(rt.SEED)
    boot = np.full((B, len(requests)), np.nan)
    for start in range(0, B, 128):
        m = min(128, B-start)
        index = rng.integers(0, n, size=(m, n))
        weights = np.zeros((m, n), float)
        np.add.at(weights, (np.repeat(np.arange(m), n), index.ravel()), 1.)
        for k, request in enumerate(requests):
            if request['n_targets'] == 0: continue
            q, numerator, reference = request['values'], request['numerator'], request['reference']
            effects = _weighted_r2(weights, q['y'], q[numerator])
            if reference is not None:
                baseline = _weighted_r2(weights, q['y'], q[reference])
                if request['ratio']:
                    effects = np.divide(effects, baseline, out=np.full_like(effects, np.nan), where=baseline != 0)
                else: effects -= baseline
            # The measured targets are fixed. A degenerate target invalidates
            # this draw instead of changing its target set with nanmedian.
            boot[start:start+m, k] = np.median(effects, axis=1)
    return boot


def _bootstrap_result(theta, boot, B, alternative=None):
    finite = np.asarray(boot, float)
    finite = finite[np.isfinite(finite)]
    valid = len(finite)
    result = dict(status='OK' if theta is not None and valid >= int(np.ceil(MIN_VALID_FRACTION*B)) else 'not evaluable',
                  theta=theta, p=None, lo=None, hi=None, B=B,
                  valid_bootstraps=valid, invalid_bootstraps=B-valid,
                  min_valid_fraction=MIN_VALID_FRACTION, bootstrap_unit='line',
                  targets_resampled=False, shared_line_indices=True,
                  bootstrap_seed=rt.SEED, inference_version=INFERENCE_VERSION,
                  interval_method='paired line bootstrap, percentile; fixed measured target set',
                  invalid_resample_rule='Omit invalid resamples, never impute; require at least 99% valid.',
                  p_value_denominator='valid_bootstraps + 1')
    if result['status'] != 'OK':
        result['reason'] = 'no eligible observed targets' if theta is None else 'fewer than 99% valid paired line bootstrap resamples'
        return result
    result.update(lo=float(np.quantile(finite, .025)), hi=float(np.quantile(finite, .975)))
    if alternative == 'two-sided':
        result['p'] = min(1., float((1+np.sum(np.abs(finite-theta) >= abs(theta)))/(valid+1)))
    elif alternative == 'greater':
        result['p'] = float((1+np.sum(finite-theta >= theta))/(valid+1))
    return result


def a_stat(arrays, B=10000):
    # Per-arm observed masks and eligibility are unchanged from the atlas.
    request = _request(arrays, 'TR', 'TG')
    boot = _line_bootstrap([request], B)[:, 0]
    return dict(_bootstrap_result(request['theta'], boot, B, alternative='two-sided'),
                n_targets=request['n_targets'])

def b_stat(groups, B=10000):
    requests = []
    for z in groups:
        # Both gains must use identical observed lines, including when a model
        # is not evaluable on a subset.  Preserve row positions for the joint
        # line bootstrap and preserve the original missing labels.
        requests.append(_request(z, 'GT', 'G', paired=True))
    assert len(requests) == 2
    group_boot = _line_bootstrap(requests, B)
    theta = requests[0]['theta']-requests[1]['theta'] if all(q['theta'] is not None for q in requests) else None
    result = _bootstrap_result(theta, group_boot[:, 0]-group_boot[:, 1], B, alternative='greater')
    result.update(n_same=requests[0]['n_targets'], n_other=requests[1]['n_targets'],
                  median_gain_same=requests[0]['theta'], median_gain_other=requests[1]['theta'])
    for k, tissue in enumerate(('same', 'other')):
        summary = _bootstrap_result(requests[k]['theta'], group_boot[:, k], B)
        result.update({f'median_gain_{tissue}_ci_low': summary['lo'],
                       f'median_gain_{tissue}_ci_high': summary['hi'],
                       f'median_gain_{tissue}_valid_bootstraps': summary['valid_bootstraps'],
                       f'median_gain_{tissue}_invalid_bootstraps': summary['invalid_bootstraps']})
    return result


def _target_rows(D, arrays, arms, differences, partition, tissue=None,
                 primary_A_difference=False, B=10000):
    """Point metrics and paired-line CIs without changing either primary test.

    Bootstrap results are reused for arms/pairs sharing the same observed-line
    mask.  Separate masks are retained when an arm has unavailable predictions;
    no missing label or prediction is imputed.
    """
    from troles_dg import bootstrap_metrics
    def interval(values):
        finite = np.asarray(values)[np.isfinite(values)]
        if len(finite) < int(np.ceil(MIN_VALID_FRACTION*B)): return np.nan, np.nan
        return tuple(float(q) for q in np.quantile(finite, [.025, .975]))
    rng = np.random.default_rng(rt.SEED)
    rows = []
    for j, target in enumerate(D['targets']):
        y = np.asarray(arrays['y'][j], float)
        P = np.asarray([arrays[arm][j] for arm in arms], float)
        row = dict(dataset=D['name'], partition=partition, compound_id=target,
                   compound=D['compounds'][j], bootstrap_B=B, bootstrap_seed=rt.SEED,
                   interval_method='paired line bootstrap, percentile; at least 99% valid resamples',
                   min_valid_fraction=MIN_VALID_FRACTION, inference_version=INFERENCE_VERSION)
        if tissue is not None: row['tissue_group'] = tissue
        cache = {}
        def samples(mask):
            key = mask.tobytes()
            if key not in cache:
                cache[key] = bootstrap_metrics(y[mask], P[:, mask], rng, B)
            return cache[key]
        for k, arm in enumerate(arms):
            score = rt.metrics(y, P[k])
            row.update({f'{key}_{arm}': value for key, value in score.items()})
            for q, name in enumerate(('R2', 'r')):
                row[f'{name}_{arm}_ci_low'] = np.nan
                row[f'{name}_{arm}_ci_high'] = np.nan
            row[f'valid_bootstraps_{arm}'] = 0
            row[f'invalid_bootstraps_{arm}'] = B
            if score['status'] == 'OK':
                mask = np.isfinite(y) & np.isfinite(P[k])
                boot = samples(mask)
                for q, name in enumerate(('R2', 'r')):
                    low, high = interval(boot[:, k, q])
                    row[f'{name}_{arm}_ci_low'] = low
                    row[f'{name}_{arm}_ci_high'] = high
                row[f'valid_bootstraps_{arm}'] = int(np.isfinite(boot[:, k, 0]).sum())
                row[f'invalid_bootstraps_{arm}'] = B-row[f'valid_bootstraps_{arm}']
                row[f'interval_status_{arm}'] = 'OK' if row[f'valid_bootstraps_{arm}'] >= int(np.ceil(MIN_VALID_FRACTION*B)) else 'not evaluable'
        for name, numerator, reference in differences:
            k, ref = arms.index(numerator), arms.index(reference)
            mask = np.isfinite(y) & np.isfinite(P[k]) & np.isfinite(P[ref])
            left, right = rt.metrics(y[mask], P[k, mask]), rt.metrics(y[mask], P[ref, mask])
            row[name] = np.nan
            row[name + '_ci_low'], row[name + '_ci_high'] = np.nan, np.nan
            row[name + '_n_paired'] = int(mask.sum())
            row[name + '_valid_bootstraps'] = 0
            row[name + '_invalid_bootstraps'] = B
            if primary_A_difference:
                # A's primary effect retains its original per-arm pooled metric.
                row[name] = row['R2_' + numerator] - row['R2_' + reference]
            if left['status'] == 'OK' and right['status'] == 'OK':
                if not primary_A_difference: row[name] = left['R2'] - right['R2']
                boot = samples(mask)
                values = boot[:, k, 0] - boot[:, ref, 0]
                row[name + '_ci_low'], row[name + '_ci_high'] = interval(values)
                row[name + '_valid_bootstraps'] = int(np.isfinite(values).sum())
                row[name + '_invalid_bootstraps'] = B-row[name + '_valid_bootstraps']
                row[name + '_interval_status'] = 'OK' if row[name + '_valid_bootstraps'] >= int(np.ceil(MIN_VALID_FRACTION*B)) else 'not evaluable'
        if 'TG' in arms and 'T' in arms:
            row['heritable_share_eligible'] = bool(np.isfinite(row['R2_T']) and row['R2_T'] >= .05
                                                  and np.isfinite(row['R2_TG']))
            row['heritable_share'] = np.nan
            row['heritable_share_ci_low'], row['heritable_share_ci_high'] = np.nan, np.nan
            row['heritable_share_valid_bootstraps'] = 0
            row['heritable_share_invalid_bootstraps'] = B
            if row['heritable_share_eligible']:
                row['heritable_share'] = row['R2_TG'] / row['R2_T']
                k, ref = arms.index('TG'), arms.index('T')
                mask = np.isfinite(y) & np.isfinite(P[k]) & np.isfinite(P[ref])
                if rt.metrics(y[mask], P[k, mask])['status'] == 'OK' and rt.metrics(y[mask], P[ref, mask])['status'] == 'OK':
                    boot = samples(mask)
                    values = np.divide(boot[:, k, 0], boot[:, ref, 0],
                                       out=np.full(B, np.nan), where=boot[:, ref, 0] != 0)
                    row['heritable_share_ci_low'], row['heritable_share_ci_high'] = interval(values)
                    row['heritable_share_valid_bootstraps'] = int(np.isfinite(values).sum())
                    row['heritable_share_invalid_bootstraps'] = B-row['heritable_share_valid_bootstraps']
                    row['heritable_share_interval_status'] = 'OK' if row['heritable_share_valid_bootstraps'] >= int(np.ceil(MIN_VALID_FRACTION*B)) else 'not evaluable'
        rows.append(row)
    return rows


def _line_summaries(requests, B=10000):
    """Descriptive fixed-target medians; shared lines, no secondary tests."""
    boot = _line_bootstrap(requests, B)
    output = []
    for k, request in enumerate(requests):
        result = _bootstrap_result(request['theta'], boot[:, k], B)
        result.update(median=request['theta'], ci_low=result['lo'], ci_high=result['hi'],
                      n_targets=request['n_targets'], bootstrap_B=B)
        output.append(result)
    return output


def _write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.partial')
    rt.pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)

def predict(ds, analysis, scheme='random', replicate=None):
    data = cohort(ds, analysis)
    D = data[0]
    if replicate is not None:
        stream = [rt.SEED, 100 if analysis=='A' else 200, rt.PUBLIC.index(ds), int(replicate)]
        permutation = np.random.default_rng(stream).permutation(D['n'])
        data = tuple(dict(d, Y=np.asarray(d['Y'])[permutation]) for d in data)
    arms = ('TG', 'TR') if analysis == 'A' else ('G', 'T', 'GT')
    arrays = [{arm: np.full((len(d['targets']), d['n']), np.nan)
               for arm in ('y',)+arms} for d in data]
    for fold, p in enumerate(D['parts'][scheme]):
        engine = fold_engine(ds, analysis, scheme, fold)
        for tissue, d in enumerate(data):
            for j in range(len(arrays[tissue]['y'])):
                pred, info = engine.fit(d, j, arms)
                for arm in arrays[tissue]: arrays[tissue][arm][j, p['test']] = pred[arm]
    return arrays

def null_unit(ds, analysis, replicate):
    rt.require_node()
    path = rt.OUT / f'checkpoints/null/{analysis}/{ds}/{replicate:03d}.json'
    if path.exists():
        result = rt.read(path)
        if result.get('inference_version') != INFERENCE_VERSION or result['stat'].get('B') != 1000:
            raise RuntimeError('Stale null inference checkpoint must be archived: ' + str(path))
        return result
    start_wall, start_cpu = time.monotonic(), time.process_time()
    arrays = predict(ds, analysis, replicate=replicate)
    if analysis == 'A':
        stat = a_stat(arrays[0], B=1000)
    else:
        stat = b_stat(arrays, B=1000)
    result = dict(dataset=ds, analysis=analysis, replicate=replicate, stat=stat,
                  cpu_seconds=time.process_time()-start_cpu, wall_seconds=time.monotonic()-start_wall,
                  completed_at=rt.now(), real_statistics=False,
                  paired_tissue_permutation=analysis=='B',
                  inference_version=INFERENCE_VERSION, bootstrap_B=1000,
                  all_frozen_targets=True, fitted_targets_per_tissue=[len(q['y']) for q in arrays])
    rt.write(path, result)
    return result

def feature_unit(ds, analysis, scheme, fold):
    rt.require_node()
    engine = fold_engine(ds, analysis, scheme, fold)
    return dict(dataset=ds, analysis=analysis, scheme=scheme, fold=fold, status='PASS')

def real_A(ds, scheme='random'):
    rt.require_node()
    assert rt.read(rt.OUT / 'gates/AG_null.json')['status'] == 'PASS'
    dest = rt.OUT / f'results/A/{ds}_{scheme}.npz'
    if not dest.exists():
        result = predict(ds, 'A', scheme=scheme)[0]
        # T and G reference fits use identical cohorts/folds and unchanged atlas code.
        D = cohort(ds, 'A')[0]
        result.update({arm: np.full_like(result['y'], np.nan) for arm in ('T', 'G')})
        for fold, p in enumerate(D['parts'][scheme]):
            engine = rt.FoldFit(D, p, dict(T=rt.native_kernels(D, p, 'A_'+scheme, fold)))
            for j in range(len(D['targets'])):
                pred, info = engine.fit(D, j, ('G', 'T'))
                for arm in ('T', 'G'): result[arm][j, p['test']] = pred[arm]
        rt.save(dest, **result)
    with np.load(dest, allow_pickle=False) as z:
        D = cohort(ds, 'A')[0]
        arrays = {arm: z[arm] for arm in ('y', 'TG', 'TR', 'T', 'G')}
        rows = _target_rows(D, arrays, ('TG', 'TR', 'T', 'G'),
                            [('difference_TR_TG', 'TR', 'TG'),
                             ('difference_TG_G', 'TG', 'G'),
                             ('difference_TR_G', 'TR', 'G'),
                             ('difference_T_G', 'T', 'G')],
                            scheme, primary_A_difference=True)
        stat = a_stat(arrays)
        heritable_share = _line_summaries([_request(arrays, 'TG', 'T', ratio=True,
            eligible=[row['heritable_share_eligible'] for row in rows])])[0]
    table = rt.OUT / f'tables/A/{ds}_{scheme}_targets.csv'
    _write_table(table, rows)
    secondary = dict(dataset=ds, partition=scheme, analysis='A',
        heritable_share=heritable_share,
        heritable_share_definition='R2(TG)/R2(T) among targets with pooled R2(T)>=0.05; eligibility fixed at observed point estimates.',
        interpretation='Model-based genetically predictable expression share at this sample size; no causal or total-heritability interpretation.',
        per_target_table=str(table.relative_to(rt.ROOT)))
    secondary_path = rt.OUT / f'results/A/{ds}_{scheme}_secondary.json'
    rt.write(secondary_path, secondary)
    rt.write(rt.OUT / f'checkpoints/{ds}/A_{scheme}.json', dict(status='COMPLETE', dataset=ds,
             partition=scheme, stat=stat, rows=rows, secondary=secondary,
             secondary_path=str(secondary_path.relative_to(rt.ROOT)),
             target_table=str(table.relative_to(rt.ROOT)), predictions=str(dest.relative_to(rt.ROOT))))
    return stat

def real_B(ds):
    rt.require_node()
    assert rt.read(rt.OUT / 'gates/AG_null.json')['status'] == 'PASS'
    dest = rt.OUT / f'results/B/{ds}.npz'
    if not dest.exists():
        arrays = predict(ds, 'B')
        rt.save(dest, **{f'{tissue}_{arm}': values for tissue, z in enumerate(arrays) for arm, values in z.items()})
    with np.load(dest, allow_pickle=False) as z:
        arrays = [{arm:z[f'{tissue}_{arm}'] for arm in ('y','G','T','GT')} for tissue in range(2)]
    stat = b_stat(arrays)
    requests = []
    for values in arrays:
        requests.extend(_request(values, arm) for arm in ('G', 'T', 'GT'))
        requests.extend(_request(values, numerator, reference, paired=True)
                        for numerator, reference in (('T', 'G'), ('GT', 'G')))
    summaries = _line_summaries(requests)
    rows, groups = [], []
    for k, (D, values, tissue) in enumerate(zip(cohort(ds, 'B'), arrays, ('same_tissue', 'other_tissue'))):
        target_rows = _target_rows(D, values, ('G', 'T', 'GT'),
            [('gain_GT_G', 'GT', 'G'), ('gain_T_G', 'T', 'G')], 'random', tissue=tissue)
        rows.extend(target_rows)
        group_summaries = summaries[k*5:(k+1)*5]
        groups.append(dict(tissue_group=tissue, n_targets=len(target_rows),
            median_R2=dict(zip(('G', 'T', 'GT'), group_summaries[:3])),
            median_gain_T_G=group_summaries[3], median_gain_GT_G=group_summaries[4]))
    table = rt.OUT / f'tables/B/{ds}_targets.csv'
    _write_table(table, rows)
    descriptive_path = rt.OUT / f'results/B/{ds}_descriptive.json'
    descriptive = dict(dataset=ds, partition='random', groups=groups,
        per_target_table=str(table.relative_to(rt.ROOT)),
        descriptive_intervals='Paired line bootstrap with the same line indices across tissues and a fixed measured target set; at least 99% valid resamples.',
        primary_median_gain_intervals='Reported in primary stat from the shared-line bootstrap without target resampling.')
    rt.write(descriptive_path, descriptive)
    rt.write(rt.OUT / f'checkpoints/{ds}/B.json', dict(status='COMPLETE', dataset=ds, stat=stat,
             rows=rows, descriptive=descriptive, descriptive_path=str(descriptive_path.relative_to(rt.ROOT)),
             target_table=str(table.relative_to(rt.ROOT)), predictions=str(dest.relative_to(rt.ROOT))))
    return stat
