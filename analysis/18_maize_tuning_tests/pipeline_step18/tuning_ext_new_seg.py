"""Fold-local segment scans, nine-way selection and prediction-only output.

The scan stores REML likelihoods/LRT/p only in memory (E2 overrides the older
scan-record instruction). Persisted outputs contain chosen segments, weights,
delta and alpha/K_max configurations. No judged step17 segment table is read.
run_many shares eigendecompositions across targets and L1/L2 with equal rows.
"""
import itertools
import numpy as np
from scipy.stats import chi2
from tuning_ext_component_base import (assemble, assert_scope, inner_criterion,
                                quiet_fitting, require_execution)
from tuning_ext_new_pc import group_folds

SCAN_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35)
SCAN_FALLBACK = (0.02, 0.1, 0.35)
SCAN_EXTENSION = (0.5, 0.7)
FINAL_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7)
FINAL_EXTENSION = (0.85, 1.0)
CONFIGS = tuple(itertools.product((0.05 / 198, 0.001, 0.01), (1, 2, 3)))


def subset_kernel(Z, columns):
    columns = np.asarray(columns, dtype=int)
    if columns.size == 0:
        raise ValueError('Empty marker subset')
    K = np.zeros((Z.shape[0], Z.shape[0]), dtype=float)
    for start in range(0, len(columns), 4000):
        X = np.asarray(Z[:, columns[start:start + 4000]], dtype=float)
        K += X @ X.T
    return K / len(columns)


def reml_fit(eigen, labels, *, extend=False):
    """Exactly fixed 121-point grid, with final-fit delta edge extensions."""
    grid = np.linspace(-3.0, 3.0, 121)
    best = eigen.reml(labels, log_delta=grid)
    low, high = float(grid[0]), float(grid[-1])
    extensions = 0
    if extend:
        for _ in range(2):
            ld = float(np.log10(best['delta']))
            if np.isclose(ld, low):
                new = low - 0.05 * np.arange(20, 0, -1)
            elif np.isclose(ld, high):
                new = high + 0.05 * np.arange(1, 21)
            else:
                break
            candidate = eigen.reml(labels, log_delta=new)
            if candidate['loglik'] > best['loglik']:
                best = candidate
            low, high = min(low, float(new.min())), max(high, float(new.max()))
            extensions += 1
    best = dict(best, delta_extensions=extensions,
                delta_edge=bool(np.isclose(np.log10(best['delta']), low) or
                                np.isclose(np.log10(best['delta']), high)))
    return best


def _fit_shared(pg, K, items, extend=False):
    train = np.asarray(items[0][1]['train_rows'])
    eigen = pg.EigenREML(K[np.ix_(train, train)])
    return {key: reml_fit(eigen, fold['y_train'], extend=extend) for key, fold in items}


def scan_group(pg, Kz, Z, segments, items, fallback=False):
    """Return ephemeral scan evidence; never serialize this return value."""
    for _, fold in items:
        assert_scope(fold)
    baseline = _fit_shared(pg, Kz, items)
    answer = {key: [] for key, _ in items}
    M = Z.shape[1]
    grid = SCAN_FALLBACK if fallback else SCAN_GRID
    with quiet_fitting():
        for index, segment in enumerate(segments):
            cols = np.arange(int(segment['col_start']), int(segment['col_end']))
            Ks = subset_kernel(Z, cols)
            w0 = len(cols) / M
            rest = (M * Kz - len(cols) * Ks) / (M - len(cols))
            best = {key: (w0, baseline[key]['loglik']) for key, _ in items}
            for w in grid:
                fits = _fit_shared(pg, (1 - w) * rest + w * Ks, items)
                for key, _ in items:
                    if fits[key]['loglik'] > best[key][1]:
                        best[key] = (w, fits[key]['loglik'])
            extend_keys = {key for key, (w, _) in best.items() if np.isclose(w, grid[-1])}
            if extend_keys:
                for w in SCAN_EXTENSION:
                    fits = _fit_shared(pg, (1 - w) * rest + w * Ks, items)
                    for key in extend_keys:
                        if fits[key]['loglik'] > best[key][1]:
                            best[key] = (w, fits[key]['loglik'])
            for key, _ in items:
                weight, likelihood = best[key]
                lrt = max(0.0, 2.0 * (likelihood - baseline[key]['loglik']))
                answer[key].append(dict(index=index, segment=str(segment['seg_id']),
                    w_hat=float(weight), w0=float(w0), LRT=lrt,
                    p=float(0.5 * chi2.sf(lrt, 1)) if weight > w0 else 1.0))
    return answer


def choose_segments(scan, alpha, k_max):
    eligible = [s for s in scan if s['w_hat'] > s['w0'] and s['p'] < alpha]
    return tuple(s['index'] for s in sorted(eligible, key=lambda s: (-s['LRT'], s['index']))[:k_max])


def fit_selected_group(pg, Kz, Z, segments, selected, items):
    """Rows and segment membership are fixed before any evaluation labels."""
    train = np.asarray(items[0][1]['train_rows'])
    if not selected:
        fits = _fit_shared(pg, Kz, items, extend=True)
        best = {key: (0.0, fits[key]) for key, _ in items}
        w0, pair = 0.0, None
    else:
        columns = np.unique(np.concatenate([np.arange(int(segments[i]['col_start']),
                                  int(segments[i]['col_end'])) for i in selected]))
        M, count = Z.shape[1], len(columns)
        Ks = subset_kernel(Z, columns)
        rest = (M * Kz - count * Ks) / (M - count)
        w0, pair = count / M, (rest, Ks)
        best = {}
        for w in sorted(set((w0,) + FINAL_GRID)):
            fits = _fit_shared(pg, (1 - w) * rest + w * Ks, items, extend=True)
            for key, _ in items:
                if key not in best or fits[key]['loglik'] > best[key][1]['loglik']:
                    best[key] = (w, fits[key])
        extending = {key for key, (w, _) in best.items() if np.isclose(w, 0.7)}
        if extending:
            for w in FINAL_EXTENSION:
                fits = _fit_shared(pg, (1 - w) * rest + w * Ks, items, extend=True)
                for key in extending:
                    if fits[key]['loglik'] > best[key][1]['loglik']:
                        best[key] = (w, fits[key])
    output = {}
    for key, fold in items:
        w, fitted = best[key]
        K = Kz if pair is None else (1 - w) * pair[0] + w * pair[1]
        pred = fitted['beta'] + K[np.ix_(fold['eval_rows'], train)] @ fitted['alpha']
        output[key] = dict(pred=np.asarray(pred), config=dict(
            segments=[str(segments[i]['seg_id']) for i in selected], w=float(w), w0=float(w0),
            delta=float(fitted['delta']), delta_extensions=int(fitted['delta_extensions']),
            delta_edge=bool(fitted['delta_edge'])))
    return output


def fit_all_configs(pg, Kz, Z, segments, items, scans):
    # Different alpha/K_max choices often choose the same union; fit that union once.
    memberships = {}
    for key, fold in items:
        for config in CONFIGS:
            chosen = tuple(sorted(choose_segments(scans[key], *config)))
            memberships.setdefault(chosen, {}).setdefault(key, (fold, []) )[1].append(config)
    output = {key: {} for key, _ in items}
    for chosen, members in memberships.items():
        fits = fit_selected_group(pg, Kz, Z, segments, chosen,
                                  [(key, value[0]) for key, value in members.items()])
        for key, (_, configs) in members.items():
            for config in configs:
                output[key][config] = fits[key]
    return output


def run_many(jobs, pg, Kz, Z, segments, paths, *, fallback=False, fallback_erratum=None):
    require_execution(paths, 'E-R16')
    if fallback and (fallback_erratum is None or not fallback_erratum.is_file()):
        raise RuntimeError('SEG fallback grid requires its recorded timing erratum')
    if len(segments) != 198 or Z.shape[1] != 90091:
        raise ValueError('SEG requires the 198 fixed label-free segments and 90091 markers')
    jobs = list(jobs)
    if len({j['key'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate SEG job key')
    for job in jobs:
        if job['outer']['tissue'] != 'kernel' or len(job['inner']) != 6:
            raise ValueError('SEG requires kernel six-fold training scopes')
        if job['outer']['label'] == 'L2' and job['outer']['target'] not in (
                'Oleic acid', 'Linoleic acid', 'log2(Oleic/Linoleic)'):
            raise ValueError('L2 SEG outside the three fixed targets')
    inner = {j['key']: {config: [] for config in CONFIGS} for j in jobs}
    for k in range(6):
        for group in group_folds([(j['key'], j['inner'][k]) for j in jobs]):
            scans = scan_group(pg, Kz, Z, segments, group, fallback)
            fitted = fit_all_configs(pg, Kz, Z, segments, group, scans)
            for key, _ in group:
                for config in CONFIGS:
                    inner[key][config].append(fitted[key][config])
            del scans
    choices = {}
    for job in jobs:
        key = job['key']
        criteria = {config: float(np.mean([inner_criterion(f, p['pred']) for f, p in
                    zip(job['inner'], inner[key][config])])) for config in CONFIGS}
        choices[key] = min(CONFIGS, key=lambda config: (criteria[config], config[1], config[0]))
        del criteria
    outer = {}
    for group in group_folds([(j['key'], j['outer']) for j in jobs]):
        scans = scan_group(pg, Kz, Z, segments, group, fallback)
        groups = {}
        for key, fold in group:
            chosen = tuple(sorted(choose_segments(scans[key], *choices[key])))
            groups.setdefault(chosen, []).append((key, fold))
        del scans
        for chosen, members in groups.items():
            outer.update(fit_selected_group(pg, Kz, Z, segments, chosen, members))
    output = {}
    for job in jobs:
        key, config = job['key'], choices[job['key']]
        chosen = dict(alpha=float(config[0]), K_max=int(config[1]))
        output[key] = assemble(job['reference'], job['outer'], job['inner'],
            [p['pred'] for p in inner[key][config]], outer[key]['pred'], chosen,
            dict(component='SEG', environment='E-R16', training_label=job['outer']['label'],
                 selected_configuration=chosen, inner_configurations=[p['config'] for p in inner[key][config]],
                 outer_configuration=outer[key]['config'], scan_fallback=bool(fallback),
                 fitting_criteria_saved=False,
                 one_se_definition='same predictions; protocol specifies only alpha/K_max selection',
                 coretrain_y_outer_definition='same-cell step12 L1 reference labels'))
    return output


def run(job, pg, Kz, Z, segments, paths, **kwargs):
    return run_many([job], pg, Kz, Z, segments, paths, **kwargs)[job['key']]
