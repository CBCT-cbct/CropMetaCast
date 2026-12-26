"""family_panel_aggregate.py -- combine per-unit result files into Track P estimand tables.

A "unit" = one (dataset, layer, outer_fold) result file written by family_panel_run.py, covering ALL
targets of that unit. This script pools outer-test predictions across folds (disjoint, so every
line is predicted exactly once) into one full-length vector per (dataset, layer, family, target),
then computes:
  - per target x family: outer R2, R2(family) - R2(LIN)
  - per dataset x layer: median over targets of the difference, for each family and STACK;
    fraction of targets where the best non-linear family beats LIN by >= 0.02; STACK - best single
  - optimism per family = median over units of (inner R2 - outer R2) -- inner R2 is derived from
    the stored inner MSE via 1 - inner_mse / var(y[train]) (OOF predictions were not persisted
    per unit to control output size; this is declared in deviations.json)
  - per outer fold: Spearman correlation of inner R2 and outer R2 across the seven families, then
    median over folds and the fraction of negative values
  - paired bootstrap (B=2000, seed 20261130) over test LINES, resampling once per draw and
    re-applying the SAME resampled index set to every family/target (paired), for the median
    difference-from-LIN statistics
"""
from __future__ import annotations
import os
import sys
import json
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import family_panel_lib as L
import family_panel_data as D

SEED = 20261130
FAMILIES = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP', 'STACK']
NONLIN = ['ENET', 'RF', 'GBM', 'KRR', 'MLP']


def dataset_n_and_folds(name, data_dir):
    meta = json.load(open(os.path.join(data_dir, f'{name}.json'), encoding='utf-8'))
    outer = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in meta['outer_folds']]
    return meta['n'], outer, meta['targets']


def load_units(result_dir, dataset, layer, n_folds=5):
    """Returns dict(fold -> list of (meta, arrs) chunk payloads -- a unit may be split across
    several target-disjoint chunk files (base '{..}_fold{f}.json' plus any '{..}_fold{f}*.json'
    suffixed chunks written when a slow unit was re-split across more lane jobs)."""
    units = {}
    for fold in range(n_folds):
        pattern = os.path.join(result_dir, f'{dataset}_{layer}_fold{fold}*.json')
        chunks = []
        for jf in sorted(glob.glob(pattern)):
            nf = jf[:-5] + '.npz'
            if not os.path.exists(nf):
                continue
            meta = json.load(open(jf, encoding='utf-8'))
            arrs = dict(np.load(nf))
            chunks.append(dict(meta=meta, arrs=arrs))
        if chunks:
            units[fold] = chunks
    return units


def pool_predictions(units, n_total, n_targets_total):
    """Returns dict(family -> (n_total x n_targets_total) array of pooled outer predictions,
    NaN where a line/target was never covered), plus inner_mse[family] (n_folds x n_targets) dict
    and per-fold test-row-index list."""
    pooled = {fam: np.full((n_total, n_targets_total), np.nan) for fam in FAMILIES}
    inner_mse_by_fold = {fam: {} for fam in FAMILIES}
    fold_test_rows = {}
    for fold, chunk_list in units.items():
        for u in chunk_list:
            meta, arrs = u['meta'], u['arrs']
            test_rows = np.asarray(meta['test_rows'], int)
            target_idx = meta['target_idx']
            fold_test_rows[fold] = test_rows
            for fam in FAMILIES:
                key_pred = f'{fam}_pred'
                key_mse = f'{fam}_inner_mse'
                if key_pred not in arrs:
                    continue
                preds = arrs[key_pred]          # (n_targets_in_chunk, n_test)
                mses = arrs[key_mse]
                for k, ti in enumerate(target_idx):
                    pooled[fam][test_rows, ti] = preds[k]
                inner_mse_by_fold[fam].setdefault(fold, {})
                inner_mse_by_fold[fam][fold].update(dict(zip(target_idx, mses.tolist())))
    return pooled, inner_mse_by_fold, fold_test_rows


def compute_estimands(dataset, layer, Y, targets, pooled, inner_mse_by_fold, fold_test_rows, outer_folds):
    n_targets = Y.shape[1]
    rows = []
    r2_table = {fam: np.full(n_targets, np.nan) for fam in FAMILIES}
    for fam in FAMILIES:
        for ti in range(n_targets):
            r2_table[fam][ti] = L.r2_score(Y[:, ti], pooled[fam][:, ti])

    diffs = {}
    for fam in FAMILIES:
        if fam == 'LIN':
            continue
        diffs[fam] = r2_table[fam] - r2_table['LIN']

    best_nonlin = np.full(n_targets, np.nan)
    best_nonlin_name = [None] * n_targets
    for ti in range(n_targets):
        vals = {fam: r2_table[fam][ti] for fam in NONLIN if np.isfinite(r2_table[fam][ti])}
        if vals:
            best_fam = max(vals, key=vals.get)
            best_nonlin[ti] = vals[best_fam]
            best_nonlin_name[ti] = best_fam
    frac_best_beats_lin = float(np.nanmean((best_nonlin - r2_table['LIN']) >= 0.02))

    best_single = np.full(n_targets, np.nan)
    for ti in range(n_targets):
        vals = {fam: r2_table[fam][ti] for fam in FAMILIES if fam != 'STACK' and np.isfinite(r2_table[fam][ti])}
        if vals:
            best_single[ti] = max(vals.values())
    stack_minus_best = r2_table['STACK'] - best_single

    # optimism per family: median over units of (inner R2 - outer R2); inner R2 derived from
    # the stored inner MSE via 1 - inner_mse / var(y[train]) for that unit's outer-train rows.
    optimism = {}
    for fam in FAMILIES:
        vals = []
        for fold, train_test in enumerate(outer_folds):
            train, test = train_test
            if fold not in inner_mse_by_fold[fam]:
                continue
            for ti, mse in inner_mse_by_fold[fam][fold].items():
                ti = int(ti)
                y_train = Y[train, ti]
                v = np.nanvar(y_train)
                if not (np.isfinite(v) and v > 1e-12 and np.isfinite(mse)):
                    continue
                inner_r2 = 1 - mse / v
                outer_r2 = L.r2_score(Y[test, ti], pooled[fam][test, ti])
                if np.isfinite(outer_r2):
                    vals.append(inner_r2 - outer_r2)
        optimism[fam] = float(np.median(vals)) if vals else np.nan

    # per outer fold: Spearman(inner_R2, outer_R2) across the 7 families, then median + frac negative
    fold_spearman = []
    for fold, train_test in enumerate(outer_folds):
        train, test = train_test
        inner_vals, outer_vals = [], []
        for ti in range(n_targets):
            for fam in FAMILIES:
                if fold not in inner_mse_by_fold[fam] or ti not in inner_mse_by_fold[fam][fold]:
                    continue
                mse = inner_mse_by_fold[fam][fold][ti]
                v = np.nanvar(Y[train, ti])
                if not (np.isfinite(v) and v > 1e-12 and np.isfinite(mse)):
                    continue
                inner_r2 = 1 - mse / v
                outer_r2 = L.r2_score(Y[test, ti], pooled[fam][test, ti])
                if np.isfinite(outer_r2):
                    inner_vals.append(inner_r2)
                    outer_vals.append(outer_r2)
        if len(inner_vals) >= 3:
            rho, _ = spearmanr(inner_vals, outer_vals)
            fold_spearman.append(rho)
    median_rho = float(np.median(fold_spearman)) if fold_spearman else np.nan
    frac_negative_rho = float(np.mean(np.asarray(fold_spearman) < 0)) if fold_spearman else np.nan

    return dict(r2_table=r2_table, diffs=diffs, frac_best_beats_lin=frac_best_beats_lin,
                stack_minus_best=stack_minus_best, optimism=optimism,
                fold_spearman=fold_spearman, median_rho=median_rho, frac_negative_rho=frac_negative_rho,
                best_nonlin_name=best_nonlin_name)


def bootstrap_median_diff(Y, pooled, fam, n_total, B=2000, seed=SEED):
    """Paired bootstrap over test lines: resample row indices (with replacement, size n_total)
    once per draw, recompute R2(fam)-R2(LIN) per target on the resampled rows, take the median
    over targets. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    n_targets = Y.shape[1]
    point_vals = np.full(n_targets, np.nan)
    for ti in range(n_targets):
        point_vals[ti] = L.r2_score(Y[:, ti], pooled[fam][:, ti]) - L.r2_score(Y[:, ti], pooled['LIN'][:, ti])
    point = float(np.nanmedian(point_vals))
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n_total, size=n_total)
        vals = np.full(n_targets, np.nan)
        for ti in range(n_targets):
            yv = Y[idx, ti]
            pf = pooled[fam][idx, ti]
            pl = pooled['LIN'][idx, ti]
            vals[ti] = L.r2_score(yv, pf) - L.r2_score(yv, pl)
        boots[b] = np.nanmedian(vals)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def run(dataset, layer, data_dir, result_dir, B=200):
    n, outer_folds, targets = dataset_n_and_folds(dataset, data_dir)
    meta_json = json.load(open(os.path.join(data_dir, f'{dataset}.json'), encoding='utf-8'))
    z = np.load(os.path.join(data_dir, f'{dataset}.npz'))
    Y = z['Y']
    units = load_units(result_dir, dataset, layer, n_folds=len(outer_folds))
    if not units:
        return None
    pooled, inner_mse_by_fold, fold_test_rows = pool_predictions(units, n, Y.shape[1])
    n_folds_done = len(units)
    est = compute_estimands(dataset, layer, Y, targets, pooled, inner_mse_by_fold, fold_test_rows, outer_folds)
    ci = {}
    for fam in NONLIN + ['STACK']:
        ci[fam] = bootstrap_median_diff(Y, pooled, fam, n, B=B)
    return dict(dataset=dataset, layer=layer, n=n, n_targets=Y.shape[1], n_folds_done=n_folds_done,
                n_folds_total=len(outer_folds), targets=targets, estimands=est, ci=ci, pooled=pooled)
