"""family_panel_run.py -- Track P driver. One call = one (dataset, layer, outer_fold), all targets.

Usage: python family_panel_run.py --dataset CUBIC_leaf --layer G --fold 0 --out /path/to/out_dir
                           [--ipk_folds_dir DIR] [--targets 0,1,2 | all] [--skip_mlp] [--skip_rf_gbm]
"""
from __future__ import annotations
import os
import sys
import json
import time
import argparse
import numpy as np

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import family_panel_lib as L
import family_panel_models as M
import family_panel_data as D

SEED = 20261130

ATLAS_RIDGE_GRID = {
    'CUBIC_leaf': 10.0 ** np.linspace(-7, 3, 41),
    'Rice210': 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2),
    'IPK_canola': np.logspace(-3, 3, 41),
}


def get_dataset(name, ipk_folds_dir=None, data_dir=None):
    if data_dir and name in ('CUBIC_leaf', 'Rice210', 'HZAU_leaf', 'HZAU_grain', 'IPK_canola'):
        return D.load_staged(name, data_dir)
    if name == 'CUBIC_leaf':
        return D.load_cubic_leaf()
    if name == 'Rice210':
        return D.load_rice210()
    if name == 'HZAU_leaf':
        return D.load_hzau('leaf')
    if name == 'HZAU_grain':
        return D.load_hzau('grain')
    if name == 'IPK_canola':
        return D.load_ipk_named64(ipk_folds_dir)
    raise ValueError(name)


def build_levels(train, test, fold_idx, seed=SEED):
    inner = L.inner_folds(train, k=5, seed=seed, fold_offset=fold_idx)
    return inner + [(train, test)]


def lin_fit_target(ds, layer, y, levels, ridge_grid=None):
    K = ds['K']
    out = {}
    if layer in ('G', 'GT'):
        gres = L.gblup_fit_predict_inner_and_outer(K, y, levels)
        out['G'] = gres
    if layer in ('T', 'GT') and ds['has_T']:
        X = ds['X']

        def lf(a, b):
            return y[a], y[b]

        def feat(li):
            a, b = levels[li]
            st = L.feature_state(X[a])
            Xa, cols = L.feature_matrix(X, a, st)
            Xb, _ = L.feature_matrix(X, b, st, cols)
            return Xa, Xb

        tres = L.tune_predict_ridge(levels, lf, feat, grid=ridge_grid, want_oof=True)
        out['T'] = tres
    if layer == 'GT':
        a, b = levels[-1]
        y_train = y[a]
        w, b0, fn = L.nnls_intercept_stack(y_train, [out['G']['oof'], out['T']['oof']], intercept=True)
        pred = fn([out['G']['pred'], out['T']['pred']])
        # inner score for GT: recompute an inner-CV MSE of the stacked predictor (reuse same weights,
        # refit per inner level for an honest inner score would be costly; approximate with the
        # weights fit once on the full outer-train OOF, applied to each inner level's own OOF slice)
        inner_mse = L.mse_score(y_train, fn([out['G']['oof'], out['T']['oof']]))
        return dict(pred=pred, oof=fn([out['G']['oof'], out['T']['oof']]), inner_mse=inner_mse,
                    weights=w.tolist(), b0=float(b0))
    return out.get(layer)


def run_unit(ds, layer, fold_idx, target_idx=None, skip_mlp=False, skip_rf_gbm=False, tag=0):
    train, test = ds['outer_folds'][fold_idx]
    levels = build_levels(train, test, fold_idx)
    Y = ds['Y']
    nT_total = Y.shape[1]
    target_idx = list(range(nT_total)) if target_idx is None else target_idx

    if layer == 'G':
        feature_raw = ds['G']
    elif layer == 'T':
        feature_raw = ds['X']
    else:
        feature_raw = None  # GT handled specially below for non-LIN families

    if layer == 'GT':
        gt_feature_of_full = L.make_gt_feature_of(ds['G'], ds['X'])

        def feature_of_factory(y):
            def feature_of(li):
                a, b = levels[li]
                return gt_feature_of_full(a, b)
            return feature_of
    else:
        def feature_of_factory(y):
            def feature_of(li):
                a, b = levels[li]
                Xa = feature_raw[a]
                Xb = feature_raw[b]
                return Xa, Xb
            return feature_of

    ridge_grid = ATLAS_RIDGE_GRID.get(ds['name'], ATLAS_RIDGE_GRID['Rice210'])

    results = {fam: {} for fam in ('LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP', 'STACK')}
    t0 = time.time()
    for ti in target_idx:
        y = Y[:, ti]

        def lf(a, b, y=y):
            return y[a], y[b]

        feature_of = feature_of_factory(y)
        lin_res = lin_fit_target(ds, layer, y, levels, ridge_grid=ridge_grid)
        results['LIN'][ti] = lin_res
        en_res = M.enet_fit_predict(levels, lf, feature_of)
        results['ENET'][ti] = en_res
        if not skip_rf_gbm:
            rf_res = M.rf_fit_predict(levels, lf, feature_of)
            results['RF'][ti] = rf_res
            gbm_res = M.gbm_fit_predict(levels, lf, feature_of)
            results['GBM'][ti] = gbm_res
        krr_res = M.krr_fit_predict(levels, lf, feature_of)
        results['KRR'][ti] = krr_res

    if not skip_mlp:
        Ysub = Y[:, target_idx]
        if layer == 'GT':
            def feature_of_mlp(li):
                a, b = levels[li]
                return gt_feature_of_full(a, b)
        else:
            def feature_of_mlp(li):
                a, b = levels[li]
                return feature_raw[a], feature_raw[b]
        mlp_out = M.mlp_fit_predict_many(levels, Ysub, feature_of_mlp, tag=tag)
        for k, ti in enumerate(target_idx):
            results['MLP'][ti] = mlp_out[k]

    # STACK (6-family, or 4-family if RF/GBM skipped): NNLS on inner OOF of the available families
    fam_order_full = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP']
    fam_order = [f for f in fam_order_full
                 if not (f in ('RF', 'GBM') and skip_rf_gbm) and not (f == 'MLP' and skip_mlp)]
    for ti in target_idx:
        a, b = levels[-1]
        y = Y[:, ti]
        oofs = [results[f][ti]['oof'] for f in fam_order]
        w, b0, fn = L.nnls_intercept_stack(y[a], oofs, intercept=False)
        preds = [results[f][ti]['pred'] for f in fam_order]
        pred = fn(preds)
        results['STACK'][ti] = dict(pred=pred, weights=w.tolist(), families=fam_order)

    elapsed = time.time() - t0
    return results, levels, elapsed


def save_results(results, ds, layer, fold_idx, target_idx, out_dir, elapsed, suffix=''):
    os.makedirs(out_dir, exist_ok=True)
    train, test = ds['outer_folds'][fold_idx]
    targets = [ds['targets'][i] for i in target_idx]
    payload = dict(dataset=ds['name'], layer=layer, fold=fold_idx, test_rows=test.tolist(),
                    targets=targets, target_idx=target_idx, elapsed_s=elapsed)
    arrs = {}
    for fam, d in results.items():
        if not d:
            continue
        preds = np.full((len(target_idx), len(test)), np.nan)
        inner_mse = np.full(len(target_idx), np.nan)
        extra = []
        for k, ti in enumerate(target_idx):
            r = d.get(ti)
            if r is None:
                continue
            preds[k, :] = r['pred']
            inner_mse[k] = r.get('inner_mse', np.nan)
            ex = {kk: vv for kk, vv in r.items() if kk not in ('pred', 'oof')}
            extra.append(ex)
        arrs[f'{fam}_pred'] = preds
        arrs[f'{fam}_inner_mse'] = inner_mse
        payload[f'{fam}_extra'] = extra
    stem = f'{ds["name"]}_{layer}_fold{fold_idx}{suffix}'
    np.savez_compressed(os.path.join(out_dir, f'{stem}.npz.tmp.npz'), **arrs)
    os.replace(os.path.join(out_dir, f'{stem}.npz.tmp.npz'), os.path.join(out_dir, f'{stem}.npz'))
    with open(os.path.join(out_dir, f'{stem}.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--layer', required=True, choices=['G', 'T', 'GT'])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ipk_folds_dir', default=None)
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--targets', default='all')
    ap.add_argument('--skip_mlp', action='store_true')
    ap.add_argument('--skip_rf_gbm', action='store_true')
    ap.add_argument('--out_suffix', default='')
    args = ap.parse_args()

    ds = get_dataset(args.dataset, ipk_folds_dir=args.ipk_folds_dir, data_dir=args.data_dir)
    if args.layer == 'T' and not ds['has_T']:
        print(json.dumps(dict(skipped=True, reason='no_T_layer', dataset=args.dataset)))
        return
    if args.layer == 'GT' and not (ds['has_T'] and ds['has_G']):
        print(json.dumps(dict(skipped=True, reason='no_GT_layer', dataset=args.dataset)))
        return
    nT_total = ds['Y'].shape[1]
    target_idx = list(range(nT_total)) if args.targets == 'all' else [int(x) for x in args.targets.split(',')]
    results, levels, elapsed = run_unit(ds, args.layer, args.fold, target_idx=target_idx,
                                         skip_mlp=args.skip_mlp, skip_rf_gbm=args.skip_rf_gbm, tag=args.fold)
    save_results(results, ds, args.layer, args.fold, target_idx, args.out, elapsed, suffix=args.out_suffix)
    print(json.dumps(dict(stage='fold_complete', dataset=args.dataset, layer=args.layer, fold=args.fold,
                           n_targets=len(target_idx), elapsed_s=elapsed)))


if __name__ == '__main__':
    main()
