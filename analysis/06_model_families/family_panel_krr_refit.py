"""family_panel_krr_refit.py -- BUG B hotfix: rerun ONLY KRR (with the y-centering fix) for a
(dataset, layer, fold), merging the fixed KRR_pred/KRR_inner_mse/KRR_extra into a COPY of the
existing (pre-fix) result file. LIN/ENET/RF/GBM/MLP arrays are copied through unchanged (Bug A
does not affect these units -- verified: 0 training-fold columns cross the new SD floor). STACK is
left UNCHANGED too (still reflects the pre-fix KRR as one of its 6 NNLS inputs) -- see deviations.json
for why this was judged an acceptable, disclosed limitation rather than a full OOF-regenerating
rerun of every family.

Usage: python family_panel_krr_refit.py --dataset X --layer L --fold F --data_dir D \
         --old_dir OLD_OUT_DIR --out NEW_OUT_DIR [--targets all|0,1,2] [--out_suffix _c0]
"""
from __future__ import annotations
import os
import sys
import json
import glob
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
import family_panel_run as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--layer', required=True, choices=['G', 'T', 'GT'])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--ipk_folds_dir', default=None)
    ap.add_argument('--old_dir', required=True, help='directory holding the pre-fix result file(s) for this unit+fold')
    ap.add_argument('--out', required=True)
    ap.add_argument('--out_suffix', default='')
    args = ap.parse_args()

    ds = R.get_dataset(args.dataset, ipk_folds_dir=args.ipk_folds_dir, data_dir=args.data_dir)
    train, test = ds['outer_folds'][args.fold]
    levels = R.build_levels(train, test, args.fold)
    Y = ds['Y']

    stem = f'{ds["name"]}_{args.layer}_fold{args.fold}'
    old_jsons = sorted(glob.glob(os.path.join(args.old_dir, f'{stem}*.json')))
    if not old_jsons:
        raise FileNotFoundError(f'no pre-fix result file found for {stem} under {args.old_dir}')

    os.makedirs(args.out, exist_ok=True)
    t_total0 = time.time()
    for old_json_path in old_jsons:
        base = os.path.splitext(os.path.basename(old_json_path))[0]
        old_npz_path = os.path.join(args.old_dir, base + '.npz')
        with open(old_json_path, encoding='utf-8') as f:
            payload = json.load(f)
        old_npz = dict(np.load(old_npz_path))
        target_idx = payload['target_idx']

        if args.layer == 'GT':
            gt_feature_of_full = L.make_gt_feature_of(ds['G'], ds['X'])
            def feature_of(li):
                a, b = levels[li]
                return gt_feature_of_full(a, b)
        else:
            feature_raw = ds['G'] if args.layer == 'G' else ds['X']
            def feature_of(li):
                a, b = levels[li]
                return feature_raw[a], feature_raw[b]

        n_test = len(test)
        krr_preds = np.full((len(target_idx), n_test), np.nan)
        krr_inner_mse = np.full(len(target_idx), np.nan)
        krr_extra = []
        t0 = time.time()
        for k, ti in enumerate(target_idx):
            y = Y[:, ti]
            def lf(a, b, y=y):
                return y[a], y[b]
            res = M.krr_fit_predict(levels, lf, feature_of)
            krr_preds[k, :] = res['pred']
            krr_inner_mse[k] = res['inner_mse']
            krr_extra.append(dict(gamma=res['gamma'], alpha=res['alpha']))
        elapsed = time.time() - t0

        old_npz['KRR_pred'] = krr_preds
        old_npz['KRR_inner_mse'] = krr_inner_mse
        payload['KRR_extra'] = krr_extra
        payload['krr_refit_elapsed_s'] = elapsed
        payload['krr_refit_bugB_fix'] = True

        out_stem = base + args.out_suffix
        np.savez_compressed(os.path.join(args.out, f'{out_stem}.npz.tmp.npz'), **old_npz)
        os.replace(os.path.join(args.out, f'{out_stem}.npz.tmp.npz'), os.path.join(args.out, f'{out_stem}.npz'))
        with open(os.path.join(args.out, f'{out_stem}.json'), 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print(json.dumps(dict(stage='krr_refit_chunk_done', file=out_stem, n_targets=len(target_idx), elapsed_s=elapsed)))

    print(json.dumps(dict(stage='krr_refit_unit_done', dataset=args.dataset, layer=args.layer, fold=args.fold,
                           n_files=len(old_jsons), elapsed_s=time.time() - t_total0)))


if __name__ == '__main__':
    main()
