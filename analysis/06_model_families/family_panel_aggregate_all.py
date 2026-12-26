"""family_gene_panel_aggregate_all.py -- run family_panel_aggregate.run() over every (dataset, layer) with data present,
save a consolidated, JSON-serialisable summary (point estimates + bootstrap CIs), on the server
(lightweight, single-process; intended for the login node or a 1-core lane slot).
Usage: python family_gene_panel_aggregate_all.py --data_dir DIR --result_dir DIR --out summary.json [--B 2000]
"""
import os
import sys
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import family_panel_aggregate as A

UNITS = [
    ('CUBIC_leaf', 'G'), ('CUBIC_leaf', 'T'), ('CUBIC_leaf', 'GT'),
    ('Rice210', 'G'), ('Rice210', 'T'), ('Rice210', 'GT'),
    ('HZAU_leaf', 'G'), ('HZAU_grain', 'G'),
    ('IPK_canola', 'G'), ('IPK_canola', 'T'), ('IPK_canola', 'GT'),
]


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--result_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--B', type=int, default=2000)
    args = ap.parse_args()

    summary = {}
    for ds, layer in UNITS:
        try:
            res = A.run(ds, layer, args.data_dir, args.result_dir, B=args.B)
        except Exception as e:
            summary[f'{ds}_{layer}'] = dict(error=str(e))
            print(f'{ds}_{layer}: ERROR {e}')
            continue
        if res is None:
            summary[f'{ds}_{layer}'] = dict(status='no_data')
            print(f'{ds}_{layer}: no data yet')
            continue
        est = res['estimands']
        out_rec = dict(
            n=res['n'], n_targets=res['n_targets'],
            n_folds_done=res['n_folds_done'], n_folds_total=res['n_folds_total'],
            median_r2=OutHelper.median_r2(est['r2_table']),
            diff_median=OutHelper.median_diff(est['diffs']),
            frac_best_beats_lin=est['frac_best_beats_lin'],
            stack_minus_best_median=float(np.nanmedian(est['stack_minus_best'])),
            optimism=est['optimism'],
            median_rho=est['median_rho'], frac_negative_rho=est['frac_negative_rho'],
            n_folds_for_rho=len(est['fold_spearman']),
            ci=res['ci'],
        )
        summary[f'{ds}_{layer}'] = out_rec
        print(f'{ds}_{layer}: done folds={res["n_folds_done"]}/{res["n_folds_total"]}')

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(clean(summary), f, ensure_ascii=False, indent=1)


class OutHelper:
    @staticmethod
    def median_r2(r2_table):
        return {fam: float(np.nanmedian(v)) for fam, v in r2_table.items()}

    @staticmethod
    def median_diff(diffs):
        return {fam: float(np.nanmedian(v)) for fam, v in diffs.items()}


if __name__ == '__main__':
    main()
