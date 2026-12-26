"""canola_production_aggregate.py -- assemble per-target accuracy tables, CV+ intervals and the
candidate-inclusion summary from the raw per-outer-split .pkl files written by canola_production_run.py.
"""
from __future__ import annotations
import os
import sys
import json
import pickle
import collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import canola_production_lib as L

RANDOM_SPLIT_NAMES = [f'random_rep{rep}_fold{fi}' for rep in (0, 1) for fi in range(5)]
GENETIC_SPLIT_NAMES = [f'genetic_fold{fi}' for fi in range(5)]


def load_splits(out_dir, names):
    out = {}
    for name in names:
        fp = os.path.join(out_dir, f'{name}.pkl')
        if os.path.exists(fp):
            with open(fp, 'rb') as f:
                out[name] = pickle.load(f)
    return out


def clustered_bootstrap_r2_r(y_true, y_pred, cluster_id, B=2000, seed=20261133, alpha=0.05):
    """Bootstrap by resampling CLUSTERS (lines) with replacement -- correct when a line
    contributes more than one row (e.g. one row per CV repeat)."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp, cl = y_true[m], y_pred[m], np.asarray(cluster_id)[m]
    uniq = np.unique(cl)
    n_clusters = len(uniq)
    if n_clusters < 5:
        return dict(R2=np.nan, R2_lo=np.nan, R2_hi=np.nan, r=np.nan, r_lo=np.nan, r_hi=np.nan, n=len(yt))
    r2_pt, r_pt = L.pooled_r2_r(yt, yp)
    rng = np.random.default_rng(seed)
    cluster_rows = {u: np.flatnonzero(cl == u) for u in uniq}
    r2b, rb = np.full(B, np.nan), np.full(B, np.nan)
    for i in range(B):
        chosen = rng.choice(uniq, size=n_clusters, replace=True)
        rows = np.concatenate([cluster_rows[u] for u in chosen])
        ytb, ypb = yt[rows], yp[rows]
        ss_tot = np.sum((ytb - ytb.mean()) ** 2)
        if ss_tot > 1e-12 and np.std(ytb) > 1e-12:
            r2b[i] = 1 - np.sum((ytb - ypb) ** 2) / ss_tot
            rb[i] = np.corrcoef(ytb, ypb)[0, 1]
    r2_lo, r2_hi = np.nanpercentile(r2b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    r_lo, r_hi = np.nanpercentile(rb, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(R2=r2_pt, R2_lo=float(r2_lo), R2_hi=float(r2_hi), r=r_pt, r_lo=float(r_lo), r_hi=float(r_hi), n=len(yt))


def assemble_target_row(target_idx, m_id, y_full, random_splits, genetic_splits, final_split):
    row = dict(target_idx=target_idx, target=m_id)

    # ---- random honest accuracy (pool 10 splits = 2 repeats x 5 folds; cluster bootstrap by line)
    preds, truths, lineids, foldlabels, selected = [], [], [], [], []
    for sname in RANDOM_SPLIT_NAMES:
        if sname not in random_splits:
            continue
        payload = random_splits[sname]
        test_idx = payload['test_idx']
        res = payload['results'].get(target_idx)
        if res is None or res.get('error') is not None:
            continue
        preds.append(res['pred'])
        truths.append(y_full[test_idx])
        lineids.append(test_idx)
        foldlabels.append(np.full(len(test_idx), sname))
        selected.append(res['best'])
    row['random_n_splits_available'] = len(preds)
    row['random_selected_families'] = selected
    if preds:
        pred_all = np.concatenate(preds)
        truth_all = np.concatenate(truths)
        line_all = np.concatenate(lineids)
        fold_all = np.concatenate(foldlabels)
        stats = clustered_bootstrap_r2_r(truth_all, pred_all, line_all)
        row.update({f'random_{k}': v for k, v in stats.items()})
        if len(RANDOM_SPLIT_NAMES) == len(preds):
            try:
                conf = L.cv_plus_calibrate(pred_all, truth_all, fold_all, level=0.9)
                row['random_conformal'] = conf
            except Exception as e:  # noqa: BLE001
                row['random_conformal_error'] = str(e)
    else:
        for k in ('R2', 'R2_lo', 'R2_hi', 'r', 'r_lo', 'r_hi'):
            row[f'random_{k}'] = np.nan

    # ---- genetic (kinship-cluster) 5-fold, once, harder reference
    preds_g, truths_g, selected_g = [], [], []
    for sname in GENETIC_SPLIT_NAMES:
        if sname not in genetic_splits:
            continue
        payload = genetic_splits[sname]
        test_idx = payload['test_idx']
        res = payload['results'].get(target_idx)
        if res is None or res.get('error') is not None:
            continue
        preds_g.append(res['pred'])
        truths_g.append(y_full[test_idx])
        selected_g.append(res['best'])
    row['genetic_n_splits_available'] = len(preds_g)
    row['genetic_selected_families'] = selected_g
    if preds_g:
        stats_g = L.bootstrap_r2_r_ci(np.concatenate(truths_g), np.concatenate(preds_g))
        row.update({f'genetic_{k}': v for k, v in stats_g.items()})
    else:
        for k in ('R2', 'R2_lo', 'R2_hi', 'r', 'r_lo', 'r_hi'):
            row[f'genetic_{k}'] = np.nan

    # ---- final production model
    if final_split is not None:
        res_f = final_split['results'].get(target_idx)
        if res_f is not None and res_f.get('error') is None:
            row['final_selected_family'] = res_f['best']
            row['final_inner_mse'] = res_f['inner_mse']
        else:
            row['final_selected_family'] = None
            row['final_error'] = res_f.get('error') if res_f else 'missing'
    all_sel = selected + selected_g
    row['selected_family_mode'] = (collections.Counter(all_sel).most_common(1)[0][0]
                                    if all_sel else None)
    row['selected_family_consistency'] = (collections.Counter(all_sel).most_common(1)[0][1] / len(all_sel)
                                           if all_sel else np.nan)
    return row


def build_accuracy_table(out_dir, meta, M):
    random_splits = load_splits(out_dir, RANDOM_SPLIT_NAMES)
    genetic_splits = load_splits(out_dir, GENETIC_SPLIT_NAMES)
    final_d = load_splits(out_dir, ['final'])
    final_split = final_d.get('final')
    rows = []
    for ti, mid in enumerate(meta['m_ids']):
        rows.append(assemble_target_row(ti, mid, M[:, ti], random_splits, genetic_splits, final_split))
    return rows, dict(random_splits_found=list(random_splits.keys()),
                       genetic_splits_found=list(genetic_splits.keys()),
                       final_found=final_split is not None)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--dest', required=True)
    args = ap.parse_args()
    with open(args.meta, encoding='utf-8') as f:
        meta = json.load(f)
    z = np.load(args.data)
    M = z['M'].astype(float)
    rows, status = build_accuracy_table(args.out_dir, meta, M)
    with open(args.dest, 'w', encoding='utf-8') as f:
        json.dump(dict(status=status, rows=rows), f, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(json.dumps(status))
