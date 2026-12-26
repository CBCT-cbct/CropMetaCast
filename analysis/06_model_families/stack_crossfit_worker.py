"""Counterfactual stack for the decomposition of the rerun: same six rerun components, except KRR is
refitted on UNCENTRED labels exactly as in the original code (family_panel_models.py before the
Bug B fix, artifact version b89c5217), then re-stacked with the same NNLS (no intercept).
  new STACK (centred KRR)  vs  cf STACK (uncentred KRR): effect of centring KRR, all else equal.
  cf STACK  vs  stored STACK: effect of everything else that differs in the rerun (ENET in 5 units).
In units whose other components reproduce, cf STACK must equal the stored STACK (validation).
Reads the rerun outputs out/<task>.npz, writes out_cf/<task>.npz."""
import os, sys, json, time, socket, traceback
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
sys.path.insert(0, '/work/scripts')
import family_panel_run as R
import family_panel_lib as L
from sklearn.kernel_ridge import KernelRidge

ROOT = '/work/stackfix_20261125'


def krr_uncentred(levels, lf, feature_of, grid_gamma_mult=(0.5, 1, 2), grid_alpha=(0.01, 0.1, 1, 10, 100)):
    """verbatim algorithm of krr_fit_predict before the Bug B fix (labels not centred)."""
    loss, count, combos, items = None, 0, None, []
    for li, (ai, bi) in enumerate(levels[:-1]):
        yai, ybi = lf(ai, bi)
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        Xai, Xbi = feature_of(li)
        Xai_s, Xbi_s = L.standardize(Xai, Xbi)
        p = Xai_s.shape[1]
        if combos is None:
            combos = [(gm / p, al) for gm in grid_gamma_mult for al in grid_alpha]
            loss = np.zeros(len(combos))
        preds = np.full((len(combos), len(bi)), np.nan)
        for ci, (gamma, al) in enumerate(combos):
            m = KernelRidge(kernel='rbf', gamma=gamma, alpha=al)
            m.fit(Xai_s[mai], yai[mai])
            preds[ci] = m.predict(Xbi_s)
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss)); gamma, al = combos[j]
    a, b = levels[-1]
    ya, yb = lf(a, b); ma = np.isfinite(ya)
    Xa, Xb = feature_of(len(levels) - 1)
    Xa_s, Xb_s = L.standardize(Xa, Xb)
    model = KernelRidge(kernel='rbf', gamma=gamma, alpha=al)
    model.fit(Xa_s[ma], ya[ma])
    pred_test = model.predict(Xb_s)
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return pred_test, oof


_DS = {}


def main():
    tasks = [l.split() for l in open(os.path.join(ROOT, 'tasks.tsv')) if l.strip()]
    outdir, claims = os.path.join(ROOT, 'out_cf'), os.path.join(ROOT, 'claims_cf')
    os.makedirs(outdir, exist_ok=True); os.makedirs(claims, exist_ok=True)
    for tid, ds_name, layer, fold, targets, enet in tasks:
        if os.path.exists(os.path.join(outdir, tid + '.npz')):
            continue
        try:
            fd = os.open(os.path.join(claims, tid), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        try:
            t0 = time.time(); fold = int(fold); targets = [int(x) for x in targets.split(',')]
            if ds_name not in _DS:
                _DS.clear(); _DS[ds_name] = R.get_dataset(ds_name, data_dir='/work/data')
            ds = _DS[ds_name]
            train, test = ds['outer_folds'][fold]
            levels = R.build_levels(train, test, fold)
            if layer == 'GT':
                gtf = L.make_gt_feature_of(ds['G'], ds['X'])
                feature_of = lambda li: gtf(*levels[li])
            else:
                Xr = ds['G'] if layer == 'G' else ds['X']
                feature_of = lambda li: (Xr[levels[li][0]], Xr[levels[li][1]])
            z = np.load(os.path.join(ROOT, 'out', tid + '.npz'))
            a = levels[-1][0]
            assert list(z['train_rows']) == list(a)
            fams = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP']
            cf_pred, cf_w, kp, ko = [], [], [], []
            for k, t in enumerate(targets):
                y = ds['Y'][:, t]
                lf = lambda aa, bb, y=y: (y[aa], y[bb])
                pt, oof = krr_uncentred(levels, lf, feature_of)
                oofs = [z[f + '_oof'][k] if f != 'KRR' else oof for f in fams]
                preds = [z[f + '_pred'][k] if f != 'KRR' else pt for f in fams]
                w, b0, fn = L.nnls_intercept_stack(y[a], oofs, intercept=False)
                cf_pred.append(fn(preds)); cf_w.append(w); kp.append(pt); ko.append(oof)
            np.savez_compressed(os.path.join(outdir, tid + '.tmp.npz'), cf_STACK_pred=np.vstack(cf_pred),
                                cf_STACK_weights=np.vstack(cf_w), KRRunc_pred=np.vstack(kp), KRRunc_oof=np.vstack(ko),
                                test_rows=z['test_rows'], target_idx=np.asarray(targets))
            os.replace(os.path.join(outdir, tid + '.tmp.npz'), os.path.join(outdir, tid + '.npz'))
            print(json.dumps(dict(msg='cf done', task=tid, secs=round(time.time() - t0, 1))), flush=True)
        except Exception:
            open(os.path.join(ROOT, 'failed_cf_' + tid + '.txt'), 'w').write(traceback.format_exc())


if __name__ == '__main__':
    main()
