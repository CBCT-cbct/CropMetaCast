"""Deployment selection and final fits of the maize kernel production models for every grid
configuration in one pass (selection on the five stored random folds over all lines, as in v1.0), and
final full-data fits for the primary configuration.

Usage (inside the analysis container):
  MAIZE_KERNEL_INPUTS=INPUTS MAIZE_KERNEL_OUT=OUT python kernel_deploy.py --grids v1.1,v1.0 \
      [--release-models DIR]   # stored v1.0 model.npz files, compared with the v1.0 selection
Requires OUT/<primary>/preds/G_stack__<target>__genetic__L1.csv (kernel_nested.py) for the
90% conformal radius. Writes OUT/<config>/deploy_selection.npz, OUT/<primary>/release_models/<target>/
model.npz and OUT/verify_deploy.json.
"""
import argparse
from kernel_models import *


def select_full_multi(d, targets, plan):
    n = len(d['ids']); nt = len(targets); nc = len(plan.configs); na = len(plan.g_alphas)
    allp = np.empty((nc, na, n, nt)); truth = np.empty((n, nt))
    for k, part in enumerate(read_parts('kernel', 'random')):
        chunk = OUT / f'checkpoints/deploy_select_fold{k}.npz'
        if chunk.exists():
            z = np.load(chunk); allp[:, :, part['test']] = z['pred']; truth[part['test']] = z['truth']; continue
        tr, te = part['train'], part['test']; Ytr, Yte = labels(d, targets, tr, te); predictions = []
        for family, h, (K, C) in g_kernels(d['K'], tr, te, plan.h_grid):
            predictions.append(ridge_multi(K, C, Ytr, plan.g_alphas))
        predictions = np.stack(predictions); allp[:, :, te] = predictions; truth[te] = Yte
        safe_npz(chunk, pred=predictions, truth=Yte, targets=np.array(targets)); log('Deployment selection fold ' + str(k) + ' saved')
    mse = np.nanmean((allp - truth[None, None, :, :]) ** 2, axis=2)
    out = {}
    for nm in plan.names:
        alphas = np.empty((nt, 2)); bandwidth = np.empty(nt); components = np.empty((n, nt, 2))
        for j in range(nt):
            for m, fam_cands in enumerate([[0], list(range(1, nc))]):
                best = select_best(mse, plan, nm, j, fam_cands)
                alphas[j, m] = plan.g_alphas[best[4]]; components[:, j, m] = allp[best[3], best[4], :, j]
                if m == 1: bandwidth[j] = plan.configs[best[3]][1]
        pred, w, b = nnls_stack(components, components, truth)
        sel = dict(targets=np.array(targets), alpha=alphas, h=bandwidth, weights=w, intercept=b, refit_oof=pred, refit_truth=truth)
        safe_npz(OUT / f'{nm}/deploy_selection.npz', **sel)
        out[nm] = sel
    return out


def final_fit(d, targets, selection, nm):
    target_y = all_labels(d, targets)
    K = np.asarray(d['K'], float)
    a = np.arange(len(K))
    diags = np.diag(K)
    distances = np.maximum(diags[:, None] + diags[None, :] - 2 * K, 0)
    np.fill_diagonal(distances, 0)
    distance_median = float(np.median(distances[np.triu_indices(len(K), 1)]))
    for j, target in enumerate(targets):
        y = target_y[:, j]
        components = []
        arrays = dict(train_rows=a, train_ids=d['ids'], y_train=y, alpha=selection['alpha'][j],
                      rkhs_h=selection['h'][j], stack_weights=selection['weights'][j],
                      stack_intercept=selection['intercept'][j], rkhs_median_distance=distance_median)
        for i, prefix in enumerate(('gblup', 'rkhs')):
            raw = K if i == 0 else np.exp(-selection['h'][j] * distances / distance_median)
            k, c, state = cc.center_trace(raw, raw)
            p, fit = cc.masked_ridge(k, c, y, [selection['alpha'][j, i]])
            components.append(p[0])
            arrays.update({prefix + '_center_mean': state.train_column_mean, prefix + '_center_grand': state.train_grand_mean,
                           prefix + '_trace_scale': state.trace_scale, prefix + '_label_mask': fit['mask'],
                           prefix + '_ridge_mean': fit['train_column_mean'], prefix + '_ridge_grand': fit['train_grand_mean'],
                           prefix + '_label_mean': fit['training_label_mean'], prefix + '_dual': fit['duals'][:, 0]})
        arrays['pred_in_sample'] = np.column_stack(components) @ selection['weights'][j] + selection['intercept'][j]
        genetic = pd.read_csv(OUT / f'{nm}/preds/G_stack__{slug(target)}__genetic__L1.csv')
        genetic = genetic[genetic.role == 'test']
        residual = (genetic.y_eval - genetic.pred).dropna().to_numpy(float)
        q = min(1, np.ceil((len(residual) + 1) * .9) / len(residual))
        arrays['conformal_radius90'] = np.quantile(np.abs(residual), q, method='higher')
        safe_npz(OUT / nm / 'release_models' / slug(target) / 'model.npz', **arrays)
    log('final fits saved for ' + nm)


def verify_release(selection, targets, release_dir, tol=1e-10):
    worst = dict(alpha_rel=0.0, h=0.0, weights=0.0, intercept=0.0)
    mism = []
    for j, target in enumerate(targets):
        z = np.load(Path(release_dir) / slug(target) / 'model.npz', allow_pickle=True)
        da = float(np.max(np.abs(np.asarray(z['alpha'], float) - selection['alpha'][j]) / np.asarray(z['alpha'], float)))
        dh = float(abs(float(z['rkhs_h']) - selection['h'][j]))
        dw = float(np.max(np.abs(np.asarray(z['stack_weights'], float) - selection['weights'][j])))
        di = float(abs(float(z['stack_intercept']) - selection['intercept'][j]))
        for kk, v in (('alpha_rel', da), ('h', dh), ('weights', dw), ('intercept', di)):
            worst[kk] = max(worst[kk], v)
        if not (da <= tol and dh == 0 and dw <= tol and di <= tol):
            mism.append(dict(target=target, alpha_rel=da, h=dh, weights=dw, intercept=di))
    out = dict(reference=str(release_dir), targets=len(targets), worst=worst, n_mismatches=len(mism), mismatches=mism, passed=not mism)
    write_json(OUT / 'verify_deploy.json', out)
    log(f'verify deployment v1.0: mismatches {len(mism)}, worst {worst}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grids', default='v1.1,v1.0')
    ap.add_argument('--release-models', default=None)
    a = ap.parse_args()
    plan = GridPlan(a.grids.split(','))
    d = load_setup()
    targets = json.loads((SETUP / 'deployment_targets.json').read_text())['targets']
    sels = select_full_multi(d, targets, plan)
    if a.release_models and 'v1.0' in plan.names:
        verify_release(sels['v1.0'], targets, a.release_models)
    final_fit(d, targets, sels[plan.names[0]], plan.names[0])
    write_json(OUT / f'{plan.names[0]}/COMPLETED.json', dict(grids=plan.describe(), release_targets=targets))


if __name__ == '__main__':
    main()
