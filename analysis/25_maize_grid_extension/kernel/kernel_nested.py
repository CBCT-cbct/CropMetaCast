"""Nested 5 x 3 cross-validation of the maize kernel G models (GBLUP, RKHS, NNLS G stack) on the
stored random and relatedness partitions, for every grid configuration in one pass.

Usage (inside the analysis container):
  MAIZE_KERNEL_INPUTS=INPUTS MAIZE_KERNEL_OUT=OUT python kernel_nested.py --grids v1.1,v1.0 [--reference REF_PREDS]

Writes OUT/checkpoints/nested/<scheme>_<fold>.npz and, per configuration, OUT/<config>/preds/
<family>__<target>__<scheme>__<scale>.csv and ..._selections.csv (same layout as the stored predictions).
With --reference (a directory of stored v1.0 prediction and selection files), every v1.0 file is
compared with it (tolerance 1e-10) and the result is written to OUT/verify_nested.json.
"""
import argparse
from kernel_models import *


def fit_fold(d, scheme, k, plan):
    path = OUT / f'checkpoints/nested/{scheme}_{k}.npz'
    if path.exists():
        return
    part = read_parts('kernel', scheme)[k]; targets = d['targets'].tolist()
    base = part['train']; te = part['test']; tr = filter_outer(d['K'], base, te, scheme)
    inner = make_inner_positions(tr, part['inner'])
    Ytrain = []; Ytest = []
    for scale in ['L1', 'L0']:
        a, _ = labels(d, targets, tr, te, scale); _, b = labels(d, targets, base, te, scale)
        Ytrain.append(a); Ytest.append(b)
    Ytr = np.column_stack(Ytrain); Yte = np.column_stack(Ytest)
    log(f'{scheme} fold {k}: train {len(tr)} / {len(base)}, test {len(te)}')
    fits = fit_g_multi(d['K'], tr, te, Ytr, inner, plan, verbose=True)
    arrays = dict(train=tr, base_train=base, test=te, y_train=Ytr, y_test=Yte)
    for nm, fit in fits.items():
        stack, w, b = nnls_stack(fit['inner_oof'], fit['pred'], Ytr)
        key = nm.replace('.', '_')
        arrays.update({key + '__pred': fit['pred'], key + '__inner_oof': fit['inner_oof'], key + '__stack': stack,
                       key + '__weights': w, key + '__intercepts': b,
                       key + '__selections_json': np.array(json.dumps(clean_json(fit['selections'])))})
    safe_npz(path, **arrays)
    log(f'{scheme} fold {k} checkpoint saved')


def assemble(d, nm):
    key = nm.replace('.', '_')
    targets = d['targets'].tolist(); nt = len(targets)
    for scheme in SCHEMES:
        files = [dict(np.load(OUT / f'checkpoints/nested/{scheme}_{k}.npz', allow_pickle=False)) for k in range(5)]
        for si, scale in enumerate(['L1', 'L0']):
            for j, target in enumerate(targets):
                jj = si * nt + j
                for m, family in enumerate(['GBLUP', 'RKHS', 'G_stack']):
                    rows = []; sels = []
                    for k, z in enumerate(files):
                        pred = z[key + '__stack'][:, jj] if m == 2 else z[key + '__pred'][:, jj, m]
                        io = None if m == 2 else z[key + '__inner_oof'][:, jj, m]
                        rows.append(standard_rows(d['ids'], z['test'], z['train'], pred, io, z['y_test'][:, jj], z['y_train'][:, jj],
                                                  k, family, target, scheme, scale, 'kernel'))
                        if m < 2: sel = json.loads(str(z[key + '__selections_json']))[m][jj]
                        else: sel = dict(weights=z[key + '__weights'][jj].tolist(), intercept=float(z[key + '__intercepts'][jj]))
                        sels.append(dict(outer_fold=k, target=target, family=family, scheme=scheme, scale=scale,
                                         **{kk: (json.dumps(val) if isinstance(val, list) else val) for kk, val in sel.items() if kk != 'family'}))
                    csv(OUT / f'{nm}/preds/{family}__{slug(target)}__{scheme}__{scale}.csv', pd.concat(rows, ignore_index=True))
                    csv(OUT / f'{nm}/preds/{family}__{slug(target)}__{scheme}__{scale}__selections.csv', pd.DataFrame(sels))


def verify(d, nm, ref_dir, tol=1e-10):
    targets = d['targets'].tolist()
    worst = dict(pred=0.0, inner_mse=0.0, alpha_rel=0.0, h=0.0, weights=0.0)
    mism, files = [], 0
    for scheme in SCHEMES:
        for scale in ['L1', 'L0']:
            for target in targets:
                for family in ['GBLUP', 'RKHS', 'G_stack']:
                    stem = f'{family}__{slug(target)}__{scheme}__{scale}'
                    a = pd.read_csv(OUT / f'{nm}/preds/{stem}.csv'); b = pd.read_csv(Path(ref_dir) / f'{stem}.csv')
                    files += 1
                    if len(a) != len(b) or not (a.line.astype(str).values == b.line.astype(str).values).all():
                        mism.append(dict(file=stem, kind='rows')); continue
                    dp = float(np.nanmax(np.abs(a.pred.values - b.pred.values)))
                    worst['pred'] = max(worst['pred'], dp)
                    if not dp <= tol: mism.append(dict(file=stem, kind='pred', max_abs_diff=dp))
                    sa = pd.read_csv(OUT / f'{nm}/preds/{stem}__selections.csv'); sb = pd.read_csv(Path(ref_dir) / f'{stem}__selections.csv')
                    if family == 'G_stack':
                        dw = max(float(np.max(np.abs(np.array(json.loads(x)) - np.array(json.loads(y))))) for x, y in zip(sa.weights, sb.weights))
                        di = float(np.max(np.abs(sa.intercept.values - sb.intercept.values)))
                        worst['weights'] = max(worst['weights'], dw, di)
                        if not max(dw, di) <= tol: mism.append(dict(file=stem, kind='stack', max_abs_diff=max(dw, di)))
                    else:
                        dm = float(np.max(np.abs(sa.inner_mse.values - sb.inner_mse.values)))
                        da = float(np.max(np.abs(sa.alpha.values - sb.alpha.values) / sb.alpha.values))
                        dh = float(np.max(np.abs(sa.h.values - sb.h.values)))
                        worst['inner_mse'] = max(worst['inner_mse'], dm); worst['alpha_rel'] = max(worst['alpha_rel'], da)
                        worst['h'] = max(worst['h'], dh)
                        if not (dm <= tol and da <= tol and dh == 0):
                            mism.append(dict(file=stem, kind='selection', inner_mse=dm, alpha_rel=da, h=dh))
    out = dict(config=nm, reference=str(ref_dir), tolerance=tol, files=files, worst=worst, n_mismatches=len(mism),
               mismatches=mism[:2000], passed=len(mism) == 0)
    write_json(OUT / 'verify_nested.json', out)
    log(f'verify {nm}: files {files}, mismatches {len(mism)}, worst {worst}')
    return out


def verify_fold(d, nm, ref_dir, scheme, k, tol=1e-10):
    """Equivalence check of one outer fold of configuration nm against the stored prediction and
    selection files (rows of that fold only): outer-test and inner out-of-fold predictions, selected
    alpha and h, inner-CV MSE and NNLS stack weights and intercept, for every target and scale."""
    key = nm.replace('.', '_')
    z = dict(np.load(OUT / f'checkpoints/nested/{scheme}_{k}.npz', allow_pickle=False))
    targets = d['targets'].tolist(); nt = len(targets)
    sel_fold = json.loads(str(z[key + '__selections_json']))
    worst = dict(pred=0.0, inner_oof=0.0, inner_mse=0.0, alpha_rel=0.0, h=0.0, weights=0.0)
    mism, n = [], 0
    ids = np.asarray(d['ids']).astype(str)
    for si, scale in enumerate(['L1', 'L0']):
        for j, target in enumerate(targets):
            jj = si * nt + j
            for m, family in enumerate(['GBLUP', 'RKHS', 'G_stack']):
                stem = f'{family}__{slug(target)}__{scheme}__{scale}'
                b = pd.read_csv(Path(ref_dir) / f'{stem}.csv')
                b = b[b.outer_fold == k]
                n += 1
                for role, rows, vals in (('test', z['test'], z[key + '__stack'][:, jj] if m == 2 else z[key + '__pred'][:, jj, m]),
                                         ('inner_oof', z['train'], None if m == 2 else z[key + '__inner_oof'][:, jj, m])):
                    if vals is None:
                        continue
                    ref = b[b.role == role].set_index(b[b.role == role].line.astype(str)).pred
                    new = pd.Series(np.asarray(vals, float), index=ids[rows])
                    if len(ref) != len(new) or set(ref.index) != set(new.index):
                        mism.append(dict(file=stem, kind=f'{role}_rows')); continue
                    dp = float(np.nanmax(np.abs(new.values - ref.loc[new.index].values)))
                    kk = 'pred' if role == 'test' else 'inner_oof'
                    worst[kk] = max(worst[kk], dp)
                    if not dp <= tol:
                        mism.append(dict(file=stem, kind=role, max_abs_diff=dp))
                sb = pd.read_csv(Path(ref_dir) / f'{stem}__selections.csv')
                sb = sb[sb.outer_fold == k].iloc[0]
                if m == 2:
                    dw = float(np.max(np.abs(np.asarray(z[key + '__weights'][jj], float) - np.array(json.loads(sb.weights)))))
                    di = abs(float(z[key + '__intercepts'][jj]) - float(sb.intercept))
                    worst['weights'] = max(worst['weights'], dw, di)
                    if not max(dw, di) <= tol:
                        mism.append(dict(file=stem, kind='stack', max_abs_diff=max(dw, di)))
                else:
                    sa = sel_fold[m][jj]
                    dm = abs(float(sa['inner_mse']) - float(sb.inner_mse))
                    da = abs(float(sa['alpha']) - float(sb.alpha)) / float(sb.alpha)
                    dh = abs(float(sa['h']) - float(sb.h))
                    worst['inner_mse'] = max(worst['inner_mse'], dm); worst['alpha_rel'] = max(worst['alpha_rel'], da)
                    worst['h'] = max(worst['h'], dh)
                    if not (dm <= tol and da <= tol and dh == 0):
                        mism.append(dict(file=stem, kind='selection', inner_mse=dm, alpha_rel=da, h=dh))
    out = dict(config=nm, scheme=scheme, outer_fold=k, reference=str(ref_dir), tolerance=tol, checked=n,
               worst=worst, n_mismatches=len(mism), mismatches=mism[:2000], passed=len(mism) == 0)
    write_json(OUT / f'verify_nested_{scheme}_{k}.json', out)
    log(f'verify {nm} {scheme} fold {k}: checked {n}, mismatches {len(mism)}, worst {worst}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grids', default='v1.1,v1.0')
    ap.add_argument('--reference', default=None)
    ap.add_argument('--folds', default=None, help='scheme:fold list, e.g. random:0 (default: all)')
    a = ap.parse_args()
    plan = GridPlan(a.grids.split(','))
    write_json(OUT / 'grids.json', plan.describe())
    d = load_setup()
    jobs = [(s, k) for s in SCHEMES for k in range(5)]
    if a.folds:
        jobs = [(x.split(':')[0], int(x.split(':')[1])) for x in a.folds.split(',')]
    for scheme, k in jobs:
        fit_fold(d, scheme, k, plan)
        if a.reference and 'v1.0' in plan.names:
            verify_fold(d, 'v1.0', a.reference, scheme, k)
    if a.folds:
        return
    for nm in plan.names:
        assemble(d, nm)
    if a.reference and 'v1.0' in plan.names:
        verify(d, 'v1.0', a.reference)
    log('nested cross-validation complete for ' + ', '.join(plan.names))


if __name__ == '__main__':
    main()
