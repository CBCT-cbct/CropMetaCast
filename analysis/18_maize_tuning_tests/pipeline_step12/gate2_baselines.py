"""G2: reproduce eight old-five-fold baseline prediction files without editing inputs.

Usage: python -B gate2_baselines.py --project PROJECT --data DATA --out OUT12
Outputs are restricted to OUT12/gate2 and OUT12/gate2_result.json. Existing
checkpoints are reused only when their locked source/data fingerprint matches.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not __import__('math').isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('maize_project'))
    parser.add_argument('--data', type=Path, default=Path('data/cubic'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--tissue', choices=['all', 'leaf', 'kernel'], default='all')
    parser.add_argument('--scheme', choices=['all', 'random', 'genetic'], default='all')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    import numpy as np
    import pandas as pd
    import scipy
    from threadpoolctl import threadpool_limits
    from g2_frozen import FrozenRuntime, sha256
    limiter = threadpool_limits(args.threads)
    out = (args.out or args.project/'reports/step12_20261028/run').resolve()
    directory = out/'gate2'
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('checkpoints', 'components', 'preds'):
        (directory/name).mkdir(exist_ok=True)

    def write_json(path, value):
        path = Path(path).resolve()
        assert path == out/'gate2_result.json' or directory == path.parent or directory in path.parents
        temp = path.with_name(path.name + '.tmp')
        temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        os.replace(temp, path)

    def log(message):
        text = f'[{datetime.now(timezone.utc).isoformat()}] {message}'
        print(text, flush=True)
        with (directory/'run.log').open('a', encoding='utf-8') as f:
            f.write(text+'\n')

    started = time.time()
    status = dict(gate='G2', status='running', passed=False, tolerance=1e-6,
                  expected_files=8, records=[], started_utc=datetime.now(timezone.utc).isoformat(),
                  environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
                  host=__import__('platform').node(), threads=args.threads,
                  script_hashes={name:sha256(Path(__file__).parent/name)
                                 for name in ('gate2_baselines.py', 'g2_frozen.py')})
    write_json(out/'gate2_result.json', status)
    try:
        rt = FrozenRuntime(args.project, args.data).build()
        manifest = rt.manifest()
        fingerprint = hashlib.sha256(json.dumps(clean(manifest), sort_keys=True).encode()).hexdigest()
        status['frozen_runtime_fingerprint'] = fingerprint
        write_json(directory/'frozen_sources_and_inputs.json', manifest)
        if args.check_only:
            status.update(status='ready_not_run', seconds=time.time()-started)
            write_json(out/'gate2_result.json', status)
            log('Locked definitions/data loaded; no model fits performed.')
            return 0

        def checkpoint(path, fit):
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    if str(z['fingerprint']) != fingerprint:
                        raise RuntimeError('Checkpoint fingerprint mismatch: '+str(path))
                    return {k:z[k] for k in z.files if k != 'fingerprint'}
            values = fit()
            tmp = path.with_name(path.stem+'.tmp.npz')
            np.savez_compressed(tmp, fingerprint=np.array(fingerprint), **values)
            os.replace(tmp, path)
            return values

        def compare(frame, reference, tissue, target, scheme, model):
            ref = rt.read_csv(reference)
            cur = frame[frame.role == 'test'].set_index('line').sort_index()
            ref = ref[ref.role == 'test'].set_index('line').sort_index()
            assert cur.index.is_unique and ref.index.is_unique
            same_ids = cur.index.equals(ref.index)
            fold_match = same_ids and np.array_equal(cur.outer_fold, ref.outer_fold)
            masks = same_ids and all(np.array_equal(np.isfinite(cur[c]), np.isfinite(ref[c])) for c in ('pred', 'y_eval'))
            dp = float(np.nanmax(np.abs(cur.pred.to_numpy()-ref.pred.to_numpy()))) if masks else float('inf')
            dy = float(np.nanmax(np.abs(cur.y_eval.to_numpy()-ref.y_eval.to_numpy()))) if masks else float('inf')
            row = dict(tissue=tissue, target=target, scheme=scheme, model=model,
                       frozen_runtime_fingerprint=fingerprint,
                       reference=str(reference), reference_sha256=sha256(reference), n=len(cur),
                       ids_match=same_ids, folds_match=fold_match, finite_masks_match=masks,
                       max_abs_diff=dp, labels_max_abs_diff=dy,
                       passed=bool(same_ids and fold_match and masks and dp <= 1e-6 and dy <= 1e-6))
            status['records'].append(row)
            write_json(directory/f'comparison_{tissue}_{target.replace(" ", "_")}_{scheme}.json', row)
            write_json(out/'gate2_result.json', status)
            log(f'{tissue} {target} {scheme}: max_prediction_diff={dp:.6g}, max_label_diff={dy:.6g}, passed={row["passed"]}')
            if not row['passed']:
                raise RuntimeError('G2 prediction reproduction failed; historical predictions unchanged')

        schemes = ('random', 'genetic') if args.scheme == 'all' else (args.scheme,)
        if args.tissue in ('all', 'leaf'):
            targets = ['D-glucose', 'Fructose']
            families = ['ridge_full_T', 'GE4_gblup_ext', 'GE5_rkhs_ext']
            for scheme in schemes:
                files = {}
                for family in families:
                    folds = []
                    for k in range(5):
                        path = directory/'checkpoints'/f'leaf_{family}_{scheme}_{k}.npz'
                        def fit_leaf(k=k, family=family, scheme=scheme):
                            tick = time.time()
                            fs = [(rt.r4.fold_data(t, scheme, k) if family == 'ridge_full_T' else
                                   rt.r4.extended_fold(t, scheme, k)) for t in targets]
                            f = fs[0]
                            Y = np.column_stack([v['y_train'] for v in fs])
                            if family == 'ridge_full_T':
                                configs, builder, alphas = (0,), rt.lc.t_kernels, rt.cc.ALPHAS
                                lab = lambda tr, te: rt.lc.label_matrix(tr, te, targets)
                            else:
                                configs = (0.,) if family == 'GE4_gblup_ext' else (.25, .5, 1., 2., 4.)
                                builder = lambda tr, te, cf: rt.lc.grm_kernels(rt.r4.grm_all()[1], tr, te, cf)
                                alphas, lab = rt.r4.FINE_ALPHAS, None
                            result = rt.lc.fit_nested(f['train'], f['test'], Y, f['inner'], builder,
                                                     configs, alphas, inner_label_fn=lab, tie='T' if lab else 'G')
                            log(f'leaf {family} {scheme} fold={k} completed in {time.time()-tick:.2f}s')
                            return dict(pred=result['pred'], oof=result['oof'], train=f['train'], test=f['test'],
                                        selections_json=np.array(json.dumps(clean(result['selections']))), seconds=np.array(time.time()-tick))
                        folds.append(checkpoint(path, fit_leaf))
                    for j, target in enumerate(targets):
                        rows=[]
                        for k, fold in enumerate(folds):
                            base=rt.r4.fold_data(target, scheme, k)
                            ids=rt.r4.cubic()['ids']
                            rows.append(pd.DataFrame(dict(line=ids[base['test']],outer_fold=k,role='test',
                                                         pred=fold['pred'][:,j],y_eval=base['y_test'])))
                            rows.append(pd.DataFrame(dict(line=ids[base['train']],outer_fold=k,role='inner_oof',
                                                         pred=fold['oof'][:len(base['train']),j],y_eval=base['y_train'])))
                        frame=pd.concat(rows,ignore_index=True).assign(family=family,target=target,scheme=scheme,scale='L1')
                        slug=rt.r4.CUBIC_NAME[target].replace(' ','_')
                        path=directory/'components'/f'{family}__{slug}__{scheme}__L1.csv'
                        frame.to_csv(path,index=False)
                        files[(family,target,scheme)]=path
                for target in targets:
                    frame, _, weights, _ = rt.stack.stack(files, families, target, scheme, 'Reduced_T_Gext')
                    slug=rt.r4.CUBIC_NAME[target].replace(' ','_')
                    filename=f'Reduced_T_Gext__{slug}__{scheme}__L1.csv'
                    frame.to_csv(directory/'preds'/filename,index=False)
                    weights.to_csv(directory/'preds'/filename.replace('.csv','__weights.csv'),index=False)
                    reference=args.project/'reports/step4_20261009/final/sensitivity'/filename
                    compare(frame,reference,'leaf',target,scheme,'Reduced_T_Gext')
        if args.tissue in ('all','kernel'):
            targets=['Linoleic acid','Methionine']
            for scheme in schemes:
                folds=[]
                for k,part in enumerate(rt.kernel_parts[scheme]):
                    path=directory/'checkpoints'/f'kernel_{scheme}_{k}.npz'
                    def fit_kernel(k=k,part=part,scheme=scheme):
                        tick=time.time()
                        base,test=part['train'],part['test']
                        train=rt.km.filter_outer(rt.kernel['K'],base,test,scheme)
                        inner=rt.km.make_inner_positions(train,part['inner'])
                        ytrain,_=rt.km.labels(rt.kernel,targets,train,test,'L1')
                        _,ytest=rt.km.labels(rt.kernel,targets,base,test,'L1')
                        result=rt.km.fit_g(rt.kernel['K'],train,test,ytrain,inner)
                        stack,weights,intercepts=rt.km.nnls_stack(result['inner_oof'],result['pred'],ytrain)
                        log(f'kernel {scheme} fold={k} completed in {time.time()-tick:.2f}s')
                        return dict(train=train,test=test,y_train=ytrain,y_test=ytest,stack=stack,
                                    pred=result['pred'],inner_oof=result['inner_oof'],weights=weights,intercepts=intercepts,
                                    selections_json=np.array(json.dumps(clean(result['selections']))),seconds=np.array(time.time()-tick))
                    folds.append(checkpoint(path,fit_kernel))
                for j,target in enumerate(targets):
                    frame=pd.concat([rt.km.standard_rows(rt.kernel['ids'],f['test'],f['train'],f['stack'][:,j],
                                    None,f['y_test'][:,j],f['y_train'][:,j],k,'G_stack',target,scheme,'L1','kernel')
                                    for k,f in enumerate(folds)],ignore_index=True)
                    filename=f'G_stack__{target.replace(" ","_")}__{scheme}__L1.csv'
                    frame.to_csv(directory/'preds'/filename,index=False)
                    reference=args.project/'reports/step11_20261025/multitrait/baseline_kernel/preds'/filename
                    compare(frame,reference,'kernel',target,scheme,'G_stack')
        # Gather independently completed tissue/scheme comparisons, if any.
        rows=[json.loads(path.read_text(encoding='utf-8')) for path in sorted(directory.glob('comparison_*.json'))]
        rows=[row for row in rows if row.get('frozen_runtime_fingerprint') == fingerprint]
        status['records']=rows
        status.update(passed=len(rows)==8 and all(v['passed'] for v in rows),seconds=time.time()-started)
        status['status']='passed' if status['passed'] else 'partial_passed'
        write_json(directory/'frozen_sources_and_inputs.json',rt.manifest())
        write_json(out/'gate2_result.json',status)
        log(f'G2 status={status["status"]}; {len(rows)}/8 comparisons.')
        return 0
    except Exception as error:
        status.update(status='failed',passed=False,error=repr(error),traceback=traceback.format_exc(),seconds=time.time()-started)
        write_json(out/'gate2_result.json',status)
        log(status['traceback'])
        return 1
    finally:
        limiter.restore_original_limits()


if __name__=='__main__':
    raise SystemExit(main())
