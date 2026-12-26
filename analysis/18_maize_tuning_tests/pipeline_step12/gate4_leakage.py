"""Real-data G4 prerequisites and perturbation tests before complete pilots.

Does not equate data-adapter assertions with a full-family fit audit. Complete
pilot records must additionally certify family-specific fit/GWAS/epoch scopes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np

from g2_frozen import sha256
from tuning_data import step12Data, LEAF_TARGETS, KERNEL_TARGETS, L2_TARGETS, assert_disjoint, row_hash
from tuning_features import FeatureBuilder, _id_hash
from tuning_statistics import write_json


def check_fold(fold):
    assert_disjoint(fold['train_rows'], fold['eval_rows'], fold['outer_test_rows'],
                    inner=fold['inner_fold'] is not None)
    assert np.isfinite(fold['y_train']).all() and np.isfinite(fold['y_eval']).all()
    assert len(fold['train_rows']) == len(fold['y_train'])
    assert len(fold['eval_rows']) == len(fold['y_eval'])


def all_l1_scopes(data):
    count, extension, multitask = 0, 0, 0
    for tissue, targets in [('leaf', LEAF_TARGETS), ('kernel', KERNEL_TARGETS)]:
        for scheme in ('random', 'genetic'):
            for target in targets:
                for outer in range(7):
                    outer_fold = data.fold(tissue, target, scheme, outer)
                    validation = []
                    for inner in [None, *range(6)]:
                        f = data.fold(tissue, target, scheme, outer, inner_fold=inner)
                        check_fold(f)
                        count += 1
                        if inner is not None:
                            validation.extend(f['eval_rows'].tolist())
                            assert set(f['train_rows']).issubset(outer_fold['train_rows'])
                        if tissue == 'leaf':
                            g = data.fold(tissue, target, scheme, outer, inner_fold=inner, genotype_extended=True)
                            check_fold(g)
                            assert np.array_equal(f['eval_rows'], g['eval_rows'])
                            assert np.array_equal(f['y_eval'], g['y_eval'])
                            assert np.array_equal(f['train_rows'], g['core_train_rows'])
                            extension += 1
                    assert len(set(validation)) == len(validation)
                    assert set(validation) == set(outer_fold['train_rows'])
                print(f'L1 scopes complete: {tissue} {scheme} {target}', flush=True)
            if tissue == 'leaf':
                for outer in range(7):
                    for inner in [None, *range(6)]:
                        f = data.multitask_leaf_fold(scheme, outer, inner)
                        separate = [data.fold('leaf', t, scheme, outer, inner_fold=inner) for t in LEAF_TARGETS]
                        assert np.array_equal(f['train_rows'], np.unique(np.concatenate([s['train_rows'] for s in separate])))
                        assert np.array_equal(f['eval_rows'], np.unique(np.concatenate([s['eval_rows'] for s in separate])))
                        assert np.isfinite(f['y_train']).any(1).all() and np.isfinite(f['y_eval']).any(1).all()
                        assert_disjoint(f['train_rows'], f['eval_rows'], f['outer_test_rows'], inner=inner is not None)
                        for j, s in enumerate(separate):
                            assert np.array_equal(f['y_train'][np.searchsorted(f['train_rows'],s['train_rows']),j],s['y_train'])
                            assert np.array_equal(f['y_eval'][np.searchsorted(f['eval_rows'],s['eval_rows']),j],s['y_eval'])
                        multitask += 1
    assert count == 14*2*7*7 and extension == 5*2*7*7 and multitask == 2*7*7
    return dict(passed=True, core_L1_scopes=count, extended_leaf_L1_scopes=extension,
                multitask_union_scopes=multitask, inner_validation_exactly_once=True,
                leaf_core_extended_evaluation_labels_identical=True)


def l2_scopes(data):
    rows = []
    for scheme in ('random', 'genetic'):
        for target in L2_TARGETS:
            for inner in (None, 0):
                l1 = data.fold('kernel',target,scheme,0,inner_fold=inner)
                l2 = data.fold('kernel',target,scheme,0,label='L2',inner_fold=inner)
                check_fold(l2)
                assert np.array_equal(l1['train_rows'], l2['train_rows'])
                assert np.array_equal(l1['eval_rows'], l2['eval_rows'])
                assert np.array_equal(l1['y_eval'], l2['y_eval'])
                rows.append(dict(target=target, scheme=scheme, outer_fold=0, inner_fold=inner,
                                 n_train=len(l2['train_rows']), evaluation_L1_identical=True,
                                 training_label_change_norm=float(np.linalg.norm(l2['y_train']-l1['y_train']))))
    return dict(passed=True, actual_L2_fits=len(rows), records=rows,
                remaining_scopes='Same indexed design and fit assertions; L2 numerical fits for other folds remain pilot/full-run audits')


def feature_perturbations(data):
    fold = data.fold('leaf','D-glucose','genetic',0,inner_fold=0)
    rows = []
    for kind, technical in [('T',False),('T',True),('G',False)]:
        if kind == 'T':
            train = data.T[fold['train_rows'], :4096]
            evaluation = data.T[fold['eval_rows'], :4096]
        else:
            train = data.G[fold['G_train_rows'], :4096]
            evaluation = data.G[fold['G_eval_rows'], :4096]
        args = dict(kind=kind,top_k=256,pca_components=12,
                    marginal_k=128 if kind=='G' else None,technical=technical,
                    technical_hook=data.technical_hook(fold) if technical else None)
        first, second = FeatureBuilder(**args), FeatureBuilder(**args)
        a = first.fit_transform(train,evaluation,fold['y_train'],fold['train_ids'],fold['eval_ids'],fold['outer_test_ids'])
        changed = np.asarray(evaluation,dtype=float).copy()*1000.+1e6
        changed[:,::17] = np.nan
        b = second.fit_transform(train,changed,fold['y_train'],fold['train_ids'],fold['eval_ids'],fold['outer_test_ids'])
        for field in ('columns_','mean_','scale_'):
            assert np.array_equal(getattr(first,field),getattr(second,field)), field
        assert np.array_equal(a.train,b.train)
        assert np.array_equal(first.pca_.components_,second.pca_.components_)
        assert np.array_equal(first.pca_.mean_,second.pca_.mean_)
        assert not np.array_equal(a.eval,b.eval)
        rejected = False
        overlap = fold['eval_ids'].copy()
        overlap[0] = fold['train_ids'][0]
        try:
            FeatureBuilder(**args).fit_transform(train,evaluation,fold['y_train'],fold['train_ids'],overlap,fold['outer_test_ids'])
        except AssertionError:
            rejected = True
        assert rejected, 'Overlapping fit/evaluation IDs were not rejected'
        rows.append(dict(kind=kind,technical=technical,supervised_marginal=kind=='G',
                         n_real_input_features=4096,n_train=len(train),n_eval=len(evaluation),
                         columns_scaler_PCA_and_training_output_unchanged=True,overlap_rejected=True))
    return dict(passed=True, records=rows, limited_feature_subset=True)


def label_perturbations(data):
    records = []
    for tissue,target in [('leaf','D-glucose'),('leaf','log2(Glc/Suc)'),
                          ('kernel','Linoleic acid'),('kernel','AA_index')]:
        for inner in (None,0):
            original = data.fold(tissue,target,'genetic',0,inner_fold=inner)
            saved_cache = data._fold_cache
            data._fold_cache = {}
            raw = data.leaf_raw[target] if tissue=='leaf' else data.rt.kernel['Y']
            replacement = raw.copy()
            heldout = np.union1d(original['eval_rows'],original['outer_test_rows'])
            if tissue=='leaf':
                replacement[heldout] += 1000.
                data.leaf_raw[target] = replacement
            else:
                compound = data.AA[0] if target=='AA_index' else target
                col = list(data.rt.kernel['compounds']).index(compound)
                replacement[heldout,col] += 1000.
                data.rt.kernel['Y'] = replacement
            try:
                perturbed = data.fold(tissue,target,'genetic',0,inner_fold=inner)
                assert np.array_equal(original['train_rows'],perturbed['train_rows'])
                assert np.array_equal(original['y_train'],perturbed['y_train'])
            finally:
                if tissue=='leaf': data.leaf_raw[target] = raw
                else: data.rt.kernel['Y'] = raw
                data._fold_cache = saved_cache
            records.append(dict(tissue=tissue,target=target,outer_fold=0,inner_fold=inner,
                                actual_training_labels_bitwise_unchanged=True,temporary_arrays_restored=True))
    original = data.multitask_leaf_fold('genetic',0,0)
    train_row,eval_row = int(original['train_rows'][0]),int(original['eval_rows'][0])
    raw,cache = data.leaf_raw[LEAF_TARGETS[0]],data._fold_cache
    changed = raw.copy()
    changed[[train_row,eval_row]] = np.nan
    data.leaf_raw[LEAF_TARGETS[0]],data._fold_cache = changed,{}
    try:
        altered = data.multitask_leaf_fold('genetic',0,0)
        assert train_row in altered['train_rows'] and eval_row in altered['eval_rows']
        assert np.isnan(altered['y_train'][np.searchsorted(altered['train_rows'],train_row),0])
        assert np.isnan(altered['y_eval'][np.searchsorted(altered['eval_rows'],eval_row),0])
    finally:
        data.leaf_raw[LEAF_TARGETS[0]],data._fold_cache = raw,cache
    return dict(passed=True,records=records,multitask_missing_target_rows_retained=True)


def audit_t1_completion(data, path):
    if path is None or not Path(path).is_file():
        return dict(status='deferred', reason='No T1 debug/full-unit completion supplied; pilot audit required')
    path = Path(path)
    complete = json.loads(path.read_text(encoding='utf-8'))
    assert complete['status'] == 'complete' and complete['unit']['family'] == 'T1'
    config = complete['unit']
    checkpoint = Path(complete['checkpoint'])
    assert sha256(checkpoint) == complete['checkpoint_sha256']
    with np.load(checkpoint, allow_pickle=False) as z:
        outer = data.fold(config['tissue'],config['target'],config['scheme'],config['outer_fold'])
        assert np.array_equal(z['eval_rows'],outer['eval_rows']) and np.array_equal(z['y_eval'],outer['y_eval'])
        assert np.array_equal(z['train_rows'],outer['train_rows'])
        assert np.isfinite(z['pred']).all() and np.isfinite(z['oof']).all()
    details = json.loads((Path(complete['attempt'])/'selected_refit.json').read_text(encoding='utf-8'))
    assert len(details['inner_details']) == 6
    for index in [*range(6),None]:
        f = data.fold(config['tissue'],config['target'],config['scheme'],config['outer_fold'],inner_fold=index)
        meta = details['outer_metadata'] if index is None else details['inner_details'][index]['metadata']
        feature,model = meta['features'],meta['model']
        assert feature['training_ids_sha256'] == _id_hash(f['train_ids'])
        assert feature['evaluation_ids_sha256'] == _id_hash(f['eval_ids'])
        assert feature['n_train'] == model['n_train'] == len(f['train_rows'])
    assert complete['outer_test_labels_used_for_selection'] is False
    return dict(status='passed', actual_model_fits_audited=7, completion=str(path),
                checkpoint_sha256=complete['checkpoint_sha256'],
                counts_as_full_pilot=complete['counts_as_full_pilot'],
                scope='six selected inner refits plus outer refit; hashes independently matched to actual rows')


def run(paths, t1_completion=None):
    out = Path(paths['out'])
    dest = out/'gate4'
    dest.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = dict(gate='G4',status='running',passed=False,base_audit_passed=False,
                  started_utc=datetime.now(timezone.utc).isoformat(),checks={},
                  deferred_full_unit_audits=['All evaluated families: complete-budget pilot completion, checkpoint and actual fit-row audit',
                      'Supervised GWAS/AMP/Bayes groups: actual fitted rows and all discovery scopes',
                      'MLP/trees: six inner-selected epochs/iterations and fixed outer refit, no outer early stopping',
                      'All units: runtime fit/evaluation assertions and source/input fingerprints'])
    write_json(out/'gate4_result.json',result)
    try:
        data = step12Data(paths['project'],paths['data'],paths['design'],paths['cache'])
        for name,check in [('all_L1_and_T11',all_l1_scopes),('L2_sampled_scopes',l2_scopes),
                           ('heldout_feature_perturbations',feature_perturbations),('heldout_label_perturbations',label_perturbations)]:
            result['checks'][name] = check(data)
            write_json(out/'gate4_result.json',result)
            print('G4 completed '+name,flush=True)
        result['checks']['T1_actual_fit_metadata'] = audit_t1_completion(data,t1_completion)
        result.update(status='base_passed_pending_full_unit_audits',base_audit_passed=True,
                      passed=False,seconds=time.monotonic()-started,
                      full_gate_rule='G4 passes only when these base checks and all required full-unit pilot audits pass')
        write_json(dest/'data_scope_audit.json',data.manifest())
        result['data_scope_audit_sha256'] = sha256(dest/'data_scope_audit.json')
    except Exception as error:
        result.update(status='failed',passed=False,base_audit_passed=False,error=repr(error),
                      traceback=traceback.format_exc(),seconds=time.monotonic()-started)
        raise
    finally:
        result['script_hashes'] = {name:sha256(Path(__file__).parent/name) for name in
                                   ('gate4_leakage.py','tuning_data.py','tuning_features.py','g2_frozen.py')}
        write_json(out/'gate4_result.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',type=Path)
    for name in ('project','data','design','cache','out'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--t1-completion',type=Path)
    args = parser.parse_args()
    paths = json.loads(args.paths.read_text(encoding='utf-8-sig')) if args.paths else {}
    for name in ('project','data','design','cache','out'):
        if getattr(args,name) is not None: paths[name] = getattr(args,name)
        if name not in paths: parser.error('Missing path: '+name)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        result = run(paths,args.t1_completion)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=True),flush=True)
    return 0 if result['base_audit_passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
