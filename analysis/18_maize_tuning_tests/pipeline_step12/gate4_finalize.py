"""Finalize G4 from complete-budget pilot artifacts without launching jobs.

Missing jobs/metadata remain pending; contradictory hashes or scopes fail.
Only a successful audit of every inventory pilot may promote G4 to passed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from g2_frozen import sha256
from tuning_data import step12Data, row_hash
from tuning_features import _id_hash
from tuning_statistics import write_json


class Pending(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def equal(a, b, message):
    if np.asarray(a).dtype.kind in 'OUS':
        assert np.array_equal(np.asarray(a).astype(str),np.asarray(b).astype(str)),message
    else:
        assert np.array_equal(np.asarray(a),np.asarray(b),equal_nan=True),message


def unit_fold(data, job, inner):
    if job['family']=='T11':
        return data.multitask_leaf_fold(job['scheme'],job['outer_fold'],inner)
    return data.fold(job['tissue'],job['target'],job['scheme'],job['outer_fold'],job['labels'],inner,
                     genotype_extended=job['tissue']=='leaf' and job['family'].startswith('G'))


def audit_features(meta, fold):
    assert meta['training_ids_sha256']==_id_hash(fold['train_ids'])
    assert meta['evaluation_ids_sha256']==_id_hash(fold['eval_ids'])
    assert meta['n_train']==len(fold['train_rows']) and meta['n_eval']==len(fold['eval_rows'])
    assert meta['fit_excludes_evaluation'] and meta['fit_excludes_outer_test']


def verify_bglr_input(dest,name,filename,expected,file_cache):
    """Verify raw inputs or lossless content-addressed archives without extraction."""
    original=dest/filename
    if original.is_file():
        assert sha256(original)==expected
        return
    receipt_path=dest/'storage_receipt.json'
    if not receipt_path.is_file(): raise Pending('BGLR input and storage receipt both absent: '+str(original))
    receipt=read(receipt_path)
    assert receipt['schema']=='step12_bglr_input_storage_v1'
    assert receipt['status'] in ('archives_verified','archived')
    assert receipt['input_manifest_sha256']==sha256(dest/'R_input_manifest.json')
    item=receipt['entries'][name]
    assert item['original_filename']==filename and item['compression']=='gzip'
    assert item['source_sha256']==item['verified_decompressed_sha256']==expected
    assert item['original_bytes']==item['verified_decompressed_bytes'] and item['original_bytes']>0
    archive=Path(item['archive_path'])
    if not archive.is_file() and item.get('archive_relative_to_work_dir'):
        archive=dest/item['archive_relative_to_work_dir']
    if not archive.is_file(): raise Pending('BGLR archived input unavailable: '+str(archive))
    stat=archive.stat()
    key='gzip:'+str(archive.resolve())+':'+expected+':'+item['compressed_sha256']+':'+str(stat.st_size)+':'+str(stat.st_mtime_ns)
    if key not in file_cache:
        assert stat.st_size==item['compressed_bytes']
        assert sha256(archive)==item['compressed_sha256']
        digest=hashlib.sha256();size=0
        with gzip.open(archive,'rb') as handle:
            for block in iter(lambda:handle.read(4*1024*1024),b''):
                digest.update(block);size+=len(block)
        assert digest.hexdigest()==expected and size==item['original_bytes'], 'BGLR archive differs from actual model input'
        file_cache[key]=dict(archive_path=str(archive),source_sha256=expected,original_bytes=size,
                             compressed_sha256=item['compressed_sha256'])


def audit_metadata(meta, fold, family, *, outer=False, selected=False, file_cache=None):
    """Compare recorded fitted row identities to independently reconstructed folds."""
    if 'features' in meta:
        if family=='C1':
            for kind in ('T','G'): audit_features(meta['features'][kind],fold)
            assert meta['feature_selection_source']==dict(T='T1',G='G1')
            assert set(meta['dependencies'])=={'T1','G1'}
        else:
            audit_features(meta['features'],fold)
        model=meta['model']
        count=model.get('n_train',model.get('n_training_rows_used',model.get('n_core_train')))
        if count is None:
            # These grid early-return branches omit a redundant model count.
            # Trial fit-row hash and actual FeatureBuilder ID/count records are
            # still mandatory; current source passes that exact train matrix.
            assert family in ('T2','T3','T5','G4'), 'Model training count is absent'
        else:
            assert count==len(fold['train_rows'])
        if 'mode' in model and outer:
            assert model['mode']=='outer_refit' and model['outer_test_labels_received'] is False
            assert model['evaluation_labels_used'] is False
        if family=='C1': assert model['evaluation_labels_received'] is False
        return
    if family not in ('G5','G11','G12'):
        raise Pending('No verifiable feature/model row metadata for '+family)
    equal(meta['fit_row_ids'],fold['train_ids'],'Special model fit IDs differ')
    equal(meta['evaluation_row_ids'],fold['eval_ids'],'Special model evaluation IDs differ')
    assert meta['evaluation_labels_received'] is False
    if family in ('G11','G12'):
        audit_features(meta['base_G1']['feature'],fold)
    if family=='G11':
        gwas=meta['gwas']
        equal(gwas['gwas_row_ids'],fold['train_ids'],'GWAS rows differ from actual finite fit rows')
        equal(gwas['design_row_ids'],fold['train_ids'],'GWAS design rows differ')
        equal(meta['lead_discovery_and_LD_rows'],fold['train_ids'],'LD/clumping rows differ')
        expected=hashlib.sha256(('\n'.join(sorted(map(str,fold['train_ids'])))+'\n').encode()).hexdigest()
        assert gwas['gwas_rows_sha256']==expected and gwas['evaluation_labels_received'] is False
        assert len(meta['selected_marker_indices'])<=meta['top']
        assert len(gwas['scan_array_sha256'])==4
    elif family=='G12':
        amp=meta['amp_set']
        source=Path(file_cache['_project'])/'reports/step11_20261025/kernel_loci/amp_gwas_leads.csv'
        source_key='amp_source:'+str(source)
        if source_key not in file_cache: file_cache[source_key]=sha256(source)
        assert amp['source_sha256']==file_cache[source_key] and amp['saved_prefix_covers_threshold']
        assert amp['frozen_250kb_set_reconstruction_passed']
        assert len(amp['selected_leads'])==amp['n_selected_leads']
        assert all(float(lead['p'])<amp['threshold'] for lead in amp['selected_leads'])
        if meta['weight']>0: assert meta['n_markers_retained']>0
    else:
        special_hash=hashlib.sha256(('\n'.join(map(str,fold['train_ids']))+'\n').encode()).hexdigest()
        assert meta['training_rows_sha256']==special_hash
        assert (meta['nIter'],meta['burnIn'],meta['thin'],meta['marker_stride'])==(20000,5000,5,2)
        dest=Path(meta['work_dir'])
        key=str(dest)
        if key not in file_cache:
            if not dest.is_dir(): raise Pending('BGLR audit directory unavailable: '+key)
            manifest=read(dest/'R_input_manifest.json')
            for field in ('fit_row_ids','evaluation_row_ids','training_rows_sha256','input_hashes','R_script_sha256'):
                assert manifest[field]==meta[field]
            for name,file in [('train','X_train.f64'),('evaluation','X_eval.f64'),('labels','training_labels.csv')]:
                if name=='labels': assert sha256(dest/file)==meta['input_hashes'][name]
                else: verify_bglr_input(dest,name,file,meta['input_hashes'][name],file_cache)
            assert sha256(Path(__file__).with_name('tuning_bglr.R'))==meta['R_script_sha256']
            labels=pd.read_csv(dest/'training_labels.csv',float_precision='round_trip').y.to_numpy()
            equal(labels,fold['y_train'],'BGLR on-disk training response differs')
            file_cache[key]=True
        diag=meta['diagnostics']
        converged=abs(float(diag['geweke_z']))<2 and float(diag['effective_size'])>200
        assert (str(diag['converged']).upper()=='TRUE')==converged
        assert str(diag['probIn_estimated']).upper()=='TRUE'
        if selected: assert converged, 'Selected BGLR fit failed predeclared convergence diagnostic'


def audit_model(data, job, root, complete, cp, identity, file_cache):
    from tuning_run_unit import source_hashes
    from tuning_postprocess import read_completed
    family=job['family']
    assert complete['script_hashes']==source_hashes(family), 'Incomplete/final script hash set mismatch'
    assert complete['counts_as_full_pilot'] and complete['tuning_budget_complete']
    assert complete['outer_test_labels_used_for_selection'] is False
    assert complete['one_se_independent_refit'] is True
    outer=unit_fold(data,job,None)
    for name in ('eval_rows','eval_ids','y_eval','train_rows','core_train_rows'):
        equal(cp[name],outer[name],'Checkpoint '+name+' differs')
    assert np.isfinite(cp['pred']).all() and np.isfinite(cp['oof']).all()
    attempt=Path(complete['attempt'])
    if not attempt.is_dir(): raise Pending('Pilot attempt audit directory absent')
    trials=[read(p) for p in sorted((attempt/'trials').glob('trial_*.json'))]
    assert len(trials)==complete['selected']['n_trials'] and trials
    folds=[unit_fold(data,job,k) for k in range(6)]
    fit_count=0
    for trial in trials:
        details=trial['fold_details']
        assert len(details)<=6
        if trial['state']=='COMPLETE': assert len(details)==6
        for index,detail in enumerate(details):
            f=folds[index]
            assert detail['fold']==index
            assert detail['fit_rows_sha256']==detail['feature_rows_sha256']==row_hash(f['train_rows'])
            assert detail['validation_rows_sha256']==row_hash(f['eval_rows'])
            assert detail['seed']==(20261028+job['unit_id']+trial['trial_id']*1009+index*9176)%(2**32)
            audit_metadata(detail['adapter_metadata'],f,family,file_cache=file_cache)
            fit_count+=1
    for name,params_key in [('selected_refit.json','params'),('one_se_refit.json','one_se_params')]:
        refit=read(attempt/name)
        assert len(refit['inner_details'])==6
        for index,detail in enumerate(refit['inner_details']):
            assert detail['fold']==index
            audit_metadata(detail['metadata'],folds[index],family,selected=True,file_cache=file_cache)
            fit_count+=1
        audit_metadata(refit['outer_metadata'],outer,family,outer=True,selected=True,file_cache=file_cache)
        fit_count+=1
        if family in ('T6','T7','T10','T11','G6','G7','G10'):
            selected_params=complete['selected'][params_key]
            chosen=[t for t in trials if t['state']=='COMPLETE' and t['params']==selected_params]
            assert chosen
            chosen=min(chosen,key=lambda t:(t['mean_inner_loss'],t['trial_id']))
            iterations=chosen['n_iter_best']
            assert len(iterations)==6 and all(v is not None for v in iterations)
            median=max(1,int(np.rint(np.median(iterations))))
            assert refit['outer_best_iteration']==median
            attempts=refit['outer_metadata']['model']['iteration_attempts']
            assert len(attempts)==1 and attempts[0]['mode']=='outer_refit' and attempts[0]['cap']==median
    if family in ('G11','G12','C1'):
        dependencies=identity['base_dependency']
        deps=dependencies if family=='C1' else {'G1':dependencies}
        for dep in deps.values():
            _,_,actual=read_completed(dep['root'],inputs_signature=identity['inputs_signature'])
            assert dep['fingerprint']==actual['fingerprint'] and dep['completion_sha256']==actual['completion_sha256']
        for meta in [read(attempt/'selected_refit.json')['outer_metadata'],read(attempt/'one_se_refit.json')['outer_metadata']]:
            if family=='C1': assert meta['dependencies']=={k:v['fingerprint'] for k,v in deps.items()}
            else: assert meta['base_G1']['dependency']==deps['G1']['fingerprint']
    return dict(trials=len(trials),actual_fit_records_checked=fit_count,
                source_hashes_match_final=True,checkpoint_rows_and_labels_match=True,
                selected_and_one_SE_refits_audited=True)


def audit_post(data,job,root,complete,cp,identity):
    from tuning_postprocess import _source_hashes,read_completed,shared_fold,arguments
    assert complete['script_hashes']==_source_hashes(job['operation'])
    outer,truth,inner=shared_fold(data,arguments(job['tissue'],job['target'],job['scheme'],job['outer_fold'],job['labels'],'pilot'))
    for name in ('eval_rows','eval_ids','y_eval','core_train_rows'): equal(cp[name],outer[name],'Postprocess '+name)
    equal(cp['oof_y_eval'],truth,'Postprocess inner label alignment differs')
    assert complete['outer_test_labels_used_for_selection'] is False
    for source in identity['dependencies']:
        dep,_,actual=read_completed(source['root'],inputs_signature=identity['inputs_signature'])
        for field in ('completion_sha256','fingerprint','checkpoint_sha256'): assert source[field]==actual[field]
    for name,model in complete['models'].items():
        selection=root/model['selection_relative']
        assert sha256(selection)==model['selection_sha256']
        details=read(selection)
        prefix=model['prefix']
        assert cp[prefix+'_pred'].shape==outer['y_eval'].shape and np.isfinite(cp[prefix+'_pred']).all()
        assert cp[prefix+'_oof'].shape==truth.shape and np.isfinite(cp[prefix+'_oof']).all()
        if job['operation']=='combine':
            meta=details['metadata']
            assert meta['outer_evaluation_labels_received'] is False
            assert set(model['selected_components']).issubset(model['candidate_pool'])
            amp='+AMPset' in name
            assert ('G12' in model['candidate_pool'])==amp
            if name.startswith('Stack12'):
                assert meta['shared_core_id_order_verified'] and meta['outer_predictions_used_only_after_selection']
                assert len(meta['scope_audit'])==6
                seen=[]
                for index,scope in enumerate(meta['scope_audit']):
                    train,validation=map(np.asarray,inner[index])
                    equal(scope['training_indices'],train,'Meta training positions differ')
                    equal(scope['validation_indices'],validation,'Meta validation positions differ')
                    equal(scope['actual_finite_label_fit_indices'],train,'Meta fit positions differ')
                    assert scope['fit_rows_sha256']==row_hash(train)
                    assert scope['validation_rows_sha256']==row_hash(validation)
                    assert not set(train)&set(validation)
                    seen.extend(validation.tolist())
                assert sorted(seen)==list(range(len(truth)))
        elif name=='G_stack_FE_oldgrid':
            scans=details['selections']['FE']['scans']
            assert len(scans)==7
            for index,scan in enumerate(scans):
                f=data.fold(job['tissue'],job['target'],job['scheme'],job['outer_fold'],inner_fold=index if index<6 else None)
                assert scan['fit_rows_sha256']==scan['gwas_rows_sha256']==row_hash(f['train_rows'])
                assert scan['threshold']==4.155e-6
    return dict(models=len(complete['models']),dependencies_checked=len(identity['dependencies']),
                source_hashes_match_final=True,checkpoint_rows_and_labels_match=True)


def _finalize(paths, inventory_path=None):
    from tuning_run_unit import verify_inputs,unit_directory,WaitingDependency
    from tuning_postprocess import read_completed,POST_FAMILIES
    out=Path(paths['out'])
    base_path=out/'gate4_result.json'
    base=read(base_path) if base_path.exists() else {}
    inventory_path=Path(inventory_path or out/'job_inventory.json')
    result=dict(gate='G4',status='pending',passed=False,base_audit_passed=base.get('base_audit_passed',False),
                audited=[],pending=[],failures=[],coverage='all pilot model/baseline/combine inventory jobs')
    if not result['base_audit_passed']:
        result['pending'].append(dict(reason='Required real-data base leakage audit has not passed'))
    for name,digest in base.get('script_hashes',{}).items():
        if sha256(Path(__file__).with_name(name))!=digest:
            result['failures'].append(dict(reason='Base G4 audit source changed',script=name))
    if not inventory_path.is_file():
        result['pending'].append(dict(reason='Pilot job inventory is not present',path=str(inventory_path)))
    else:
        inventory=read(inventory_path)
        assert inventory['schema']=='step12_job_inventory_v1'
        from tuning_schedule import inventory as expected_inventory,signature
        expected=expected_inventory()
        assert inventory['jobs']==expected['jobs'] and inventory['pilot_count']==expected['pilot_count'], 'Pilot inventory differs from complete deterministic plan'
        if 'fingerprint' in inventory: assert inventory['fingerprint']==signature(expected), 'Pilot inventory fingerprint differs'
        jobs=[j for j in inventory['jobs'] if j['pilot']]
        assert len(jobs)==inventory['pilot_count'] and jobs
        result['required_pilot_jobs']=len(jobs)
        result['inventory_sha256']=sha256(inventory_path)
        data=None;inputs=None;file_cache={'_project':str(paths['project'])};script_cache={}
        for job in jobs:
            args=SimpleNamespace(**{k:job[k] for k in ('tissue','target','scheme','labels','outer_fold','family')},stage='pilot',debug_single_candidate=False)
            root=unit_directory(paths,args,POST_FAMILIES.get(job['operation'],job['family']))
            try:
                if not (root/'completion.json').is_file(): raise Pending('Complete pilot artifact absent')
                if data is None:
                    inputs=verify_inputs(paths)
                    data=step12Data(paths['project'],paths['data'],paths['design'],paths['cache'])
                complete,cp,source=read_completed(root,inputs_signature=inputs['signature'],script_cache=script_cache)
                identity=read(root/'identity.json')
                for field in ('tissue','target','scheme','labels','outer_fold'):
                    assert complete['unit'][field]==job[field]
                assert complete['unit']['stage']=='pilot'
                if job['operation']=='model':
                    assert complete['unit']['family']==job['family'] and complete['unit']['unit_id']==job['unit_id']
                record=(audit_model(data,job,root,complete,cp,identity,file_cache) if job['operation']=='model' else
                        audit_post(data,job,root,complete,cp,identity))
                result['audited'].append(dict(key=job['key'],family=job['family'],operation=job['operation'],**record,source=source))
            except (Pending,WaitingDependency,FileNotFoundError,KeyError) as error:
                result['pending'].append(dict(key=job['key'],reason=repr(error),root=str(root)))
            except Exception as error:
                result['failures'].append(dict(key=job['key'],reason=repr(error),root=str(root)))
        result['bglr_input_archives_checked']=[value for key,value in file_cache.items() if key.startswith('gzip:')]
    if result['failures']: result['status']='failed'
    elif not result['pending']: result.update(status='passed',passed=True)
    result['script_sha256']=sha256(Path(__file__))
    write_json(out/'gate4_finalization.json',result)
    pending_status='base_passed_pending_full_unit_audits' if result['base_audit_passed'] else 'pending_base_audit'
    base.update(status=result['status'] if result['status']!='pending' else pending_status,
                passed=result['passed'],finalization_file=str(out/'gate4_finalization.json'),
                finalization_sha256=sha256(out/'gate4_finalization.json'),
                complete_pilot_audits_passed=result['passed'])
    write_json(base_path,base)
    return result


def finalize(paths, inventory_path=None):
    try:
        return _finalize(paths,inventory_path)
    except Exception as error:
        out=Path(paths['out'])
        out.mkdir(parents=True,exist_ok=True)
        try: base=read(out/'gate4_result.json')
        except Exception: base={}
        result=dict(gate='G4',status='failed',passed=False,base_audit_passed=base.get('base_audit_passed',False),
                    audited=[],pending=[],failures=[dict(reason=repr(error),scope='finalizer inventory/source preflight')],
                    script_sha256=sha256(Path(__file__)))
        write_json(out/'gate4_finalization.json',result)
        base.update(status='failed',passed=False,complete_pilot_audits_passed=False,
                    finalization_file=str(out/'gate4_finalization.json'),
                    finalization_sha256=sha256(out/'gate4_finalization.json'))
        write_json(out/'gate4_result.json',base)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',type=Path,required=True)
    parser.add_argument('--inventory',type=Path)
    args=parser.parse_args()
    from tuning_run_unit import load_paths
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1): result=finalize(load_paths(args.paths),args.inventory)
    print(json.dumps(dict(status=result['status'],passed=result['passed'],audited=len(result['audited']),
                         pending=len(result['pending']),failures=result['failures']),ensure_ascii=True))
    return 0 if result['passed'] else 2 if result['status']=='pending' else 1


if __name__=='__main__': raise SystemExit(main())
