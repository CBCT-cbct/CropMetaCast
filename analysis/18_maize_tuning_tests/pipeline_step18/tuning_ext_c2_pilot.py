"""Prediction-only replay of every stored model in both locked pilot units."""
from pathlib import Path
import sys
import contextlib
import io
import numpy as np
from tuning_ext_common import load_paths,read_json,atomic_json,runtime,sha256,utc
from tuning_ext_data import load_cell,load_unit,validate_against_frozen_data,reproduce_loaded,equal

def main():
    cfg=load_paths(); runtime()
    manifest=read_json(Path(cfg['SRV18'])/'transfer/manifest.json')
    if manifest.get('status')!='PASS' or not manifest.get('originals_pinned') or manifest.get('metrics_exported') is not False:
        raise AssertionError('E3 blind transfer receipt required')
    if not manifest.get('inputs_signature_verified') or manifest.get('identity_script_hashes_verified') is not True:
        raise AssertionError('Locked input/source verification required')
    verification=dict(inputs_signature=manifest['inputs_signature_verified'],scripts=cfg['R12SCRIPTS'],script_cache={})
    from tuning_data import step12Data
    from tuning_postprocess import arguments
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        data=step12Data(cfg['R12PROJECT'],cfg['R12DATA'],cfg['R12DESIGN'],Path(cfg['SRV18'])/'cache/data')
    gate={'utc':utc(),'status':'RUNNING','comparison':'predictions and available selected components only','units':[],'tolerance':0.0,
          'errata':['E1_environment.md','E2_blinding_scope.md','E3_identity_sanitising.md'],
          'archive_sha256':read_json(Path(cfg['SRV18'])/'transfer/archive_digest.json')['archive_sha256'],
          'reproduction_script_hashes':{name:sha256(Path(__file__).with_name(name)) for name in
              ('tuning_ext_c2_pilot.py','tuning_ext_data.py','tuning_ext_stack.py','tuning_ext_common.py','tuning_ext_blind_fetch_server.py')}}
    for tissue,target in (('leaf','D-glucose'),('kernel','Sucrose')):
        root=Path(cfg['SRV18'])/'transfer/tuning_units'
        args=arguments(tissue,target,'random',0,'L1','pilot')
        loaded=load_cell(root,tissue,target,target,'random','L1',0,**verification)
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            validate_against_frozen_data(data,loaded,args)
        metadata,stored=load_unit(root/'pilot'/tissue/target/'random/L1/outer_00/Stack12',**verification)
        expected=dict(tissue=tissue,target=target,scheme='random',labels='L1',outer_fold=0,stage='pilot',family='Stack12')
        if any(metadata['unit'].get(k)!=v for k,v in expected.items()): raise AssertionError('Combination unit context mismatch')
        for key in ('core_train_rows','eval_rows','eval_ids','y_eval'): equal(stored[key],loaded['outer'][key],key)
        equal(stored['core_ids'],loaded['outer']['train_ids'],'combination core IDs')
        equal(stored['oof_y_eval'],loaded['truth'],'combination inner labels')
        try:
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                rerun=reproduce_loaded(data.rt,loaded,tissue,target,'L1')
        finally:
            # Locked fitting criteria never reach a persisted result, even if
            # reproduction stops before completing all models.
            loaded.pop('losses',None); loaded.pop('one_losses',None)
        if set(rerun)!=set(metadata['models']): raise AssertionError('Stored model set differs')
        record={'tissue':tissue,'target':target,'scheme':'random','labels':'L1','outer_fold':0,'models':[]}
        gate['units'].append(record)
        dest=Path(cfg['SRV18'])/'reproduced'/tissue; dest.mkdir(parents=True,exist_ok=True)
        outputs={}; selections={}
        for name,info in metadata['models'].items():
            actual=rerun[name]; prefix=info['prefix']; differences={}
            for field,suffix in (('outer_pred','pred'),('inner_oof','oof')):
                a,b=np.asarray(actual[field]),stored[prefix+'_'+suffix]
                if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all(): raise AssertionError('Prediction array invalid')
                differences[suffix]=float(np.max(np.abs(a-b)))
                outputs[prefix+'_'+suffix]=a
            selected=actual.get('selected_components',[actual['selected_component']] if 'selected_component' in actual else [])
            same=selected==info['selected_components']
            record['models'].append({'name':name,'max_abs_diff':differences,'selected_components_equal':same})
            allowed=('selected_components','selected_component','candidate_pool','forward_selection_order',
                     'method','penalty','excluded_components','fitted_meta_models','metadata')
            selections[name]={k:actual[k] for k in allowed if k in actual}
            if max(differences.values())>0 or not same:
                gate['status']='FAIL_STOP'; gate['failed_model']=name
                atomic_json(Path(cfg['OUT18'])/'gates/G1_c2_pilot.json',gate)
                print('C2_PILOT_FAIL_STOP',flush=True)
                return 2
        from tuning_ext_blind_fetch_server import sanitise_counted
        if sanitise_counted(selections)[1]: raise AssertionError('Forbidden fitting criteria in persistence output')
        np.savez_compressed(dest/'checkpoint.npz',**outputs)
        atomic_json(dest/'selected_configurations.json',selections)
    gate.update(status='PASS',max_abs_prediction_diff=0.0,weights_comparison='Not available in completion whitelist; selection detail files were not opened.',
                compared_model_count=sum(len(unit['models']) for unit in gate['units']),
                fingerprint_verification='E3 nonmetric fields, original JSON pins, checkpoint fingerprint/hash and current runtime source hashes',
                outer_performance_computed=False,fitting_criteria_persisted=False)
    atomic_json(Path(cfg['OUT18'])/'gates/G1_c2_pilot.json',gate)
    print('C2_PILOT_PASS_MAX_ABS_DIFF_0',flush=True)
    return 0

if __name__=='__main__': raise SystemExit(main())
