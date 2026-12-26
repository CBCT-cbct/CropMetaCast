"""Blind checkpoint verification and explicit row/target alignment."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from tuning_ext_common import read_json, sha256

def equal(a,b,label):
    a,b=np.asarray(a),np.asarray(b)
    numeric=np.issubdtype(a.dtype,np.number) and np.issubdtype(b.dtype,np.number)
    if not np.array_equal(a,b,equal_nan=numeric): raise AssertionError('Alignment mismatch: '+label)

def positions(source,requested,*,exact=True):
    source,requested=np.asarray(source),np.asarray(requested)
    if source.ndim!=1 or requested.ndim!=1 or len(np.unique(source))!=len(source) or len(np.unique(requested))!=len(requested): raise AssertionError('Invalid row IDs')
    lookup={int(x):i for i,x in enumerate(source)}
    if any(int(x) not in lookup for x in requested) or (exact and len(source)!=len(requested)): raise AssertionError('Row sets disagree')
    return np.asarray([lookup[int(x)] for x in requested],int)

def load_unit(root, *, inputs_signature=None, scripts=None, script_cache=None):
    """Verify E3-sanitised provenance without reconstructing the raw identity.

    Sanitising deliberately changes canonical identity bytes. The original
    identity remains pinned by its sidecar; only surviving non-metric fields
    and the original checkpoint's fingerprint/hash establish agreement here.
    """
    from tuning_ext_blind_fetch_server import FIELDS, sanitise_counted
    root=Path(root); meta=read_json(root/'completion.json'); ident=read_json(root/'identity.json')
    if not isinstance(meta,dict) or not isinstance(ident,dict): raise AssertionError('Invalid unit metadata')
    if set(meta)-FIELDS or sanitise_counted(meta)[1] or sanitise_counted(ident)[1]:
        raise ValueError('Only E3-sanitised metadata may be loaded')
    for name in ('identity.json','completion.json'):
        pin=(root/(name+'.sha256')).read_text(encoding='ascii').split()
        if len(pin)!=2 or re.fullmatch(r'[0-9a-f]{64}',pin[0]) is None or pin[1]!=name:
            raise AssertionError('Invalid original JSON hash pin')
    if meta.get('status')!='complete' or ident['config'].get('debug_single_candidate'): raise AssertionError('Incomplete/debug unit')
    if meta['fingerprint']!=ident['fingerprint'] or meta['unit']!=ident['config']: raise AssertionError('Unit identity mismatch')
    for key in ('inputs_signature','script_hashes'):
        if key not in meta or key not in ident or meta[key]!=ident[key]:
            raise AssertionError('Unit provenance mismatch: '+key)
    if 'checkpoint_sha256' in ident and ident['checkpoint_sha256']!=meta['checkpoint_sha256']:
        raise AssertionError('Unit provenance mismatch: checkpoint_sha256')
    for key in ('fingerprint','checkpoint_sha256'):
        if not isinstance(meta[key],str) or re.fullmatch(r'[0-9a-f]{64}',meta[key]) is None:
            raise AssertionError('Invalid provenance digest: '+key)
    if inputs_signature is not None and ident['inputs_signature']!=inputs_signature:
        raise AssertionError('STOP: locked input signature mismatch')
    if not isinstance(ident['script_hashes'],dict): raise AssertionError('Invalid script hashes')
    if scripts is not None:
        scripts=Path(scripts).resolve(); script_cache={} if script_cache is None else script_cache
        for name,expected in ident['script_hashes'].items():
            source=(scripts/name).resolve()
            if not source.is_relative_to(scripts): raise AssertionError('STOP: source path escape')
            if name not in script_cache: script_cache[name]=sha256(source)
            if script_cache[name]!=expected: raise AssertionError('STOP: locked source checksum mismatch')
    path=root/'checkpoint.npz'
    if sha256(path)!=meta['checkpoint_sha256']: raise AssertionError('STOP: checkpoint checksum mismatch')
    with np.load(path,allow_pickle=False) as z: checkpoint={k:z[k] for k in z.files}
    fp=np.asarray(checkpoint['fingerprint'])
    if fp.size!=1 or str(fp.reshape(-1)[0])!=ident['fingerprint']: raise AssertionError('Checkpoint fingerprint mismatch')
    return meta,checkpoint

def target_vector(checkpoint,name,rows,target):
    targets=list(checkpoint['targets'].astype(str))
    if len(set(targets))!=len(targets) or target not in targets: raise AssertionError('Target mismatch')
    a=np.asarray(checkpoint[name],float)
    if a.ndim==2 and a.shape[1]==len(targets): return a[rows,targets.index(target)]
    if a.ndim==1 and len(targets)==1: return a[rows]
    raise AssertionError('Target array shape mismatch: '+name)

def align_checkpoints(checkpoints,target,reference='G1'):
    ref=checkpoints[reference]
    core=np.asarray(ref['core_train_rows']); ev=np.asarray(ref['eval_rows'])
    if np.intersect1d(core,ev).size: raise AssertionError('Outer rows overlap core')
    assignment=np.asarray(ref['inner_fold_index'],int)
    if assignment.shape!=core.shape or set(assignment.tolist())!=set(range(6)): raise AssertionError('Six meta folds required')
    truth=target_vector(ref,'oof_y_eval',np.arange(len(core)),target)
    outer=dict(core_train_rows=core,eval_rows=ev,train_ids=ref['core_train_ids'].astype(str),
               eval_ids=ref['eval_ids'].astype(str),y_eval=target_vector(ref,'y_eval',np.arange(len(ev)),target))
    folds=[(np.flatnonzero(assignment!=k),np.flatnonzero(assignment==k)) for k in range(6)]
    loaded=dict(outer=outer,truth=truth,folds=folds,main={},one={},checkpoints=checkpoints)
    for family,cp in checkpoints.items():
        cpos=positions(cp['core_train_rows'],core,exact=family!='T11')
        epos=positions(cp['eval_rows'],ev,exact=family!='T11')
        equal(cp['core_train_ids'][cpos].astype(str),outer['train_ids'],'core line IDs')
        equal(cp['eval_ids'][epos].astype(str),outer['eval_ids'],'evaluation line IDs')
        equal(cp['inner_fold_index'][cpos],assignment,'meta folds')
        equal(target_vector(cp,'y_eval',epos,target),outer['y_eval'],'outer L1 labels')
        for prefix,dest in (('',loaded['main']),('one_se_',loaded['one'])):
            equal(target_vector(cp,prefix+'oof_y_eval',cpos,target),truth,'inner L1 labels')
            value=dict(inner_oof=target_vector(cp,prefix+'oof',cpos,target),outer_pred=target_vector(cp,prefix+'pred',epos,target),
                       core_ids=outer['train_ids'],outer_ids=outer['eval_ids'],family=family)
            if not np.isfinite(value['inner_oof']).all() or not np.isfinite(value['outer_pred']).all(): raise AssertionError('Nonfinite predictions')
            dest[family]=value
    return loaded

def planned_families(tissue,target,labels):
    names=[f'G{i}' for i in range(1,12)]
    if tissue=='leaf': names += [f'T{i}' for i in range(1,12)]+['C1']
    if tissue=='kernel' and labels=='L2' and target in ('Linoleic acid','log2(Oleic/Linoleic)'): names+=['G12']
    return names

def load_cell(root,tissue,target,target_dir,scheme,labels,outer_fold,stage='pilot',**verification):
    base=Path(root)/stage/tissue
    checkpoints={}; metas={}
    for family in planned_families(tissue,target,labels):
        path=base/('multitask_leaf' if family=='T11' else target_dir)/scheme/labels/f'outer_{outer_fold:02d}'/family
        metas[family],checkpoints[family]=load_unit(path,**verification)
        expected=dict(tissue=tissue,target='__multitask_leaf__' if family=='T11' else target,scheme=scheme,labels=labels,outer_fold=outer_fold,stage=stage,family=family)
        if any(metas[family]['unit'].get(k)!=v for k,v in expected.items()): raise AssertionError('Requested unit context mismatch: '+family)
    loaded=align_checkpoints(checkpoints,target)
    loaded['metas']=metas
    return loaded

def validate_against_frozen_data(data,loaded,args):
    from tuning_postprocess import shared_fold,component_inner_loss
    outer,truth,folds=shared_fold(data,args)
    for key in ('core_train_rows','eval_rows','train_ids','eval_ids','y_eval'): equal(loaded['outer'][key],outer[key],key)
    equal(loaded['truth'],truth,'locked inner labels')
    for (a,b),(c,d) in zip(loaded['folds'],folds): equal(a,c,'meta training positions'); equal(b,d,'meta validation positions')
    # Auto selects using original component fitting criteria; these exist only in memory.
    for dest,name in (('main','losses'),('one','one_losses')):
        loaded[name]={family:component_inner_loss(data,args,family,value,truth,outer['core_train_rows']) for family,value in loaded[dest].items()}
    return loaded

def reproduce_loaded(rt,loaded,tissue,target,labels):
    from tuning_ext_stack import c2_predictions
    from tuning_combine import auto_predictions
    result={}
    for suffix,key,losskey in (('','main','losses'),('__oneSE','one','one_losses')):
        pools=[]
        if tissue=='leaf': pools.append(('Stack12_GT',[f'T{i}' for i in range(1,12)]+[f'G{i}' for i in range(1,12)]+['C1'],False,'AutoGT'))
        name='Stack12_G_leaf' if tissue=='leaf' else 'Stack12_G_kernel'
        auto='AutoG_leaf' if tissue=='leaf' else 'AutoG_kernel'
        pools.append((name,[f'G{i}' for i in range(1,12)],False,auto))
        if tissue=='kernel' and labels=='L2' and target in ('Linoleic acid','log2(Oleic/Linoleic)'):
            pools.append((name+'+AMPset',[f'G{i}' for i in range(1,13)],True,None))
        for name,families,amp,auto in pools:
            pool={f:loaded[key][f] for f in families}
            result[name+suffix]=c2_predictions(rt,pool,loaded['truth'],loaded['folds'],include_amp=amp,core_ids=loaded['outer']['train_ids'],outer_ids=loaded['outer']['eval_ids'])
            if auto is not None:
                raw=auto_predictions(pool,{f:loaded[losskey][f] for f in families})
                result[auto+suffix]={k:raw[k] for k in ('outer_pred','inner_oof','selected_component','candidate_pool') if k in raw}
                if 'outer_pred' not in result[auto+suffix]: result[auto+suffix]['outer_pred']=raw['pred']
                result[auto+suffix]['selected_components']=[raw['selected_component']]
                del raw
    return result
