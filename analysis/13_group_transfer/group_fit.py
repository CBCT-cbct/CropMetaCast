"""Unchanged locked real-data batteries; resumable training-set checkpoints."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse, json, gzip, time, traceback, hashlib, threading
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from group_g2 import check_freeze, digest
from group_design import generate
from group_models import train_predict, BoundedKernelCache
from group_responses import ResponseBuilder,ResponseNA

ROOT=Path('/work');OUT=ROOT/'out';REAL=OUT/'real_fits';RIN=ROOT/'real_inputs';IN=ROOT/'inputs'
LAYERS=('G','T','GT','PC')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def clean(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    return v
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(clean(v),ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8');q.replace(p)
def check():
    check_freeze()
    for row in read(OUT/'stage10_code_manifest.json')['files']:assert digest(ROOT/row['name'])==row['sha256'],row
    for row in read(RIN/'manifest.json')['files']:assert digest(RIN/row['name'])==row['sha256'],row
    assert read(OUT/'gates/G2.json')['status']=='FAIL'
    assert not (OUT/'gates/R22_stop.json').exists()

def make_plan():
    path=REAL/'plan.json'
    if path.exists():return read(path)
    check();meta=read(RIN/'metadata.json');cohorts=[];alltasks=[]
    for dataset,D in meta['datasets'].items():
        K=np.load(OUT/(dataset+'_cluster_K.npy' if dataset=='canola' else dataset+'_reference_K.npy'))
        groups=np.asarray(D['groups']);grouped=defaultdict(list)
        for ti,t in enumerate(D['targets']):grouped[(tuple(t['eligible_rows']),t['name']=='AA_index')].append(ti)
        for ci,((eligible,_),indices) in enumerate(grouped.items()):
            modes=['primary']+(['sensitivity_D_SNP5'] if dataset=='canola' else [])
            for scope in modes:
                tag=f'{dataset}_c{ci:03d}_{scope}';designs=[];jobs=defaultdict(list)
                directions=[(direction,groups,'primary') for direction in D['directions']]
                if scope=='primary' and dataset in ('AMP','canola'):
                    aux='Mixed' if dataset=='AMP' else 'Swede';src='all other groups' if dataset=='AMP' else 'WOSR+SpOSR'
                    ag=groups.copy()
                    if dataset=='AMP':ag=np.where(groups==aux,aux,src)
                    else:ag=np.where(np.isin(groups,['WOSR','SpOSR']),src,groups)
                    if sum(ag[np.asarray(eligible)]==aux)>=5:directions.append((dict(source_group=src,target_group=aux),ag,'auxiliary'))
                for direction,cg,kind in directions:
                    ds=generate(D['ids'],cg,eligible,direction,dataset,K=K)
                    if scope=='sensitivity_D_SNP5':ds['records']=[r for r in ds['records'] if r['scheme'] in ('S0','S2')]
                    if kind=='auxiliary':ds['records']=[r for r in ds['records'] if r['scheme']=='S1']
                    ds['scope']=kind if scope=='primary' else scope
                    di=len(designs);designs.append(ds)
                    for ri,r in enumerate(ds['records']):jobs[(tuple(r['train']),r['inner_seed'])].append((di,ri))
                tasks=[]
                for ji,((train,inner),locations) in enumerate(jobs.items()):
                    ev=sorted(set(int(i) for di,ri in locations for i in designs[di]['records'][ri]['test']))
                    tid=f'{tag}_{ji:05d}';task=dict(id=tid,cohort=tag,train=list(train),inner_seed=inner,eval_rows=ev,locations=locations)
                    tasks.append(task);alltasks.append(dict(id=tid,cohort=tag,index=ji))
                cohort=dict(tag=tag,dataset=dataset,scope=scope,target_indices=indices,designs=designs,tasks=tasks)
                write(REAL/'plans'/f'{tag}.json',cohort);cohorts.append(dict(tag=tag,dataset=dataset,tasks=len(tasks)))
    plan=dict(created_utc=utc(),cohorts=cohorts,tasks=alltasks,total_fits=len(alltasks),scientific_model_code='frozen/group_models.py unchanged',no_outcome_metric_summary=True)
    write(path,plan);return plan

_BUNDLES={};_PLANS={}
def bundle(dataset):
    if dataset in _BUNDLES:return _BUNDLES[dataset]
    # One dataset per worker cache at a time, bounding all resident working data.
    _BUNDLES.clear();D=read(RIN/'metadata.json')['datasets'][dataset]
    arrays=D['arrays']
    def load(name,optional=False):
        if name not in arrays:return None
        path=RIN/arrays[name]
        if not path.exists():path=IN/arrays[name]
        return np.load(path,mmap_mode='r')
    G=load('G');T=load('T');Y=load('Y')
    builder=ResponseBuilder(dataset,Y,covariates=load('C'),aa_components=load('AA16'),target_names=[t['name'] for t in D['targets']])
    b=(D,G,T,builder,BoundedKernelCache(max_bytes=256*1024**2,max_entries=128));_BUNDLES[dataset]=b;return b
def fit_one(ref):
    tag=ref['cohort']
    if tag not in _PLANS:_PLANS[tag]=read(REAL/'plans'/f'{tag}.json')
    cohort=_PLANS[tag];task=cohort['tasks'][ref['index']];folder=REAL/'tasks'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    done=folder/'result.json'
    if done.exists():
        result=read(done);assert digest(folder/'predictions.npz')==result['sha256'];return dict(id=task['id'],elapsed=result['elapsed_seconds'],skipped=True)
    claim=folder/'claim.json'
    try:
        fd=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    except FileExistsError:
        old=read(claim)
        if old['job_id']!=os.environ.get('PBS_JOBID'):raise RuntimeError('Existing incomplete claim requires explicit engineering recovery: '+task['id'])
        raise RuntimeError('Duplicate ownership: '+task['id'])
    event=dict(event='fit_start',utc=utc(),pid=os.getpid(),job_id=os.environ.get('PBS_JOBID'),node=os.uname().nodename,task=task['id'],dataset=cohort['dataset'],scope=cohort['scope'],train=task['train'],evaluation=task['eval_rows'],inner_seed=task['inner_seed'])
    with os.fdopen(fd,'w',encoding='utf-8') as stream:json.dump(event,stream)
    write(folder/'first_fit.json',event);start=time.monotonic()
    try:
        D,G,T,builder,cache=bundle(cohort['dataset']);tr=np.asarray(task['train']);ev=np.asarray(task['eval_rows'])
        fn=builder.label_fn(cohort['target_indices'])
        fit=train_predict
        if cohort['scope']=='sensitivity_D_SNP5':
            from group_stage10_snp5 import train_predict_snp5
            fit=train_predict_snp5
        try:
            model=fit(G,T,tr,ev,dataset=cohort['dataset'],seed=task['inner_seed'],cache=cache,label_fn=fn)
            pred=np.stack([model[l] for l in LAYERS],axis=-1);reason=None
        except ResponseNA as ex:
            pred=np.full((len(ev),len(cohort['target_indices']),4),np.nan);reason=str(ex);model=dict(metadata=dict(NA_reason=reason),counts={})
        except ValueError as ex:
            genuine=('No genotype marker passes training MAF/call filters','No expression features','Degenerate centered training kernel','Degenerate feature energy','Degenerate training GRM','Degenerate median training GRM distance')
            if not any(s in str(ex) for s in genuine):raise
            pred=np.full((len(ev),len(cohort['target_indices']),4),np.nan);reason='failfit: '+str(ex);model=dict(metadata=dict(NA_reason=reason,classification='ENGINEERING_ERROR_TRUE_DEGENERACY'),counts={})
        np.savez_compressed(folder/'predictions.npz',predictions=pred,eval_rows=ev)
        with gzip.open(folder/'fit_metadata.json.gz','wt',encoding='utf-8') as stream:json.dump(clean(model['metadata']),stream,ensure_ascii=False)
        result=dict(status='COMPLETE',completed_utc=utc(),task=task['id'],elapsed_seconds=time.monotonic()-start,sha256=digest(folder/'predictions.npz'),counts=model['counts'],NA_reason=reason)
        write(done,result)
        return dict(id=task['id'],elapsed=result['elapsed_seconds'],skipped=False)
    except Exception:
        write(folder/'error.json',dict(utc=utc(),error=traceback.format_exc(),task=task['id']));raise

def assemble(plan):
    entries=[];ownership=[]
    meta=read(RIN/'metadata.json')
    for c in plan['cohorts']:
        cohort=read(REAL/'plans'/f'{c["tag"]}.json');D,G,T,builder,cache=bundle(cohort['dataset']);indices=cohort['target_indices']
        predictions=[];ys=[]
        for ds in cohort['designs']:
            p={};responses={'y':np.full((5,len(ds['target']),len(indices)),np.nan)}
            for r in ds['records']:
                key=r['scheme']+(f'_k{r["k"]}' if r['k'] else '')
                if key not in p:p[key]=np.full((5,ds['draw_counts'][r['scheme']],len(ds['target']),len(indices),4),np.nan)
                ykey='y_S0k' if r['scheme']=='S0k' else 'y'
                if ykey not in responses:responses[ykey]=np.full_like(responses['y'],np.nan)
                try:responses[ykey][r['repeat'],r['target_pos']]=builder.common(np.asarray(r['reference']),np.asarray(r['test']),indices)
                except ResponseNA:pass
            predictions.append(p);ys.append(responses)
        for task in cohort['tasks']:
            folder=REAL/'tasks'/task['id'];result=read(folder/'result.json');assert digest(folder/'predictions.npz')==result['sha256']
            assert len(list(folder.glob('result.json')))==1
            ownership.append(dict(task=task['id'],result_sha256=result['sha256'],claim=read(folder/'claim.json')))
            with np.load(folder/'predictions.npz') as z:output=z['predictions'];positions={int(v):i for i,v in enumerate(z['eval_rows'])}
            for di,ri in task['locations']:
                r=cohort['designs'][di]['records'][ri];key=r['scheme']+(f'_k{r["k"]}' if r['k'] else '')
                predictions[di][key][r['repeat'],r['draw'],r['target_pos']]=output[[positions[int(i)] for i in r['test']]]
        for di,ds in enumerate(cohort['designs']):
            missing={}
            if ds['scope']=='primary':
                if not ds['S0k_applicable']:missing['S0k']='Whole-cluster holdout leaves fewer than the fixed nstar training lines.'
                for k,ok in ds['applicable_k'].items():
                    if not ok:
                        for s in ('S3','S3L'):missing[f'{s}_k{k}']='k exceeds target-training size or fewer than 15 heldout lines in a fold.'
            for tj,index in enumerate(indices):
                target=D['targets'][index]['name'];name=f'{c["tag"]}_d{di}_t{tj}.npz';path=REAL/'predictions'/name;path.parent.mkdir(exist_ok=True)
                values={k:v[:,:,:,tj,:] for k,v in predictions[di].items()};values.update({k:v[:,:,tj] for k,v in ys[di].items()})
                np.savez_compressed(path,**values,target_ids=np.asarray([D['ids'][i] for i in ds['target']]),target_rows=np.asarray(ds['target']))
                # Layer checkpoints support resumption/review without altering the joint fixed fit.
                for scheme,value in values.items():
                    if not scheme.startswith('S'):continue
                    for li,layer in enumerate(LAYERS):
                        cp=REAL/'layer_checkpoints'/cohort['dataset']/f'd{di}'/scheme/layer;cp.mkdir(parents=True,exist_ok=True)
                        write(cp/(name+'.json'),dict(prediction_file=str(path.relative_to(OUT)),scheme=scheme,layer=layer,layer_index=li,sha256=digest(path),target=target,scope=ds['scope']))
                entries.append(dict(scope=ds['scope'],dataset=cohort['dataset'],direction=ds['direction'],target=target,path=str(path.relative_to(OUT)),layers=list(LAYERS),nstar=ds['nstar'],target_ids=[D['ids'][i] for i in ds['target']],scheme_y_keys={'S0k':'y_S0k'},inapplicable=missing,plan=str((REAL/'plans'/f'{c["tag"]}.json').relative_to(OUT)),design_index=di,target_index_in_cohort=tj))
    assert len(ownership)==plan['total_fits']
    assert len(list((REAL/'tasks').glob('*/result.json')))==plan['total_fits']
    write(OUT/'stage10_real_ownership_audit.json',dict(status='PASS',tasks=len(ownership),unique_tasks=len({r['task'] for r in ownership}),duplicates=0,missing=0,records=ownership))
    write(OUT/'stage10_prediction_manifest.json',dict(created_utc=utc(),entries=entries,bootstrap_B=10000,calibration='not calibrated: G2 failed',fitting_complete=True,all_fits_complete_before_any_real_metric_summary=True))

def run(workers):
    assert workers<=int(os.environ.get('LANE_NCPUS','0'))<=60
    check();REAL.mkdir(exist_ok=True);plan=make_plan();clock=time.monotonic();lock=threading.Lock();stop=threading.Event();completed=[]
    pending=[t for t in plan['tasks'] if not (REAL/'tasks'/t['id']/'result.json').exists()]
    # Prefer the primary fitted arms from the outset; in particular, a long
    # projection must never place secondary sensitivity before primary work.
    def priority(t):
        c=read(REAL/'plans'/f'{t["cohort"]}.json');task=c['tasks'][t['index']]
        primary=any(c['designs'][di]['scope']=='primary' and c['designs'][di]['records'][ri]['scheme'] in ('S0','S1','S2','S3','S3L') for di,ri in task['locations'])
        return 0 if primary else 1
    cohort_plans={c['tag']:read(REAL/'plans'/f'{c["tag"]}.json') for c in plan['cohorts']}
    def priority(t):
        c=cohort_plans[t['cohort']];task=c['tasks'][t['index']]
        return 0 if any(c['designs'][di]['scope']=='primary' and c['designs'][di]['records'][ri]['scheme'] in ('S0','S1','S2','S3','S3L') for di,ri in task['locations']) else 1
    pending.sort(key=priority)
    status=dict(status='RUNNING',stage='step3_real_fits',updated_utc=utc(),workers=workers,total_fits=plan['total_fits'],fits_completed=plan['total_fits']-len(pending),fits_started=plan['total_fits']-len(pending),job_id=os.environ.get('PBS_JOBID'),node=os.uname().nodename,errors=[],no_real_metrics_summarized=True,live_processes=[])
    def heartbeat():
        while not stop.wait(60):
            with lock:
                status.update(updated_utc=utc(),fits_started=len(list((REAL/'tasks').glob('*/first_fit.json'))),live_processes=[dict(pid=os.getpid(),role='real_fit_coordinator',job_id=os.environ.get('PBS_JOBID'))])
                write(OUT/'stage10_status.json',status)
    write(OUT/'stage10_status.json',status);thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(fit_one,t) for t in pending]):
                r=fut.result();completed.append(r)
                with lock:
                    status['fits_completed']+=1;status['updated_utc']=utc()
                    if 'core_hours_projection' not in status and len(completed)>=max(1,int(np.ceil(.05*len(pending)))):
                        elapsed=time.monotonic()-clock;taskseconds=sum(x['elapsed'] for x in completed)
                        status['core_hours_projection']=dict(recorded_utc=utc(),fraction=len(completed)/len(pending),completed_for_projection=len(completed),total_pending=len(pending),actual_lane_cores=workers,projected_core_hours=taskseconds/len(completed)*len(pending)/3600,projected_wall_hours=elapsed/len(completed)*len(pending)/3600,primary_first_if_over48h=True,primary_priority_applied_from_start=True)
                    write(OUT/'stage10_status.json',status)
        status.update(stage='step3_assembling_predictions',updated_utc=utc());write(OUT/'stage10_status.json',status)
        assemble(plan)
        status.update(status='FITS_COMPLETE',stage='step3_complete_ready_for_descriptive_statistics',updated_utc=utc(),fits_started=plan['total_fits'],fits_completed=plan['total_fits'],live_processes=[]);write(OUT/'stage10_status.json',status)
    except Exception:
        status.update(status='ENGINEERING_ERROR',updated_utc=utc(),errors=[traceback.format_exc()]);write(OUT/'stage10_status.json',status);raise
    finally:stop.set();thread.join(timeout=1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=60);a=p.parse_args();run(a.workers)
