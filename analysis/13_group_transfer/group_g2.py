"""Locked node003 G2 runner, full schemes with a mandatory 5% cost barrier."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import threading
import traceback
import numpy as np
from group_statistics import seed,contrast_bootstrap,holm,binomial_interval
from group_design import generate
from group_models import train_predict,BoundedKernelCache

ROOT=Path('/work');IN=ROOT/'inputs';OUT=ROOT/'out';FROZEN=ROOT/'frozen'
STATUS_LOCK=threading.RLock()
def utc():return datetime.now(timezone.utc).isoformat()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    if p==OUT/'status.json':
        with STATUS_LOCK:return _write(p,v)
    return _write(p,v)
def _write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');q.replace(p)
def read(p):return json.loads(p.read_text(encoding='utf-8'))

def check_freeze():
    f=read(FROZEN/'freeze_record.json')
    for r in f['protocol_files']:
        assert digest(FROZEN/r['name'])==r['pc_sha256']==r['server_sha256']
    for r in f['analysis_code']:
        assert digest(ROOT/r['name'])==r['sha256'],r['name']
    assert datetime.now(timezone.utc)>datetime.fromisoformat(f['frozen_server_utc'])
    return f

def setup():
    """Only label-independent candidate filtering, once after the freeze check."""
    check_freeze();meta=read(IN/'metadata.json')
    for dataset in ('AMP','canola'):
        path=OUT/(dataset+'_causal_candidates.npz')
        if path.exists():continue
        D=meta['datasets'][dataset];G=np.load(IN/D['arrays']['G'],mmap_mode='r');T=np.load(IN/D['arrays']['T'],mmap_mode='r')
        gkeep=np.load(OUT/(dataset+'_reference_markers.npy'))
        tkeep=np.zeros(T.shape[1],bool)
        for a in range(0,T.shape[1],2048):
            x=np.asarray(T[:,a:a+2048],float);keep=(x>0).mean(0)>=.5
            if dataset=='AMP':keep &= (x>=1).mean(0)>=.1
            z=np.log2(x+1);keep &= np.nanstd(z,axis=0)>1e-6
            if dataset=='AMP':keep &= (z>np.log1p(.1)).mean(0)>=.5
            tkeep[a:a+len(keep)]=keep
        assert gkeep.sum()>=500 and tkeep.sum()>=100
        np.savez_compressed(path,G=np.flatnonzero(gkeep),T=np.flatnonzero(tkeep))

def standardized_features(raw,reference=None):
    ref=raw if reference is None else reference
    mu=np.nanmean(ref,axis=0);sd=np.nanstd(np.where(np.isfinite(ref),ref,mu),axis=0)
    assert np.all(sd>1e-12)
    return (np.where(np.isfinite(raw),raw,mu)-mu)/sd

def scaled(v,variance,rows=None):
    values=v if rows is None else v[rows]
    sd=values.std();assert sd>1e-12
    return (v-values.mean())/sd*np.sqrt(variance)

def simulated(D,G,T,dataset,scenario,rep,target,eligible,candidates):
    rng=np.random.default_rng(seed(20261114,'G2',scenario,rep,dataset,'labels',target))
    feature_rng=np.random.default_rng(seed(20261114,'G2',scenario,rep,dataset,'causal_features'))
    gm=feature_rng.choice(candidates['G'],500,replace=False)
    gx=np.asarray(G[:,gm],float)
    gr=None
    if dataset=='AMP':gr=np.asarray(np.load(IN/'AMP_reference_G.npy',mmap_mode='r')[:,gm],float)
    X=standardized_features(gx,gr)
    n=G.shape[0];groups=np.asarray(D['groups'])
    if scenario=='a':
        tm=feature_rng.choice(candidates['T'],100,replace=False)
        tx=np.log2(np.asarray(T[:,tm],float)+1);TX=standardized_features(tx)
        g=scaled(X@rng.normal(size=500),.30);t=scaled(TX@rng.normal(size=100),.20)
        y=g+t+rng.normal(0,np.sqrt(.50),n)
        y=(y-y.mean())/y.std()
    else:
        tm=np.array([],int);shared=rng.normal(size=500);ga=rng.normal(size=500);gb=rng.normal(size=500)
        effects=[np.sqrt(.5)*shared+np.sqrt(.5)*ga,np.sqrt(.5)*shared+np.sqrt(.5)*gb]
        primary=[D['directions'][0]['source_group'],D['directions'][0]['target_group']]
        g=np.zeros(n)
        for group,effect in zip(primary,effects):
            rows=np.intersect1d(eligible,np.flatnonzero(groups==group))
            full=X@effect;g[rows]=scaled(full,.40,rows)[rows]
        y=g+rng.normal(0,np.sqrt(.60),n)
    return y,dict(markers=gm.tolist(),genes=tm.tolist(),seed=seed(20261114,'G2',scenario,rep,dataset,'labels',target))

def task(dataset,scenario,rep):
    start=time.monotonic();f=check_freeze();tag=f'{dataset}_{scenario}_{rep:03d}'
    folder=OUT/'G2'/tag;folder.mkdir(parents=True,exist_ok=True)
    done=folder/'result.json'
    if done.exists():return read(done)
    try:
        D=read(IN/'metadata.json')['datasets'][dataset]
        G=np.load(IN/D['arrays']['G'],mmap_mode='r');T=np.load(IN/D['arrays']['T'],mmap_mode='r')
        K=np.load(OUT/(dataset+'_cluster_K.npy' if dataset=='canola' else dataset+'_reference_K.npy'))
        candidates=np.load(OUT/(dataset+'_causal_candidates.npz'))
        primary={D['directions'][0]['source_group'],D['directions'][0]['target_group']}
        groups=np.asarray(D['groups']);cohorts=defaultdict(list)
        for t in D['targets']:
            eligible=tuple(i for i in t['eligible_rows'] if groups[i] in primary)
            cohorts[eligible].append(t)
        results=[];fit_count=0;logical=0;cache=BoundedKernelCache(max_bytes=1024**3,max_entries=256)
        allplanned=0
        for cohort_index,(eligible,targets) in enumerate(cohorts.items()):
            real=np.array(eligible,int);cg=groups.copy()
            if scenario=='a':
                rng=np.random.default_rng(seed(20261114,'G2','a',rep,dataset,'groups',sorted(D['ids'][i] for i in real)))
                cg[real]=rng.permutation(groups[real])
            Y=[];causal={}
            for t in targets:
                y,info=simulated(D,G,T,dataset,scenario,rep,t['name'],real,candidates);Y.append(y);causal[t['name']]=info
            Y=np.column_stack(Y)
            designs=[];pred={};jobs=defaultdict(list)
            for direction in D['directions']:
                ds=generate(D['ids'],cg,real,direction,dataset,base=20261114,prefix=('G2',scenario,rep),reduced=True,K=K)
                di=len(designs);designs.append(ds);p={}
                for r in ds['records']:
                    key=r['scheme']+(f'_k{r["k"]}' if r['k'] else '')
                    if key not in p:p[key]=np.full((5,ds['draw_counts'][r['scheme']],len(ds['target']),len(targets),4),np.nan)
                    jobs[(tuple(r['train']),r['inner_seed'])].append((di,key,r))
                pred[di]=p
            allplanned+=len(jobs)
            with gzip.open(folder/'fit_logs.jsonl.gz','at',encoding='utf-8') as log:
                for (training,innerseed),locations in jobs.items():
                    tr=np.asarray(training,int);ev=np.unique(np.concatenate([r['test'] for _,_,r in locations]))
                    event=dict(event='fit_start',utc=utc(),dataset=dataset,scenario=scenario,replicate=rep,
                        job_id=os.environ.get('PBS_JOBID'),pid=os.getpid(),freeze_utc=f['frozen_server_utc'],freeze_PC_utc=f['frozen_utc'],train=tr.tolist(),
                        test=ev.tolist(),targets=[t['name'] for t in targets],inner_seed=int(innerseed))
                    if not (folder/'first_fit.json').exists():write(folder/'first_fit.json',event)
                    log.write(json.dumps(event)+'\n');log.flush()
                    model=train_predict(G,T,tr,ev,Y,dataset=dataset,seed=innerseed,cache=cache)
                    output=np.stack([model[l] for l in ('G','T','GT','PC')],axis=-1)
                    position={int(i):j for j,i in enumerate(ev)}
                    for di,key,r in locations:
                        pos=[position[int(i)] for i in r['test']]
                        pred[di][key][r['repeat'],r['draw'],r['target_pos']]=output[pos]
                    fit_count+=1;logical+=model['counts']['layer_refits']+model['counts']['meta_fits']
                    log.write(json.dumps(dict(event='fit_complete',utc=utc(),counts=model['counts'],metadata=model['metadata']))+'\n');log.flush()
                    write(folder/'progress.json',dict(updated_utc=utc(),pid=os.getpid(),dataset=dataset,scenario=scenario,replicate=rep,
                        unique_fits_completed=fit_count,logical_refits_completed=logical,elapsed_seconds=time.monotonic()-start,
                        planned_this_cohort=len(jobs),cache=cache.stats(),stage='G2_fitting_no_metric_summary'))
            for di,ds in enumerate(designs):
                # Full repeated/draw prediction tensors are retained, even for
                # schemes not tested by G2. No averaged-prediction ensemble.
                p=pred[di]
                np.savez_compressed(folder/f'predictions_{len(results)}.npz',**p,
                    y=Y[ds['target']],target_rows=ds['target'],names=np.array([t['name'] for t in targets]))
                for j,t in enumerate(targets):
                    a=p['S0'][:,:,:,j,:].reshape(-1,len(ds['target']),4)
                    b=p['S2'][:,:,:,j,:].reshape(-1,len(ds['target']),4)
                    rows=contrast_bootstrap(a,b,Y[ds['target'],j],2000,seed(20261114,'G2',scenario,rep,dataset,'bootstrap',ds['direction'],t['name']))
                    for row in rows:row.update(dataset=dataset,direction=ds['direction'],target=t['name'],nstar=ds['nstar'])
                    results.extend(rows)
            write(folder/f'causal_features_{cohort_index}.json',dict(causal_features=causal,groups=cg.tolist(),eligible_rows=list(eligible)))
        result=dict(status='COMPLETE',dataset=dataset,scenario=scenario,replicate=rep,completed_utc=utc(),
            elapsed_seconds=time.monotonic()-start,unique_fits=fit_count,logical_refits=logical,contrasts=results)
        write(done,result);return result
    except Exception:
        write(folder/'error.json',dict(utc=utc(),error=traceback.format_exc(),pid=os.getpid()))
        raise

def aggregate(results):
    families=defaultdict(list);detection=defaultdict(list)
    for dataset in ('AMP','canola'):
        for rep in range(200):
            a=next(r for r in results if r['dataset']==dataset and r['scenario']=='a' and r['replicate']==rep)
            fam=defaultdict(list)
            for row in a['contrasts']:fam[(row['contrast'],row['layer'])].append(row['p'])
            for key,ps in fam.items():families[(dataset,*key)].append(bool(np.any(holm(ps)<.05)))
            b=next(r for r in results if r['dataset']==dataset and r['scenario']=='b' and r['replicate']==rep)
            dirs=defaultdict(list)
            for row in b['contrasts']:
                if row['contrast']=='C1' and row['layer']=='G':dirs[row['direction']].append(row['estimate'])
            for direction,values in dirs.items():
                detection[(dataset,direction)].append(all(v is not None for v in values) and float(np.mean(values))<0)
    rows=[]
    for key,v in families.items():
        k=sum(v);n=len(v);rows.append(dict(dataset=key[0],contrast=key[1],layer=key[2],rejections=k,replicates=n,rate=k/n,ci95=binomial_interval(k,n),passed=k/n<=.10))
    det=[]
    for key,v in detection.items():
        k=sum(v);n=len(v);det.append(dict(dataset=key[0],direction=key[1],negative_replicates=k,replicates=n,rate=k/n,ci95=binomial_interval(k,n),passed=k/n>=.80))
    return dict(status='PASS' if all(r['passed'] for r in rows+det) else 'FAIL',created_utc=utc(),null_families=rows,group_specific_detection=det)

def run(workers):
    check_freeze()
    clock=OUT/'G2_run_clock.json'
    if not clock.exists():write(clock,dict(first_started_utc=utc(),workers=workers))
    prior=max(0.,(datetime.now(timezone.utc)-datetime.fromisoformat(read(clock)['first_started_utc'])).total_seconds())
    start=time.monotonic()-prior;setup();allresults=[]
    tasks=[(d,s,r) for r in range(200) for d in ('AMP','canola') for s in ('a','b')]
    status=dict(status='RUNNING',stage='G2',updated_utc=utc(),workers=workers,total_task_replicates=800,completed_task_replicates=0,
        real_fits_started=0,errors=[],live_processes=[dict(pid=os.getpid(),role='G2_coordinator')])
    write(OUT/'status.json',status)
    # The first 10 complete replicate indices (all panels and scenarios) form
    # the compulsory 5% barrier; no later task is submitted before its decision.
    halt=threading.Event()
    def heartbeat():
        while not halt.wait(60):
            progress=[]
            for path in (OUT/'G2').glob('*/progress.json'):
                try:progress.append(read(path))
                except (OSError,ValueError):pass
            # This is a separate progress receipt so concurrent coordinator
            # checkpoints never race while replacing the primary status file.
            write(OUT/'heartbeat.json',dict(updated_utc=utc(),coordinator_pid=os.getpid(),stage='G2',
                live_worker_progress=progress,elapsed_seconds=time.monotonic()-start,
                unique_fits_completed=sum(p['unique_fits_completed'] for p in progress),
                logical_refits_completed=sum(p['logical_refits_completed'] for p in progress)))
            with STATUS_LOCK:
                status.update(updated_utc=utc(),heartbeat_path='heartbeat.json',
                    counts_including_partial_tasks=dict(unique_fits=sum(p['unique_fits_completed'] for p in progress),
                        logical_refits=sum(p['logical_refits_completed'] for p in progress)),
                    live_processes=[dict(pid=os.getpid(),role='G2_coordinator')]+[
                        dict(pid=p['pid'],role='G2_worker',dataset=p['dataset'],scenario=p['scenario'],replicate=p['replicate'])
                        for p in progress if not (OUT/'G2'/f'{p["dataset"]}_{p["scenario"]}_{p["replicate"]:03d}'/'result.json').exists()])
                write(OUT/'status.json',status)
    threading.Thread(target=heartbeat,daemon=True).start()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for batch in (tasks[:40],tasks[40:]):
            futures={pool.submit(task,*args):args for args in batch}
            for future in as_completed(futures):
                try:result=future.result()
                except Exception:
                    for pending in futures:pending.cancel()
                    status.update(status='ERROR',stage='G2_engineering_error',updated_utc=utc(),errors=[traceback.format_exc()])
                    write(OUT/'status.json',status);halt.set();raise
                allresults.append(result)
                elapsed=time.monotonic()-start
                status.update(updated_utc=utc(),completed_task_replicates=len(allresults),
                    unique_fits_completed=sum(r['unique_fits'] for r in allresults),
                    logical_refits_completed=sum(r['logical_refits'] for r in allresults),elapsed_seconds=elapsed)
                write(OUT/'status.json',status)
            if len(allresults)==40:
                elapsed=time.monotonic()-start;projected=elapsed*20
                core_seconds=sum(r['elapsed_seconds'] for r in allresults)*20
                status.update(stage='G2_5_percent_cost_checkpoint',projected_wall_hours=projected/3600,
                    projected_core_hours=core_seconds/3600,projection=dict(completed=40,total=800,fraction=.05,elapsed_seconds=elapsed,
                        method='Measured wall time from persistent first launch through all panels/scenarios for replicate indices0..9 times20; fixed worker cap; restart downtime retained conservatively.'))
                write(OUT/'status.json',status);write(OUT/'G2_cost_projection.json',status['projection']|dict(projected_wall_hours=projected/3600,projected_core_hours=core_seconds/3600))
                if projected>72*3600:
                    stop=dict(status='STOP',reason_code='G2_PROJECTED_WALL_TIME_EXCEEDS_72_HOURS',created_utc=utc(),
                        projection=read(OUT/'G2_cost_projection.json'),gate_results=dict(G1='PASS',G2='INCOMPLETE_COST_STOP',G3='NOT_RUN'),
                        question_for_lead='Decide the binding cost limit before any further G2 replication or real-data fitting.',
                        completed_task_replicates=40,real_fits_started=0,procedure_or_seeds_changed=False)
                    write(OUT/'gates/R22_stop.json',stop);status.update(status='STOP',stage='G2_cost_stop',stop_file='gates/R22_stop.json',live_processes=[])
                    write(OUT/'status.json',status);halt.set();return
    halt.set();gate=aggregate(allresults);write(OUT/'gates/G2.json',gate)
    status.update(status=gate['status'],stage='G2_complete',updated_utc=utc(),gate_results=dict(G1='PASS',G2=gate['status'],G3='NOT_RUN'),live_processes=[])
    if gate['status']=='FAIL':
        write(OUT/'gates/R22_stop.json',dict(status='STOP',reason_code='G2_CALIBRATION_FAILED',created_utc=utc(),evidence='gates/G2.json',
            question_for_lead='G2 failed; no seeds or procedure may be changed to force a pass.',real_fits_started=0))
        status['status']='STOP'
    write(OUT/'status.json',status)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=16);x=a.parse_args()
    assert 1<=x.workers<=16 and x.workers<=int(os.environ.get('LANE_NCPUS','16'))
    run(x.workers)
