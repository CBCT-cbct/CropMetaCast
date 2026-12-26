"""Deterministic step12 task inventory and bounded single-thread scheduler.

The pilot stage is a complete-search subset with dependency closure, never a
reduced search. This launcher does not promote G5 or automatically bypass gates.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

LEAF = ['D-glucose','Fructose','D-malic acid','log2(Glc/Suc)','log2(Fru/Suc)']
KERNEL = ['Sucrose','Raffinose','Oleic acid','Linoleic acid','Palmitic acid',
          'log2(Oleic/Linoleic)','Lysine','Methionine','AA_index']
L2 = ['Oleic acid','Linoleic acid','log2(Oleic/Linoleic)']
GFAMILIES = ['G1','G1_grid'] + ['G'+str(i) for i in range(2,12)]

def now():
    return datetime.now(timezone.utc).isoformat()

def key(job):
    return '|'.join(str(job[k]) for k in ('operation','tissue','target','scheme','labels','outer_fold','family'))

def inventory():
    jobs=[]
    def add(operation,tissue,target,scheme,label,fold,family):
        job=dict(operation=operation,tissue=tissue,target=target,scheme=scheme,labels=label,
                 outer_fold=fold,family=family,unit_id=len(jobs),dependencies=[])
        job['key']=key(job); jobs.append(job)
    for tissue,targets in [('leaf',LEAF),('kernel',KERNEL)]:
        for target in targets:
            for scheme in ('random','genetic'):
                for label in (['L1','L2'] if tissue=='kernel' and target in L2 else ['L1']):
                    for fold in range(7):
                        families=(['T'+str(i) for i in range(1,11)] if tissue=='leaf' else []) + GFAMILIES
                        if tissue=='leaf': families+=['C1']
                        if tissue=='kernel' and target in ('Linoleic acid','log2(Oleic/Linoleic)'):
                            families+=['G12']
                        for family in families: add('model',tissue,target,scheme,label,fold,family)
                        if label=='L1': add('baseline',tissue,target,scheme,label,fold,'old_baseline')
                        add('combine',tissue,target,scheme,label,fold,'combinations')
    for scheme in ('random','genetic'):
        for fold in range(7): add('model','leaf','__multitask_leaf__',scheme,'L1',fold,'T11')
    lookup={j['key']:j for j in jobs}
    def dep(j,family,target=None):
        item=dict(j,operation='model',family=family,target=target or j['target'])
        return lookup[key(item)]['key']
    for j in jobs:
        if j['family'] in ('G11','G12'): j['dependencies']=[dep(j,'G1')]
        elif j['family']=='C1': j['dependencies']=[dep(j,'T1'),dep(j,'G1')]
        elif j['operation']=='combine':
            fams=['G'+str(i) for i in range(1,12)]
            if j['tissue']=='leaf': fams+=['T'+str(i) for i in range(1,11)]+['C1']
            elif j['labels']=='L2' and j['target'] in ('Linoleic acid','log2(Oleic/Linoleic)'): fams+=['G12']
            j['dependencies']=[dep(j,f) for f in fams]
            if j['tissue']=='leaf': j['dependencies']+=[dep(j,'T11','__multitask_leaf__')]
    assert len(lookup)==len(jobs)
    # At least one full unit of each applicable tissue/family plus an L2 AMP unit.
    pilot=set()
    for j in jobs:
        if j['scheme']!='random' or j['outer_fold']!=0: continue
        if ((j['tissue']=='leaf' and j['target'] in ('D-glucose','__multitask_leaf__')) or
            (j['tissue']=='kernel' and j['target']=='Sucrose') or
            (j['tissue']=='kernel' and j['target']=='Linoleic acid' and j['labels']=='L2' and j['family']=='G12') or
            (j['tissue']=='kernel' and j['target']=='log2(Oleic/Linoleic)' and j['operation']=='baseline')):
            pilot.add(j['key'])
    while True:
        expanded=pilot|{d for k in pilot for d in lookup[k]['dependencies']}
        if expanded==pilot: break
        pilot=expanded
    for j in jobs: j['pilot']=j['key'] in pilot
    return dict(schema='step12_job_inventory_v1',seed=20261028,jobs=jobs,
                counts=dict(Counter(j['operation'] for j in jobs)),pilot_count=len(pilot),
                G13=dict(status='not_evaluated',reason='PlantCaduceus annotation table absent'),
                pilot_rule='complete searches; one per tissue/family, L2 G12 with G1 dependency, baseline FE; dependency closure',
                seed_rule='20261028 + stable unit_id shared by pilot and full',
                note='Full search is not launched until all G1-G5 pass. G1_grid is a control, not an extra stacking component.')

def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def atomic(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)

def allocated_cpus():
    count=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    path=Path('/sys/fs/cgroup/cpu.max')
    if path.exists():
        quota,period=path.read_text().split()
        if quota!='max': count=min(count,int(quota)//int(period))
    return max(1,count)

def memory_ready():
    root=Path('/sys/fs/cgroup')
    if (root/'memory.max').exists():
        limit=(root/'memory.max').read_text().strip()
        if limit!='max': return int((root/'memory.current').read_text())<.85*int(limit)
    return True

def runtime_ready(job,paths):
    if job['family']!='G5': return True
    marker=paths.get('r_ready')
    executable = str(paths.get('rscript', 'Rscript'))
    return Path(marker).is_file() if marker else (Path(executable).is_file() or shutil.which(executable) is not None)


def worker_count(requested=None, available=None):
    available = allocated_cpus() if available is None else int(available)
    if available < 1 or (requested is not None and requested < 1):
        raise ValueError('CPU allocation and requested worker count must be positive')
    capacity = max(1, available - 2)
    return min(capacity, requested) if requested is not None else capacity


def validate_inventory(manifest):
    """Check full and pilot dependency closure and acyclicity before launching."""
    jobs = manifest['jobs']
    lookup = {j['key']: j for j in jobs}
    if len(lookup) != len(jobs) or len({j['unit_id'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate task key or unit ID')
    pilot = {j['key'] for j in jobs if j['pilot']}
    for job in jobs:
        deps = set(job['dependencies'])
        if not deps.issubset(lookup) or job['key'] in deps:
            raise ValueError('Missing or self-referential dependency: ' + job['key'])
        if job['pilot'] and not deps.issubset(pilot):
            raise ValueError('Pilot dependency closure is incomplete: ' + job['key'])
    resolved = set()
    while len(resolved) < len(jobs):
        ready = {key for key, job in lookup.items() if key not in resolved and set(job['dependencies']).issubset(resolved)}
        if not ready:
            raise ValueError('Task dependency graph has a cycle')
        resolved.update(ready)
    return dict(total=len(jobs), pilot=len(pilot), acyclic=True)

def command(job,args,paths):
    script=Path(__file__).with_name('tuning_run_unit.py' if job['operation']=='model' else 'tuning_postprocess.py')
    cmd=[str(paths.get('python',sys.executable)),'-B',str(script),'--paths',str(args.paths),
         '--stage',args.stage,'--tissue',job['tissue'],'--target',job['target'],
         '--scheme',job['scheme'],'--labels',job['labels'],'--outer-fold',str(job['outer_fold'])]
    if job['operation']=='model': cmd+=['--family',job['family'],'--unit-id',str(job['unit_id'])]
    else: cmd+=['--operation',job['operation']]
    return cmd

def run(args):
    paths=json.loads(args.paths.read_text(encoding='utf-8-sig')); out=Path(paths['out'])
    manifest=inventory(); manifest['fingerprint']=signature(manifest)
    validate_inventory(manifest)
    inventory_path=out/'job_inventory.json'
    if inventory_path.exists():
        assert json.loads(inventory_path.read_text(encoding='utf-8'))==manifest,'Immutable job inventory differs'
    else: atomic(inventory_path,manifest)
    jobs=[j for j in manifest['jobs'] if args.stage=='full' or j['pilot']]
    if args.inventory_only:
        print(json.dumps(dict(counts=manifest['counts'],pilot_count=manifest['pilot_count'],path=str(inventory_path))));return 0
    # Import the same guard used by every model so no scheduler option bypasses it.
    from tuning_run_unit import gate_check,load_paths
    gate_check(load_paths(args.paths),args.stage)
    if args.stage=='pilot':
        gates=json.loads(Path(paths.get('gates',out/'gates.json')).read_text(encoding='utf-8'))
        gates=gates.get('gates',gates)
        if isinstance(gates,list):
            gates={str(item.get('gate',item.get('name',''))):item for item in gates}
        for name in ('G1','G2','G3'):
            assert gates[name].get('status') in ('pass','passed') or gates[name].get('passed') is True,name+' not passed'
        assert (gates['G4'].get('base_audit_passed') is True or gates['G4'].get('passed') is True or
                gates['G4'].get('status') in ('pass','passed')), 'G4 base audits not passed'
    workers=worker_count(args.workers)
    state_dir=out/'scheduler'/args.stage;state_dir.mkdir(parents=True,exist_ok=True)
    lock=state_dir/'active.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,json.dumps(dict(pid=os.getpid(),started=now())).encode());os.close(fd)
    journal=state_dir/'events.jsonl'
    done=set();failed={};running={}; pending={j['key']:j for j in jobs}
    def event(value):
        with journal.open('a',encoding='utf-8') as f: f.write(json.dumps(dict(at=now(),**value),ensure_ascii=False)+'\n')
    # Re-invoke completed units on resume: each component verifies its own current
    # input/source/environment fingerprint before returning reusable completion.
    started=time.monotonic()
    env=os.environ.copy();env.update({k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']})
    env['PYTHONUNBUFFERED']='1';env['PYTHONDONTWRITEBYTECODE']='1'
    try:
        event(dict(event='scheduler_started',pid=os.getpid(),workers=workers,total=len(jobs),manifest_sha256=manifest['fingerprint']))
        while pending or running:
            for k,item in list(running.items()):
                code=item['process'].poll()
                if code is None: continue
                item['log'].close();elapsed=time.monotonic()-item['started']
                event(dict(event='job_finished',key=k,unit_id=item['job']['unit_id'],exit_code=code,seconds=elapsed,log=str(item['path'])))
                if code==0: done.add(k)
                else: failed[k]=dict(exit_code=code,log=str(item['path']))
                del running[k]
            if not failed and memory_ready():
                ready=[j for j in pending.values() if set(j['dependencies']).issubset(done) and runtime_ready(j,paths)]
                # Start expensive full pilots early; dependency G1 still comes first.
                ready.sort(key=lambda j:(0 if j['family']=='G1' else 1 if j['family']=='G5' else 2,j['unit_id']))
                for j in ready[:max(0,workers-len(running))]:
                    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
                    path=state_dir/f"unit_{j['unit_id']:05d}_{stamp}.log";handle=path.open('x',encoding='utf-8')
                    cmd=command(j,args,paths);proc=subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT,env=env)
                    running[j['key']]=dict(process=proc,log=handle,path=path,started=time.monotonic(),job=j)
                    del pending[j['key']]
                    event(dict(event='job_started',key=j['key'],unit_id=j['unit_id'],pid=proc.pid,log=str(path),command=cmd))
            state=dict(status='failed_draining' if failed and running else 'failed' if failed else 'running' if running else 'complete' if not pending else 'waiting',
                       updated=now(),pid=os.getpid(),stage=args.stage,workers=workers,total=len(jobs),completed=len(done),
                       pending=len(pending),running=[dict(key=k,pid=v['process'].pid,log=str(v['path'])) for k,v in running.items()],
                       failures=failed,waiting_for_R=[j['key'] for j in pending.values() if not runtime_ready(j,paths)],
                       wall_seconds=time.monotonic()-started,manifest_sha256=manifest['fingerprint'])
            atomic(state_dir/'status.json',state)
            if failed and not running: return 1
            if pending and not running and memory_ready() and not state['waiting_for_R']:
                raise RuntimeError('No ready jobs: dependency cycle or absent required job')
            if pending or running: time.sleep(10)
        event(dict(event='scheduler_complete',completed=len(done)))
        return 0
    finally:
        # Running children are never killed just because the launcher is stopped.
        if lock.exists() and json.loads(lock.read_text())['pid']==os.getpid(): lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths',type=Path,required=True);p.add_argument('--stage',choices=('pilot','full'),required=True)
    p.add_argument('--workers',type=int);p.add_argument('--inventory-only',action='store_true')
    raise SystemExit(run(p.parse_args()))
