"""Local resumable R26 workflow supervisor. No remote compute or named pipes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,subprocess,time,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'out'
os.environ['PYTHONPATH']=str(OUT/'runtime_env')+os.pathsep+os.environ.get('PYTHONPATH','')
sys.path.insert(0,str(OUT/'runtime_env'))
import sitecustomize
sys.path.insert(0,str(OUT/'scripts'))
import rice_bio_finish as finish
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):finish.write(p,d)
def merge_records():
    p=OUT/'deviations.json';d=read(p);existing={x['id'] for x in d['engineering_choices']}
    if (OUT/'secondary/engineering_choices.json').exists():
        val=read(OUT/'secondary/engineering_choices.json')
        entries=val if isinstance(val,list) else val.get('engineering_choices',val.get('choices',[]))
        for i,x in enumerate(entries,20):
            x=dict(x);x['id']='ENG'+str(i)
            if x['id'] not in existing:d['engineering_choices'].append(x)
    extra=[{'id':'ENG14','choice':'GS1 chooses highest-LOD published pair separately for leaf and seed per candidate. Genome-ordered gene midpoints determine interval inclusion, with overlap also audited. Outside-interval candidates are not evaluable. If several S2 intervals contain the S5 midpoint, use highest LOD and stable source-order ties. Distance controls use up to ten interval genes nearest in distance-to-peak difference, including the candidate. Seed missing labels use pairwise-complete Pearson if needed.'},{'id':'ENG15','choice':'Europe PMC nomination methods audit is not evaluable because article full text was inaccessible (HTTP403/500). Metadata was retrieved; no expression-data-independence claim is inferred.'},{'id':'ENG16','choice':'Descriptive GO uses successive per-target PCG64 offsets in metadata target order, empirical p=(1+upper-tail count)/1001, sample SD for z, BH within target only; FFT shift means verified against explicit circular shifts.'}]
    for x in extra:
        if x['id'] not in existing:d['engineering_choices'].append(x)
    write(p,d)
    p=OUT/'freeze_record.json';d=read(p)
    d['rice_bio_analysis_scripts']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'scripts').glob('rice_bio_*.py') if p.name not in ('rice_bio_step0.py','rice_bio_record_stop.py')}
    d['rice_bio_analysis_scripts_recorded_at']=datetime.now(timezone.utc).isoformat();write(p,d)
def run(script,args,stage):
    finish.status(status='RUNNING',running=stage)
    log=OUT/'logs'/f'workflow_{stage}.log';log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        proc=subprocess.Popen([sys.executable,str(OUT/script),*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        finish.status(live_processes=[proc.pid])
        while proc.poll() is None:
            time.sleep(10)
            extra={}
            for phase in ('smoke','primary'):
                p=OUT/f'audit/jh3_progress_{phase}.json'
                if not p.exists():continue
                q=read(p)
                if q['status']=='RUNNING':extra.update(jh3_phase=phase,jh3_fits_completed=q['completed_outer_prediction_fits'],live_worker_pids=q.get('live_worker_pids',[]))
                est=q.get('runtime_estimate_after_5_percent')
                if est and phase=='primary':extra.update(jh3_runtime_projection_hours=est['projected_total_seconds']/3600,jh3_runtime_projection_record=est,primary_priority_if_over_10_hours=est['projected_over_10_hours'])
            finish.status(**extra)
        finish.status(live_processes=[],live_worker_pids=[])
        if proc.returncode:raise RuntimeError(f'{stage}: exit {proc.returncode}; see {log}')
def main():
    merge_records()
    finish.status(resume={'command':f'& "{sys.executable}" out/scripts/rice_bio_workflow.py','checkpoints':'All completed per-analysis and per-fit checkpoint files are reused; locked script hashes must remain unchanged.'})
    # The first resumed session can already be running Smoke J-H3 under the root.
    p=OUT/'gates/R26_smoke_jh3.json'
    if not p.exists():
        progress=OUT/'audit/jh3_progress_smoke.json'
        if progress.exists() and read(progress)['status']=='RUNNING':
            finish.status(running='Smoke S: J-H3 (external launch), GS2 already PASS')
            while not p.exists():
                q=read(progress)
                if q['status']=='ENGINEERING_ERROR':raise RuntimeError(q)
                if q['status']=='COMPLETE':
                    time.sleep(2)
                    if not p.exists():raise RuntimeError('Smoke finished without gate')
                finish.status(jh3_fits_completed=q['completed_outer_prediction_fits'],live_worker_pids=q.get('live_worker_pids',[]));time.sleep(10)
        else:run(Path('scripts/rice_bio_jh3.py'),['smoke','--workers','4'],'jh3_smoke')
    if not (OUT/'gates/gs2_smoke.json').exists():run(Path('scripts/rice_bio_gs2.py'),['smoke'],'gs2_smoke')
    finish.smoke_gate()
    if not (OUT/'tables/jh3_summary.json').exists():run(Path('scripts/rice_bio_jh3.py'),['primary','--workers','4'],'jh3_primary')
    if not (OUT/'tables/gs2_summary.json').exists():run(Path('scripts/rice_bio_gs2.py'),['primary'],'gs2_primary')
    finish.family();finish.reports()
    run(Path('scripts/rice_bio_secondary.py'),['all','--workers','4'],'secondary')
    finish.figures();finish.status(status='VERIFYING',running='completion audit',step_done='all analyses and figures');finish.reports()
    run(Path('audit/rice_bio_final_validate.py'),['--write-complete'],'completion_audit')
    finish.status(status='COMPLETE',running=None,live_processes=[],live_worker_pids=[],step_done='all required outputs and completion gate',pending=[],resume='All required outputs complete; see gates/R26_complete.json')
    finish.reports()
    print(json.dumps({'status':'COMPLETE','gate':'out/gates/R26_complete.json'}),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        finish.status(status='CHECKPOINTED_ENGINEERING_ERROR',running=None,error=repr(exc),live_processes=[])
        finish.reports();raise
