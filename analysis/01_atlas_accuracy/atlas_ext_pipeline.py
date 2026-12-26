"""node003 lane controller; no computation on the login host or PC."""
from atlas_common import *
import resource
import subprocess
import time
import traceback

def verify():
    f=read(OUT/'freeze_record.json');assert f['status']=='FROZEN'
    for name,expected in f['scripts'].items():assert sha(ROOT/name)==expected,name
    m=read(OUT/'audit/upload_sha256_verified.json');assert m['status']=='PASS'
    for row in m['files']:
        if row['remote_relative'] in ('out/status.json','out/deviations.json'):continue
        assert sha(ROOT/row['remote_relative'])==row['local_sha256'],row['remote_relative']
    assert m['protocol_and_freeze_copies_equal']

def state(stage,**values):
    s=read(OUT/'status.json');s.update(status='RUNNING',stage=stage,updated_utc=now(),**values);write(OUT/'status.json',s)

def run(script,*args):
    log=OUT/'logs'/((Path(script).stem+'_'+'_'.join(args)).rstrip('_')+'.log')
    with log.open('ab') as f:
        code=subprocess.call([sys.executable,'-B',str(OUT/'scripts'/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if code:raise RuntimeError(f'{script} {args} failed with code{code}; see{log}')

def predictions():
    ncpus=int(os.environ.get('LANE_NCPUS','12'));workers=max(1,ncpus-1)
    total=sum(10*4*len(load(ds)['targets']) for ds in NEW_DATASETS)
    jobs=[(ds,scheme,str(f)) for ds in NEW_DATASETS for scheme in ('random','genetic') for f in range(5)]
    pending=[j for j in jobs if not (OUT/f'results/base/{j[0]}_{j[1]}_{j[2]}.npz').exists()]
    live=[];started=time.monotonic();baseline=resource.getrusage(resource.RUSAGE_CHILDREN)
    projection_done=False
    while pending or live:
        while pending and len(live)<workers:
            args=pending.pop(0);name='_'.join(args);f=(OUT/'logs'/('base_'+name+'.log')).open('ab')
            p=subprocess.Popen([sys.executable,'-B',str(OUT/'scripts/atlas_models.py'),'base',*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            live.append(dict(args=args,process=p,log=f,pid=p.pid))
        completed=0
        for p in (OUT/'logs').glob('progress_*.json'):
            try:r=read(p)
            except (ValueError,OSError):continue
            if p.name.startswith(('progress_Canola_RIPR_','progress_AMP_kernel_')):completed+=4*int(r.get('completed',0))
        cpu=resource.getrusage(resource.RUSAGE_CHILDREN);seconds=cpu.ru_utime+cpu.ru_stime-baseline.ru_utime-baseline.ru_stime
        for j in live:
            try:
                fields=Path(f"/proc/{j['pid']}/stat").read_text().split();seconds+=(int(fields[13])+int(fields[14]))/os.sysconf('SC_CLK_TCK')
            except (OSError,ValueError):pass
        s=read(OUT/'status.json');projection=s.get('core_hour_projection',{})
        if completed>=.05*total and not projection_done:
            projection=dict(status='PROJECTED_AFTER_5_PERCENT',at=now(),prediction_fits_completed=completed,total_prediction_fits=total,completed_fraction=completed/total,observed_worker_core_hours=seconds/3600,projected_prediction_core_hours=(seconds/3600)*total/completed,elapsed_prediction_hours=(time.monotonic()-started)/3600,definition='Four completed outer prediction arms per compound/fold; CPU time measured from child rusage and live /proc workers; properties/aggregation/secondary excluded and separately timed.')
            projection_done=True
        state('Step1_predictions',prediction_fits=completed,fits_started=completed,live_processes=[dict(pid=j['pid'],unit='_'.join(j['args'])) for j in live],core_hour_projection=projection)
        failures=[]
        for j in live[:]:
            code=j['process'].poll()
            if code is not None:
                j['log'].close();live.remove(j)
                if code:failures.append(dict(unit=j['args'],returncode=code))
        if failures:
            for j in live:j['process'].terminate()
            for j in live:j['process'].wait();j['log'].close()
            raise RuntimeError('Prediction worker failed: '+json.dumps(failures))
        if pending or live:time.sleep(5)
    assert completed==total

def stop(gate):
    record=dict(status='STOP',created_utc=now(),reason_code='MANDATORY_NULL_OR_H3_CALIBRATION_FAILED',reason='New-dataset mandatory G2/G3 failed; no real Step3 tests run.',evidence=['gates/R24_null.json','freeze_record.json'],question='Review of locked code and failed calibration is required before any affected real test.',gate_results=gate,live_processes=[])
    write(OUT/'gates/R24b_stop.json',record)
    s=read(OUT/'status.json');s.update(status='STOP',stage='mandatory_null_gate',stop_file='gates/R24b_stop.json',live_processes=[]);write(OUT/'status.json',s)
    (OUT/'summary_en.md').write_text('Status: STOP at mandatory new-dataset null/calibration gate. Real Step3 tests were not run. See gates/R24b_stop.json.\n',encoding='utf-8')
    (OUT/'results_summary_atlas_ext.md').write_text('Status: STOP. Mandatory null or H3 calibration gate for the new dataset failed; no real Step3 tests were run. See gates/R24b_stop.json.\n',encoding='utf-8')

def main():
    verify();state('node003_design_preparation',lane_job_id=os.environ.get('PBS_JOBID'),live_processes=[])
    run('atlas_ext_prepare.py');state('node003_properties');run('atlas_ext_properties.py')
    # Freeze derived formats/design by hash before the first predictive fit.
    write(OUT/'audit/derived_prefit_sha256.json',dict(at=now(),files={str(p.relative_to(ROOT)):sha(p) for p in sorted((OUT/'setup').rglob('*')) if p.is_file()},prediction_fits=0))
    predictions();state('prediction_aggregation');run('atlas_aggregate.py')
    state('new_dataset_null_gate');run('atlas_statistics.py','null');gate=read(OUT/'gates/R24_null.json')
    if gate['status']!='PASS':stop(gate);return
    state('new_dataset_real_tests');run('atlas_statistics.py','real')
    state('secondary_reproduction_and_checks');run('atlas_ext_secondary.py')
    state('reports_and_completion');run('atlas_ext_finalize.py')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        traceback.print_exc();s=read(OUT/'status.json');s.update(status='ENGINEERING_ERROR',stage='node003_pipeline_error',updated_utc=now(),error=str(exc),live_processes=[]);write(OUT/'status.json',s);raise
