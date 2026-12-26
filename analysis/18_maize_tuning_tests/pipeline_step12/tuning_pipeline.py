"""Remote durable controller: full pilots, gates, full run, collection, statistics.

Exceeding the locked timing estimate by >1.5 stops before the full run and
requires an actual user-facing timing report record. No approval is fabricated.
"""
import argparse
from datetime import datetime,timezone
import json,os,math
from pathlib import Path
import subprocess,sys
from tuning_schedule import atomic

def stamp():return datetime.now(timezone.utc).isoformat()


def passed(value):
    return isinstance(value,dict) and (value.get('passed') is True or value.get('status') in ('pass','passed'))


def gate_table(path):
    value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    value=value.get('gates',value)
    if isinstance(value,list):
        value={str(g.get('gate',g.get('name',''))):g for g in value}
    if not isinstance(value,dict):raise ValueError('Gate record must be a mapping')
    return value


def timing_released(value):
    if not passed(value) or value.get('passed') is not True:return False
    ratio=value.get('estimate_multiplier')
    if isinstance(ratio,bool) or not isinstance(ratio,(int,float)) or not math.isfinite(ratio):return False
    if ratio<=1.5:return True
    record=value.get('exceedance_report_record',{})
    return (record.get('projection_signature')==value.get('projection_signature') and
            bool(record.get('reported_to_user_at')))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--paths',type=Path,required=True)
    p.add_argument('--after-pilot',action='store_true');p.add_argument('--timing-report',type=Path)
    a=p.parse_args();cfg=json.loads(a.paths.read_text(encoding='utf-8-sig'));out=Path(cfg['out'])
    py=str(cfg.get('python',sys.executable));scripts=Path(__file__).parent
    control=out/'pipeline';control.mkdir(parents=True,exist_ok=True)
    log=control/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.jsonl')
    env=os.environ.copy();env.update({k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']})
    env['PYTHONUNBUFFERED']='1'
    def status(phase,state,**extra):
        value=dict(phase=phase,status=state,updated=stamp(),pid=os.getpid(),**extra)
        atomic(out/'pipeline_status.json',value)
        with log.open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
        print(json.dumps(value,ensure_ascii=True),flush=True)
    def run(phase,name,args):
        status(phase,'running')
        with (control/(phase+'.log')).open('a',encoding='utf-8') as f:
            code=subprocess.call([py,'-B',str(scripts/name)]+list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=env)
        if code:
            status(phase,'requires_attention',exit_code=code,log=str(control/(phase+'.log')))
        return code
    if not a.after_pilot:
        if run('pilot','tuning_schedule.py',['--paths',a.paths,'--stage','pilot','--workers',cfg.get('workers',18)]):return 1
    g4_code=run('G4_finalize','gate4_finalize.py',['--paths',a.paths])
    gates_path=Path(cfg.get('gates',out/'gates.json'))
    table=gate_table(gates_path)
    table['G4']=json.loads((out/'gate4_result.json').read_text(encoding='utf-8-sig'))
    # G5 reads this final G4 result. Revoke a previous timing PASS while current
    # artifacts are being verified, so an interrupted controller cannot leave
    # an old full-run authorization behind.
    table['G5']=dict(status='pending',passed=False,reason='Current pilot timing verification pending')
    atomic(gates_path,dict(gates=table,full_run_allowed=False,updated=stamp()))
    if g4_code or not passed(table['G4']):return 2
    args=['--paths',a.paths]+(['--report-record',a.timing_report] if a.timing_report else [])
    if run('G5_timing','gate5_timing.py',args):
        result=json.loads((out/'gate5_result.json').read_text(encoding='utf-8'))
        status('G5_timing',result['status'],projection_file=str(out/'gate5_result.json'),
               projected_core_hours=result.get('projected_core_hours'),estimate_multiplier=result.get('estimate_multiplier'))
        return 3
    table=gate_table(gates_path)
    for name,file in [('G4','gate4_result.json'),('G5','gate5_result.json')]:
        table[name]=json.loads((out/file).read_text(encoding='utf-8'))
    for name in ('G1','G2','G3','G4','G5'):
        if not passed(table.get(name)):
            status('gates','failed',gate=name);return 4
    if not timing_released(table['G5']):
        status('gates','failed',gate='G5',reason='Timing threshold/report release not verified');return 4
    atomic(gates_path,dict(gates=table,full_run_allowed=True,updated=stamp()))
    if run('full','tuning_schedule.py',['--paths',a.paths,'--stage','full','--workers',cfg.get('workers',18)]):return 5
    if run('collect','tuning_postprocess.py',['--paths',a.paths,'--stage','full','--operation','collect']):return 6
    statargs=[]
    for key in ('project','data','design','cache','out'):statargs+=['--'+key,cfg[key]]
    statargs+=['--registry',out/'collected/full/registry.json']
    if run('statistics','tuning_statistics.py',statargs):return 7
    if run('report','tuning_report.py',['--paths',a.paths]):return 8
    report=json.loads((out/'report_manifest.json').read_text(encoding='utf-8-sig'))
    if report.get('status')!='scientific_results_complete' or report.get('primary_tests_reported')!=50:
        status('report','requires_attention',reason='Report does not certify all 50 primary tests');return 8
    status('primary_complete','complete',report=str(out/'results_summary.md'),
           secondary_old_budget_controls='Not yet executed; see deviations and secondary plan.')
    return 0

if __name__=='__main__':raise SystemExit(main())
