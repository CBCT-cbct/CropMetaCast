"""Resumable local controller: two single-thread workers, hard memory caps, ordered gates."""
from atlas_common import *
import subprocess
import time
import ast


def verify_frozen(full=True):
    f = read(OUT/'freeze_record.json')
    checks = []
    for section in ['scripts']+(['data','public_references','sources'] if full else []):
        for path,expected in f[section].items():
            p = Path(path)
            if not p.is_absolute(): p = ROOT/p
            actual = sha(p)
            if actual!=expected: checks.append(dict(path=path,expected=expected,actual=actual))
    if checks:
        write(OUT/'audit/freeze_integrity_errors.json',checks)
        raise RuntimeError('Fixed file integrity mismatch')


def resources_ready():
    from resource_check import audit
    return audit(exclude=[os.getpid()])['passed']


def state(stage,done,total,live,errors=None):
    status = read(OUT/'status.json')
    status.update(status='RUNNING' if not errors else 'ENGINEERING_ERROR',stage=stage,updated_at=now(),
                  errors=errors or [],controller_pid=os.getpid(),
                  live_processes=[dict(pid=j['process'].pid,unit=j['name']) for j in live])
    status.setdefault('counts',{}).update(stage_units_completed=done,stage_units_total=total)
    fitted=0
    for p in (OUT/'logs').glob('progress_*.json'):
        entry=read(p)
        fitted += int(entry.get('folds_completed',0))*202 if p.name.startswith('progress_pathway_') else int(entry.get('completed',0))*(1 if 'CUBIC_kernel' in p.name else 4)
    status['counts']['real_label_fits']=fitted
    status['fit_counter_definition']='Completed outer prediction fits including PC10, guarded stack, pathway/control/calibration sets; inner candidates not counted.'
    status['next_action'] = 'Complete predictions, null gate, and real tests in locked order.'
    write(OUT/'status.json',status)


def pool(stage,jobs):
    pending = [j for j in jobs if not j[2].exists()]
    total,done = len(jobs),len(jobs)-len(pending)
    live=[]
    while pending or live:
        while pending and len(live)<2:
            name,args,checkpoint = pending.pop(0)
            log = (OUT/'logs'/f'{name}.log').open('ab')
            process = subprocess.Popen([sys.executable,'-B',str(OUT/'scripts'/args[0]),*args[1:]],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            live.append(dict(name=name,process=process,log=log,checkpoint=checkpoint))
        state(stage,done,total,live)
        time.sleep(5)
        failures=[]
        for j in live[:]:
            code=j['process'].poll()
            if code is None: continue
            j['log'].close();live.remove(j)
            if code or not j['checkpoint'].exists(): failures.append(dict(unit=j['name'],returncode=code,log=str(OUT/'logs'/f"{j['name']}.log")))
            else: done+=1
        if failures:
            while live:
                state(stage,done,total,live,failures)
                time.sleep(5)
                for j in live[:]:
                    if j['process'].poll() is not None: j['log'].close();live.remove(j)
            state(stage,done,total,[],failures)
            raise RuntimeError('Engineering worker failure; inspect task logs and repair before resuming')
    state(stage,done,total,[])


def single(name,script,checkpoint,*args):
    pool(name,[(name,[script,*args],checkpoint)])


def stop_for_null(gate):
    from atlas_report import stop_report
    failed_property=[d for d,v in gate['datasets'].items() if not v['passed']]
    failed_cal=[d for d,v in gate['h3_calibration'].items() if not v['passed']]
    stop=dict(status='STOP',created_at=now(),confidentiality=NOTICE,stage='mandatory_null_gate',
              reason='Mandatory D4 property permutation gate or separate H3 calibration failed. Real Step3 tests were not run.',
              evidence=['gates/R24_null.json','freeze_record.json','gates/R24_predictions.json'],
              failed_property_datasets=failed_property,failed_H3_calibration_datasets=failed_cal,
              question_for_lead='Review the fixed implementation and failed null calibration; any authorized change requires a pre-result erratum. Should the analysis remain stopped or receive a revised instruction?',
              gates=dict(sources='PASS',adapters='PASS',freeze='PASS',predictions='PASS',null='FAIL',real_hypotheses='NOT_RUN'),
              errata=read(OUT/'deviations.json').get('errata',[]),live_processes=[])
    write(OUT/'gates/R24_stop.json',stop)
    stop_report(stop)
    s=read(OUT/'status.json');s.update(status='STOP',stage='mandatory_null_gate',updated_at=now(),live_processes=[],gate='gates/R24_stop.json',errors=['NULL_GATE_FAILED']);write(OUT/'status.json',s)


def complete():
    verify_frozen(True)
    P=pd.read_csv(OUT/'setup/properties_P1_P5.csv')
    A=pd.read_csv(OUT/'tables/predictability_all.csv')
    H=pd.read_csv(OUT/'tables/hypotheses.csv')
    V=pd.read_csv(OUT/'tables/hypotheses_overall.csv')
    checks=[dict(check='All eligible compounds in both fixed partitions',passed=len(A)==2*len(P) and not A.duplicated(['dataset','compound_id','partition']).any()),
            dict(check='All dataset/hypothesis rows reported',passed=len(H)==len(DATASETS)*len(V)),
            dict(check='Both partitions retained',passed=set(A.partition)=={'random','genetic'}),
            dict(check='G metrics defined or explicitly documented as degenerate',passed=bool((np.isfinite(A.R2_G)|(A.score_status_G=='degenerate_evaluation_variance')).all() and not np.isinf(A[['R2_G','R2_G_lo','R2_G_hi']]).any().any())),
            dict(check='Fixed artifacts intact',passed=True),
            dict(check='Real tests after null PASS',passed=read(OUT/'gates/R24_null.json')['status']=='PASS' and read(OUT/'gates/Step3_real_started.json')['null_gate_sha256']==sha(OUT/'gates/R24_null.json'))]
    required=['results_summary_atlas.md','summary_en.md','tables/predictability_all.csv','tables/properties_all.csv',
              'tables/hypotheses.csv','tables/pathway_vs_random.csv','tables/class_mapping.csv','tables/compound_pathway_mapping.csv',
              'evidence_rows_atlas.csv','deviations.json','protocol_atlas.md','protocol_atlas.json','freeze_record.json']
    checks += [dict(check='Required output: '+p,passed=(OUT/p).is_file()) for p in required]
    for name in ['results_summary_atlas.md','summary_en.md']:
        checks.append(dict(check='Confidentiality notice: '+name,passed=(OUT/name).read_text(encoding='utf-8').startswith(NOTICE)))
    for name in ['H1','H2','H3','H4','H5','H6','H7','T_against_G']+['predictability_by_class_'+d for d in DATASETS]:
        checks.append(dict(check='Figure: '+name,passed=all((OUT/'figures'/f'{name}.{ext}').is_file() for ext in ['png','pdf'])))
    result=dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',created_at=now(),confidentiality=NOTICE,
                scope='Scientific task completion and artifact integrity',checks=checks,
                gates={p:read(OUT/'gates'/f'{p}.json')['status'] for p in ['R24_sources','R24_adapters','R24_synthetic_workers','R24_synthetic_pipeline','R24_scheduler','R24_predictions','R24_null','R24_hypotheses','R24_reports']},
                counts=dict(eligible_compounds=len(P),prediction_rows=len(A),hypothesis_rows=len(H),overall_hypotheses=len(V)),
                output_hashes={p:sha(OUT/p) for p in required},open_questions=[],
                errata=read(OUT/'deviations.json').get('errata',[]),analysis_deviations=read(OUT/'deviations.json').get('analysis_deviations',[]),live_processes=[])
    if result['status']!='PASS':
        write(OUT/'audit/completion_check_failed.json',result)
        raise RuntimeError('Completion integrity checks need engineering repair')
    write(OUT/'gates/R24_complete.json',result)
    s=read(OUT/'status.json');s.update(status='PASS',stage='complete',updated_at=now(),live_processes=[],errors=[],gate='gates/R24_complete.json',next_action=None,progress_note='All requested work and gates complete.');s['counts'].update(result['counts']);write(OUT/'status.json',s)
    print(json.dumps(dict(status='PASS',stage='complete',counts=result['counts'])))


def main():
    if (OUT/'gates/R24_complete.json').exists() and read(OUT/'gates/R24_complete.json')['status']=='PASS':
        verify_frozen(True)
        for p,expected in read(OUT/'gates/R24_complete.json')['output_hashes'].items(): assert sha(OUT/p)==expected
        print(json.dumps(dict(status='PASS',stage='verified_existing_completion')));return
    if (OUT/'gates/R24_stop.json').exists(): raise RuntimeError('Unresolved STOP gate; do not continue')
    verify_frozen(True)
    while not resources_ready():
        state('waiting_for_resource_gate',0,0,[])
        time.sleep(30)
    jobs=[]
    for ds in DATASETS:
        for scheme in ['random','genetic']:
            for f in range(5):
                jobs.append((f'base_{ds}_{scheme}_{f}',['atlas_models.py','base',ds,scheme,str(f)],OUT/f'results/base/{ds}_{scheme}_{f}.npz'))
    pool('Step1_base_predictions_and_P6_P7',jobs)
    eligibility=read(OUT/'setup/h3_eligibility.json')
    jobs=[(f'pathway_{ds}_{t}',['atlas_models.py','pathway',ds,t],OUT/f'results/pathway/{ds}_{t}.npz')
          for ds,items in eligibility.items() for t,e in items.items() if e['eligible']]
    pool('Step1_pathway_and_random_controls',jobs)
    single('aggregate','atlas_aggregate.py',OUT/'gates/R24_predictions.json')
    single('null_gate','atlas_statistics.py',OUT/'gates/R24_null.json','null')
    null=read(OUT/'gates/R24_null.json')
    if null['status']!='PASS': stop_for_null(null);return
    single('real_hypotheses','atlas_statistics.py',OUT/'gates/R24_hypotheses.json','real')
    single('reports','atlas_report.py',OUT/'gates/R24_reports.json')
    complete()


if __name__=='__main__':
    if sys.argv[1:]==['precheck']:
        assert not (OUT/'freeze_record.json').exists()
        for p in (OUT/'scripts').glob('*.py'): ast.parse(p.read_text(encoding='utf-8-sig'))
        assert resources_ready(), 'Resource gate not yet ready'
        single('scheduler_probe','atlas_child_probe.py',OUT/'gates/R24_scheduler.json')
        assert read(OUT/'gates/R24_scheduler.json')['status']=='PASS'
        print(json.dumps(dict(stage='scheduler_precheck',status='PASS')))
    else: main()
