"""Checkpointing controller for the ag lane; never launches scheduler jobs."""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import troles_runtime as rt

def status(stage, **extra):
    path = rt.OUT / 'status.json'
    s = rt.read(path) if path.exists() else {}
    for key in ('error','error_type','traceback','failed_phase'):
        s.pop(key,None)
    job = os.environ.get('PBS_JOBID')
    ids = list(dict.fromkeys(s.get('job_ids', []) + ([job] if job else [])))
    s.update(status='RUNNING', stage=stage, updated_at=rt.now(), task='20261111-46_ag_gt_roles_r4',
             job_ids=ids, active_jobs=[job] if job else [], jobs_left_running=bool(job),
             fits_started=1, step0_complete=True, optional_unpublished_included=False,
             resume_from='Re-run this controller phase; atomic per-feature/per-permutation checkpoints are reused.',
             allocated_cores=24, worker_processes=22, allocated_mem_gb=120, BLAS_threads_per_worker=1)
    s.update(extra)
    rt.write(path, s)

def invoke(task):
    start_cpu = time.process_time()
    import troles_ab
    kind, args = task
    if kind == 'feature': result = troles_ab.feature_unit(*args)
    elif kind == 'null': result = troles_ab.null_unit(*args)
    elif kind == 'A': result = troles_ab.real_A(*args)
    elif kind == 'B': result = troles_ab.real_B(*args)
    elif kind == 'D':
        import troles_dg
        result = troles_dg.run_d(*args)
    elif kind == 'G':
        import troles_dg
        result = troles_dg.run_g(*args)
    elif kind == 'matched':
        import troles_dg
        result = troles_dg.run_matched_n(*args)
    elif kind == 'E':
        import troles_cef
        result = troles_cef.run_E(*args)
    elif kind == 'C':
        import troles_cef
        result = troles_cef.run_C_unit(*args)
    elif kind == 'F':
        import troles_cef
        result = troles_cef.run_F(*args)
    else: raise ValueError(task)
    return dict(task=task, cpu_seconds=time.process_time()-start_cpu, result=result)

def batch(stage, tasks):
    completed, total = 0, len(tasks)
    cpu = 0.
    start = time.monotonic()
    status(stage, stage_completed=0, stage_total=total)
    # 22 single-thread workers plus controller/tracker fit the r4 allocation.
    with cf.ProcessPoolExecutor(max_workers=min(22, max(1,total)),
                               mp_context=mp.get_context('spawn'),
                               initializer=rt.verify_execution_freeze) as pool:
        pending = {pool.submit(invoke, task): task for task in tasks}
        while pending:
            ready, _ = cf.wait(pending, timeout=15, return_when=cf.FIRST_COMPLETED)
            for future in ready:
                task = pending.pop(future)
                result = future.result()
                completed += 1
                cpu += result['cpu_seconds']
                rt.write(rt.OUT / 'checkpoints/controller' / (stage + '.json'),
                         dict(stage=stage, completed=completed, total=total, cpu_seconds=cpu,
                              last_completed=task, updated_at=rt.now()))
            extra = dict(stage_completed=completed, stage_total=total,
                         elapsed_stage_seconds=time.monotonic()-start,
                         stage_cpu_seconds=cpu)
            if stage == 'null_A_B':
                extra['null_analysis_dataset_units_completed'] = completed
                extra['null_permutations_completed'] = min(
                    sum((rt.OUT / f'checkpoints/null/{a}/{d}/{r:03d}.json').exists()
                        for r in range(200))
                    for a, datasets in [('A', rt.T_DATASETS), ('B', ('CUBIC_leaf','Canola_RIPR'))]
                    for d in datasets)
                if completed >= max(1, int(.05*total)):
                    # Explicit, reproducible pilot projection. Larger supplementary
                    # fits are conservatively assigned 10 null-unit equivalents.
                    remaining_equivalents = (total-completed) + 10*(10+2+5+6+2+500+5+2)
                    projection = (cpu + cpu/completed*remaining_equivalents) / 3600
                    extra.update(core_hours_projection=projection,
                        projection_status='5% null-calibration milestone reached; pilot CPU extrapolation, supplementary units weighted 10x. Updated as work completes.',
                        projection_basis=dict(null_units=total, completed_null_units=completed,
                            measured_cpu_seconds=cpu, remaining_weighted_equivalents=remaining_equivalents),
                        primary_first_due_to_projection=projection>150)
            status(stage, **extra)
    return dict(stage=stage, cpu_seconds=cpu, completed=completed, total=total)

def finish_stage(stage, **extra):
    s = rt.read(rt.OUT / 'status.json')
    s.update(status='READY', stage=stage, updated_at=rt.now(), active_jobs=[], jobs_left_running=False)
    s.update(extra)
    rt.write(rt.OUT / 'status.json', s)

def null_gate():
    from scipy.stats import binomtest
    all_rows = []
    events = {d: 0 for d in rt.T_DATASETS}
    invalid = []
    evaluable_A = {d: 0 for d in rt.T_DATASETS}
    evaluable_B = {d: 0 for d in ('CUBIC_leaf', 'Canola_RIPR')}
    def evaluable(stat):
        return stat['status'] == 'OK' and stat.get('p') is not None and rt.np.isfinite(stat['p'])
    for replicate in range(200):
        A, B = {}, {}
        for ds in rt.T_DATASETS:
            value = rt.read(rt.OUT / f'checkpoints/null/A/{ds}/{replicate:03d}.json')
            A[ds] = value['stat']
        for ds in ('CUBIC_leaf', 'Canola_RIPR'):
            B[ds] = rt.read(rt.OUT / f'checkpoints/null/B/{ds}/{replicate:03d}.json')['stat']
        if any(not evaluable(s) for s in list(A.values())+list(B.values())):
            invalid.append(replicate)
        # Neutral 1 values retain the predeclared family size internally;
        # unavailable p values remain unavailable in output and never reject.
        ap = rt.rc.holm([A[d]['p'] if evaluable(A[d]) else 1 for d in rt.PRIMARY_A])
        bp = rt.rc.holm([B[d]['p'] if evaluable(B[d]) else 1 for d in ('CUBIC_leaf','Canola_RIPR')])
        adjusted_A = dict(zip(rt.PRIMARY_A, ap))
        adjusted_B = dict(zip(('CUBIC_leaf','Canola_RIPR'), bp))
        for ds in rt.T_DATASETS:
            ok_A = evaluable(A[ds])
            ok_B = ds in B and evaluable(B[ds])
            evaluable_A[ds] += int(ok_A)
            if ds in B: evaluable_B[ds] += int(ok_B)
            pa = float(adjusted_A.get(ds, A[ds]['p'])) if ok_A else None
            pb = float(adjusted_B[ds]) if ok_B else None
            event = (ok_A and pa < .05) or (ok_B and pb < .05)
            events[ds] += int(event)
            all_rows.append(dict(dataset=ds, replicate=replicate, p_A=A[ds]['p'], p_A_family_adjusted=pa,
                                 p_B=B.get(ds,{}).get('p'), p_B_family_adjusted=pb,
                                 A_evaluable=ok_A, B_evaluable=ok_B if ds in B else None,
                                 false_rejection_event=event))
    results = []
    for ds, count in events.items():
        ci = binomtest(count, 200).proportion_ci(confidence_level=.95, method='exact')
        results.append(dict(dataset=ds, false_rejections=count, permutations=200, familywise_rate=count/200,
                            rate_ci_low=ci.low, rate_ci_high=ci.high, pass_limit=.10, passed=count<=20,
                            evaluable_A_replicates=evaluable_A[ds], not_evaluable_A_replicates=200-evaluable_A[ds],
                            evaluable_B_replicates=evaluable_B.get(ds),
                            not_evaluable_B_replicates=200-evaluable_B[ds] if ds in evaluable_B else None))
    passed = all(x['passed'] for x in results)
    gate = dict(status='PASS' if passed else 'FAIL', created_at=rt.now(),
        protocol_sha256=rt.read(rt.OUT/'freeze_record.json')['expected_protocol_sha256'],
        permutation_count=200, target_scope='ALL locked targets of each dataset/tissue',
        bootstrap_unit='paired lines shared by all targets,arms,and tissues',
        bootstrap_B=1000, minimum_valid_bootstrap_fraction=.99,
        binding_errata=['E-AG1','E-AG2','E-AG3','E-AG4'], datasets=results,
        invalid_replicates=invalid, primary_A_family=list(rt.PRIMARY_A),
        primary_B_family=['CUBIC_leaf','Canola_RIPR'],
        event_definition='Either applicable primary adjusted A/B test rejects; secondary A nominal .05.',
        decision_rule='No more than 20 of 200 events in every dataset; CI is descriptive only.',
        not_evaluable_rule='No statistic or p-value imputation. Retain fixed Holm family size internally with a nonrejecting placeholder; report unavailable adjusted values as null. Not evaluable cases do not reject and are counted separately.',
        real_A_B_statistics_printed=False, optional_unpublished_included=False)
    (rt.OUT / 'tables').mkdir(parents=True, exist_ok=True)
    rt.pd.DataFrame(all_rows).to_csv(rt.OUT/'tables/AG_null_replicates.csv', index=False)
    rt.pd.DataFrame(results).to_csv(rt.OUT/'tables/AG_null_calibration.csv', index=False)
    rt.write(rt.OUT / 'gates/AG_null.json', gate)
    if not passed:
        stop = dict(status='STOP', reason='A_B_NULL_CALIBRATION_FAILED', created_at=rt.now(),
                    evidence='out/gates/AG_null.json', datasets=results, invalid_replicates=invalid,
                    no_real_AG_analyses_run=True, retry_permitted=False,
                    binding_erratum='E-AG4', A_B_inference_after_failure='Descriptive only: estimates and intervals, no tests; no real analysis run because global stop applies.')
        rt.write(rt.OUT/'gates/AG_stop.json', stop)
        s = rt.read(rt.OUT/'status.json')
        s.update(status='STOP', stage='null_gate_failed', stop_gate='out/gates/AG_stop.json',
                 active_jobs=[], jobs_left_running=False, real_AG_statistics_computed=0,
                 updated_at=rt.now(), required_next_action='Review of failed pre-specified null gate; do not retry or run real analyses.')
        rt.write(rt.OUT/'status.json',s)
        report_null_stop(gate)
    return passed

def report_null_stop(gate):
    limits_en = ('A/E are model-based decompositions: T_G is the part predictable by GBLUP on K at this sample size, not all heritable expression. '
                 'B is limited to two datasets. C depends on assumed costs. F selects loci in sample and its effects are optimistic, with no causal claim. '
                 'G compares populations differing in species, traits and platforms. Canola G and T come from the same leaf mRNA-seq reads; G covers expressed genes and measurements are not independent.')
    lines = ['# A–G: null-calibration stop after binding erratum', '', 'The A/B null gate rerun under E-AG1–4 failed. All targets and 1,000 paired-line bootstrap draws per permutation were used. No real A–G statistic has been calculated. The mandatory stop applies. Any later A/B analysis is descriptive only (estimates and intervals, no tests), unless the analyst decides otherwise.', '']
    for d in gate['datasets']: lines.append(f"- {d['dataset']}: {d['false_rejections']}/200 false rejections; limit 20/200.")
    lines += ['', limits_en, '', 'This is a calibration report, not a biological result. The unpublished dataset was excluded. See gates/AG_null.json and gates/AG_stop.json.']
    (rt.OUT/'summary_en.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    zh = ['# A–G: null-permutation calibration stop after erratum rerun', '', 'After rerunning under E-AG1–4 for all targets with 1000 paired-line bootstrap draws per permutation, the A/B null-permutation gate still failed, and the process was stopped as required. No real A–G statistic has been calculated. Unless the analyst decides otherwise, subsequent A/B reporting will be descriptive only (estimates and intervals), with no tests.', '']
    for d in gate['datasets']: zh.append(f"- {d['dataset']}: {d['false_rejections']}/200 false positives; threshold is 20/200.")
    zh += ['', 'Pre-specified limitations: A/E is a model decomposition; T_G represents only the GBLUP-predictable expression on K at this sample size, not all heritable expression; B involves only two datasets; C depends on assumed costs; F selects loci within the same data, so effect sizes are optimistically biased and cannot be interpreted causally; G involves populations that differ in species, trait set, and platform. Canola G/T come from the same leaf mRNA-seq; G covers only expressed genes, so the two are not independent measurements.', '', 'This is a calibration-failure report, not a biological conclusion. The optional unpublished dataset was not included. See gates/AG_null.json and gates/AG_stop.json for details.']
    (rt.OUT/'results_summary_transcriptome_roles_zh.md').write_text('\n'.join(zh)+'\n',encoding='utf-8')

def run_null():
    from troles_decomposition import synthetic_selfcheck
    status('synthetic_equivalence_before_null')
    rt.synthetic_selfcheck()
    synthetic_selfcheck()
    from troles_inference_selfcheck import run as inference_selfcheck
    inference_selfcheck()
    features = [('feature',(ds,'A','random',fold)) for ds in rt.T_DATASETS for fold in range(5)]
    features += [('feature',(ds,'B','random',fold)) for ds in ('CUBIC_leaf','Canola_RIPR') for fold in range(5)]
    batch('null_feature_precomputation', features)
    tasks = [('null',(ds,'A',rep)) for ds in rt.T_DATASETS for rep in range(200)]
    tasks += [('null',(ds,'B',rep)) for ds in ('CUBIC_leaf','Canola_RIPR') for rep in range(200)]
    batch('null_A_B',tasks)
    if null_gate(): finish_stage('null_gate_passed_ready_A', null_permutations_completed=200,
                                null_analysis_dataset_units_completed=1400, null_gate='out/gates/AG_null.json')

def run_primary():
    assert rt.read(rt.OUT/'gates/AG_null.json')['status']=='PASS'
    batch('A', [('A',(ds,scheme)) for scheme in ('random','genetic') for ds in rt.T_DATASETS])
    batch('B', [('B',(ds,)) for ds in ('CUBIC_leaf','Canola_RIPR')])
    import troles_amp
    troles_amp.run()
    batch('D', [('D',(ds,)) for ds in rt.T_DATASETS])
    batch('G', [('G',(ds,)) for ds in rt.PUBLIC])
    import troles_dg
    troles_dg.aggregate()
    troles_dg.figures()
    finish_stage('primary_A_B_D_G_complete_ready_secondary', real_AG_statistics_computed=1)
    import troles_reporting
    troles_reporting.build_reports(partial=True)

def run_secondary():
    assert rt.read(rt.OUT/'status.json')['stage'] in ('primary_A_B_D_G_complete_ready_secondary','secondary_resume')
    import troles_cef
    batch('C', [('C', (tissue, draw, sub)) for tissue in ('leaf', 'kernel')
                for draw in range(5) for sub in range(5)])
    troles_cef.run_C()
    batch('E',[('E',(ds,)) for ds in rt.T_DATASETS])
    batch('F',[('F',(ds,)) for ds in ('CUBIC_leaf','Canola_RIPR')])
    batch('G_matched_n',[('matched',(ds,)) for ds in ('CUBIC_leaf','WiDiv')])
    finish_stage('all_computation_complete_ready_report')
    import troles_reporting
    result = troles_reporting.build_reports(partial=False)
    if result['status'] != 'PASS':
        raise RuntimeError('All computation finished but final coverage gate is incomplete: '+str(result['missing']))
    finish_stage('all_AG_complete', real_AG_statistics_computed=1, required_next_action='Verify and copy outputs back to PC.')
    s = rt.read(rt.OUT/'status.json')
    s.update(status='COMPLETE', analysis_stage_runs={a:True for a in 'ABCDEFG'})
    rt.write(rt.OUT/'status.json',s)

def run_all():
    run_null()
    if rt.read(rt.OUT/'gates/AG_null.json')['status'] != 'PASS': return
    run_primary()
    run_secondary()

def main():
    rt.require_node()
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['null','primary','secondary','all'])
    args=parser.parse_args()
    try:
        rt.verify_execution_freeze()
        {'null':run_null,'primary':run_primary,'secondary':run_secondary,'all':run_all}[args.phase]()
    except BaseException as exc:
        s=rt.read(rt.OUT/'status.json') if (rt.OUT/'status.json').exists() else {}
        s.update(status='ERROR',failed_phase=args.phase,error_type=type(exc).__name__,error=str(exc),
                 traceback=traceback.format_exc(),updated_at=rt.now(),active_jobs=[],jobs_left_running=False,
                 resume_from='Fix the documented engineering error, retain valid checkpoints, and rerun phase '+args.phase)
        rt.write(rt.OUT/'status.json',s)
        raise

if __name__=='__main__': main()
