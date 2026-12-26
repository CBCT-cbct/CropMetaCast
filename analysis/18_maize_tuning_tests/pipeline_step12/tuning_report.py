"""Generate a Chinese report and figures from real saved step12 records only.

Without the complete validated 50-test table and successful independent check,
the document reports execution status and tuning diagnostics, not conclusions.
Debug/synthetic units are excluded from all displayed analysis results.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from g2_frozen import sha256
from tuning_statistics import FAMILY_COUNTS, write_json


def read(path, default=None):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default


def completed_units(out):
    records,issues=[],[]
    for stage in ('pilot','full'):
        directory=out/'units'/stage
        if not directory.exists(): continue
        for path in sorted(directory.rglob('completion.json')):
            try:
                c=read(path)
                if 'selected' not in c or c.get('status')!='complete': continue
                if c['unit'].get('debug_single_candidate') or not c.get('tuning_budget_complete'): continue
                current=all(sha256(Path(__file__).with_name(name))==digest for name,digest in c['script_hashes'].items())
                if not current:
                    issues.append(dict(path=str(path),reason='completed under an earlier script version'))
                    continue
                checkpoint=Path(c['checkpoint'])
                assert sha256(checkpoint)==c['checkpoint_sha256']
                records.append(dict(completion=c,path=path,stage=stage))
            except Exception as error:
                issues.append(dict(path=str(path),reason=repr(error)))
    return records,issues


def tuning_tables(records):
    edges,convergence,curves=[],[],[]
    for item in records:
        c=item['completion'];s=c['selected'];u=c['unit']
        base={k:u[k] for k in ('tissue','target','scheme','labels','outer_fold','family')}
        base['stage']=item['stage']
        edges.append(dict(**base,initial_edge_hit=bool(s.get('extensions') or s.get('edge_flags')),
                          edge_unresolved=bool(s.get('edge_flags')),
                          iteration_edge_unresolved=bool(s.get('iteration_edge_unresolved')),
                          edge_flags=json.dumps(s.get('edge_flags',{}),ensure_ascii=False),
                          extensions=len(s.get('extensions',[])),stop_reason=s.get('stop_reason')))
        trials=[]
        for path in sorted((Path(c['attempt'])/'trials').glob('trial_*.json')):
            t=read(path)
            if t['state']=='COMPLETE' and t['mean_inner_loss'] is not None:
                trials.append((int(t['trial_position']),float(t['mean_inner_loss'])))
        best=np.minimum.accumulate([loss for _,loss in trials]) if trials else np.array([])
        relative=None
        previous=[loss for position,loss in trials if position<=int(s.get('n_trials',0))-50]
        if previous:
            old=min(previous);relative=(old-float(best[-1]))/max(abs(old),1e-12)
        convergence.append(dict(**base,n_trials=s.get('n_trials'),n_completed=s.get('n_completed'),
                                best_trial_position=s.get('best_trial_position'),
                                best_trial_position_fraction=s.get('best_trial_position_fraction'),
                                best_inner_loss=s.get('mean_inner_loss'),last_50_trial_positions_relative_gain=relative,
                                converged=s.get('converged'),model_fit_converged=s.get('model_fit_converged'),
                                seconds_total=c.get('seconds_total'),cpu_seconds_total=c.get('cpu_seconds_total'),
                                completion_file=str(item['path'])))
        for (position,loss),running in zip(trials,best):
            curves.append(dict(**base,trial_position=position,inner_loss=loss,best_inner_loss=float(running)))
    return pd.DataFrame(edges),pd.DataFrame(convergence),pd.DataFrame(curves)


def figures(out,contrasts,curves,edges):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=out/'figures';dest.mkdir(exist_ok=True)
    created=[]
    if contrasts is not None:
        for family in FAMILY_COUNTS:
            frame=contrasts[contrasts.family==family].sort_values('test_index')
            fig,ax=plt.subplots(figsize=(9,max(3,.34*len(frame)+1.5)))
            y=np.arange(len(frame));color=np.where(frame.verdict=='improvement','#1b9e77',np.where(frame.verdict=='worse','#d95f02','#7570b3'))
            for j,(_,r) in enumerate(frame.iterrows()):
                ax.plot([r.dR2_lo,r.dR2_hi],[j,j],color=color[j],lw=1.5)
                ax.scatter([r.dR2],[j],color=color[j],s=25,zorder=3)
            labels=[f"{r.target} | {r.scheme} | {r.train_labels}" for r in frame.itertuples()]
            ax.set_yticks(y,labels,fontsize=8);ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8)
            ax.set_xlabel('Pooled OOF delta R2 (95% cluster-bootstrap CI)');ax.set_title(f'{family}: pre-specified comparisons')
            ax.grid(axis='x',alpha=.2);fig.tight_layout()
            for suffix in ('png','pdf'):
                path=dest/f'forest_{family}.{suffix}';fig.savefig(path,dpi=180);created.append(path)
            plt.close(fig)
    if len(curves):
        families=sorted(curves.family.unique());cols=4;rows=(len(families)+cols-1)//cols
        fig,axes=plt.subplots(rows,cols,figsize=(14,3*rows),squeeze=False)
        keys=['stage','tissue','target','scheme','labels','outer_fold']
        for ax,family in zip(axes.flat,families):
            sub=curves[curves.family==family]
            for _,part in sub.groupby(keys,dropna=False):
                ax.plot(part.trial_position,part.best_inner_loss,lw=.8,alpha=.5)
            ax.set_title(family);ax.set_xlabel('Trial position');ax.set_ylabel('Best inner loss');ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(families):]:ax.set_visible(False)
        fig.tight_layout();path=dest/'tuning_best_inner_loss.png';fig.savefig(path,dpi=160);created.append(path);plt.close(fig)
    if len(edges):
        summary=edges.groupby('family')[['initial_edge_hit','edge_unresolved']].mean().sort_index()
        fig,ax=plt.subplots(figsize=(max(7,len(summary)*.45),3.5))
        x=np.arange(len(summary))
        ax.bar(x-.18,summary.initial_edge_hit,width=.36,color='#b8c6d5',label='Initial edge hit')
        ax.bar(x+.18,summary.edge_unresolved,width=.36,color='#526b87',label='Unresolved after expansion')
        ax.set_xticks(x,summary.index);ax.set_ylim(0,1);ax.legend(fontsize=8)
        ax.set_ylabel('Fraction of completed units');ax.set_xlabel('Family')
        ax.tick_params(axis='x',rotation=45);fig.tight_layout();path=dest/'edge_unresolved_rate.png'
        fig.savefig(path,dpi=160);created.append(path);plt.close(fig)
    return created


def generate_report(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    stats=out/'stats';stats.mkdir(exist_ok=True)
    inventory=read(out/'job_inventory.json',{})
    gates=read(out/'gates.json',{})
    gates=gates.get('gates',gates)
    status=read(stats/'statistics_status.json',{})
    independent=read(out/'independent_recomputation.json',{})
    records,issues=completed_units(out)
    edges,convergence,curves=tuning_tables(records)
    for name,frame in [('edge_summary',edges),('convergence_summary',convergence),('tuning_curves',curves)]:
        if len(frame):frame.to_csv(stats/(name+'.csv'),index=False)
    contrasts=None;not_ready=[]
    try:
        if status.get('status')!='complete':raise ValueError('Full set of 50 statistics not yet complete')
        if not independent.get('passed') or independent.get('tests')!=50 or independent.get('max_abs_diff',1)>=1e-9:
            raise ValueError('50-item independent recomputation not yet passed')
        c=pd.read_csv(stats/'contrasts.csv')
        assert len(c)==50 and Counter(c.family)==FAMILY_COUNTS and c.test_index.is_unique
        assert np.isfinite(c[['dR2','dR2_lo','dR2_hi','p','p_holm']].to_numpy()).all()
        assert set(c.evaluation_label)=={'L1'}
        contrasts=c
    except Exception as error:
        not_ready.append(str(error))
    outputs=figures(out,contrasts,curves,edges) if contrasts is not None or len(curves) or len(edges) else []
    lines=['# Results Summary','',f"Update time: {datetime.now(timezone.utc).isoformat()}",'']
    if contrasts is None:
        lines+=['This is a run status report. Not all 50 primary comparisons yet have validated seven-fold predictions and independent recomputation results; model improvement, significance, or scientific conclusions are not reported at this time.','']
    else:
        lines+=['Completed 50 pre-specified primary comparisons. Used pooled outer-fold R², a fixed 10,000-iteration Ward-50 clustering bootstrap, and Holm correction within each of families F12a/F12b/F12c/F12d; all grain-sample comparisons are evaluated using L1 labels.','',
                '| Test Family | Comparisons | Improved | Worsened | No Clear Change |','|---|---:|---:|---:|---:|']
        for family in FAMILY_COUNTS:
            group=contrasts[contrasts.family==family]
            lines.append(f"| {family} | {len(group)} | {(group.verdict=='improvement').sum()} | {(group.verdict=='worse').sum()} | {(group.verdict=='no clear change').sum()} |")
        lines+=['','Improvement requires simultaneously satisfying Holm p<0.05, ΔR²≥0.01, and a 95% interval lower bound >0; worsening requires an interval upper bound <0. All others are classified as no clear change.',
                f"Independent recomputation of 50 items, maximum absolute difference: {independent['max_abs_diff']:.3g}.",'']
    lines+=['## Execution Status','']
    if inventory:
        lines.append(f"Task list: {len(inventory.get('jobs',[]))} units; full-budget pilot subset: {inventory.get('pilot_count','Unknown')} units.")
    for stage in ('pilot','full'):
        runtime=read(out/'scheduler'/stage/'status.json')
        if runtime:
            lines.append(f"- {stage}: status {runtime.get('status')}, completed {runtime.get('completed',0)}/{runtime.get('total','?')}, running {len(runtime.get('running',[]))}, pending {runtime.get('pending','?')}. Recorded time {runtime.get('updated','Unknown')}.")
            if runtime.get('failures'):lines.append(f"  Recorded {len(runtime['failures'])} failures; see scheduler/{stage}/status.json for details.")
    if not any((out/'scheduler'/stage/'status.json').is_file() for stage in ('pilot','full')):
        lines.append('No scheduler status record found in this directory; cannot confirm from this whether the remote process has started.')
    lines+=['','| Gate | Recorded Status |','|---|---|']
    for gate in ('G1','G2','G3','G4','G5'):
        record=gates.get(gate,{})
        if not record:
            candidates={'G1':'gate1_effective_result.json','G2':'gate2_result.json','G3':'gate3_result.json','G4':'gate4_result.json','G5':'gate5_result.json'}
            record=read(out/candidates[gate],{})
        text=record.get('status','No record yet')
        if gate=='G4' and record.get('base_audit_passed') and not record.get('passed'):
            text+='(Basic audit passed, full pilot audit pending)'
        lines.append(f'| {gate} | {text} |')
    lines+=['','## Tuning Audit','',f'Currently verifiable non-debug complete model units: {len(records)}.']
    if len(convergence):
        lines += [f"Of these, {int(convergence.converged.fillna(False).sum())} converged, and {int(edges.edge_unresolved.sum())} still have unresolved endpoints.",
                  'Tuning plots only show the actually saved inner-loss trajectories; they are not used to reselect models from outer-test results.',
                  'See stats/edge_summary.csv, stats/convergence_summary.csv, and stats/tuning_curves.csv for details.']
    if issues:lines.append(f'{len(issues)} additional items from legacy source code or validation anomalies were not included in this report; see report_manifest.json for details.')
    lines+=['','## Evidence and Scope','',
            '- Leaf: 5 targets, grain: 9 targets; outer 7-fold, inner 6-fold, fixed seed 20261028.',
            '- The legacy grid baseline retains locked math; G2 uses the original five-fold validation. The new seven-fold scheme uniformly uses an effective-kinship exclusion design.',
            '- AMP components are kept separate from the regular candidate pool; G13 can only be evaluated when annotation input with coverage validation is available, otherwise it is marked as not evaluated.',
            '- Full pilot, debug validation, and actual full-scale scientific results are recorded separately; this report does not treat simulated or debug output as the primary test result.']
    if contrasts is not None:lines+=['','Full values are in stats/metrics_all.csv and stats/contrasts.csv; forest plots are in figures/forest_F12a.png through forest_F12d.png.']
    if not_ready:lines+=['','Reasons final results are not yet available: '+'; '.join(not_ready)+'.']
    report=out/'results_summary.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest=dict(status='scientific_results_complete' if contrasts is not None else 'run_status_only',
                  primary_tests_reported=50 if contrasts is not None else 0,actual_complete_model_units=len(records),
                  not_ready_reasons=not_ready,excluded_artifacts=issues,
                  generated_files={str(p.relative_to(out)):sha256(p) for p in [report,*outputs]},
                  script_sha256=sha256(Path(__file__)),
                  input_status_files={str(p.relative_to(out)):sha256(p) for p in
                    [out/'job_inventory.json',out/'gates.json',stats/'statistics_status.json',out/'independent_recomputation.json',stats/'contrasts.csv'] if p.is_file()})
    write_json(out/'report_manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--paths',type=Path)
    args=parser.parse_args()
    out=args.out or (Path(read(args.paths)['out']) if args.paths else None)
    if out is None:parser.error('--out or --paths is required')
    result=generate_report(out)
    print(json.dumps(result,ensure_ascii=True))
    return 0


if __name__=='__main__':raise SystemExit(main())
