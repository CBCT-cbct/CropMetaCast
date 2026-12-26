"""Render a Chinese report from inspected step18 result files after authorization."""
import argparse
import json
from collections import Counter
from pathlib import Path

from tuning_ext_fig import read_rows
from tuning_ext_stats import require_authorization


def _table(rows,columns):
    def escape(value):
        return str(value if value is not None else '').replace('|','\\|').replace('\n',' ')
    result=['| '+' | '.join(columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    result.extend('| '+' | '.join(escape(row.get(k,'')) for k in columns)+' |' for row in rows)
    return '\n'.join(result)


def write_report(root, protocol, *, authorization=None):
    require_authorization(authorization)
    from tuning_ext_common import safe_path
    from tuning_ext_registry import write_csv
    root=safe_path(root)
    primary=read_rows(root/'stats/contrasts_primary.csv')
    secondary=read_rows(root/'stats/contrasts_secondary.csv')
    sensitivity=read_rows(root/'stats/contrasts_sensitivity.csv')
    contributions=read_rows(root/'stats/module_contributions.csv')
    expected={x['id'] for x in protocol['tests']['primary_list']}
    if {x['id'] for x in primary}!=expected or len(primary)!=242:
        raise ValueError('Report requires all 242 fixed primary tests')
    independent=json.loads((root/'independent_recomputation.json').read_text(encoding='utf-8-sig'))
    if independent.get('status')!='PASS':
        raise ValueError('Report requires a passed independent recomputation')
    summary=[]
    for code in ('P1','P2','P3','P4','P5'):
        selected=[x for x in primary if x['test_type']==code]
        tuning=Counter(x['verdict_tuning'] for x in selected)
        unified=Counter(x['verdict_pm002'] for x in selected)
        summary.append(dict(test=code,n=len(selected),improved_tuning=tuning['improved'],worse_tuning=tuning['worse'],
                            unclear_tuning=tuning['no clear change'],improved_pm002=unified['improved'],worse_pm002=unified['worse'],
                            unclear_pm002=unified['no clear change']))
    write_csv(root/'stats/report_counts.csv',summary)
    # Render numeric strings read back from their durable source rather than reformatting estimates.
    summary=read_rows(root/'stats/report_counts.csv')
    gates=[]
    gate_root=Path(root)/'gates'
    if gate_root.exists():
        for path in sorted(gate_root.glob('*.json')):
            value=json.loads(path.read_text(encoding='utf-8-sig'))
            gates.append(dict(file=path.name,status=value.get('status','status not recorded')))
    deviation_file=root/'deviations.json'
    deviations=deviation_file.read_text(encoding='utf-8-sig') if deviation_file.exists() else 'deviations.json not provided; this cannot be used to infer that there are no deviations.'
    sensitive=[]
    main={r['id']:r for r in primary}
    for family in protocol['tests']['holm_families']:
        compared=[r for r in sensitivity if r.get('variant')=='convex' and r.get('source_id') in family['test_ids']]
        if len(compared)!=family['size']:
            raise ValueError('Incomplete convex sensitivity family in report')
        changed=sum(r['verdict_tuning']!=main[r['source_id']]['verdict_tuning'] for r in compared)
        sensitive.append(dict(family=family['family'],changed=changed,n=len(compared),
                              stacker_sensitive=changed/len(compared)>.2))
    write_csv(root/'stats/stacker_sensitivity.csv',sensitive)
    evidence=[{k:r.get(k,'') for k in ('id','test_type','family','class','tissue','target','scheme','module','dR2','dR2_lo','dR2_hi','p_holm','verdict_tuning','verdict_pm002')} for r in primary]
    write_csv(root/'evidence_matrix_step18.csv',evidence)
    title='Submodel, module contribution, and sensitivity results' if authorization.kind=='unblinded' else 'Pipeline dry run (not real label results)'
    text=['# '+title,'',
          'Primary metric is the L1 evaluation label; seven outer folds are combined to compute R²; all paired comparisons use the same evaluation rows.'
          'Ward-50 paired bootstrap uses 10,000 locked weight replicates. Primary tests apply Holm correction across 44 locked families; secondary tests apply BH correction.',
          '', '## Primary Test Summary','',_table(summary,list(summary[0])),
          '', 'Two decision rules are listed together: the primary rule takes precedence, with the ±0.02 rule reported alongside. An upper interval bound below zero is sufficient for the primary rule to classify as worse; improvement additionally requires corrected p < 0.05, an increment of at least 0.01, and a lower interval bound above zero.',
          '', '## Module Independent Contribution, Individual Contribution, and Overlap','',_table(contributions,list(contributions[0])),
          '', 'Independent contribution comes from module ablation within A_pre; individual contribution comes from addition at the reference level or leaf-reversal comparison. M_Gext is only testable when G1 is retained within the G portion. M_L3 does not enter A_pre and is only tested in P5.',
          '', '## Convex Combination Sensitivity','',_table(read_rows(root/'stats/stacker_sensitivity.csv'),['family','changed','n','stacker_sensitive']),
          '', 'Full label sensitivity values are in [contrasts_sensitivity.csv](stats/contrasts_sensitivity.csv). These scores retain the original stacking weights and module selection.',
          '', '## Gating and Deviations','',_table(gates,['file','status']),
          '', 'Independent recomputation: '+json.dumps(independent,ensure_ascii=False),
          '', 'Deviation record:','```json',deviations,'```',
          '', '## Interpretation Boundaries','',
          'The member evidence for A_evid comes from earlier stages of the same batch of data; its benefit may be affected by selection bias, and is included only as a secondary description.'
          'Multiple locus modules may capture the same region, so single-module removal and group removal cannot substitute for each other.'
          'G5 (BayesB) continues to use fixed components; its previous convergence issues still need to be noted.'
          'This is a re-evaluation on the same CUBIC data and cannot replace external data validation.',
          '', '## All Primary Tests','',_table(primary,protocol['outputs']['contrast_columns']),
          '', 'Secondary tests are in [contrasts_secondary.csv](stats/contrasts_secondary.csv); the complete evidence matrix is in [evidence_matrix_step18.csv](evidence_matrix_step18.csv).','']
    path=root/'results_summary_step18.md'
    path.write_text('\n'.join(text),encoding='utf-8')
    paper=['# Paper Material','',
           'Sub-models and module comparisons were pre-specified for this step; the metric is the R² of the seven pooled outer folds, with a Ward-50 paired bootstrap and multiple-comparison correction within families.',
           '',_table(summary,list(summary[0])),
           '', 'A_evid uses prior evidence from the same data; L3 is tested only in the reference model. Full estimates and both sets of determinations are in the report and evidence matrix.','']
    (root/'paper_notes_step18.md').write_text('\n'.join(paper),encoding='utf-8')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',required=True)
    parser.add_argument('--authorization',required=True)
    args=parser.parse_args()
    import os
    os.environ['R18_PATHS']=args.paths
    from tuning_ext_common import load_paths,require_stage
    from tuning_ext_registry import load_design
    from tuning_ext_stats import authorization_from_file
    paths=load_paths(args.paths)
    auth=authorization_from_file(args.authorization)
    if auth.kind=='unblinded': require_stage('C8',paths)
    elif auth.kind=='permuted': require_stage('B',paths)
    root=Path(paths['OUT18'])/{'synthetic':'synthetic','permuted':'dryrun','unblinded':''}[auth.kind]
    write_report(root,load_design(paths),authorization=auth)


if __name__=='__main__':
    main()
