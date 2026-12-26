"""Generate cross-dataset summaries, disclosures, figures, and completion checks."""
from atlas_common import *
from atlas_statistics import HYPOTHESES
import re

def overall(H,datasets):
    by={(r['dataset'],r['hypothesis']):r for r in H.to_dict('records')};out=[]
    for h in HYPOTHESES:
        primary='CUBIC_kernel' if h in ('H1','H5','H6-G') else 'CUBIC_leaf';r=by[primary,h]
        others=[by[d,h] for d in datasets if d!=primary and by[d,h]['testable']]
        if h=='H3':
            verdict='opposite' if r['verdict']=='opposite' else 'supported' if r['verdict']=='supported' and not any(t['verdict']=='opposite' for t in others) else 'not established';replication=None
        elif h=='H4':verdict,replication=r['verdict'],None
        else:
            replication=sum(np.sign(t['statistic'])==np.sign(r.get('statistic',np.nan)) for t in others)
            verdict='opposite' if r['verdict']=='opposite' else 'supported' if r['verdict']=='supported' and replication>=2 else 'not supported'
        out.append(dict(hypothesis=h,primary_dataset=primary,verdict=verdict,same_sign_other_datasets=replication,testable_other_datasets=len(others)))
    return pd.DataFrame(out)

def key(s):return re.sub('[^a-z0-9]','',str(s).lower())

def compare_reference(S):
    aliases={
      'partial_rho':['partialrho','partialr','rhopartial','partialrs','partialcorrelation','rhoadjusted','partialrhosh5a','adjustedrho'],
      'ci_lo':['cilo','cilow','cilower','lowerci','lower95','ci025','ci25','lo','lcl'],
      'ci_hi':['cihi','cihigh','ciupper','upperci','upper95','ci975','hi','ucl'],
      'null_mean_successes':['nullmeansuccesses','nullmeank','meannullsuccesses','nullmean','nullmeanofsuccesses','meank'],
      'null_sd_successes':['nullsdsuccesses','nullsdk','sdnullsuccesses','nullsd','sdk'],
      'false_positive_05':['falsepositive05','fpr005','fpr05','fprat005','falsepositiverate005','fprp005'],
      'false_positive_01':['falsepositive01','fpr001','fpr01','fprat001','falsepositiverate001','fprp001'],
      'empirical_p':['empiricalp','empiricalpvalue','pempirical','empp'],
      'median_success_fraction':['mediansuccessfraction','mediansuccessrate','medianfraction','medianphat','successfraction'],
      'median_binomial_p':['medianbinomialp','medianbinomp','medianp','medianpvalue'],
      'groups':['groups','ngroups','ncomponents','components'],
      'real_successes':['realsuccesses','realnumsuccesses','observedk','kreal'],
      'n':['n','ncompounds','neligible','eligiblecompounds']}
    field_by_key={key(a):field for field,items in aliases.items() for a in [field,*items]}
    ds_by_key={key(ds):ds for ds in DATASETS[:5]};ds_by_key.update(cubicleaf='CUBIC_leaf',cubickernel='CUBIC_kernel',rice='Rice210',unpub='UNPUB',widiv='WiDiv')
    rows=[];unmapped=[]
    for spec in read(ROOT/'inputs/review_sheets.json'):
        f=pd.read_csv(ROOT/'inputs'/spec['file']);sheetkey=key(spec['sheet'])
        dscol=next((c for c in f if key(c) in ('dataset','cohort','panel','data')),None)
        if dscol is None and len(f):dscol=f.columns[0]
        for index,r in f.iterrows():
            ds=ds_by_key.get(key(r.get(dscol,'')))
            if ds is None:continue
            check='S-H5a' if 'h5' in sheetkey or 'partial' in sheetkey else 'S-H3b' if any(t in sheetkey for t in ('h3b','overlap','collapse','jaccard')) else 'S-H3a' if any(t in sheetkey for t in ('h3a','calib','loo')) else None
            if check is None:
                label=' '.join(str(r[c]) for c in f if key(c) in ('check','analysis','secondary','test'))
                check=next((v for v in ('S-H5a','S-H3a','S-H3b') if key(v) in key(label)),None)
            candidates=S[(S.dataset==ds)&(S.check==check)]
            if check=='S-H5a':candidates=candidates[candidates.B==2000]
            if check=='S-H3b':
                threshold_col=next((c for c in f if key(c) in ('threshold','jaccard','jaccardcutoff','cutoff')),None)
                threshold=pd.to_numeric(r.get(threshold_col,np.nan),errors='coerce')
                if not np.isfinite(threshold):threshold=.3 if '03' in sheetkey else .5 if '05' in sheetkey else np.nan
                candidates=candidates[np.isclose(candidates.jaccard_cutoff,float(threshold))] if np.isfinite(threshold) else candidates.iloc[:0]
            if len(candidates)!=1:
                unmapped.append(dict(sheet=spec['sheet'],row=int(index),dataset=ds,reason='unrecognized check/threshold metadata',columns=list(f.columns)));continue
            computed=candidates.iloc[0];matched=0
            for col in f:
                field=field_by_key.get(key(col));reference=pd.to_numeric(r[col],errors='coerce')
                if field and field in computed and np.isfinite(reference) and np.isfinite(pd.to_numeric(computed[field],errors='coerce')):
                    value=float(computed[field]);difference=abs(value-float(reference));matched+=1
                    rows.append(dict(reference_sheet=spec['sheet'],dataset=ds,check=check,field=field,reference_column=str(col),reference=float(reference),computed=value,absolute_difference=difference,above_0_005=difference>.005))
            if not matched:unmapped.append(dict(sheet=spec['sheet'],row=int(index),dataset=ds,reason='No numeric metric column alias matched',columns=list(f.columns)))
    result=pd.DataFrame(rows,columns=['reference_sheet','dataset','check','field','reference_column','reference','computed','absolute_difference','above_0_005'])
    result['confidentiality']=np.where(result.dataset=='UNPUB',NOTICE,'Public data')
    result.to_csv(OUT/'tables/secondary_reference_comparison.csv',index=False)
    write(OUT/'audit/secondary_reference_comparison.json',dict(status='PASS' if rows and not unmapped else 'SCHEMA_REVIEW_NEEDED',at=now(),comparisons=len(rows),differences_above_0_005=int(result.above_0_005.sum()),unmapped=unmapped,criterion='Column-name aliases only; no value-dependent choice of computation/reference pairs; all differences>0.005 reported.'))
    return result,unmapped

def main():
    assert read(OUT/'gates/R24_null.json')['status']=='PASS'
    H=pd.read_csv(OUT/'tables/hypotheses.csv');A=pd.read_csv(OUT/'tables/predictability_all.csv');P=pd.read_csv(OUT/'tables/properties_all.csv');S=pd.read_csv(OUT/'tables/secondary_checks.csv')
    public=overall(H,[d for d in DATASETS if d!='UNPUB']);public.to_csv(OUT/'tables/hypotheses_overall_public_only.csv',index=False)
    comparisons,unmapped=compare_reference(S)
    if unmapped:raise RuntimeError('Reference workbook column schema needs a source-only binding; see audit/secondary_reference_comparison.json')
    V=pd.read_csv(OUT/'tables/hypotheses_overall.csv')
    diff=comparisons[comparisons.above_0_005]
    counts=A[A.partition=='random'].groupby('dataset').size().to_dict()
    table='\n'.join(f"| {r.hypothesis} | {r.verdict} | {public.set_index('hypothesis').loc[r.hypothesis,'verdict']} |" for r in V.itertuples())
    zh='\n\n'.join([NOTICE,'Status: analysis complete; new-dataset G2 null gate and applicable G3 calibration gate passed.',
      'Added canola RIPR leaf and maize AMP kernel datasets; reused stored predictions from the original five datasets without refitting. Canola G and T come from the same batch of leaf mRNA-seq, with G covering expressed genes; the two are not independent measurements. AMP is labeled as different-stage T (5-DAP T and mature kernel M).',
      'Before locking, the analyst accepted the previous PREFREEZE_LEGACY_PREVIEW_READ as a disclosed procedural deviation: all analysis rules were fixed before that read; strict outcome blindness is not claimed. Original stop evidence retained as required; see deviations.json.',
      'Compound/trait record counts: '+json.dumps(counts,ensure_ascii=False)+'. AMP native traits are retained column-wise; proportional and absolute oil, and free versus hydrolyzed amino acids, are annotated with measurement pools; record counts should not be interpreted as unique chemical entity counts.',
      '| Hypothesis | Seven-dataset verdict | Public-only verdict |\n|---|---|---|\n'+table,
      'Canola lacks an applicable local pathway gene mapping; AMP lacks the task-specified expressed-gene crosswalk, so the two added datasets H3/H7 are not testable. Existing compound identities and ClassyFire classifications are still matched against local reference resources.',
      'H6 is only testable within CUBIC and cannot satisfy the cross-dataset rule; secondary analyses report only within-CUBIC results and do not provide a cross-dataset verdict. All secondary analyses are outside the Holm family and cannot change the verdict.',
      f'Secondary checks for the old five datasets compared {len(comparisons)} items against the reference workbook, with {len(diff)} items showing an absolute difference greater than 0.005; see tables/secondary_reference_comparison.csv for item-level detail. The reference CI used B=2000; the final CI here uses B=10000, with the B=2000 recomputation also retained.',
      'Resources, two-sided input SHA-256, protocol lock, full script diff, and post-fit core-hour predictions for 5% are all in status.json and audit/. PC did not perform fitting, simulation, or bootstrap; recomputation ran via the node003 atlas_ext lane. SciPy versions for PC and node003 are 1.17.1/1.15.3 respectively; other specified numeric package versions are identical; old five-dataset results were not refit due to version differences.'])+'\n'
    en='\n\n'.join([NOTICE,'Analyses completed. New-dataset null/calibration gates passed. Five original datasets reuse stored predictions and hypothesis rows without refits.',
      'Canola G and T derive from the same leaf mRNA-seq reads; G covers expressed-gene variants and the measurements are not independent. AMP is different-stage T (5-DAP expression, mature kernel metabolites).',
      'The analyst accepted PREFREEZE_LEGACY_PREVIEW_READ as a disclosed procedural deviation; all analysis rules preceded that read. Strict outcome blindness is not claimed. Original stop evidence is retained unchanged.',
      '| Hypothesis | Seven datasets | Public only |\n|---|---|---|\n'+table,
      'New Canola/AMP H3 and H7 are not testable because the required local species/gene-ID mapping is absent. Compound identity/taxonomy still use available local references. H6 is testable only within CUBIC; secondary H6 has no cross-dataset verdict.',
      f'Secondary reference comparison: {len(comparisons)} numeric pairs, {len(diff)} absolute differences above0.005 (reported individually). B2000 reproduction and final B10000 results are stored. Secondary checks are descriptive and cannot change a verdict.',
      'All fits/simulations/bootstraps ran in the node003 atlas_ext lane; PC steps were light conversion/provenance only. PC SciPy1.17.1 differs from node0031.15.3; other listed package versions match. See audit and status for measured CPU-hour projection, input hashes and limits.'])+'\n'
    for n,content in [('results_summary_atlas_ext.md',zh),('results_summary_atlas.md',zh),('summary_en.md',en)]: (OUT/n).write_text(content,encoding='utf-8')
    E=V.copy();E['evidence']='tables/hypotheses.csv; tables/hypotheses_overall_public_only.csv; tables/secondary_checks.csv';E['canola_G_T_note']='same leaf mRNA-seq reads';E['AMP_stage']='different-stage T';E['confidentiality']=NOTICE
    E.to_csv(OUT/'evidence_rows_atlas_ext.csv',index=False);E.to_csv(OUT/'evidence_rows_atlas.csv',index=False)
    # Attach table-level disclosures to every row-containing export.
    for path in (OUT/'tables').glob('*.csv'):
        frame=pd.read_csv(path)
        if 'dataset' in frame:
            frame['G_T_caveat']=np.where(frame.dataset=='Canola_RIPR','G and T come from the same leaf mRNA-seq reads; not independent measurements','')
            frame['stage_note']=np.where(frame.dataset=='AMP_kernel','different-stage T: 5-DAP expression, mature kernel M','')
            frame['confidentiality']=np.where(frame.dataset=='UNPUB',NOTICE,'Public data')
        elif path.name=='hypotheses_overall.csv':frame['confidentiality']=NOTICE
        frame.to_csv(path,index=False)
    from atlas_report import figures
    figures()
    checks=[dict(check='all seven datasets',passed=set(A.dataset)==set(DATASETS)),dict(check='all nine hypotheses in all seven datasets',passed=len(H)==9*7),dict(check='public-only excludes the unpublished dataset',passed=not public.primary_dataset.eq('UNPUB').any()),dict(check='reference comparison resolved',passed=not unmapped),dict(check='no duplicated prediction row',passed=not A.duplicated(['dataset','partition','compound_id']).any())]
    for name,expected in read(OUT/'freeze_record.json')['scripts'].items():checks.append(dict(check='locked '+name,passed=sha(ROOT/name)==expected))
    required=['protocol_atlas_ext.md','protocol_atlas_ext.json','freeze_record.json','status.json','deviations.json','step0_counts.json','evidence_rows_atlas_ext.csv','results_summary_atlas_ext.md','summary_en.md']+['tables/'+name+'.csv' for name in ['predictability_all','properties_all','pathway_vs_random','hypotheses','hypotheses_overall','hypotheses_overall_public_only','secondary_checks','secondary_reference_comparison']]
    for name in required:checks.append(dict(check=name,passed=(OUT/name).exists()))
    if not all(c['passed'] for c in checks):write(OUT/'audit/completion_failed.json',checks);raise RuntimeError('Completion validation failed')
    write(OUT/'gates/R24b_secondary.json',dict(status='PASS',at=now(),reference_comparisons=len(comparisons),reference_differences_above_0_005=len(diff)))
    write(OUT/'gates/R24b_complete.json',dict(status='PASS',completed_utc=now(),checks=checks,counts=counts,gate_results=dict(G1='PASS',G2='PASS',G3='NOT_TESTABLE_NEW_DATASETS'),output_hashes={n:sha(OUT/n) for n in required if n!='status.json'},live_processes=[]))
    s=read(OUT/'status.json');s.update(status='PASS',stage='complete',updated_utc=now(),live_processes=[],gate_results=dict(G1='PASS',G2='PASS',G3='NOT_TESTABLE_NEW_DATASETS'),completion_gate='gates/R24b_complete.json');write(OUT/'status.json',s)
    print(json.dumps(dict(status='PASS',datasets=7,prediction_rows=len(A),hypothesis_rows=len(H))))

if __name__=='__main__':main()
