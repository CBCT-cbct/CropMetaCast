"""Primary-family bookkeeping, manuscript artifacts, and checkpointed status."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv,json,hashlib,sys
from datetime import datetime,timezone
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'out'
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def status(**kwargs):
    d=read(OUT/'status.json');d.update(updated_at=now(),**kwargs);write(OUT/'status.json',d)
def smoke_gate():
    j=read(OUT/'gates/R26_smoke_jh3.json');g=read(OUT/'gates/gs2_smoke.json')
    passed=j['status']==g['status']=='PASS'
    d={'status':'PASS' if passed else 'FAIL','completed_at':now(),'datasets':50,'J_H3_panels':20,'J_H3_p_denominator':21,'GS2_pairings':720,'stop_at':11,'J_H3_count':j['count_p_lt_0_05'],'GS2_count':g['significant_strict_p_below_005'],'J_H3':j,'GS2':g,'interpretation':'Software smoke only; no calibration claim'}
    write(OUT/'gates/R26_smoke.json',d)
    if not passed:
        write(OUT/'gates/R26_stop.json',{'status':'STOP','reason':'Smoke S failed','observed_primary_results_computed':False,'gate':d,'created_at':now()})
        status(status='STOPPED_SMOKE_FAILURE',running=None,step_done='Smoke S',resume='Investigate software; affected analysis change requires lead analyst erratum')
        reports();raise RuntimeError('Mandatory Smoke S failed')
    status(step_done='Smoke S',running='J-H3 primary',smoke_status='PASS')
def family():
    assert read(OUT/'gates/R26_smoke.json')['status']=='PASS'
    j=read(OUT/'tables/jh3_summary.json');g=read(OUT/'tables/gs2_summary.json');s=j['statistic']
    p=np.array([s['p'],g['p_exact']],float);order=np.argsort(p,kind='stable');q=np.empty(2);q[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.array([2,1])))
    rows=[]
    for i,(name,stat,est,n) in enumerate([('J-H3','Delta',s['delta'],j['targets']),('GS2','D_bal',g['D_bal'],sum(g['target_counts'].values()))]):
        verdict=('pathway genes carry more predictive information than random genes of the same number' if q[i]<=.05 else 'not rejected; report Delta and null quantiles; no equivalence verdict') if i==0 else ('true class/function pairing has stronger association than alternative pairings' if q[i]<=.05 else 'not rejected; report D_bal and pairing-null quantiles')
        rows.append({'test':name,'statistic':stat,'estimate':est,'p_raw':float(p[i]),'p_holm':float(q[i]),'holm_family_size':2,'significant':bool(q[i]<=.05),'verdict':verdict,'gate_status':'PASS','n':n})
    pd.DataFrame(rows).to_csv(OUT/'tables/primary_family.csv',index=False)
    evidence=OUT/'evidence_rows_rice_bio.csv'
    with evidence.open(encoding='utf-8-sig',newline='') as f:header=next(csv.reader(f))
    with evidence.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header);w.writeheader()
        for r in rows:
            w.writerow(dict(analysis=r['test'],dataset='Rice210',partition='random' if r['test']=='J-H3' else 'all_210_lines',status='complete',reason=r['verdict'],n=r['n'],source_table='out/tables/primary_family.csv',source_row=r['test'],public_only=True,statistic=r['statistic'],estimate=r['estimate'],p_value=r['p_raw'],p_holm=r['p_holm'],holm_family_size=2))
    status(step_done='primary family',running='secondary analyses in protocol order',fits_completed=48240+252000,correlations_completed=51,primary_family_complete=True)
    print(json.dumps(rows))
def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.joinpath('figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,3,figsize=(13,3.8))
    J=pd.read_csv(OUT/'tables/jh3_rice.csv');N=pd.read_csv(OUT/'tables/jh3_null.csv');G=pd.read_csv(OUT/'tables/gs2_matrix_A.csv',index_col=0)
    ax[0].scatter(J.random_R2_median,J.pathway_R2,s=15,alpha=.7)
    lim=[min(J.random_R2_median.min(),J.pathway_R2.min()),max(J.random_R2_median.max(),J.pathway_R2.max())];ax[0].plot(lim,lim,c='grey',lw=.8);ax[0].set(xlabel='Median random-set R²',ylabel='Pathway-set R²',title='J-H3: 48 tier-1 compounds')
    ax[1].hist(N.Delta_null,bins=25,color='#80a6bf');ax[1].axvline(read(OUT/'tables/jh3_summary.json')['statistic']['delta'],color='#a83232',label='Observed');ax[1].set(xlabel='Panel median difference',ylabel='Panels',title='Joint panel null');ax[1].legend()
    im=ax[2].imshow(G.to_numpy(),cmap='RdBu_r',aspect='auto');ax[2].set_xticks(range(6),G.columns,rotation=70,ha='right',fontsize=7);ax[2].set_yticks(range(6),G.index,fontsize=7);ax[2].set_title('GS2 class/function association');fig.colorbar(im,ax=ax[2],shrink=.8)
    fig.tight_layout();fig.savefig(OUT/'figures/primary_rice_bio.png',dpi=220);fig.savefig(OUT/'figures/primary_rice_bio.pdf');plt.close(fig)
    if (OUT/'tables/b_rice.csv').exists():
        B=pd.read_csv(OUT/'tables/b_rice.csv');fig,ax=plt.subplots(figsize=(5,4));ax.scatter(B.seed_gain,B.leaf_gain,s=13,alpha=.65);ax.axhline(0,c='grey',lw=.5);ax.axvline(0,c='grey',lw=.5);ax.set(xlabel='Seed-condition T gain',ylabel='Leaf-2009 T gain',title='100 paired peaks');fig.tight_layout();fig.savefig(OUT/'figures/b_rice.png',dpi=220);plt.close(fig)
    if (OUT/'tables/class_predictability_rice.csv').exists():
        C=pd.read_csv(OUT/'tables/class_predictability_rice.csv');P=C.pivot(index='coarse_class',columns='score',values='median');P[['R2_G','R2_T','R2_GT','T_minus_G']].plot.bar(figsize=(10,4));plt.ylabel('Median R² or difference');plt.tight_layout();plt.savefig(OUT/'figures/class_predictability_rice.png',dpi=220);plt.close()
def reports():
    d=read(OUT/'deviations.json');st=read(OUT/'status.json');has=(OUT/'tables/primary_family.csv').exists()
    en=['# Rice210 biological interpretation',''];zh=['# Rice210 biological interpretation','']
    if has:
        P=pd.read_csv(OUT/'tables/primary_family.csv');en+=['Results (two-test Holm family):',''];zh+=['Main results (Holm family of two tests):','']
        for r in P.itertuples():
            en.append(f'- {r.test}: {r.statistic} = {r.estimate:.6g}; raw p = {r.p_raw:.6g}; Holm p = {r.p_holm:.6g}. {r.verdict}.')
            zh.append(f'- {r.test}: {r.statistic} = {r.estimate:.6g}, raw p = {r.p_raw:.6g}, Holm p = {r.p_holm:.6g}; '+('significant after multiple-comparison correction.' if r.significant else 'failed to reject the null hypothesis; this should not be interpreted as evidence of equivalence.'))
        j=read(OUT/'tables/jh3_summary.json');g=read(OUT/'tables/gs2_summary.json');s=j['statistic']
        en+=['',f"J-H3 null quantiles (2.5%, 50%, 95%, 97.5%): {s['null_quantiles']}. Own-95th-percentile successes: {s['wins']}/{j['targets']}; leave-one-panel-out p = {s['wins_p']:.6g}. Single-C-ID sensitivity: {j['single_cid_targets']} targets.",f"GS2 exact pairing-null quantiles: {g['null_quantiles']}. Sensitivities are in gs2_summary.json; these are association contrasts, with no prediction or causal claim."]
        zh+=['',f"2.5%, 50%, 95%, 97.5% quantiles of the J-H3 joint null distribution: {s['null_quantiles']}. Compounds above the 95th percentile of their respective random sets: {s['wins']}/{j['targets']}, corresponding leave-one-panel test p = {s['wins_p']:.6g}.",'See gs2_summary.json for GS2 and sensitivity analyses; interpretation is limited to category-functional set correlation pairing, not predictive or causal inference.']
        sensrows=[]
        for label,val in g['sensitivities'].items():
            sensrows.append({'sensitivity':label,'D_bal':val.get('D_bal'),'p_descriptive':val.get('p_exact',val.get('p_empirical'))})
        stable=pd.DataFrame(sensrows)
        en+=['','GS2 sensitivities (descriptive; outside the primary Holm family):','',markdown_table(stable)]
        zh+=['','GS2 sensitivity analysis (descriptive only, not included in main Holm family):','',markdown_table(stable.rename(columns={'sensitivity':'Sensitivity analysis','p_descriptive':'Descriptive p'}))]
        one=j.get('single_cid_sensitivity')
        if one:
            en+=['',f"J-H3 single-C-ID sensitivity: Delta={one['delta']:.6g}, p={one['p']:.6g} ({j['single_cid_targets']} compounds; no new fits)."]
            zh+=['',f"J-H3 single KEGG compound ID sensitivity analysis: Delta={one['delta']:.6g}, p={one['p']:.6g} ({j['single_cid_targets']} compounds, no additional fitting)."]
        pc=pd.read_csv(OUT/'tables/gs2_per_class.csv')[['function_class','targets','function_genes','diagonal_minus_row_mean']]
        en+=['','GS2 per-class contrasts (each class weighted equally):','',markdown_table(pc)]
        zh+=['','GS2 comparison of diagonal minus row mean by category (equal weight per category):','',markdown_table(pc)]
    else:
        en += [f"Current checkpoint: {st['status']}; {st.get('running')}. Primary results are pending the mandatory ordered workflow."]
        zh += [f"Current checkpoint: {st['status']}; {st.get('running')}. Main results are still pending completion in the specified order."]
    if (OUT/'gates/R26_smoke.json').exists():
        sm=read(OUT/'gates/R26_smoke.json')
        en+=['',f"Smoke S: {sm['status']}; 50 shared datasets, 20 J-H3 panels, 720 GS2 pairings. This is a software check, not a calibration claim."]
        zh+=['',f"Smoke test S: {sm['status']}; the two tests share 50 row-permutation datasets, J-H3 uses 20 panels, GS2 uses 720 pairings. This is a software check, not a calibration conclusion."]
    for fname in ['h3_atlas_rice.json','gs1_summary.json','b_rice_summary.json','gs2_go_summary.json']:
        p=OUT/'tables'/fname
        if p.exists():
            val=read(p)
            if fname=='h3_atlas_rice.json':
                txt=f"H3-atlas calibration {val['calibration']['status']}; descriptive label: {val.get('D1_descriptive_label','not evaluable')}."
                ztxt=f"H3-atlas calibration gate: {val['calibration']['status']}; descriptive label: {val.get('D1_descriptive_label','not evaluable')}. See h3_atlas_rice.json for S-H3a/S-H3b."
            elif fname=='b_rice_summary.json':
                txt=f"Difference in the T gain between the leaf-2009 and germinating-seed conditions: median paired difference {val['median_paired_difference']:.6g}, paired-line 95% CI [{val['ci_lo']:.6g}, {val['ci_hi']:.6g}], {val['valid_bootstraps']}/10000 valid resamples. This cannot be attributed to tissue alone."
                ztxt=f"B-rice: median paired difference in T gain between 2009 leaf and germinating seed conditions was {val['median_paired_difference']:.6g}, paired-material bootstrap 95% interval [{val['ci_lo']:.6g}, {val['ci_hi']:.6g}], {val['valid_bootstraps']} of 10000 valid. The difference cannot be attributed to tissue alone."
            elif fname=='gs2_go_summary.json':
                txt=f"Exploratory GO: {val['named_targets']} named targets, {val['go_sets']} sets, {val['targets_with_any_q_below_005']} targets with any within-target q<0.05. This does not control errors across targets."
                ztxt=f"Exploratory GO: {val['named_targets']} named features, {val['go_sets']} sets; {val['targets_with_any_q_below_005']} features have at least one within-feature BH q<0.05. This correction does not control the error rate across features."
            else:
                txt=f"GS1: leaf {val['leaf']['evaluable_units']}/{val['leaf']['candidate_units']} and seed {val['seed']['evaluable_units']}/{val['seed']['candidate_units']} candidate units evaluable. Nomination methods audit was not evaluable because Europe PMC full text was unavailable; independence from expression data is not established."
                ztxt=f"GS1: leaf {val['leaf']['evaluable_units']}/{val['leaf']['candidate_units']}, seed {val['seed']['evaluable_units']}/{val['seed']['candidate_units']} candidate gene units evaluable. See gs1_units.csv for IRGSP-1.0 and MSU7 coordinate audit. Europe PMC full text not accessible; audit of candidate gene nomination method not evaluable; cannot determine whether it is independent of expression data."
                for cond in ('leaf','seed'):
                    item=val[cond]
                    if item['evaluable_units']:
                        txt+=f" {cond}: mean interval percentile {item['mean_interval_percentile']:.4g}, distance-matched descriptive p={item['descriptive_p']:.4g}."
                        ztxt+=f" {'leaf' if cond=='leaf' else 'seed'}: mean percentile within interval {item['mean_interval_percentile']:.4g}, distance-matched descriptive p={item['descriptive_p']:.4g}."
            en+=['',txt];zh+=['',ztxt]
    if (OUT/'tables/h7_rice.csv').exists():
        H=pd.read_csv(OUT/'tables/h7_rice.csv')
        for r in H.itertuples():
            en+=['',f"{r.hypothesis} (descriptive): partial rho {r.partial_rho:.4g}, D4 permutation p {r.D4_permutation_p:.4g}, n={r.n}. H7a uses the KEGG pathway union size rather than an unavailable RiceCyc two-step count."]
            zh+=['',f"{r.hypothesis} (descriptive only): partial rho={r.partial_rho:.4g}, D4 permutation p={r.D4_permutation_p:.4g}, n={r.n}. H7a uses KEGG pathway union size; original RiceCyc two-step network counts are unavailable."]
    if (OUT/'tables/jh3_summary_tier2.json').exists():
        t=read(OUT/'tables/jh3_summary_tier2.json')
        en+=['',f"Tier 2 J-H3 (descriptive): {t['targets']} compounds, Delta={t['statistic']['delta']:.6g}, p={t['statistic']['p']:.6g}."]
        zh+=['',f"Secondary set J-H3 (descriptive only): {t['targets']} compounds, Delta={t['statistic']['delta']:.6g}, p={t['statistic']['p']:.6g}."]
    for name,label in [('a_rice_associations.csv','Published architecture / original mQTL architecture'),('class_predictability_rice.csv','Class predictability / class predictability'),('cross_dataset_rice_bio.csv','Cross-dataset comparison / cross-dataset comparison')]:
        if (OUT/'tables'/name).exists():
            en+=['',f"{label.split(' / ')[0]}: see [the complete table](tables/{name})."]
            zh+=['',f"{label.split(' / ')[1]}: see [full results table](tables/{name})."]
            frame=pd.read_csv(OUT/'tables'/name)
            if name=='a_rice_associations.csv':
                display=frame[['property','outcome','raw_rho','partial_rho','n','partial_n']]
                descen='Raw and SNP-heritability-adjusted Spearman correlations; largest_locus_share is the in-fold P7 comparator. Published mQTL never enter a prediction model.'
                desczh='The table below shows Spearman correlations between raw and corrected SNP heritability; largest_locus_share is the within-fold P7 control. Original mQTL information is not used in the prediction model.'
            elif name=='class_predictability_rice.csv':
                display=frame.pivot(index='coarse_class',columns='score',values='median').reset_index()
                descen='Per-class medians; these comparisons are descriptive.';desczh='The table below shows medians for each coarse class; these comparisons are descriptive only.'
            else:
                display=frame[['dataset','targets','sampling','median_R2_G','median_R2_T','median_R2_GT','median_T_minus_G']]
                descen="The complete table also contains the locked review checks. Maize J-H3 needs a separate addendum with new fits."
                desczh='The complete table also lists the locked review values. Maize J-H3 requires a separate addendum with new fits; no conclusion is drawn here.'
            en+=['',descen,'',markdown_table(display)];zh+=['',desczh,'',markdown_table(display)]
    if (OUT/'figures/primary_rice_bio.png').exists():
        en+=['','![Primary results](figures/primary_rice_bio.png)'];zh+=['','![Primary results](figures/primary_rice_bio.png)']
    en+=['','Limits stated before analysis:','', '- KEGG tier-1 coverage is 48 eligible compounds, about 40% amino acids, with only 14 groups at Jaccard >=0.3.', '- Widely targeted LC-MS gives relative quantification; most named features are putative level B identifications. Implausible rice identifications were excluded from GS2 by fixed name rules.', '- T is flag-leaf expression from 2008; leaf M is from 2009; seed M is germinating seed at 72h from 2009/2010. Genetic linkage in this biparental RIL mostly drives covariance. GS2 tests the true pairing against other pairings, not genome-wide enrichment.', '- Parental-reference microarray probes may show hybridisation differences. Cis association does not establish transcriptional regulation.', '- One population with two indica parents; no transfer claim.', '- GS1 uses mQTL discovered from the same 210 lines and is not independent validation. Null GS1 does not refute candidates acting through protein sequence. B-rice also differs in year, developmental stage, noise and heritability. All secondary results are descriptive.']
    zh+=['','Limits stated before analysis:','', '- KEGG tier-1 matching yields only 48 compounds usable for J-H3, about 40% amino acids; only 14 groups at Jaccard >=0.3.', '- Widely targeted LC-MS data are relative quantification; most named features are putative level B identifications. GS2 excluded implausible rice identifications using fixed name rules.', '- Transcriptome is flag-leaf expression at heading stage in 2008; leaf metabolome is from 2009; seed metabolome is germinating seed at 72h from 2009/2010. Genetic linkage in this biparental RIL mostly drives covariance. GS2 compares the true pairing against other pairings, not genome-wide enrichment.', '- Array probes based on a single parental reference may show hybridisation differences; cis association does not establish transcriptional regulation.', '- Only one population with two indica parents; no cross-population transfer claim is made.', '- GS1 uses the same 210 lines as the original mQTL and is not independent validation; a null result does not refute candidate genes acting through protein sequence. B-rice cannot be attributed to tissue alone — year, developmental stage, noise, and heritability also differ. All secondary analyses are descriptive only.']
    for arr,title in [(en,'Deviations and engineering choices (complete register):'),(zh,'Deviations and engineering choices (complete register):')]:
        arr+=['',title,'']
        for group in ('execution_deviations','engineering_choices'):
            for x in d.get(group,[]):arr.append('- '+x['id']+': '+json.dumps({k:v for k,v in x.items() if k!='id'},ensure_ascii=False))
        arr+=['',f"Execution checkpoint: {st['status']}. See status.json for current state and resume commands."]
    (OUT/'summary_en.md').write_text('\n'.join(en)+'\n',encoding='utf-8');(OUT/'results_summary_rice_bio.md').write_text('\n'.join(zh)+'\n',encoding='utf-8')
def markdown_table(frame):
    def fmt(v):
        if isinstance(v,(float,np.floating)):return '' if pd.isna(v) else f'{v:.5g}'
        return str(v).replace('|','/').replace('\n',' ')
    cols=list(frame.columns)
    return '\n'.join(['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])
if __name__=='__main__':
    {'smoke':smoke_gate,'family':family,'figures':figures,'reports':reports}[sys.argv[1]]()
