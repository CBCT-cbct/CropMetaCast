"""Prespecified descriptive secondary checks; every simulation runs on node003."""
from atlas_common import *
from atlas_statistics import association,seed_for
from scipy import stats

def partial(frame):
    return association(frame.largest_locus_share.to_numpy(float),frame.r_G_over_sqrt_h2.to_numpy(float),frame.h2_snp.to_numpy(float),np.repeat('all',len(frame)))[:2]

def h5(frame,B):
    dataset=frame.dataset.iloc[0] if len(frame) else ''
    frame=frame[np.isfinite(frame[['largest_locus_share','r_G_over_sqrt_h2','h2_snp']]).all(axis=1)].reset_index(drop=True)
    if len(frame)<4:return dict(check='S-H5a',dataset=dataset,B=B,n=len(frame),status='not testable')
    rho,p=partial(frame);values=[];rng=np.random.default_rng(seed_for(frame.dataset.iloc[0],'S-H5a','CI'))
    for _ in range(B):
        r,_=partial(frame.iloc[rng.integers(0,len(frame),len(frame))])
        if np.isfinite(r):values.append(r)
    lo,hi=np.quantile(values,[.025,.975]) if values else (np.nan,np.nan)
    return dict(check='S-H5a',dataset=frame.dataset.iloc[0],B=B,n=len(frame),partial_rho=rho,p=p,ci_lo=lo,ci_hi=hi)

def h3_checks(ds,A,sets):
    if not len(A):return [dict(check='S-H3a',dataset=ds,status='not testable'),dict(check='S-H3b',dataset=ds,status='not testable')]
    controls=np.asarray([json.loads(row.random_R2_values)+[row.calibration_R2] for row in A.itertuples()],float)
    successes=[]
    for i in range(201):successes.append(int((controls[:,i]>np.quantile(np.delete(controls,i,axis=1),.95,axis=1)).sum()))
    n=len(A);real=int((A.pathway_R2>A.random_R2_q95).sum());nullp=np.array([stats.binomtest(k,n,.05,alternative='greater').pvalue for k in successes])
    rows=[dict(check='S-H3a',dataset=ds,status='OK',n=n,real_successes=real,null_mean_successes=float(np.mean(successes)),null_sd_successes=float(np.std(successes,ddof=1)),false_positive_05=float(np.mean(nullp<.05)),false_positive_01=float(np.mean(nullp<.01)),empirical_p=float((1+np.sum(np.asarray(successes)>=real))/202))]
    paths=[set(sets.get(str(t),[])) for t in A.compound_id]
    observed=(A.pathway_R2>A.random_R2_q95).to_numpy(bool)
    for cutoff in (.5,.3):
        parent=list(range(n))
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        for i in range(n):
            for j in range(i):
                union=paths[i]|paths[j]
                if union and len(paths[i]&paths[j])/len(union)>=cutoff:parent[find(i)]=find(j)
        grouped={}
        for i in range(n):grouped.setdefault(find(i),[]).append(i)
        groups=list(grouped.values());rng=np.random.default_rng(20261113);fractions=[];pvalues=[]
        for _ in range(2000):
            selected=[g[int(rng.integers(0,len(g)))] for g in groups];k=int(observed[selected].sum());m=len(selected)
            fractions.append(k/m);pvalues.append(stats.binomtest(k,m,.05,alternative='greater').pvalue)
        rows.append(dict(check='S-H3b',dataset=ds,status='OK',jaccard_cutoff=cutoff,groups=len(groups),draws=2000,seed=20261113,median_success_fraction=float(np.median(fractions)),median_binomial_p=float(np.median(pvalues))))
    return rows

def main():
    assert read(OUT/'gates/R24_null.json')['status']=='PASS'
    A=pd.read_csv(OUT/'tables/predictability_all.csv');P=pd.read_csv(OUT/'tables/properties_all.csv')
    merged=A[A.partition=='random'].merge(P[P.partition=='random'][['dataset','compound_id','h2_snp','largest_locus_share']],on=['dataset','compound_id'],validate='one_to_one')
    pathway=pd.read_csv(OUT/'tables/pathway_vs_random.csv');checks=[]
    # First reproduce all three old-dataset checks at the workbook's B=2000.
    for ds in DATASETS[:5]:
        checks.append(h5(merged[merged.dataset==ds],2000))
        sets=read(ROOT/'legacy/setup'/ds/'pathway_sets.json')
        checks+=h3_checks(ds,pathway[pathway.dataset==ds].reset_index(drop=True),sets)
    from atlas_ext_finalize import compare_reference
    reproduction=pd.DataFrame(checks)
    reproduction['confidentiality']=np.where(reproduction.dataset=='UNPUB',NOTICE,'Public data')
    reproduction.to_csv(OUT/'tables/secondary_old_five_reproduction.csv',index=False)
    _,unmapped=compare_reference(reproduction)
    if unmapped:raise RuntimeError('Review workbook schema requires a source-only column binding before final secondary analyses')
    for ds in DATASETS:
        checks.append(h5(merged[merged.dataset==ds],10000))
        if ds in NEW_DATASETS:
            sets=read(OUT/'setup'/ds/'pathway_sets.json')
            checks+=h3_checks(ds,pathway[pathway.dataset==ds].reset_index(drop=True),sets)
    for ds in DATASETS:
        checks.append(dict(check='S-H6',dataset=ds,status='Within-CUBIC only; cross-dataset rule cannot be met' if ds.startswith('CUBIC') else 'not testable',cross_dataset_verdict='not issued'))
    output=pd.DataFrame(checks);output['confidentiality']=np.where(output.dataset=='UNPUB',NOTICE,'Public data')
    output.to_csv(OUT/'tables/secondary_checks.csv',index=False)
    # All reference sheets and computed B2000 values are preserved for explicit, auditable comparison.
    comparisons=[]
    for spec in read(INPUT_REVIEW()/'review_sheets.json'):
        frame=pd.read_csv(INPUT_REVIEW()/spec['file'])
        frame['reference_sheet']=spec['sheet'];frame.to_csv(OUT/'audit'/('reference_'+spec['file']),index=False)
    write(OUT/'gates/R24b_secondary.json',dict(status='COMPUTED_REFERENCE_COMPARISON_PENDING',at=now(),rows=len(output),B=10000,reproduction_B=2000))
    print(json.dumps(dict(stage='secondary_computed',rows=len(output))))

def INPUT_REVIEW():return ROOT/'inputs'
if __name__=='__main__':main()
