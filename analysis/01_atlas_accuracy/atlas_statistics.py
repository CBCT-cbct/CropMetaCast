"""Shared real/null hypothesis code. The null entry point never evaluates real associations."""
from atlas_common import *
from scipy import stats

HYPOTHESES = ('H1','H2','H3','H4','H5','H6-G','H6-T','H7a','H7b')
FAMILY = ('H2','H3','H5','H6-G','H6-T','H7a','H7b')
PROPERTY_SCOPE = ('H1','H2','H5','H6-G','H6-T','H7a','H7b')


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([SEED,*parts]).encode()).digest()[:8],'little')


def holm(p):
    p = np.asarray(p,float)
    ix = np.argsort(p,kind='stable')
    adjusted = np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    result = np.empty(len(p))
    result[ix] = adjusted
    return result


def association(x,y,h2=None,classes=None):
    m = np.isfinite(x)&np.isfinite(y)
    if h2 is not None: m &= np.isfinite(h2)
    x,y = np.asarray(x)[m],np.asarray(y)[m]
    n = len(x)
    if n<3 or np.std(x)==0 or np.std(y)==0: return np.nan,np.nan,n
    if h2 is None:
        stat,p = stats.spearmanr(x,y)
        return float(stat),float(p),n
    hr = stats.rankdata(np.asarray(h2)[m])
    cl = np.asarray(classes)[m]
    levels = sorted(set(cl))
    Z = np.column_stack([np.ones(n),hr]+[(cl==v).astype(float) for v in levels[1:]])
    rank = np.linalg.matrix_rank(Z)
    if n<=rank+2: return np.nan,np.nan,n
    xr,yr = stats.rankdata(x),stats.rankdata(y)
    xr -= Z@np.linalg.lstsq(Z,xr,rcond=None)[0]
    yr -= Z@np.linalg.lstsq(Z,yr,rcond=None)[0]
    if np.linalg.norm(xr)<1e-10 or np.linalg.norm(yr)<1e-10: return np.nan,np.nan,n
    rho = float(np.clip(np.dot(xr,yr)/(np.linalg.norm(xr)*np.linalg.norm(yr)),-1,1))
    df = n-rank-1
    t = rho*np.sqrt(df/max(1-rho*rho,1e-30))
    return rho,float(2*stats.t.sf(abs(t),df)),n


def property_test(h,P,O):
    def col(table,name):
        return table[name].to_numpy(float) if name in table else np.full(len(table),np.nan)
    if h=='H1': return association(col(P,'h2_snp'),col(O,'R2_G'))
    if h=='H2':
        gap = col(O,'R2_T')-col(O,'R2_G')
        central = P.central_carbon.to_numpy(bool)
        a,b = gap[central&np.isfinite(gap)],gap[~central&np.isfinite(gap)]
        if len(a)<2 or len(b)<2: return np.nan,np.nan,len(a)+len(b)
        return float(np.median(a)-np.median(b)),float(stats.mannwhitneyu(a,b,alternative='two-sided',method='auto').pvalue),len(a)+len(b)
    if h=='H5': return association(col(P,'largest_locus_share'),col(O,'r_G_over_sqrt_h2'))
    if h.startswith('H6'):
        return association(col(P,'run_day_variance_share'),col(O,'R2_'+h[-1]))
    if h in ('H7a','H7b'):
        return association(col(P,'log_genes_2step' if h=='H7a' else 'pathway_median_cv'),col(O,'R2_T'),col(P,'h2_snp'),P.chemical_class.to_numpy(str))
    raise ValueError(h)


def all_property_tests(P,O):
    return [dict(hypothesis=h,statistic=s,p=p,n=n,testable=bool(np.isfinite(p)))
            for h in PROPERTY_SCOPE for s,p,n in [property_test(h,P,O)]]


def adjust(rows):
    eligible = [r for r in rows if r['hypothesis'] in FAMILY and r.get('testable') and np.isfinite(r.get('p',np.nan))]
    for r,p in zip(eligible,holm([r['p'] for r in eligible])): r['p_holm'] = float(p)
    return rows


def data_for(ds):
    P = pd.read_csv(OUT / 'setup/properties_P1_P5.csv')
    P = P[P.dataset==ds].sort_values('compound_id').reset_index(drop=True)
    O = pd.read_csv(OUT / 'tables/predictability_all.csv')
    O = O[(O.dataset==ds)&(O.partition=='random')].set_index('compound_id').loc[P.compound_id].reset_index()
    I = pd.read_csv(OUT / 'tables/properties_infold.csv')
    I = I[(I.dataset==ds)&(I.partition=='random')].set_index('compound_id').loc[P.compound_id]
    P['largest_locus_share'] = I.largest_locus_share.to_numpy()
    return P,O


def bootstrap_property(h,P,O,B=10000):
    rng = np.random.default_rng(seed_for(str(P.dataset.iloc[0]),h,'CI'))
    n = len(P)
    values = []
    for _ in range(B):
        ix = rng.integers(0,n,n)
        s,_,_ = property_test(h,P.iloc[ix],O.iloc[ix])
        if np.isfinite(s): values.append(s)
    if not values: return np.nan,np.nan,0
    lo,hi = np.quantile(values,[.025,.975])
    return float(lo),float(hi),len(values)


def bootstrap_median(x,seed,B=10000):
    x = np.asarray(x,float)
    x = x[np.isfinite(x)]
    if not len(x): return np.nan,np.nan
    rng = np.random.default_rng(seed)
    med = []
    for start in range(0,B,200):
        draws = rng.integers(0,len(x),(min(200,B-start),len(x)))
        med.extend(np.median(x[draws],axis=1))
    return tuple(map(float,np.quantile(med,[.025,.975])))


def pathway_scores(ds):
    p = OUT / 'tables/pathway_vs_random.csv'
    A = pd.read_csv(p)
    return A[A.dataset==ds].reset_index(drop=True)


def h3(P):
    n = len(P)
    if n==0: return dict(hypothesis='H3',testable=False,n=0,verdict='not testable')
    k = int((P.pathway_R2>P.random_R2_q95).sum())
    upper = float(stats.beta.ppf(.95,k+1,n-k)) if k<n else 1.
    effect = (P.pathway_R2-P.random_R2_median).to_numpy()
    lo,hi = bootstrap_median(effect,seed_for(P.dataset.iloc[0],'H3'))
    return dict(hypothesis='H3',statistic=k/n,p=float(stats.binomtest(k,n,.05,alternative='greater').pvalue),
                n=n,successes=k,cp_upper_95=upper,testable=True,effect_median=float(np.median(effect)),effect_lo=lo,effect_hi=hi)


def h4(O,ds):
    if 'R2_T' not in O: return dict(hypothesis='H4',testable=False,n=0,verdict='not testable')
    okay = np.isfinite(O.R2_T)&np.isfinite(O.R2_PC10)&(O.R2_T>=.05)
    x = (O.loc[okay,'R2_PC10']/O.loc[okay,'R2_T']).to_numpy()
    if len(x)<10: return dict(hypothesis='H4',testable=False,n=len(x),verdict='not testable')
    lo,hi = bootstrap_median(x,seed_for(ds,'H4'))
    return dict(hypothesis='H4',testable=True,n=len(x),statistic=float(np.median(x)),ci_lo=lo,ci_hi=hi,
                verdict='supported' if lo>=.5 else 'opposite' if hi<.5 else 'not established')


def null_gate():
    assert (OUT / 'freeze_record.json').exists()
    assert not (OUT / 'gates/Step3_real_started.json').exists()
    output = dict(confidentiality=NOTICE,created_at=now(),seed=SEED,permutations=200,pass_limit=.10,
                  datasets={},h3_calibration={},real_tests_run=False)
    for ds in NEW_DATASETS:
        P,O = data_for(ds)
        cols = [c for c in O if c.startswith('R2_') or c.startswith('r_')]
        rng = np.random.default_rng(SEED)
        indicators,counts = [],{h:0 for h in PROPERTY_SCOPE}
        for _ in range(200):
            permuted = O.copy()
            permuted.loc[:,cols] = O.iloc[rng.permutation(len(O))][cols].to_numpy()
            rows = adjust(all_property_tests(P,permuted))
            any_sig = False
            for r in rows:
                reject = r.get('testable',False) and (r['p']<.05 if r['hypothesis']=='H1' else r.get('p_holm',1)<.05)
                counts[r['hypothesis']] += int(reject)
                if r['hypothesis'] in FAMILY: any_sig |= reject
            indicators.append(bool(any_sig))
        rate = float(np.mean(indicators))
        output['datasets'][ds] = dict(any_holm_significant=indicators,rejection_counts=counts,
            H1_count_scope='Nominal p outside Holm and outside familywise indicator',fraction=rate,passed=rate<=.10)
        A = pathway_scores(ds)
        if len(A):
            k,n = int((A.calibration_R2>A.random_R2_q95).sum()),len(A)
            pv = float(stats.binomtest(k,n,.05,alternative='greater').pvalue)
            output['h3_calibration'][ds] = dict(n=n,successes=k,p_hat=k/n,upper_tail_p=pv,passed=pv>.01)
        else:
            output['h3_calibration'][ds] = dict(n=0,passed=True,status='not testable')
        progress('null_gate_'+ds,completed_null_gate_permutations=200*len(output['datasets']))
    output['status'] = 'PASS' if all(d['passed'] for d in output['datasets'].values()) and all(d['passed'] for d in output['h3_calibration'].values()) else 'FAIL'
    write(OUT / 'gates/R24_null.json',output)
    print(json.dumps(dict(stage='null_gate_complete',status=output['status'],datasets=len(output['datasets']))))
    return output


def real_tests():
    assert read(OUT / 'gates/R24_null.json')['status']=='PASS'
    write(OUT / 'gates/Step3_real_started.json',dict(started_at=now(),null_gate_sha256=sha(OUT / 'gates/R24_null.json')))
    rows = []
    for ds in NEW_DATASETS:
        P,O = data_for(ds)
        rds = all_property_tests(P,O)+[h3(pathway_scores(ds)),h4(O,ds)]
        adjust(rds)
        for r in rds:
            h = r['hypothesis']
            r.update(dataset=ds,partition='random')
            if h in PROPERTY_SCOPE and r['testable']:
                r['ci_lo'],r['ci_hi'],r['valid_bootstraps'] = bootstrap_property(h,P,O)
            if h=='H3' and r['testable']:
                r['verdict'] = 'opposite' if r.get('p_holm',1)<.05 else 'supported' if r['cp_upper_95']<.20 else 'not established'
            elif h!='H4':
                if not r['testable']: r['verdict'] = 'not testable'
                elif h!='H3':
                    sig = r['p']<.05 if h=='H1' else r.get('p_holm',1)<.05
                    expect = -1 if h.startswith('H6') else 1
                    r['verdict'] = ('supported' if h.startswith('H7') or r['statistic']*expect>0 else 'opposite') if sig else 'not supported'
            rows.append(r)
            progress('real_tests_'+ds,real_hypothesis_tests=len(rows))
    rows = pd.read_csv(ROOT/'legacy/tables/hypotheses.csv').to_dict('records') + rows
    by = {(r['dataset'],r['hypothesis']):r for r in rows}
    overall = []
    for h in HYPOTHESES:
        primary = 'CUBIC_kernel' if h in ('H1','H5','H6-G') else 'CUBIC_leaf'
        r = by[primary,h]
        others = [by[d,h] for d in DATASETS if d!=primary and by[d,h]['testable']]
        if h=='H3':
            verdict = 'opposite' if r['verdict']=='opposite' else 'supported' if r['verdict']=='supported' and not any(t['verdict']=='opposite' for t in others) else 'not established'
            replication = None
        elif h=='H4':
            verdict,replication = r['verdict'],None
        else:
            replication = sum(np.sign(t['statistic'])==np.sign(r.get('statistic',np.nan)) for t in others)
            verdict = 'opposite' if r['verdict']=='opposite' else 'supported' if r['verdict']=='supported' and replication>=2 else 'not supported'
        overall.append(dict(hypothesis=h,primary_dataset=primary,verdict=verdict,same_sign_other_datasets=replication,
                            testable_other_datasets=len(others)))
    pd.DataFrame(rows).sort_values(['hypothesis','dataset']).to_csv(OUT / 'tables/hypotheses.csv',index=False)
    pd.DataFrame(overall).to_csv(OUT / 'tables/hypotheses_overall.csv',index=False)
    write(OUT / 'gates/R24_hypotheses.json',dict(status='PASS',completed_at=now(),tests=len(rows),hypotheses=len(overall)))


if __name__=='__main__':
    if sys.argv[1]=='null': null_gate()
    elif sys.argv[1]=='real': real_tests()
