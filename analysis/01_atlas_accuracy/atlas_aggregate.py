"""Aggregate stored predictions without running or printing any Step-3 test."""
from atlas_common import *


def scores(y,p,W):
    m = np.isfinite(y)&np.isfinite(p)
    y,p,W = y[m],p[m],W[:,m]
    n = W.sum(1)
    sy,sp = W@y,W@p
    yvar = W@(y*y)-sy*sy/n
    pvar = W@(p*p)-sp*sp/n
    cv = W@(y*p)-sy*sp/n
    br2 = 1-np.divide(W@((y-p)**2),yvar,out=np.full(len(n),np.nan),where=yvar>0)
    br = np.divide(cv,np.sqrt(np.maximum(yvar*pvar,0)),out=np.full(len(n),np.nan),where=(yvar*pvar)>0)
    br = np.where((yvar>0)&(pvar<=0),0.0,br)                     # constant prediction in a resample: r = 0 (Methods)
    variance = np.sum((y-y.mean())**2)
    r2 = 1-np.sum((y-p)**2)/variance if variance>0 else np.nan
    r = (np.corrcoef(y,p)[0,1] if np.std(p)>0 else 0.0) if variance>0 else np.nan   # constant prediction: r = 0 (Methods)
    def ci(x):
        z=x[np.isfinite(x)]
        return list(map(float,np.quantile(z,[.025,.975]))) if len(z) else [np.nan,np.nan]
    return [float(r2),float(r),*ci(br2),*ci(br),int(np.isfinite(br2).sum()),int(np.isfinite(br).sum())]


def main():
    rows,infold,paths = [],[],[]
    P = pd.read_csv(OUT / 'setup/properties_P1_P5.csv').set_index(['dataset','compound_id'])
    for ds in NEW_DATASETS:
        D = load(ds)
        des = read(OUT / f'setup/{ds}/design.json')
        boot_seed = 20261008 if ds=='CUBIC_leaf' else 20261023 if ds=='CUBIC_kernel' else 20261104+100+{'WiDiv':1,'Rice210':2,'UNPUB':4,'Canola_RIPR':5,'AMP_kernel':6}[ds]
        W = rc.make_weights(np.asarray(des['bootstrap_groups']),2000,boot_seed)
        for scheme in ('random','genetic'):
            nt,n = len(D['targets']),D['n']
            arms = ['G','T','GT','PC10'] if D['has_T'] else ['G']
            y = np.full((nt,n),np.nan)
            pred = {a:np.full((nt,n),np.nan) for a in arms}
            p7 = []
            for fold in range(len(D['parts'][scheme])):
                z = np.load(OUT / f'results/base/{ds}_{scheme}_{fold}.npz')
                assert list(z['targets'])==D['targets']
                y[:,z['test']] = z['y']
                for a in arms: pred[a][:,z['test']] = z[a]
                p7.append(z['p7'])
            p7 = np.mean(p7,axis=0)
            assert all(np.isfinite(x).all() for x in pred.values()), 'Nonfinite stored predictions'
            for j,target in enumerate(D['targets']):
                row = dict(dataset=ds,partition=scheme,compound_id=target,compound=D['compounds'][j],n_observed=int(np.isfinite(y[j]).sum()))
                for a in arms:
                    names = [f'R2_{a}',f'r_{a}',f'R2_{a}_lo',f'R2_{a}_hi',f'r_{a}_lo',f'r_{a}_hi',f'R2_{a}_valid_bootstraps',f'r_{a}_valid_bootstraps']
                    row.update(zip(names,scores(y[j],pred[a][j],W)))
                    row['score_status_'+a] = 'OK' if np.isfinite(row['R2_'+a]) else 'degenerate_evaluation_variance'
                h2 = float(P.loc[(ds,target),'h2_snp'])
                row['r_G_over_sqrt_h2'] = row['r_G']/np.sqrt(h2) if h2>0 else np.nan
                rows.append(row)
                infold.append(dict(dataset=ds,partition=scheme,compound_id=target,largest_locus_share=p7[j],
                                   R2_PC10=row.get('R2_PC10',np.nan)))
        elig = read(OUT / 'setup/h3_eligibility.json').get(ds,{})
        for target,e in elig.items():
            if not e['eligible']: continue
            z = np.load(OUT / f'results/pathway/{ds}_{target}.npz')
            truth,ps = z['y'],z['prediction']
            m = np.isfinite(truth)
            r2 = 1-np.sum((ps[:,m]-truth[m])**2,axis=1)/np.sum((truth[m]-truth[m].mean())**2)
            paths.append(dict(dataset=ds,compound_id=target,compound=D['compounds'][D['targets'].index(target)],
                              pathway_R2=r2[0],random_R2_median=np.median(r2[1:201]),
                              random_R2_q95=np.quantile(r2[1:201],.95),calibration_R2=r2[201],
                              random_R2_values=json.dumps(r2[1:201].tolist()),minimum_training_pathway_genes=e['minimum_training_genes']))
        progress('aggregate_predictions_'+ds,prediction_table_rows=len(rows),pathway_comparisons=len(paths))
    rows = pd.read_csv(ROOT/'legacy/tables/predictability_all.csv').to_dict('records') + rows
    infold = pd.read_csv(ROOT/'legacy/tables/properties_infold.csv').to_dict('records') + infold
    paths = pd.read_csv(ROOT/'legacy/tables/pathway_vs_random.csv').to_dict('records') + paths
    pd.DataFrame(rows).to_csv(OUT / 'tables/predictability_all.csv',index=False)
    pd.DataFrame(infold).to_csv(OUT / 'tables/properties_infold.csv',index=False)
    columns=['dataset','compound_id','compound','pathway_R2','random_R2_median','random_R2_q95','calibration_R2','random_R2_values','minimum_training_pathway_genes']
    pd.DataFrame(paths,columns=columns).to_csv(OUT / 'tables/pathway_vs_random.csv',index=False)
    P.reset_index().merge(pd.DataFrame(infold),on=['dataset','compound_id'],validate='one_to_many').to_csv(OUT / 'tables/properties_all.csv',index=False)
    write(OUT / 'gates/R24_predictions.json',dict(status='PASS',completed_at=now(),prediction_table_rows=len(rows),
          pathway_comparisons=len(paths),real_hypothesis_tests=0))
    print(json.dumps(dict(stage='predictions_aggregated',table_rows=len(rows),pathway_comparisons=len(paths))))


if __name__=='__main__': main()
