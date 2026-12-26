"""Descriptive cross-environment AMP amino-acid predictions; public data only."""
from __future__ import annotations
import re
import numpy as np
import troles_runtime as rt

AMINO = ('L_Arginine', 'L_Aspartic_acid', 'L_Proline', 'L_Tryptophan')

def run():
    rt.require_node()
    assert rt.read(rt.OUT/'gates/AG_null.json')['status']=='PASS'
    choices = dict(analysis='B_secondary_AMP', descriptive_only=True, primary_statistics_affected=False,
        paired_amino_acids=list(AMINO), outer='Original AMP random test-line folds; no line is used to train its own prediction.',
        direction='Train and inner-tune in source environment; test in the other environment on held-out lines.',
        label_transform='Task4b log2 nonnegative LCMS: zero replacement half the smallest positive source-training value; subtract mean log2 source-training value for both environments.',
        E2_missing='Locked amp_missing_e2_ids.json, before any transform; all missing remain missing.',
        note='Training-only centering preserves cross-environment shifts. This descriptive extension does not enter B Holm or the A/B null gate.')
    rt.write(rt.OUT/'audit/B_secondary_AMP_choices.json', choices)
    D = rt.load('AMP_kernel')
    raw = rt.pd.read_csv(rt.OUT/'inputs/amp_lcms_raw.csv')
    canonical = lambda s: re.sub(r'[\s_-]', '', str(s).upper())
    raw.index = raw['*stock_name'].map(canonical)
    assert not raw.index.duplicated().any()
    missing = set(map(canonical, rt.read(rt.OUT/'inputs/amp_missing_e2_ids.json')))
    arrays = {}
    for env in ('E1','E2'):
        values = raw[[f'#{a}_{env}' for a in AMINO]].apply(rt.pd.to_numeric, errors='coerce')
        if env=='E2': values.loc[values.index.isin(missing)] = np.nan
        values = values.reindex(list(map(canonical,D['ids']))).to_numpy(float)
        assert not np.any(values[np.isfinite(values)]<0)
        arrays[env] = values
    engines=[]
    for fold,p in enumerate(D['parts']['random']):
        engines.append(rt.FoldFit(D,p,dict(T=rt.native_kernels(D,p,'AMP_cross_environment',fold))))
    rows=[]
    from troles_dg import bootstrap_metrics, interval
    rng=np.random.default_rng(rt.SEED)
    for source,target_env in (('E1','E2'),('E2','E1')):
        dest=rt.OUT/f'results/B/AMP_{source}_to_{target_env}.npz'
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z: output={k:z[k] for k in ('y','G','T','GT')}
        else:
            output={a:np.full((len(AMINO),D['n']),np.nan) for a in ('y','G','T','GT')}
            for fold,p in enumerate(D['parts']['random']):
                engine=engines[fold]
                tr,te=p['train'],p['test']
                for j in range(len(AMINO)):
                    def lf(a,b):
                        ya=np.asarray(arrays[source][a,j],float).copy()
                        is_outer=np.array_equal(a,tr) and np.array_equal(b,te)
                        yb=np.asarray(arrays[target_env if is_outer else source][b,j],float).copy()
                        positive=ya[np.isfinite(ya)&(ya>0)]
                        if not len(positive): return np.full(len(a),np.nan),np.full(len(b),np.nan)
                        replacement=float(positive.min()/2)
                        ya=np.log2(np.where(ya==0,replacement,ya))
                        yb=np.log2(np.where(yb==0,replacement,yb))
                        center=np.nanmean(ya)
                        return ya-center,yb-center
                    ytr,yte=lf(tr,te)
                    mask=np.isfinite(ytr)
                    if mask.sum()<3: continue
                    pg=engine.G.fit(tr[mask],ytr[mask],te)[0]
                    oof=np.full(len(tr),np.nan)
                    pos={int(r):i for i,r in enumerate(tr)}
                    for a,b in engine.levels[:-1]:
                        ya,yb=lf(a,b)
                        ma=np.isfinite(ya)
                        oof[[pos[int(r)] for r in b]]=engine.G.fit(a[ma],ya[ma],b)[0]
                    tfit=rt.model.tune_predict(D,engine.levels,lf,lambda li,m:engine.factory('T',li,m),True)
                    pgt,info=rt.rl.stack(tfit,dict(pred=pg,oof=oof,ytr=ytr))
                    output['y'][j,te],output['G'][j,te]=yte,pg
                    output['T'][j,te],output['GT'][j,te]=tfit['pred'],pgt
            rt.save(dest,**output)
        for j,amino in enumerate(AMINO):
            valid=np.isfinite(output['y'][j]) & np.all(np.isfinite([output[a][j] for a in ('G','T','GT')]),axis=0)
            y=output['y'][j,valid]
            predictions=np.asarray([output[a][j,valid] for a in ('G','T','GT')])
            boot=bootstrap_metrics(y,predictions,rng,10000) if len(y)>=50 else None
            for k,arm in enumerate(('G','T','GT')):
                row=dict(analysis='B_secondary_AMP',dataset='AMP_kernel',amino_acid=amino,
                         source_environment=source,test_environment=target_env,arm=arm,**rt.metrics(y,predictions[k]))
                row.update(R2_ci_low=None,R2_ci_high=None,r_ci_low=None,r_ci_high=None)
                if boot is not None:
                    row['R2_ci_low'],row['R2_ci_high']=interval(boot[:,k,0])
                    row['r_ci_low'],row['r_ci_high']=interval(boot[:,k,1])
                rows.append(row)
    rt.pd.DataFrame(rows).to_csv(rt.OUT/'tables/B/AMP_cross_environment.csv',index=False)
    rt.write(rt.OUT/'checkpoints/AMP_kernel/B_secondary.json',dict(status='COMPLETE',rows=rows,choices=choices))
    return dict(status='COMPLETE',rows=len(rows))
