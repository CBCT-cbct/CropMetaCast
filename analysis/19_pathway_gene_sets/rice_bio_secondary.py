"""R26 descriptive secondary analyses; real work is locked behind primary_family.csv.

Copied R24 modules are never edited. Model adapters bind only provenance checks,
the output directory, and (for seed fits) the dataset loaded by the original code.
Run each command separately to preserve the registered checkpoint order.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'out'
R24=ROOT.parent/'atlas/out'
BASE=OUT/'secondary'
SEED=20261126

def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)):return [clean(v) for v in x]
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,Path):return str(x)
    if isinstance(x,float) and not __import__('math').isfinite(x):return None
    return x
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def guard():
    assert (OUT/'tables/primary_family.csv').is_file(),'Primary family must finish before secondary calculations'
    assert not (OUT/'gates/R26_stop.json').exists(),'Unresolved stop'
def checkpoint(stage,**kw):
    write(BASE/f'{stage}_checkpoint.json',dict(status='PASS',stage=stage,completed_at=now(),**kw))
def libs():
    import numpy as np
    import pandas as pd
    from scipy import stats
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    return np,pd,stats
def models():
    sys.path.insert(0,str(OUT/'scripts_atlas'))
    import atlas_models as model
    def verified():
        frozen=read(OUT/'freeze_record.json')
        for item in frozen['scripts_atlas']:
            assert sha(ROOT/item['copy'])==item['copy_sha256'],'Copied R24 script hash mismatch'
        return frozen
    model.verify_freeze=verified
    return model
def source_definitions(path,names,namespace):
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    assert {x.name for x in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)

def prepare(tier=1):
    """Regenerate feature eligibility and R24 P3/P5 with unchanged filter/formulae."""
    guard();np,pd,_=libs();model=models();D=model.load('Rice210')
    dest=OUT if tier==1 else BASE/'tier2'
    sets=read(ROOT/f'inputs/pathway_sets_tier{tier}_colidx.json')
    # Every fixed target remains present and retains its original position/seed.
    assert list(sets)==D['targets']
    write(dest/'setup/Rice210/pathway_sets.json',sets)
    states=[]
    for fold in range(len(D['parts']['random'])):
        p=model.part_for(D,'random',fold)
        states.extend(model.feature_fit(D,a) for a,b in p['inner']+[(p['train'],p['test'])])
    eligibility={t:dict(eligible=min(int(s['keep'][sets[t]].sum()) for s in states)>=10,
                         minimum_training_genes=min(int(s['keep'][sets[t]].sum()) for s in states)) for t in D['targets']}
    write(dest/'setup/h3_eligibility.json',{'Rice210':eligibility})
    full=model.feature_fit(D,np.arange(D['n']))
    mappings=pd.read_csv(ROOT/'inputs/compound_kegg_map.csv').fillna('').set_index('target')
    classes=pd.read_csv(ROOT/'inputs/compound_classes.csv').fillna('').set_index('target')
    rows=[]
    for t,compound in zip(D['targets'],D['compounds']):
        cols=np.asarray(sets[t],int);m=mappings.loc[t]
        genes=int(m[f'n_path_genes_tier{tier}'])
        row=dict(dataset='Rice210',compound_id=t,compound=compound,chemical_class=classes.loc[t,'coarse_class'],
                 genes_2step=genes,log_genes_2step=np.log1p(genes) if genes else np.nan,
                 pathway_median_log_expression=np.nan,pathway_median_cv=np.nan,
                 expressed_pathway_genes=int(full['keep'][cols].sum()),
                 pathway_expressed_fraction=int(full['keep'][cols].sum())/genes if genes else np.nan,
                 pathway_status=f'frozen_KEGG_tier{tier}')
        if len(cols):
            x=np.asarray(D['X'][:,cols],float)
            abundance=np.expm1(x) if D['x_kind']=='tpm' else np.exp2(x)-1
            mean=abundance.mean(0)
            cv=np.divide(abundance.std(0),mean,out=np.full(len(cols),np.nan),where=mean>0)
            row.update(pathway_median_log_expression=float(np.median(np.median(x,axis=0))),pathway_median_cv=float(np.nanmedian(cv)))
        rows.append(row)
    dest.joinpath('setup').mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'setup/properties_P3_P5.csv',index=False)
    checkpoint(f'prepare_tier{tier}',eligible=sum(x['eligible'] for x in eligibility.values()),targets=len(rows),
               pathway_sets_sha256=sha(dest/'setup/Rice210/pathway_sets.json'),
               eligibility_sha256=sha(dest/'setup/h3_eligibility.json'))
    print(json.dumps(dict(stage=f'prepare_tier{tier}',eligible=sum(x['eligible'] for x in eligibility.values()))))

def h3_worker(tier,target):
    guard();model=models()
    if tier==2:
        original_load=model.load
        model.OUT=BASE/'tier2'
        # X/K/Y and folds always come from the required copied Rice210 setup.
        # Only pathway definitions, eligibility, logs and results use tier2 OUT.
        model.load=lambda ds:original_load(ds)
    # Function, DATASETS order, SEED=20261112 and target positions are unchanged.
    model.run_pathway('Rice210',target)

def h3_aggregate(tier=1):
    guard();np,pd,stats=libs();model=models();D=model.load('Rice210')
    dest=OUT if tier==1 else BASE/'tier2'
    eligibility=read(dest/'setup/h3_eligibility.json')['Rice210'];rows=[]
    for t,e in eligibility.items():
        if not e['eligible']:continue
        z=np.load(dest/f'results/pathway/Rice210_{t}.npz')
        y,p=z['y'],z['prediction'];mask=np.isfinite(y)
        denom=np.sum((y[mask]-y[mask].mean())**2)
        r2=1-np.sum((p[:,mask]-y[mask])**2,axis=1)/denom
        assert len(r2)==202 and np.isfinite(r2).all()
        rows.append(dict(dataset='Rice210',compound_id=t,compound=D['compounds'][D['targets'].index(t)],
            pathway_R2=r2[0],random_R2_median=np.median(r2[1:201]),random_R2_q95=np.quantile(r2[1:201],.95),
            calibration_R2=r2[201],random_R2_values=json.dumps(r2[1:201].tolist()),minimum_training_pathway_genes=e['minimum_training_genes']))
    A=pd.DataFrame(rows)
    out_table=OUT/'tables'/('h3_atlas_rice.csv' if tier==1 else 'h3_atlas_rice_tier2.csv')
    A.to_csv(out_table,index=False)
    n=len(A);k=int((A.calibration_R2>A.random_R2_q95).sum()) if n else 0
    pv=float(stats.binomtest(k,n,.05,alternative='greater').pvalue) if n else None
    cal=dict(status='PASS' if not n or pv>.01 else 'FAIL',n=n,successes=k,upper_tail_p=pv,rule='upper_tail_p > 0.01',tier=tier,completed_at=now())
    write(OUT/'gates'/('R26_h3_atlas_calibration.json' if tier==1 else 'R26_h3_atlas_tier2_calibration.json'),cal)
    import atlas_statistics as st
    result=st.h3(A)
    ns=dict(np=np,json=json,stats=stats)
    source_definitions(OUT/'reference/atlas_ext/atlas_ext_secondary.py',{'h3_checks'},ns)
    sens=ns['h3_checks']('Rice210',A,read(dest/'setup/Rice210/pathway_sets.json'))
    # Retain the original family size and peer tests, replacing only Rice H3.
    old=pd.read_csv(R24/'tables/hypotheses.csv')
    old=old[(old.dataset=='Rice210')&old.hypothesis.isin(st.FAMILY)]
    family=[dict(hypothesis=r.hypothesis,p=float(r.p),testable=bool(r.testable)) for r in old.itertuples() if r.hypothesis!='H3' and bool(r.testable) and np.isfinite(r.p)]
    if result.get('testable'):
        family.append(result.copy());st.adjust(family)
        adjusted=next(r for r in family if r['hypothesis']=='H3')['p_holm']
        result['p_holm_atlas_family']=adjusted
        label='opposite' if adjusted<.05 else 'supported' if result['cp_upper_95']<.20 else 'not established'
        result['D1_descriptive_label']=label if cal['status']=='PASS' else 'not evaluable: calibration failed'
    result.update(status='descriptive only',tier=tier,calibration=cal,S_H3a=[r for r in sens if r['check']=='S-H3a'],S_H3b=[r for r in sens if r['check']=='S-H3b'],
        original_atlas_family_peer_p=family,warning='labels are descriptive; independent-compound binomial inference is not confirmatory')
    write(OUT/'tables'/('h3_atlas_rice.json' if tier==1 else 'h3_atlas_rice_tier2.json'),result)
    checkpoint(f'h3_atlas_tier{tier}',n=n,calibration_status=cal['status'])
    print(json.dumps(dict(stage=f'h3_atlas_tier{tier}',n=n,calibration_status=cal['status'])))

def rice_tables():
    np,pd,_=libs()
    O=pd.read_csv(R24/'tables/predictability_all.csv')
    O=O[(O.dataset=='Rice210')&(O.partition=='random')].copy()
    P=pd.read_csv(R24/'tables/properties_all.csv')
    if 'partition' in P:P=P[P.partition=='random']
    P=P[P.dataset=='Rice210'].copy()
    return O,P

def h7():
    guard();np,pd,_=libs();models();import atlas_statistics as st
    O,P=rice_tables();new=pd.read_csv(OUT/'setup/properties_P3_P5.csv')
    keep=new.genes_2step.gt(0)
    P=new[keep].merge(P[['compound_id','h2_snp']],on='compound_id',validate='one_to_one').sort_values('compound_id').reset_index(drop=True)
    O=O.set_index('compound_id').loc[P.compound_id].reset_index()
    rng=np.random.default_rng(20261112);null={h:[] for h in ('H7a','H7b')}
    outcome_columns=[c for c in O if c.startswith('R2_') or c.startswith('r_')]
    for _ in range(200):
        perm=O.copy();perm.loc[:,outcome_columns]=O.iloc[rng.permutation(len(O))][outcome_columns].to_numpy()
        for h in null:null[h].append(st.property_test(h,P,perm)[0])
    rows=[]
    for h in null:
        rho,p,n=st.property_test(h,P,O);v=np.asarray(null[h]);finite=np.isfinite(v)
        permutation_p=(1+int((np.abs(v[finite])>=abs(rho)).sum()))/(1+int(finite.sum())) if np.isfinite(rho) else np.nan
        lo,hi,valid=st.bootstrap_property(h,P,O)
        rows.append(dict(hypothesis=h,partial_rho=rho,parametric_p_descriptive=p,D4_permutation_p=permutation_p,
                         permutations=200,valid_permutations=int(finite.sum()),n=n,ci_lo=lo,ci_hi=hi,valid_bootstraps=valid,
                         status='descriptive only: overlapping compound pathway sets',covariates='rank SNP h2 and fixed S1 coarse class'))
    pd.DataFrame(rows).to_csv(OUT/'tables/h7_rice.csv',index=False)
    pd.DataFrame(null).to_csv(OUT/'tables/h7_rice_D4_null.csv',index=False)
    checkpoint('h7_rice',n=len(P),tests=2)

def seed_worker(fold):
    """Unchanged R24 G/T/GT algorithms, excluding unused P7 and PC10 work."""
    guard();np,_,_=libs();model=models();from collections import OrderedDict
    D=model.load('Rice210');md=read(OUT/'setup/Rice210_seed/metadata.json')
    D.update(md,Y=np.load(OUT/'setup/Rice210_seed/Y.npy',mmap_mode='r'))
    # Dataset name stays Rice210 for all filtering, Genetics and label conventions.
    p=model.part_for(D,'random',fold);tr,te=p['train'],p['test'];levels=p['inner']+[(tr,te)]
    dest=BASE/f'seed/Rice210_random_{fold}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():return
    G=model.Genetics(D);kernels={};cache=OrderedDict()
    for li,(a,b) in enumerate(levels):
        state=model.feature_fit(D,a);cols=np.flatnonzero(state['keep'])
        kernels[li]=model.rc.block_kernel(model.feature_matrix(D,a,state,cols),model.feature_matrix(D,b,state,cols))
    def factory(li,mask):
        key=(li,mask.tobytes())
        if key not in cache:
            if len(cache)>=40:cache.popitem(last=False)
            cache[key]=model.KernelRidge(*kernels[li],mask)
        return cache[key]
    output={a:np.full((len(D['targets']),len(te)),np.nan) for a in ('y','G','T','GT')};selections=[]
    for j,target in enumerate(D['targets']):
        lf=model.labels(D,j);ytr,yte=lf(tr,te);mask=np.isfinite(ytr)
        pred,fit,eig=G.fit(tr[mask],ytr[mask],te)
        pos={int(row):i for i,row in enumerate(tr)};oof=np.full(len(tr),np.nan)
        for a,b in levels[:-1]:
            ya,_=lf(a,b);m=np.isfinite(ya);oof[[pos[int(r)] for r in b]]=G.fit(a[m],ya[m],b)[0]
        rG=dict(pred=pred,oof=oof,ytr=ytr)
        rT=model.tune_predict(D,levels,lf,factory,True)
        gt,info=model.rl.stack(rT,rG)
        output['y'][j]=yte;output['G'][j]=pred;output['T'][j]=rT['pred'];output['GT'][j]=gt
        selections.append(dict(target=target,T=rT['info'],GT=info,G=dict(log_delta=fit['log_delta'],edge=fit['edge'])))
        write(BASE/f'seed/progress_fold{fold}.json',dict(fold=fold,completed=j+1,total=len(D['targets']),at=now()))
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,**output,test=te,targets=np.asarray(D['targets']));tmp.replace(dest)
    write(dest.with_suffix('.json'),dict(fold=fold,completed_at=now(),selections=selections,scope='R24 unchanged G/T/GT; unused PC10/P7 omitted'))

def stored_oof(folder,md):
    np,_,_=libs();n=md['n'];nt=len(md['targets'])
    y=np.full((nt,n),np.nan);pred={a:np.full((nt,n),np.nan) for a in ('G','T','GT')}
    for fold in range(5):
        z=np.load(folder/f'Rice210_random_{fold}.npz');assert list(z['targets'])==md['targets']
        y[:,z['test']]=z['y']
        for a in pred:pred[a][:,z['test']]=z[a]
    assert all(np.isfinite(p).all() for p in pred.values())
    return y,pred
def r2_matrix(y,p,weights=None):
    np,_,_=libs();mask=np.isfinite(y)&np.isfinite(p)
    yy=np.where(mask,y,0);err=np.where(mask,(y-p)**2,0)
    if weights is None:
        n=mask.sum(1);var=(yy*yy).sum(1)-yy.sum(1)**2/n
        return 1-np.divide(err.sum(1),var,out=np.full(len(y),np.nan),where=var>0)
    n=weights@mask.T;sy=weights@yy.T;var=weights@(yy*yy).T-sy*sy/n
    return 1-np.divide(weights@err.T,var,out=np.full(var.shape,np.nan),where=var>0)
def b_rice():
    guard();np,pd,_=libs()
    leaf=read(OUT/'setup/Rice210/metadata.json');seed=read(OUT/'setup/Rice210_seed/metadata.json')
    yl,pl=stored_oof(R24/'results/base',leaf);ys,ps=stored_oof(BASE/'seed',seed)
    assert leaf['ids']==seed['ids']
    gainl=r2_matrix(yl,pl['GT'])-r2_matrix(yl,pl['G']);gains=r2_matrix(ys,ps['GT'])-r2_matrix(ys,ps['G'])
    leafidx={x[:-2]:i for i,x in enumerate(leaf['compounds'])};seedidx={x[:-2]:i for i,x in enumerate(seed['compounds'])}
    paired=sorted(set(leafidx)&set(seedidx));li=np.asarray([leafidx[x] for x in paired]);si=np.asarray([seedidx[x] for x in paired])
    observed=float(np.median(gainl[li]-gains[si]));rng=np.random.default_rng(SEED);values=[];invalid=0
    for start in range(0,10000,100):
        draws=rng.integers(0,leaf['n'],size=(min(100,10000-start),leaf['n']))
        weights=np.zeros(draws.shape,float)
        for i,idx in enumerate(draws):weights[i]=np.bincount(idx,minlength=leaf['n'])
        gl=r2_matrix(yl[li],pl['GT'][li],weights)-r2_matrix(yl[li],pl['G'][li],weights)
        gs=r2_matrix(ys[si],ps['GT'][si],weights)-r2_matrix(ys[si],ps['G'][si],weights)
        good=np.isfinite(gl-gs).all(1);values.extend(np.median((gl-gs)[good],axis=1));invalid+=int((~good).sum())
    lo,hi=np.quantile(values,[.025,.975]) if values else (np.nan,np.nan)
    rows=[dict(peak=x,leaf_feature=leaf['compounds'][l],seed_feature=seed['compounds'][s],leaf_gain=gainl[l],seed_gain=gains[s],paired_difference=gainl[l]-gains[s]) for x,l,s in zip(paired,li,si)]
    pd.DataFrame(rows).to_csv(OUT/'tables/b_rice.csv',index=False)
    full=[]
    for condition,md,gains_,y,pred in [('leaf_2009',leaf,gainl,yl,pl),('germinating_seed_2009_2010',seed,gains,ys,ps)]:
        scores={a:r2_matrix(y,pred[a]) for a in pred}
        full.extend(dict(condition=condition,feature=feature,target=t,gain=gains_[j],**{f'R2_{a}':v[j] for a,v in scores.items()}) for j,(feature,t) in enumerate(zip(md['compounds'],md['targets'])))
    pd.DataFrame(full).to_csv(OUT/'tables/b_rice_full_distributions.csv',index=False)
    write(OUT/'tables/b_rice_summary.json',dict(status='descriptive only' if invalid<=100 else 'not evaluable',paired_peaks=len(paired),
        median_paired_difference=observed,ci_lo=lo,ci_hi=hi,B=10000,valid_bootstraps=len(values),invalid_bootstraps=invalid,seed=SEED,
        wording='difference in the T gain between the leaf-2009 and germinating-seed conditions',
        leaf_targets=len(leaf['targets']),seed_targets=len(seed['targets']),
        bootstrap='shared resampled lines across all targets, both arms, and both conditions; E-AG1/E-AG3',
        p_value=None,reason='R26 secondary descriptive analysis; no confirmatory inference'))
    checkpoint('b_rice',paired_peaks=len(paired),bootstrap_valid=len(values),bootstrap_invalid=invalid)

def a_rice(s2_csv):
    guard();np,pd,_=libs();models();import atlas_statistics as st
    O,P=rice_tables()
    # Supplement schema is bound explicitly after the once-only source conversion.
    aliases=read(BASE/'s2_column_binding.json')
    source=pd.read_csv(s2_csv,header=aliases.get('header_row',0))
    tissuecol=aliases.get('tissue');traitcol=aliases['trait'];varcol=aliases['variance_explained']
    S=source if tissuecol is None else source[source[tissuecol].astype(str).eq(aliases['leaf_label'])]
    groups={str(k):v for k,v in S.groupby(traitcol)};rows=[]
    for row in O.itertuples():
        feature=str(row.compound);g=groups.get(feature)
        if g is None:g=groups.get(feature[:-2])
        values=pd.to_numeric(g[varcol],errors='coerce').dropna().to_numpy() if g is not None else np.asarray([])
        rows.append(dict(compound_id=row.compound_id,feature=feature,n_published_mQTL=len(g) if g is not None else 0,
                         max_variance_explained=float(np.max(values)) if len(values) else 0.,sum_variance_explained=float(np.sum(values)),
                         R2_G=row.R2_G,r_G_over_sqrt_h2=row.r_G_over_sqrt_h2))
    A=pd.DataFrame(rows).merge(P[['compound_id','h2_snp','largest_locus_share']],on='compound_id',validate='one_to_one')
    A.to_csv(OUT/'tables/a_rice.csv',index=False);associations=[]
    for prop in ('n_published_mQTL','max_variance_explained','sum_variance_explained','largest_locus_share'):
        for outcome in ('R2_G','r_G_over_sqrt_h2'):
            rho,p,n=st.association(A[prop].to_numpy(float),A[outcome].to_numpy(float))
            partial,pp,np_=st.association(A[prop].to_numpy(float),A[outcome].to_numpy(float),A.h2_snp.to_numpy(float),np.repeat('all',len(A)))
            associations.append(dict(property=prop,outcome=outcome,raw_rho=rho,raw_p_descriptive=p,n=n,partial_rho=partial,partial_p_descriptive=pp,partial_n=np_,
                                     status='descriptive only; published mQTL use all lines' if prop!='largest_locus_share' else 'R24 in-fold P7 comparator'))
    pd.DataFrame(associations).to_csv(OUT/'tables/a_rice_associations.csv',index=False)
    checkpoint('a_rice',features=len(A),source_csv_sha256=sha(s2_csv))

def class_predictability():
    guard();np,pd,_=libs();O,P=rice_tables()
    cls=pd.read_csv(ROOT/'inputs/compound_classes.csv')
    A=O.merge(cls,left_on='compound_id',right_on='target',validate='one_to_one')
    A['T_minus_G']=A.R2_T-A.R2_G
    A.to_csv(OUT/'tables/class_predictability_rice_per_target.csv',index=False)
    rows=[]
    for name,g in A.groupby('coarse_class',dropna=False):
        for score in ('R2_G','R2_T','R2_GT','T_minus_G'):
            v=g[score].dropna().to_numpy(float)
            rows.append(dict(coarse_class=name,score=score,n=len(v),median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)),minimum=float(np.min(v)),maximum=float(np.max(v))))
    pd.DataFrame(rows).to_csv(OUT/'tables/class_predictability_rice.csv',index=False)
    checkpoint('class_predictability_rice',classes=A.coarse_class.nunique(),targets=len(A))

def cross_dataset():
    guard();np,pd,_=libs();A=pd.read_csv(R24/'tables/predictability_all.csv');H=pd.read_csv(R24/'tables/hypotheses.csv');rows=[]
    import openpyxl
    review_path=Path(r'inputs/atlas_review_checks_20261111.xlsx')
    book=openpyxl.load_workbook(review_path,read_only=True,data_only=True)
    review={}
    for sheet in book:
        raw=list(sheet.values);frame=pd.DataFrame(raw[1:],columns=raw[0]);review[sheet.title]=frame
        frame.to_csv(OUT/'audit'/f'atlas_review_{sheet.title}.csv',index=False)
    for ds in ('CUBIC_leaf','WiDiv','Rice210'):
        g=A[(A.dataset==ds)&(A.partition=='random')]
        row=dict(dataset=ds,targets=len(g),source='fixed stored predictions',sampling='same sample' if ds=='CUBIC_leaf' else 'same plant, same day' if ds=='WiDiv' else 'same tissue, different year',J_H3='computed separately' if ds=='Rice210' else 'needs new fits; separate addendum')
        for score in ('R2_G','R2_T','R2_GT'):row['median_'+score]=float(np.median(g[score]))
        row['median_T_minus_G']=float(np.median(g.R2_T-g.R2_G))
        for h in ('H3','H5'):
            z=H[(H.dataset==ds)&(H.hypothesis==h)]
            if len(z):
                for col in ('statistic','p','p_holm','verdict'):row[f'R24_{h}_{col}']=z.iloc[0].get(col)
        for sheet,frame in review.items():
            selected=frame[frame.dataset.eq(ds)]
            for _,rr in selected.iterrows():
                suffix=('_J'+str(rr['jaccard_threshold'])) if 'jaccard_threshold' in rr else ''
                for key,value in rr.items():
                    if key!='dataset':row[f'review_{sheet}{suffix}_{key}']=value
        if ds=='Rice210':
            primary=pd.read_csv(OUT/'tables/primary_family.csv')
            for record in primary.to_dict('records'):
                test=record.get('test',record.get('hypothesis',record.get('analysis','test')))
                for key,value in record.items():row[f'R26_{test}_{key}']=value
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'tables/cross_dataset_rice_bio.csv',index=False)
    checkpoint('cross_dataset_rice_bio',datasets=len(rows),review_workbook=str(review_path),review_workbook_sha256=sha(review_path),review_checks=list(review))

def synthetic():
    """Numerical check on generated arrays only; no real analysis is evaluated."""
    np,_,_=libs();rng=np.random.default_rng(17);y=rng.normal(size=(7,25));p=y+rng.normal(size=y.shape)*.4
    indices=rng.integers(0,25,(8,25));W=np.stack([np.bincount(i,minlength=25) for i in indices])
    actual=r2_matrix(y,p,W)
    expected=np.asarray([[1-((yy[ix]-pp[ix])**2).sum()/((yy[ix]-yy[ix].mean())**2).sum() for yy,pp in zip(y,p)] for ix in indices])
    assert np.allclose(actual,expected,atol=1e-12)
    y[1,0]=np.nan;actual=r2_matrix(y,p,W)
    expected=[]
    for ix in indices:
        result=[]
        for yy,pp in zip(y,p):
            m=np.isfinite(yy[ix])&np.isfinite(pp[ix]);v=yy[ix][m];pr=pp[ix][m]
            result.append(1-((v-pr)**2).sum()/((v-v.mean())**2).sum())
        expected.append(result)
    assert np.allclose(actual,expected,atol=1e-12)
    write(BASE/'synthetic_checks.json',dict(status='PASS',completed_at=now(),checks=['paired line-weighted R2 agrees with explicit row resampling','missing labels excluded per target on identical resampled lines'],real_outcomes_accessed=False))
    print('synthetic PASS')

def run_all(workers=4):
    """Sequential registered analyses, at most four Popen fit workers at once."""
    guard()
    if not 1<=workers<=4:raise ValueError('Use 1..4 conservative workers')
    import subprocess,time
    logs=BASE/'logs';logs.mkdir(parents=True,exist_ok=True)
    runfile=BASE/'run_checkpoint.json'
    state=read(runfile) if runfile.exists() else dict(status='RUNNING',done=[],started_at=now())
    # Do not silently reuse a run after source changes.
    signature=sha(__file__)
    if state.get('script_sha256') not in (None,signature):raise RuntimeError('Secondary runner changed after checkpoint; review explicitly before resume')
    state.update(status='RUNNING',script_sha256=signature,workers=workers,blas_threads=1,
                 maximum_atlas_worker_memory_gb=3*workers,supervisor='Popen without multiprocessing pipes',live_pids=[])
    def sync(**kw):state.update(updated_at=now(),**kw);write(runfile,state)
    def execute(stage,commands):
        if stage in state['done']:return
        sync(running=stage)
        waiting=list(enumerate(commands));active=[]
        try:
            while waiting or active:
                while waiting and len(active)<workers:
                    i,args=waiting.pop(0);log=open(logs/f'{stage}_{i:03d}.log','a',encoding='utf-8')
                    process=subprocess.Popen([sys.executable,*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    active.append((process,log,i))
                sync(live_pids=[p.pid for p,l,i in active],pending_jobs=len(waiting),active_jobs=len(active))
                finished=[]
                for item in active:
                    process,log,i=item
                    if process.poll() is not None:
                        log.close();finished.append(item)
                        if process.returncode:
                            raise RuntimeError(f'{stage} job {i} failed: see {logs}/{stage}_{i:03d}.log')
                for item in finished:active.remove(item)
                if active:time.sleep(2)
        except BaseException as exc:
            for process,log,i in active:
                if process.poll() is None:process.terminate()
                log.close()
            sync(status='ENGINEERING_ERROR',error=repr(exc),live_pids=[])
            raise
        state['done'].append(stage);sync(running=None,live_pids=[])
        print(json.dumps(dict(secondary_stage=stage,status='PASS',at=now())),flush=True)
    script=Path(__file__)
    def one(stage,command,*args):execute(stage,[[script,command,*args]])
    one('prepare_tier1','prepare')
    for tier in (1,):
        elig=read(OUT/'setup/h3_eligibility.json')['Rice210']
        execute('h3_atlas_tier1_fits',[[script,'h3-worker','--tier',tier,'--target',t] for t,e in elig.items() if e['eligible']])
    one('h3_atlas_tier1','h3-aggregate')
    one('h7_rice','h7')
    one('prepare_tier2','prepare','--tier',2)
    # J-H3 tier2 is descriptive; use the same fixed shared panel library.
    execute('jh3_tier2',[[OUT/'scripts/rice_bio_jh3.py','primary','--workers',workers,'--tier',2]])
    elig=read(BASE/'tier2/setup/h3_eligibility.json')['Rice210']
    execute('h3_atlas_tier2_fits',[[script,'h3-worker','--tier',2,'--target',t] for t,e in elig.items() if e['eligible']])
    one('h3_atlas_tier2','h3-aggregate','--tier',2)
    execute('gs1',[[OUT/'scripts/rice_bio_gs1.py']])
    execute('b_rice_seed_fits',[[script,'seed-worker','--fold',fold] for fold in range(5)])
    one('b_rice','b')
    one('a_rice','a','--s2-csv',OUT/'reference/gong_csv/Gong2013_PNAS_sd02_Dataset2_sheet2.csv')
    execute('gs2_go_descriptive',[[OUT/'scripts/rice_bio_gs2.py','descriptive','--r2-table',R24/'tables/predictability_all.csv']])
    one('class_predictability_rice','class')
    one('cross_dataset_rice_bio','cross')
    sync(status='COMPLETE',running=None,completed_at=now())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['synthetic','prepare','h3-worker','h3-aggregate','h7','seed-worker','b','a','class','cross','all']);p.add_argument('--tier',type=int,choices=[1,2],default=1);p.add_argument('--target');p.add_argument('--fold',type=int);p.add_argument('--s2-csv',type=Path);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    {'synthetic':synthetic,'prepare':lambda:prepare(args.tier),'h3-worker':lambda:h3_worker(args.tier,args.target),'h3-aggregate':lambda:h3_aggregate(args.tier),'h7':h7,'seed-worker':lambda:seed_worker(args.fold),'b':b_rice,'a':lambda:a_rice(args.s2_csv),'class':class_predictability,'cross':cross_dataset,'all':lambda:run_all(args.workers)}[args.command]()
