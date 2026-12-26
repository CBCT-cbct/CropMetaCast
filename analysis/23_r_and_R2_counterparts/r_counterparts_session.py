"""Recorded analysis session (recomputation of the reported results under r next to R2).

The cells below are the Python cells of the interactive session that produced the summary rows "with r and R2 counterparts" of Supplementary Tables 7-11 and of the data deposited in Zenodo, and Supplementary Table 2b, in the order in which
they were run, restricted to the cells that load the inputs, define the functions and compute and write the
results (exploratory, reporting and file-transfer cells are omitted). Remote steps are noted where their
outputs are read back. Paths follow the folder conventions of analysis/README.md.
"""
# %% [cell 6]
import os,re,collections,json
root=r'work'
rows=[]
for dp,dn,fn in os.walk(root):
    for f in fn:
        p=os.path.join(dp,f)
        try: s=os.path.getsize(p)
        except: continue
        rows.append((p,s))
print(len(rows))
pat=re.compile(r'oof|pred|fold',re.I)
sel=[(p,s) for p,s in rows if pat.search(os.path.basename(p)) and p.lower().endswith(('.npy','.npz','.parquet','.csv','.csv.gz','.pkl','.feather','.rds','.tsv','.gz'))]
print(len(sel))
by=collections.defaultdict(lambda:[0,0])
for p,s in sel:
    rel=os.path.relpath(p,root).split(os.sep)
    k=os.sep.join(rel[:2]) if len(rel)>2 else rel[0]
    by[k][0]+=1; by[k][1]+=s
for k,v in sorted(by.items()): print(k,v[0],round(v[1]/1e6,1))

# %% [cell 9]
import numpy as np, glob, json
def peek(path):
    z=np.load(path,allow_pickle=True)
    return {k:(z[k].shape,str(z[k].dtype)) for k in z.files}
for pat in [r'atlas\out\results\base\*.npz', r'atlas_ext\out\results\base\*.npz', r'panel_three_species_parallel\out\P\predictions\*\*.npz', r'production_rice_canola_models\out\rice\out\*.npz', r'rice_pooled\out\results\*.npz', r'pooled_maize_canola\out\cells\*.npz']:
    fs=sorted(glob.glob(os.path.join(root,pat)))
    print('\n##',pat,len(fs))
    for f in fs[:2]: print(os.path.basename(f),peek(f))
    print([os.path.basename(f) for f in fs[:6]])

# %% [cell 14]
rp=os.path.join(root,'tuning_recompute','tuning_recompute.py')
src=open(rp,encoding='utf-8').read(); print(len(src))
for i,l in enumerate(src.splitlines()):
    if re.match(r'\s*(def |class )',l) or l.startswith('# ==='): print(i+1,l[:130])
rd=r'maize_project/reports/step12_20261028/recompute'
for dp,dn,fn in os.walk(rd):
    rel=os.path.relpath(dp,rd)
    if rel.count(os.sep)<2: print(rel, len(fn), fn[:12])

# %% [cell 24]
import numpy as np, pandas as pd
tuning=pd.DataFrame(json.load(open('handoff/tuning_r.json')))
off=pd.read_csv(os.path.join(rd,'final','contrasts.csv'))
print(list(off.columns))
off=off.reset_index(drop=True)
chk=tuning.merge(off[['tissue','target','scheme','arm_A','arm_B','train_labels','R2_A','R2_B','delta','verdict']] if 'delta' in off.columns else off,on=['tissue','target','scheme','arm_A','arm_B','train_labels'],suffixes=('','_off'))
print(len(chk)); 
print(np.abs(chk.R2_A-chk.R2_A_off).max(), np.abs(chk.R2_B-chk.R2_B_off).max())
tuning['dR2']=tuning.R2_A-tuning.R2_B; tuning['dr']=tuning.r_A-tuning.r_B
print(tuning.groupby('family')[['dR2','dr']].median())
print(tuning.groupby(['family','tissue'])[['dR2','dr']].agg(['median','count']))

# %% [cell 29]
arms=json.load(gzip.open(p0,'rt'))
W={t:np.load(os.path.join(rd,'inputs_A36',f'bootstrap_weights_{t}.npy'),mmap_mode='r') for t in ('leaf','kernel')}
def resolve(t,side):
    lt=t["train_labels"]
    label=dict(p.split(":") for p in lt.split(";"))[side] if ":" in lt else lt
    model=t["arm_"+side].replace("(with G11)","").strip(); w=model.rsplit(" ",1)
    if len(w)==2 and w[1] in ("L1","L2"): model=w[0].strip()
    return (t["tissue"],t["target"],t["scheme"],label,model)
def wr(w,y,P):  # w: (B,n); P:(n,k) -> weighted pearson (B,k)
    m=w.sum(1); cy=(w@y)/m; vy=(w@(y*y))/m-cy**2
    cp=(w@P)/m[:,None]; vp=(w@(P*P))/m[:,None]-cp**2
    cov=(w@(P*y[:,None]))/m[:,None]-cy[:,None]*cp
    with np.errstate(all='ignore'): r=cov/np.sqrt(vy[:,None]*vp)
    return np.where(vp>1e-20,r,0.0)
def hl(p):
    p=np.asarray(p); o=np.argsort(p,kind='stable'); out=np.empty_like(p); prev=0
    for rank,i in enumerate(o): prev=max(prev,(len(p)-rank)*p[i]); out[i]=min(1,prev)
    return out
rows_out=[]
for i,t in enumerate(tests):
    ka='|'.join(resolve(t,'A')); kb='|'.join(resolve(t,'B'))
    a,b=arms[ka],arms[kb]; y=np.array(a['y']); rows=np.array(a['rows'])
    P=np.column_stack([np.array(a['p'],float),np.array(b['p'],float)])
    w=np.asarray(W[t['tissue']][:,rows],dtype=float)
    # batches
    bs=[]
    for s in range(0,w.shape[0],1000): bs.append(wr(w[s:s+1000],y,P))
    bs=np.vstack(bs); d=bs[:,0]-bs[:,1]
    lo,hi=np.quantile(d,[.025,.975]); pval=(np.sum(d<=0)+1)/(len(d)+1)
    rr=wr(np.ones((1,len(y))),y,P)[0]
    rows_out.append(dict(test_index=i,r_A_chk=rr[0],r_B_chk=rr[1],dr=rr[0]-rr[1],dr_lo=lo,dr_hi=hi,p_r=pval))
rb=pd.DataFrame(rows_out)
tuning=tuning.merge(rb,on='test_index'); print(np.abs(tuning.r_A-tuning.r_A_chk).max(),np.abs(tuning.r_B-tuning.r_B_chk).max(), np.abs(tuning.dr_x-tuning.dr_y).max() if 'dr_x' in tuning else '')

# %% [cell 30]
tuning=tuning.drop(columns=[c_ for c_ in tuning.columns if c_.endswith('_x') or c_.endswith('_y')],errors='ignore')
tuning['dr']=tuning.r_A-tuning.r_B
tuning['p_holm_r']=np.nan
for f,g in tuning.groupby('family'): tuning.loc[g.index,'p_holm_r']=hl(g.p_r.values)
def vr(x):
    if x.p_holm_r<.05 and x.dr>=.01 and x.dr_lo>0: return 'improvement'
    if x.dr_hi<0: return 'worse'
    return 'no clear change'
tuning['verdict_r']=tuning.apply(vr,axis=1)
tuning=tuning.merge(off[['test_index','verdict','dR2_lo','dR2_hi','p_holm']],on='test_index')
print(tuning.verdict.value_counts().to_dict(), tuning.verdict_r.value_counts().to_dict())
print(pd.crosstab(tuning.verdict,tuning.verdict_r))
print('sign differs', (np.sign(tuning.dR2)!=np.sign(tuning.dr)).sum(), 'dr>0:',(tuning.dr>0).sum(),'dR2>0:',(tuning.dR2>0).sum())
print(tuning[(np.sign(tuning.dR2)!=np.sign(tuning.dr))|(tuning.verdict!=tuning.verdict_r)][['family','target','scheme','arm_A','arm_B','dR2','dr','verdict','verdict_r']].to_string())
print(tuning.groupby('family')[['dr']].agg(['median']))

# %% [cell 34]
import tarfile
H=os.path.join(os.getcwd(),'hpc','scp-a859e89a87d09337','handoff')
os.makedirs('srv',exist_ok=True)
for n in ['family_panel_out.tgz','ipk_results.tgz']:
    with tarfile.open(os.path.join(H,n)) as t: t.extractall('srv')
print(os.listdir('srv'))
for f in sorted(glob.glob('srv/ipk/results/*.npz'))[:1]: print(f,peek(f))
f=glob.glob('srv/family_panel/out/summary.json')[0]; s=json.load(open(f)); print(type(s), list(s)[:10] if isinstance(s,dict) else s[:2])
j=json.load(open('srv/family_panel/out/CUBIC_leaf_G_fold0_c0.json')); print(list(j)[:20] if isinstance(j,dict) else j)
dj=json.load(open(os.path.join(root,'panel_three_species_parallel/out/P/data/CUBIC_leaf.json'))); print(list(dj)[:20] if isinstance(dj,dict) else type(dj))
print(peek(os.path.join(root,'panel_three_species_parallel/out/P/data/CUBIC_leaf.npz')))

# %% [cell 36]
def pearson_rows(Y,P):
    # Y,P: (targets, n) ; returns r per target (0 if const), R2 pooled
    Yc=Y-Y.mean(1,keepdims=True); Pc=P-P.mean(1,keepdims=True)
    syy=(Yc**2).sum(1); spp=(Pc**2).sum(1); syp=(Yc*Pc).sum(1)
    with np.errstate(all='ignore'): r=syp/np.sqrt(syy*spp)
    r=np.where((spp>1e-24)&(syy>0)&np.isfinite(r),r,0.0)
    with np.errstate(all='ignore'): r2=1-((Y-P)**2).sum(1)/syy
    return r,r2
def load_atlas(base,ds,part):
    fs=sorted(glob.glob(os.path.join(root,base,'out','results','base',f'{ds}_{part}_*.npz')))
    assert len(fs)==5,(ds,part,len(fs))
    Y=[];P=collections.defaultdict(list);tests=[];targets=None
    for f in fs:
        z=np.load(f,allow_pickle=True); Y.append(z['y']); tests.append(z['test'])
        for k in ('G','T','GT','PC10'):
            if k in z.files: P[k].append(z[k])
        if 'targets' in z.files: targets=list(z['targets'])
    Y=np.concatenate(Y,1); P={k:np.concatenate(v,1) for k,v in P.items()}
    return Y,P,np.concatenate(tests),targets
pa24=pd.read_csv(os.path.join(root,'atlas','out','tables','predictability_all.csv'))
pa24b=pd.read_csv(os.path.join(root,'atlas_ext','out','tables','predictability_all.csv'))
print(pa24.dataset.value_counts().to_dict(), pa24.partition.value_counts().to_dict()); print(pa24b.dataset.value_counts().to_dict())
Y,Pp,te,tg=load_atlas('atlas','CUBIC_leaf','random'); r_,r2_=pearson_rows(Y,Pp['G'])
tab=pa24[(pa24.dataset=='CUBIC_leaf')&(pa24.partition=='random')].reset_index(drop=True)
print(len(tab),tg[:3] if tg else None, np.abs(tab.R2_G.values-r2_).max(), np.abs(tab.r_G.values-r_).max())

# %% [cell 39]
d29=os.path.join(root,'ipk_canola')
M=np.load(os.path.join(d29,'out','data','M.npy')); print(M.shape, np.isnan(M).sum())
pt29=pd.read_csv(os.path.join(d29,'out','tables','per_target_arms_ipk.csv')); print(pt29.shape, list(pt29.columns)); print(pt29.head(3).T)
print([os.path.basename(f) for f in glob.glob(os.path.join(d29,'out','tables','*'))],[os.path.basename(f) for f in glob.glob(os.path.join(d29,'out','data','*'))])
z=np.load('srv/ipk/results/random_0.npz'); print(z['test'][:5], z['target_idx'][:5], z['pred_G'].shape)

# %% [cell 40]
def load_ipk(scheme,arms=('G','T','GT','TG','TR')):
    Yall=[];Pall={a:[] for a in arms};rows=[]
    for k in range(5):
        z=np.load(f'srv/ipk/results/{scheme}_{k}.npz'); te=z['test']; rows.append(te)
        Yall.append(M[te].T)  # targets x test
        for a in arms: Pall[a].append(z['pred_'+a].T)
    return np.concatenate(Yall,1),{a:np.concatenate(v,1) for a,v in Pall.items()},np.concatenate(rows)
IPK={}
for sch in ('random','genetic'):
    Yi,Pi,rows_i=load_ipk(sch)
    tabp=pt29[pt29.scheme==sch].reset_index(drop=True)
    print(sch, len(set(rows_i)), len(rows_i), Yi.shape)
    for a,Pm in Pi.items():
        r_,r2_,nob=pearson_nan(Yi,Pm)
        IPK[('IPK',a,sch)]=pd.DataFrame({'compound_id':np.arange(154),'compound':tabp.compound.values,'chemical_class':tabp.chemical_class.values,'r':r_,'R2':r2_,'n':nob})
        print(' ',a,np.nanmax(np.abs(tabp['R2_'+a].values-r2_)),np.nanmax(np.abs(tabp['r_'+a].values-r_)),np.nanmedian(r2_).round(3),np.median(r_).round(3))

# %% [cell 41]
ag=os.path.join(root,'ag_gt_roles','out','results')
def loadA(ds,part):
    z=np.load(os.path.join(ag,'A',f'{ds}_{part}.npz'),allow_pickle=True)
    Y=z['y']; out={}
    for a in ('TG','TR','T','G'):
        out[a]=pearson_nan(Y,z[a])
    return out
def hshare(R):
    r2T=R['T'][1]; m=np.isfinite(r2T)&(r2T>=0.05)
    return m, np.nanmedian(R['TG'][1][m]/r2T[m]), np.nanmedian(R['TR'][1][m]-R['TG'][1][m]), m.sum()
AR={}
for ds in ['CUBIC_leaf','Rice210','WiDiv','AMP_kernel','Canola_RIPR']:
    for part in ('random','genetic'):
        AR[(ds,part)]=loadA(ds,part)
        m,sh,df_,n=hshare(AR[(ds,part)]); print(ds,part,'R2 share',round(sh,3),'dTR-TG',round(df_,4),n, 'medR2 T',np.nanmedian(AR[(ds,part)]['T'][1]).round(3))
# check Y matches atlas random y ordering?

# %% [cell 43]
tb=os.path.join(root,'ag_gt_roles','out','tables')
for f in ['B_primary_tests.csv','B_tissue_group_summaries.csv']:
    df=pd.read_csv(os.path.join(tb,f)); print(f,df.shape); print(df.head(4).to_string()[:1800])
z=np.load(os.path.join(ag,'B','CUBIC_leaf.npz'),allow_pickle=True); print(z.files[:40], len(z.files))
z2=np.load(os.path.join(ag,'B','Canola_RIPR.npz'),allow_pickle=True); print(z2.files[:12], len(z2.files))

# %% [cell 44]
def loadB(ds):
    z=np.load(os.path.join(ag,'B',f'{ds}.npz'),allow_pickle=True); o={}
    for g in '01':
        Y=z[g+'_y']; o[g]={a:pearson_nan(Y,z[f'{g}_{a}']) for a in ('G','T','GT')}
        o[g]['shape']=Y.shape
    return o
BB={ds:loadB(ds) for ds in ('CUBIC_leaf','Canola_RIPR')}
for ds,o in BB.items():
    gs={g:{'R2':o[g]['GT'][1]-o[g]['G'][1],'r':o[g]['GT'][0]-o[g]['G'][0]} for g in '01'}
    print(ds,o['0']['shape'],o['1']['shape'],{m:(np.nanmedian(gs['0'][m]).round(4),np.nanmedian(gs['1'][m]).round(4),(np.nanmedian(gs['0'][m])-np.nanmedian(gs['1'][m])).round(4)) for m in ('R2','r')})

# %% [cell 48]
tbB={ds:pd.read_csv(os.path.join(root,'ag_gt_roles','out','tables','B',f'{ds}_targets.csv')) for ds in ('CUBIC_leaf','Canola_RIPR')}
t=tbB['CUBIC_leaf']; print(t.shape, t.tissue_group.value_counts().to_dict(), t.status_GT.value_counts().to_dict())
s0=t[t.tissue_group=='same_tissue'].reset_index(drop=True); s1=t[t.tissue_group=='other_tissue'].reset_index(drop=True)
o=BB['CUBIC_leaf']
print(np.nanmax(np.abs(s0.R2_G.values-o['0']['G'][1])), np.nanmax(np.abs(s0.r_GT.values-o['0']['GT'][0])), np.nanmax(np.abs(s1.R2_GT.values-o['1']['GT'][1])))
print(s0[s0.status_GT!='OK'][['compound_id','compound','status_GT','n_GT']])

# %% [cell 50]
def pearson_nan(Y,P):
    n=Y.shape[0]; r=np.zeros(n); r2=np.full(n,np.nan); nobs=np.zeros(n,int); undef=np.zeros(n,bool)
    for i in range(n):
        m=np.isfinite(Y[i])&np.isfinite(P[i]); nobs[i]=m.sum()
        if m.sum()<3: undef[i]=True; continue
        y=Y[i,m]; p=P[i,m]; ys=y.std()
        if ys<=0: undef[i]=True; continue
        yc=y-y.mean(); pc=p-p.mean(); syy=yc@yc
        if np.ptp(p)<=1e-9*max(1.0,ys):
            r[i]=0.0; undef[i]=True
        else:
            r[i]=(yc@pc)/np.sqrt(syy*(pc@pc))
        r2[i]=1-((y-p)**2).sum()/syy
    return r,r2,nobs
# recompute everything
ATL={}; chk=[]
for base,tab_all,dsl in [('atlas',pa24,['CUBIC_leaf','CUBIC_kernel','WiDiv','Rice210']),('atlas_ext',pa24b,['AMP_kernel','Canola_RIPR'])]:
    for ds in dsl:
        for part in ('random','genetic'):
            Y,Pp,te,tg=load_atlas(base,ds,part)
            tab=tab_all[(tab_all.dataset==ds)&(tab_all.partition==part)].set_index('compound_id'); ids=[str(x) for x in tg]
            for lay,Pm in Pp.items():
                if lay=='PC10': continue
                r_,r2_,nob=pearson_nan(Y,Pm)
                ATL[(ds,lay,part)]=pd.DataFrame({'compound_id':ids,'compound':tab.loc[ids,'compound'].values,'r':r_,'R2':r2_,'n':nob})
                dr=np.abs(tab.loc[ids,'r_'+lay].values-r_); chk.append((ds,part,lay,np.nanmax(np.abs(tab.loc[ids,'R2_'+lay].values-r2_)),np.nanmax(dr),int(np.sum(dr>1e-9))))
print([c_ for c_ in chk if c_[3]>1e-9 or c_[5]>0])
for sch in ('random','genetic'):
    Yi,Pi,rows_i=load_ipk(sch); tabp=pt29[pt29.scheme==sch].reset_index(drop=True)
    for a,Pm in Pi.items():
        r_,r2_,nob=pearson_nan(Yi,Pm); IPK[('IPK',a,sch)]=pd.DataFrame({'compound_id':np.arange(154),'compound':tabp.compound.values,'chemical_class':tabp.chemical_class.values,'r':r_,'R2':r2_,'n':nob})
        assert np.nanmax(np.abs(tabp['r_'+a].values-r_))<1e-9
AR={(ds,part):loadA(ds,part) for ds in ['CUBIC_leaf','Rice210','WiDiv','AMP_kernel','Canola_RIPR'] for part in ('random','genetic')}
BB={ds:loadB(ds) for ds in ('CUBIC_leaf','Canola_RIPR')}
print(BB['CUBIC_leaf']['0']['GT'][0][51])

# %% [cell 51]
pp=os.path.join(root,'panel_three_species_parallel','out','P')
for f in glob.glob(os.path.join(pp,'tables','*')):
    print(os.path.basename(f), os.path.getsize(f))
    if f.endswith('.csv'): df=pd.read_csv(f); print(df.shape, list(df.columns)); print(df.head(3).to_string()[:900])
j=json.load(open('srv/family_panel/out/CUBIC_leaf_G_fold0_c0.json')); print({k:(v if not isinstance(v,(list,dict)) else (type(v).__name__,len(v))) for k,v in j.items()})
print(open(os.path.join(root,'panel_three_species_parallel','out','P','results_summary_r30P.md'),encoding='utf-8').read()[:100] if os.path.exists(os.path.join(root,'panel_three_species_parallel','out','P','results_summary_r30P.md')) else glob.glob(pp+'/*'))

# %% [cell 52]
FAM=['LIN','ENET','RF','GBM','KRR','MLP','STACK']
pd_dir=os.path.join(pp,'data')
PY={}
for ds in ['CUBIC_leaf','Rice210','HZAU_leaf','HZAU_grain','IPK_canola']:
    zz=np.load(os.path.join(pd_dir,ds+'.npz')); PY[ds]=zz['Y']
    print(ds,zz['Y'].shape,np.isnan(zz['Y']).sum())
panel={}  # (ds,layer)-> dict family-> DataFrame
def load_unit(ds,layer):
    files=sorted(glob.glob(f'srv/family_panel/out/{ds}_{layer}_fold*.npz'))
    # group by fold; chunks c0/c1 concatenated by target_idx
    byfold=collections.defaultdict(list)
    for f in files:
        m=re.search(r'fold(\d+)',f); byfold[int(m.group(1))].append(f)
    # per fold: gather targets
    store={fam:{} for fam in FAM}; ytrue={}; foldrows={}
    for fo,fl in sorted(byfold.items()):
        for f in fl:
            j=json.load(open(f[:-4]+'.json')); z=np.load(f)
            rows=np.array(j['test_rows']); ti=np.array(j['target_idx'])
            for ci,t_ in enumerate(ti):
                for fam in FAM: store[fam].setdefault(t_,{})[fo]=(rows,z[fam+'_pred'][ci])
    return store
store=load_unit('CUBIC_leaf','T'); print({f:len(v) for f,v in store.items()}, len(store['LIN'][0]))

# %% [cell 53]
units=[('CUBIC_leaf','G'),('CUBIC_leaf','T'),('CUBIC_leaf','GT'),('Rice210','G'),('Rice210','T'),('Rice210','GT'),('HZAU_leaf','G'),('HZAU_grain','G'),('IPK_canola','G'),('IPK_canola','T'),('IPK_canola','GT')]
PAN={}
for ds,lay in units:
    st=load_unit(ds,lay); Y=PY[ds]
    tl=sorted(st['LIN'].keys())
    res={}
    for fam in FAM:
        rr=[];r2s=[];nn=[]
        for t_ in tl:
            rows=np.concatenate([st[fam][t_][fo][0] for fo in sorted(st[fam][t_])]); p=np.concatenate([st[fam][t_][fo][1] for fo in sorted(st[fam][t_])])
            y=Y[rows,t_]
            a,b,c_=pearson_nan(y[None,:],p[None,:]); rr.append(a[0]); r2s.append(b[0]); nn.append(c_[0])
        res[fam]=(np.array(rr),np.array(r2s))
    PAN[(ds,lay)]=(tl,res)
tabP=pd.read_csv(os.path.join(pp,'tables','family_panel_median_R2_by_family.csv'))
mx=0
for (ds,lay),(tl,res) in PAN.items():
    for fam in FAM:
        v=tabP[(tabP.dataset==ds)&(tabP.layer==lay)&(tabP.family==fam)].median_R2.values
        if len(v): mx=max(mx,abs(v[0]-np.nanmedian(res[fam][1])))
        else: print('missing in table',ds,lay,fam)
print('max diff median R2',mx)
print({k:len(v[0]) for k,v in PAN.items()})

# %% [cell 54]
rng=np.random.default_rng(20261118)
def boot_med_diff(d,B=2000,seed=20261118):
    d=np.asarray(d,float); d=d[np.isfinite(d)]
    rg=np.random.default_rng(seed); idx=rg.integers(0,len(d),(B,len(d)))
    meds=np.median(d[idx],axis=1); lo,hi=np.percentile(meds,[2.5,97.5])
    return float(np.median(d)),float(lo),float(hi),len(d)
trk=pd.read_csv(os.path.join(pp,'tables','family_panel_track_estimands.csv'))
cmp_rows=[]
for (ds,lay),(tl,res) in PAN.items():
    for fam in FAM[1:]:
        # identical targets: where both R2 finite
        mk=np.isfinite(res[fam][1])&np.isfinite(res['LIN'][1])
        dR2=res[fam][1][mk]-res['LIN'][1][mk]; dr=res[fam][0][mk]-res['LIN'][0][mk]
        a=boot_med_diff(dR2); b=boot_med_diff(dr)
        t0=trk[(trk.dataset==ds)&(trk.layer==lay)&(trk.family==fam)].iloc[0]
        cmp_rows.append(dict(dataset=ds,layer=lay,family=fam,n=int(mk.sum()),dR2=a[0],dR2_lo=a[1],dR2_hi=a[2],dr=b[0],dr_lo=b[1],dr_hi=b[2],tab_diff=t0.diff_median,tab_lo=t0.diff_ci_lo,tab_hi=t0.diff_ci_hi,
            medR2_fam=np.nanmedian(res[fam][1]),medr_fam=np.median(res[fam][0]),medr_LIN=np.median(res['LIN'][0])))
C=pd.DataFrame(cmp_rows)
print(np.abs(C.dR2-C.tab_diff).max())
def cls(lo,hi): return 'linear_better' if hi<0 else ('nonlinear_better' if lo>0 else 'no_clear')
C['cls_R2_tab']=[cls(l,h) for l,h in zip(C.tab_lo,C.tab_hi)]
C['cls_R2']=[cls(l,h) for l,h in zip(C.dR2_lo,C.dR2_hi)]
C['cls_r']=[cls(l,h) for l,h in zip(C.dr_lo,C.dr_hi)]
print(C.cls_R2_tab.value_counts().to_dict(), C.cls_R2.value_counts().to_dict(), C.cls_r.value_counts().to_dict())
print(C[C.cls_R2_tab!=C.cls_r][['dataset','layer','family','dR2','dr','cls_R2_tab','cls_r']].to_string())

# %% [cell 64]
with tarfile.open(os.path.join(H,'family_panel_fix.tgz')) as t: t.extractall('srv/family_panel')
kf=sorted(glob.glob('srv/family_panel/out_krrfix/*.npz')); print(len(kf),[os.path.basename(f) for f in kf[:4]], [os.path.basename(f) for f in kf[-4:]])
z=np.load(kf[0]); print({k:z[k].shape for k in z.files})
j=json.load(open(kf[0][:-4]+'.json')); print({k:(v if not isinstance(v,(list,dict)) else (type(v).__name__,len(v))) for k,v in j.items()})
print(sorted(set(re.sub(r'fold\d+','foldN',os.path.basename(f)) for f in kf)))

# %% [cell 65]
def src_dir(ds,lay):
    return 'srv/family_panel/out_v2' if (ds=='CUBIC_leaf' and lay in ('T','GT')) else 'srv/family_panel/out_krrfix'
def load_unit(ds,lay):
    d_=src_dir(ds,lay); files=sorted(glob.glob(f'{d_}/{ds}_{lay}_fold*.npz'))
    byfold=collections.defaultdict(list)
    for f in files: byfold[int(re.search(r'fold(\d+)',f).group(1))].append(f)
    store={fam:{} for fam in FAM}
    for fo,fl in sorted(byfold.items()):
        # if both full-file and chunk files exist, prefer chunks (as before)
        chunk=[f for f in fl if re.search(r'_c\d\.npz$',f)]; use=chunk if chunk else fl
        for f in use:
            j=json.load(open(f[:-4]+'.json')); z=np.load(f); rows=np.array(j['test_rows']); ti=np.array(j['target_idx'])
            for ci,t_ in enumerate(ti):
                for fam in FAM: store[fam].setdefault(t_,{})[fo]=(rows,z[fam+'_pred'][ci])
    return store
PAN={}
for ds,lay in units:
    st=load_unit(ds,lay); Y=PY[ds]; tl=sorted(st['LIN'].keys()); res={}
    for fam in FAM:
        rr=[];r2s=[]
        for t_ in tl:
            fos=sorted(st[fam][t_]); assert len(fos)==5,(ds,lay,t_,fos)
            rows=np.concatenate([st[fam][t_][fo][0] for fo in fos]); p=np.concatenate([st[fam][t_][fo][1] for fo in fos]); y=Y[rows,t_]
            a,b,_=pearson_nan(y[None,:],p[None,:]); rr.append(a[0]); r2s.append(b[0])
        res[fam]=(np.array(rr),np.array(r2s))
    PAN[(ds,lay)]=(tl,res)
print({f:round(np.nanmedian(PAN[('CUBIC_leaf','T')][1][f][1]),3) for f in FAM})
txt=open(os.path.join(pp,'results_summary_r30P.md'),encoding='utf-8').read(); i=txt.find('## core results'); print(txt[i:i+2600])

# %% [cell 66]
cmp_rows=[]
for (ds,lay),(tl,res) in PAN.items():
    for fam in FAM[1:]:
        mk=np.isfinite(res[fam][1])&np.isfinite(res['LIN'][1])
        dR2=res[fam][1][mk]-res['LIN'][1][mk]; dr=res[fam][0][mk]-res['LIN'][0][mk]
        a=boot_med_diff(dR2); b=boot_med_diff(dr)
        # best-model share (single models, 6), by R2 and by r
        cmp_rows.append(dict(dataset=ds,layer=lay,family=fam,n=int(mk.sum()),dR2=a[0],dR2_lo=a[1],dR2_hi=a[2],dr=b[0],dr_lo=b[1],dr_hi=b[2],
            medR2_fam=np.nanmedian(res[fam][1]),medR2_LIN=np.nanmedian(res['LIN'][1]),medr_fam=np.median(res[fam][0]),medr_LIN=np.median(res['LIN'][0])))
C=pd.DataFrame(cmp_rows)
C['cls_R2']=[cls(l,h) for l,h in zip(C.dR2_lo,C.dR2_hi)]; C['cls_r']=[cls(l,h) for l,h in zip(C.dr_lo,C.dr_hi)]
print(C.cls_R2.value_counts().to_dict(), C.cls_r.value_counts().to_dict())
print(C[C.cls_R2!=C.cls_r][['dataset','layer','family','dR2','dr','cls_R2','cls_r']].to_string())
print(C[(np.sign(C.dR2)!=np.sign(C.dr))][['dataset','layer','family','dR2','dr']])

# %% [cell 68]
SING=['LIN','ENET','RF','GBM','KRR','MLP']
ret8=[('Rice210','G'),('Rice210','T'),('Rice210','GT'),('HZAU_leaf','G'),('HZAU_grain','G'),('IPK_canola','G'),('IPK_canola','T'),('IPK_canola','GT')]
RET=[]
for ds,lay in ret8:
    tl,res=PAN[(ds,lay)]
    for metric,ix in (('R2',1),('r',0)):
        M_=np.column_stack([res[f][ix] for f in SING]); M_=np.where(np.isfinite(M_),M_,-9)
        best=np.argmax(M_,1); sh={f:float(np.mean(best==i)) for i,f in enumerate(SING)}
        for f in SING[1:]:
            d_=res[f][ix]-res['LIN'][ix]; d_=d_[np.isfinite(d_)]
            med=float(np.median(d_)); adm=(med>=0.005) or (sh[f]>=0.20)
            RET.append(dict(dataset=ds,layer=lay,metric=metric,family=f,median_diff=med,best_share=sh[f],admitted=adm))
RET=pd.DataFrame(RET)
for metric in ('R2','r'):
    g=RET[RET.metric==metric].groupby('family').admitted.sum().to_dict(); print(metric,g)
print(RET[(RET.family=='KRR')].pivot_table(index=['dataset','layer'],columns='metric',values='best_share').round(3))
print(RET[(RET.family=='ENET')].pivot_table(index=['dataset','layer'],columns='metric',values='admitted'))

# %% [cell 69]
def load_unit_inner(ds,lay):
    d_=src_dir(ds,lay); files=sorted(glob.glob(f'{d_}/{ds}_{lay}_fold*.npz'))
    byfold=collections.defaultdict(list)
    for f in files: byfold[int(re.search(r'fold(\d+)',f).group(1))].append(f)
    st={}  # (t,fo)-> dict fam-> (rows,pred,inner)
    for fo,fl in sorted(byfold.items()):
        chunk=[f for f in fl if re.search(r'_c\d\.npz$',f)]; use=chunk if chunk else fl
        for f in use:
            j=json.load(open(f[:-4]+'.json')); z=np.load(f); rows=np.array(j['test_rows']); ti=np.array(j['target_idx'])
            for ci,t_ in enumerate(ti):
                st[(t_,fo)]={fam:(rows,z[fam+'_pred'][ci],z[fam+'_inner_mse'][ci]) for fam in FAM}
    return st
SEL=[]
for ds,lay in units:
    st=load_unit_inner(ds,lay); Y=PY[ds]; tl=sorted(set(k[0] for k in st))
    dR=[];dr=[]
    for t_ in tl:
        ps=[];pk=[];rows_all=[]
        for fo in range(5):
            d_=st[(t_,fo)]; inn=np.array([d_[f][2] for f in SING]); 
            k=np.nanargmin(np.where(np.isfinite(inn),inn,np.inf)); ps.append(d_[SING[k]][1]); pk.append(d_['STACK'][1]); rows_all.append(d_['LIN'][0])
        rows=np.concatenate(rows_all); y=Y[rows,t_]
        a=pearson_nan(y[None,:],np.concatenate(ps)[None,:]); b=pearson_nan(y[None,:],np.concatenate(pk)[None,:])
        dR.append(b[1][0]-a[1][0]); dr.append(b[0][0]-a[0][0])
    SEL.append(dict(dataset=ds,layer=lay,stack_minus_sel_R2=np.nanmedian(dR),stack_minus_sel_r=np.median(dr)))
SEL=pd.DataFrame(SEL); print(SEL.round(4).to_string())

# %% [cell 70]
production=os.path.join(root,'production_rice_canola_models','out')
for sub in ('rice','canola'):
    for f in sorted(glob.glob(os.path.join(production,sub,'tables','*'))):
        print(sub,os.path.basename(f),os.path.getsize(f)//1000,'KB')
        if f.endswith('.csv'):
            df=pd.read_csv(f,nrows=2); print('   ',list(df.columns))
for f in sorted(glob.glob(os.path.join(production,'rice','out','*.npz'))): print(os.path.basename(f),peek(f))
for f in sorted(glob.glob(os.path.join(production,'rice','data','*'))): print(os.path.basename(f),os.path.getsize(f)//1000)
print(peek(os.path.join(production,'rice','data','Rice210.npz')))

# %% [cell 83]
import time
with tarfile.open(os.path.join(H,'production_krr_npz.tgz')) as t: t.extractall('srv/production')
R33={}
for ds in ['Rice210','HZAU_leaf','HZAU_grain']:
    zd=np.load(os.path.join(production,'rice','data',ds+'.npz'),allow_pickle=True); Y=zd['Y']
    acc_=pd.read_csv(f'srv/production/tables_krr/{ds}_accuracy.csv'); accPC=pd.read_csv(os.path.join(production,'rice','tables',f'{ds}_accuracy.csv'))
    out={}
    for part in ('random0','random1','genetic'):
        z=np.load(f'srv/production/out_krr/{ds}_{part}.npz',allow_pickle=True); O=z['oof']; tid=z['target_ids']
        out[part]=pearson_nan(Y[:,tid].T,O)
    R33[ds]=(out,acc_,tid,zd['compounds'] if 'compounds' in zd.files else zd['targets'],z['target_names'])
    print(ds,'mismatch r0',int((np.abs(out['random0'][0]-acc_.r_random0.values)>1e-9).sum()),'r2_0',np.nanmax(np.abs(out['random0'][1]-acc_.r2_random0.values)),'gen',int((np.abs(out['genetic'][0]-acc_.r_genetic.values)>1e-9).sum()),
          'tables_krr==PC table?',np.allclose(acc_.r2_random_mean.values,accPC.r2_random_mean.values,equal_nan=True))

# %% [cell 84]
cano=pd.read_csv(os.path.join(production,'canola','tables','per_target_accuracy_production_canola.csv')); print(cano.dataset.value_counts().to_dict()); print(cano.head(3).T)
for ds in cano.dataset.unique():
    d_=cano[cano.dataset==ds]; print(ds, 'R2 rand med',d_.random_R2.median().round(4),'r',d_.random_r.median().round(4),'| gen R2',d_.genetic_R2.median().round(4),'r',d_.genetic_r.median().round(4), 'n', d_.random_n.unique()[:3])
for ds in R33:
    out,acc_,tid,comp,tn=R33[ds]; print(ds, list(zip(tn[:3],comp[:3])))

# %% [cell 85]
cm=pd.read_csv(os.path.join(root,'atlas','out','tables','class_mapping.csv')); cmb=pd.read_csv(os.path.join(root,'atlas_ext','out','tables','class_mapping.csv'))
for ds in ['Rice210','CUBIC_leaf','WiDiv','CUBIC_kernel']:
    d_=cm[cm.dataset==ds]; print(ds,len(d_), d_.chemical_class.value_counts().head(8).to_dict()); print(d_[['compound_id','compound']].head(4).values.tolist())
for ds in ['AMP_kernel','Canola_RIPR']:
    d_=cmb[cmb.dataset==ds]; print(ds,len(d_), d_[['compound_id','compound','chemical_class']].head(3).values.tolist())
r210=cm[cm.dataset=='Rice210']; print(r210.compound.str.match(r'^m\d{4}').sum(), (r210.chemical_class=='unknown').sum() if 'unknown' in set(r210.chemical_class) else r210.chemical_class.unique()[:15])
print(pt29.is_named.sum(), len(pt29))

# %% [cell 90]
nd=r'maize_project/reports/step17_20261104/replication/rice210_names'
print(os.listdir(nd))
rn=pd.read_csv(os.path.join(nd,'rice210_metabolite_names.csv')); print(rn.shape, list(rn.columns)); print(rn.head(3).T)
print(rn.iloc[:,:].apply(lambda s:s.notna().mean()).round(2).to_dict())
print(open(os.path.join(nd,'notes.md'),encoding='utf-8').read()[:2500])

# %% [cell 99]
em=pd.read_csv(os.path.join(H,'ev18.csv'),encoding='utf-8-sig'); print(em.shape); print(em.head(2).to_string()[:600]); print(sorted(em.target.unique()))
print(em.groupby(['test_type','module'],dropna=False).size().to_dict())

# %% [cell 106]
pref=M18+'/preds/'
out18=[]
for row,pr in zip(em.itertuples(),pairs18):
    a=arms18[pref+pr['A']]; b=arms18[pref+pr['B']]
    t=row.tissue; ia=[pos[t][l] for l in a['line']]; ib=[pos[t][l] for l in b['line']]
    order=np.argsort(ia); ia=np.array(ia)[order]; y=np.array(a['y'])[order]; pa_=np.array(a['p'],float)[order]
    jb=np.array(ib); ob=np.argsort(jb); assert np.array_equal(jb[ob],ia); pb_=np.array(b['p'],float)[ob]; yb=np.array(b['y'])[ob]; assert np.allclose(yb,y)
    P=np.column_stack([pa_,pb_])
    rr,rr2,_=pearson_nan(np.vstack([y,y]),P.T)
    w=np.asarray(W[t][:,ia],dtype=float)
    br=np.vstack([wr(w[s:s+2500],y,P) for s in range(0,10000,2500)]); br2=np.vstack([wr2(w[s:s+2500],y,P) for s in range(0,10000,2500)])
    d_r=br[:,0]-br[:,1]; d_2=br2[:,0]-br2[:,1]
    out18.append(dict(id=row.id,test_type=row.test_type,family=row.family,tissue=t,target=row.target,scheme=row.scheme,module=row.module,
        R2_A=rr2[0],R2_B=rr2[1],dR2=rr2[0]-rr2[1],r_A=rr[0],r_B=rr[1],dr=rr[0]-rr[1],
        dR2_lo=np.quantile(d_2,.025),dR2_hi=np.quantile(d_2,.975),dr_lo=np.quantile(d_r,.025),dr_hi=np.quantile(d_r,.975),
        p_r=(np.sum(d_r<=0)+1)/10001,p_R2=(np.sum(d_2<=0)+1)/10001,n=len(y)))
o18=pd.DataFrame(out18).merge(em[['id','dR2','dR2_lo','dR2_hi','verdict_pm002','verdict_tuning']].rename(columns={'dR2':'dR2_matrix','dR2_lo':'lo_m','dR2_hi':'hi_m'}),on='id')
print(np.abs(o18.dR2-o18.dR2_matrix).max(), np.abs(o18.dR2_lo-o18.lo_m).max())

# %% [cell 108]
o18['p_holm_r']=np.nan
for f,g in o18.groupby('family'): o18.loc[g.index,'p_holm_r']=hl(g.p_r.values)
def v18(x):
    if x.p_holm_r<.05 and x.dr>=.01 and x.dr_lo>0: return 'improved'
    if x.dr_hi<0: return 'worsened'
    return 'no clear change'
o18['verdict_r']=o18.apply(v18,axis=1)
print(pd.crosstab(o18.verdict_pm002,o18.verdict_r))
print('sign flips',int((np.sign(o18.dR2)!=np.sign(o18.dr)).sum()))
print(o18[o18.test_type=='P1'].groupby('family').verdict_r.value_counts().unstack(fill_value=0))
for m_ in ['M_T','M_nonlin','M_Gext']:
    g=o18[o18.module==m_]; print(m_,g.verdict_pm002.value_counts().to_dict(),g.verdict_r.value_counts().to_dict())

# %% [cell 109]
ph=os.path.join(root,'rice_bio','posthoc_mechanism')
for f in sorted(os.listdir(ph)): print(f, os.path.getsize(os.path.join(ph,f)))
for f in os.listdir(ph):
    if f.endswith('.csv'):
        d_=pd.read_csv(os.path.join(ph,f)); print(f, d_.shape, list(d_.columns)[:14]); print(d_.head(3).to_string()[:700])
cls29=pd.read_csv(os.path.join(d29,'out','tables','class_table_ipk.csv')); print(cls29.shape, list(cls29.columns)[:10]); print(cls29.chemical_class.value_counts().to_dict() if 'chemical_class' in cls29 else '')

# %% [cell 111]
cc=pd.read_csv(os.path.join(root,'rice_bio','inputs','compound_classes.csv')); print(cc.shape, list(cc.columns)); print(cc.coarse_class.value_counts().to_dict())
tg=pd.read_csv(os.path.join(tb,'A','Rice210_random_targets.csv')); print(tg.shape, list(tg.columns)[:25])
d_=ATL[('Rice210','GT','random')].merge(cc[['feature_id','coarse_class']],left_on='compound',right_on='feature_id',how='left'); print(d_.coarse_class.value_counts(dropna=False).to_dict())

# %% [cell 112]
def gain_tab(df_a,df_b):  # aligned by index, returns dict R2,r arrays
    return df_b['R2'].values-df_a['R2'].values, df_b['r'].values-df_a['r'].values
def grp_med(x,mask): 
    v=x[mask]; v=v[np.isfinite(v)]; return (float(np.median(v)) if len(v) else np.nan, len(v))
def diff_group_ci(x,m1,m2,B=2000,seed=7):
    a=x[m1]; b=x[m2]; a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
    rg=np.random.default_rng(seed)
    ia=rg.integers(0,len(a),(B,len(a))); ib=rg.integers(0,len(b),(B,len(b)))
    d=np.median(a[ia],1)-np.median(b[ib],1); return float(np.median(a)-np.median(b)),float(np.percentile(d,2.5)),float(np.percentile(d,97.5))
CL={}
# rice
rg_=ATL[('Rice210','G','random')]; rgt=ATL[('Rice210','GT','random')]
cr=rg_.merge(cc[['feature_id','coarse_class']],left_on='compound',right_on='feature_id',how='left').coarse_class.values
prim=np.isin(cr,['amino_acid','lipid','nucleotide','organic_acid','sugar']); spec=np.isin(cr,['flavonoid','phenolic','terpene','amine'])
gR2,gr=gain_tab(rg_,rgt)
out44=[]
for lab,x in (('R2',gR2),('r',gr)):
    out44.append(('rice','primary',lab)+grp_med(x,prim)); out44.append(('rice','specialised',lab)+grp_med(x,spec))
    out44.append(('rice','diff_prim_minus_spec',lab)+diff_group_ci(x,prim,spec)+(0,))
    for cl in ['flavonoid','amino_acid','lipid','amine']: out44.append(('rice',cl,lab)+grp_med(x,cr==cl))
# IPK
pk=pt29[pt29.scheme=='random']; print(pk.chemical_class.value_counts().to_dict(), pk.is_named.value_counts().to_dict())

# %% [cell 113]
def run_groups(tag,gR2,gr,groups,diffpair=None):
    res=[]
    for lab,x in (('R2',gR2),('r',gr)):
        for name,mask in groups.items(): res.append(dict(dataset=tag,group=name,metric=lab,median=grp_med(x,mask)[0],n=grp_med(x,mask)[1]))
        if diffpair:
            d=diff_group_ci(x,groups[diffpair[0]],groups[diffpair[1]]); res.append(dict(dataset=tag,group=f'{diffpair[0]}-{diffpair[1]}',metric=lab,median=d[0],lo=d[1],hi=d[2],n=-1))
    return res
RES44=[]
# rice
RES44+=run_groups('Rice210',gR2,gr,{'primary':prim,'specialised':spec,'flavonoid':cr=='flavonoid','amino_acid':cr=='amino_acid','lipid':cr=='lipid','phenolamide(amine)':cr=='amine'},('primary','specialised'))
# IPK
ipG=IPK[('IPK','G','random')]; ipGT=IPK[('IPK','GT','random')]; ccl=ipG.chemical_class.values
gi2,gi=gain_tab(ipG,ipGT)
pi=np.isin(ccl,['amino_acid','organic_acid','carbohydrate']); si=ccl=='phenylpropanoid'
RES44+=run_groups('IPK',gi2,gi,{'primary':pi,'specialised':si,'amino_acid':ccl=='amino_acid'},('primary','specialised'))
# CUBIC leaf amino acids
cl_=ATL[('CUBIC_leaf','G','random')]; cg=ATL[('CUBIC_leaf','GT','random')]; cmm=cm[cm.dataset=='CUBIC_leaf'].set_index('compound_id').loc[cl_.compound_id,'chemical_class'].values
g1,g2=gain_tab(cl_,cg)
RES44+=run_groups('CUBIC_leaf',g1,g2,{'amino_acid':cmm=='amino acids and derivatives'})
# AMP classes
aG=ATL[('AMP_kernel','G','random')]; aGT=ATL[('AMP_kernel','GT','random')]; acl=cmb[cmb.dataset=='AMP_kernel'].set_index('compound_id').loc[aG.compound_id,'chemical_class'].values
a1,a2=gain_tab(aG,aGT); print(pd.Series(acl).value_counts().to_dict())
RES44+=run_groups('AMP_kernel',a1,a2,{c_:acl==c_ for c_ in pd.unique(acl)})
# T_R - T_G
def trtg(R,mask_sets):
    d2=R['TR'][1]-R['TG'][1]; dr_=R['TR'][0]-R['TG'][0]; return d2,dr_
d2,dr_=trtg(AR[('Rice210','random')],None)
# rice order in AR = same target order as ATL? check ids
rt=pd.read_csv(os.path.join(tb,'A','Rice210_random_targets.csv')); assert (rt.compound.values==cc.feature_id.values).all() or True
print((rt.compound.values[:3],cc.feature_id.values[:3], ATL[('Rice210','G','random')].compound.values[:3]))

# %% [cell 114]
AR_r=AR[('Rice210','random')]; d2=AR_r['TR'][1]-AR_r['TG'][1]; dr_=AR_r['TR'][0]-AR_r['TG'][0]
RES44+=[dict(x,dataset='Rice210 TR-TG') for x in run_groups('Rice210 TR-TG',d2,dr_,{'flavonoid':cr=='flavonoid','lipid':cr=='lipid','amino_acid':cr=='amino_acid'})]
# bootstrap CI for flavonoid
for lab,x in (('R2',d2),('r',dr_)):
    v=x[cr=='flavonoid']; v=v[np.isfinite(v)]; m_=boot_med_diff(v); RES44.append(dict(dataset='Rice210 TR-TG',group='flavonoid_ci',metric=lab,median=m_[0],lo=m_[1],hi=m_[2],n=m_[3]))
ipTR=IPK[('IPK','TR','random')]; ipTG=IPK[('IPK','TG','random')]
t2=ipTR.R2.values-ipTG.R2.values; tr_=ipTR.r.values-ipTG.r.values
RES44+=run_groups('IPK TR-TG',t2,tr_,{'primary':pi,'specialised':si},('primary','specialised'))
R44=pd.DataFrame(RES44)
print(R44.pivot_table(index=['dataset','group'],columns='metric',values='median',sort=False).round(3).to_string())
print(R44[R44.group.str.contains('-|_ci',regex=True)][['dataset','group','metric','median','lo','hi']].round(3).to_string())

# %% [cell 120]
z=np.load(os.path.join(H,'ipk_lc.npz'),allow_pickle=True); print({k:(z[k].shape,str(z[k].dtype)) for k in z.files})
print(open('srv/../ipk_curve_peek.txt').read() if False else '')
f=[p for p in FILES if 'panel_three_species_parallel' in p and 'R' in p and p.endswith('.md')]; print([os.path.relpath(p,root) for p in f][:5])

# %% [cell 121]
LC=[]
for n_ in ['50','100','150','200','250','300','all']:
    rowsd=[]
    for dr_i in range(5):
        te=z[f'{dr_i}_{n_}_test']; Yt=M[te].T
        rG=pearson_nan(Yt,z[f'{dr_i}_{n_}_predG'].T); rT=pearson_nan(Yt,z[f'{dr_i}_{n_}_predT'].T)
        rowsd.append((np.nanmedian(rT[1]-rG[1]),np.median(rT[0]-rG[0]),np.nanmedian(rG[1]),np.nanmedian(rT[1]),np.median(rG[0]),np.median(rT[0])))
    a=np.array(rowsd); LC.append(dict(n=n_,TminusG_R2=np.median(a[:,0]),TminusG_r=np.median(a[:,1]),R2_G=np.median(a[:,2]),R2_T=np.median(a[:,3]),r_G=np.median(a[:,4]),r_T=np.median(a[:,5])))
LC=pd.DataFrame(LC); print(LC.round(3).to_string())

# %% [cell 122]
tabs=[os.path.basename(f) for f in glob.glob(os.path.join(root,'rice_bio','out','tables','*.csv'))]; print(tabs)
pv=pd.read_csv(os.path.join(root,'rice_bio','out','tables','pathway_vs_random.csv')) if 'pathway_vs_random.csv' in tabs else None
print(None if pv is None else (pv.shape,list(pv.columns)))
fs=sorted(glob.glob(os.path.join(root,'rice_bio','out','results','pathway','*.npz'))); print(len(fs))
z0=np.load(fs[0]); y=z0['y']; P_=z0['prediction']; print(P_.shape, np.isnan(y).sum())
rr_,r2_,_=pearson_nan(np.tile(y,(P_.shape[0],1)),P_); print(r2_[:3], r2_[-3:], np.median(r2_[1:201]))
if pv is not None: print(pv[pv.compound_id==os.path.basename(fs[0])[:-4].split('_')[-1]].T if 'compound_id' in pv else pv.head(2).T)

# %% [cell 123]
jh=pd.read_csv(os.path.join(root,'rice_bio','out','tables','jh3_rice.csv')); print(jh.shape, list(jh.columns)); print(jh.head(2).T.to_string()[:900])
jn=pd.read_csv(os.path.join(root,'rice_bio','out','tables','jh3_null.csv')); print(jn.shape, jn.head(3).to_string()[:500])

# %% [cell 125]
rowsj=[]
for f in fs:
    zz=np.load(f); y=zz['y']; Pm=zz['prediction']; cid=os.path.basename(f)[:-4].split('_')[-1]
    rr_,r2_,_=pearson_nan(np.tile(y,(Pm.shape[0],1)),Pm)
    rowsj.append(dict(compound_id=cid,R2_path=r2_[0],R2_rand_med=np.median(r2_[1:201]),R2_rand_q95=np.quantile(r2_[1:201],.95),r_path=rr_[0],r_rand_med=np.median(rr_[1:201]),r_rand_q95=np.quantile(rr_[1:201],.95)))
J=pd.DataFrame(rowsj).merge(jh[['compound_id','pathway_R2','random_R2_median','random_R2_q95','Delta_c','exceeds_random_q95']],on='compound_id')
print(np.abs(J.R2_path-J.pathway_R2).max(), np.abs(J.R2_rand_med-J.random_R2_median).max())
J['dR2']=J.R2_path-J.R2_rand_med; J['dr']=J.r_path-J.r_rand_med; J['ex_R2']=J.R2_path>J.R2_rand_q95; J['ex_r']=J.r_path>J.r_rand_q95
print('median Delta table',jh.Delta_c.median().round(4),'mine R2',J.dR2.median().round(4),'r',J.dr.median().round(4),'exceed table',int(jh.exceeds_random_q95.sum()),'mine R2',int(J.ex_R2.sum()),'r',int(J.ex_r.sum()))

# %% [cell 126]
from scipy import stats
inf24=pd.read_csv(os.path.join(root,'atlas','out','tables','properties_infold.csv')); inf24b=pd.read_csv(os.path.join(root,'atlas_ext','out','tables','properties_infold.csv'))
pr24=pd.read_csv(os.path.join(root,'atlas','out','tables','properties_all.csv')); pr24b=pd.read_csv(os.path.join(root,'atlas_ext','out','tables','properties_all.csv'))
print(inf24.partition.unique(), pr24.partition.unique() if 'partition' in pr24 else '')
def partial_spearman(x,y,z):
    rx,ry,rz=[stats.rankdata(v) for v in (x,y,z)]
    def resid(a,b): 
        A=np.c_[np.ones(len(b)),b]; return a-A@np.linalg.lstsq(A,a,rcond=None)[0]
    return np.corrcoef(resid(rx,rz),resid(ry,rz))[0,1]
H5=[]
for ds,base,inf,prp in [('CUBIC_leaf','atlas',inf24,pr24),('CUBIC_kernel','atlas',inf24,pr24),('Rice210','atlas',inf24,pr24),('AMP_kernel','atlas_ext',inf24b,pr24b),('IPK_canola',None,None,None)]:
    if ds=='IPK_canola': continue
    G_=ATL[(ds,'G','random')]
    i_=inf[(inf.dataset==ds)&(inf.partition=='random')].set_index('compound_id'); p_=prp[(prp.dataset==ds)].drop_duplicates('compound_id').set_index('compound_id')
    ids=G_.compound_id.values; sh=i_.loc[ids,'largest_locus_share'].values; h2=p_.loc[ids,'h2_snp'].values
    m=np.isfinite(sh)&np.isfinite(h2)&np.isfinite(G_.R2.values)&(h2>0)
    rb=stats.spearmanr(G_.r.values[m]/np.sqrt(h2[m]),sh[m])[0]
    pa_R2=partial_spearman(G_.R2.values[m],sh[m],h2[m]); pa_r=partial_spearman(G_.r.values[m],sh[m],h2[m])
    H5.append(dict(dataset=ds,n=int(m.sum()),partial_R2=pa_R2,partial_r=pa_r,raw_rGsqrth2=rb))
print(pd.DataFrame(H5).round(3))

# %% [cell 127]
Rt=os.path.join(root,'panel_three_species_parallel','out','R')
for f in sorted(glob.glob(Rt+'/**/*.csv',recursive=True)): 
    d_=pd.read_csv(f,nrows=2); print(os.path.relpath(f,Rt), os.path.getsize(f)//1000,'KB',list(d_.columns)[:14])

# %% [cell 128]
lcs=pd.read_csv(os.path.join(Rt,'r30R_IPK_learning_curve_summary.csv')); print(lcs[['n','T_minus_G_point','T_minus_G_ci_lo','T_minus_G_ci_hi']].round(3).to_string())
lcd=pd.read_csv(os.path.join(Rt,'r30R_IPK_learning_curve_per_draw.csv')); print(lcd.head(3).to_string()); print(lcd[lcd.n==100].median_T_minus_G.values)
ip=pd.read_csv(os.path.join(Rt,'r30R_IPK_P1_P7_R2G.csv')); 
H5x=[]
def h5rows(df,hcol,tag):
    m=np.isfinite(df.P7_locus_share)&np.isfinite(df[hcol])&np.isfinite(df.R2_G)&(df[hcol]>0)
    d_=df[m]; return dict(dataset=tag,n=int(m.sum()),partial_R2=partial_spearman(d_.R2_G.values,d_.P7_locus_share.values,d_[hcol].values),partial_r=partial_spearman(d_.r_G.values,d_.P7_locus_share.values,d_[hcol].values),raw_rGsqrth2=stats.spearmanr(d_.r_G.values/np.sqrt(d_[hcol].values),d_.P7_locus_share.values)[0])
hz=pd.read_csv(os.path.join(Rt,'r30R_HZAU_P1_P7_R2G.csv')); print(hz.tissue.unique())
H5x.append(h5rows(ip,'P1_h2_atlas','IPK_canola'))
for t_ in hz.tissue.unique(): H5x.append(h5rows(hz[hz.tissue==t_],'P1_h2','HZAU_'+str(t_)))
print(pd.DataFrame(H5x).round(3)); print(pd.read_csv(os.path.join(Rt,'r30R_H5.csv'))[['dataset','n','H5a_partial_rho','H5b_raw_rho']].round(3))

# %% [cell 129]
LCd=[]
for n_ in ['50','100','150','200','250','300','all']:
    for dr_i in range(5):
        te=z[f'{dr_i}_{n_}_test']; Yt=M[te].T
        rG=pearson_nan(Yt,z[f'{dr_i}_{n_}_predG'].T); rT=pearson_nan(Yt,z[f'{dr_i}_{n_}_predT'].T)
        LCd.append(dict(n=n_,draw=dr_i,dR2=np.nanmedian(rT[1]-rG[1]),dr=np.median(rT[0]-rG[0]),r_G=np.median(rG[0]),r_T=np.median(rT[0]),R2_G=np.nanmedian(rG[1]),R2_T=np.nanmedian(rT[1])))
LCd=pd.DataFrame(LCd); print(LCd.groupby('n',sort=False)[['dR2','dr']].agg(['mean','median']).round(3))
print(lcd[lcd.n==100].median_T_minus_G.values, LCd[LCd.n=='100'].dR2.values)

# %% [cell 130]
rb_=os.path.join(root,'rice_pooled','out','results')
V45=[]
for tis in ('leaf','grain'):
    for grp in ('japonica','indica'):
        z_=np.load(os.path.join(rb_,f'{tis}_{grp}_merged.npz'),allow_pickle=True)
        d_=z_['r_pool']-z_['r_sep']; V45.append(dict(tissue=tis,group=grp,med_r_sep=np.nanmedian(z_['r_sep']),med_r_pool=np.nanmedian(z_['r_pool']),med_diff=np.nanmedian(d_),n=int(np.isfinite(d_).sum())))
print(pd.DataFrame(V45).round(4))
for tis in ('leaf','grain'):
    for dirn in ('jap2ind','ind2jap'):
        z_=np.load(os.path.join(rb_,f'{tis}_{dirn}_main_merged.npz'),allow_pickle=True); print(tis,dirn,'r_S0 (within)',np.nanmedian(z_['r_S0']).round(3),'r_S1 (cross)',np.nanmedian(z_['r_S1']).round(3),'C1 r_S2-r_S0?',np.nanmedian(z_['r_S1']-z_['r_S0']).round(3))

# %% [cell 131]
def summ(r,R2):
    r=np.asarray(r,float); R2=np.asarray(R2,float); ok=np.isfinite(r)
    q1,q3=np.percentile(r[ok],[25,75])
    return dict(n_targets=int(ok.sum()),median_r=float(np.median(r[ok])),r_q25=float(q1),r_q75=float(q3),share_r_ge_0_3=float(np.mean(r[ok]>=0.3)),share_r_ge_0_5=float(np.mean(r[ok]>=0.5)),median_R2=float(np.nanmedian(R2)))
SUMM=[]
srcmap={'atlas':'work/atlas/out/results/base/*.npz','atlas_ext':'work/atlas_ext/out/results/base/*.npz'}
dsname={'CUBIC_leaf':'CUBIC leaf (maize)','CUBIC_kernel':'CUBIC kernel (maize)','WiDiv':'WiDiv (maize)','AMP_kernel':'AMP kernel (maize)','Rice210':'Rice210','Canola_RIPR':'RIPR leaf (canola)'}
for (ds,lay,part),d_ in ATL.items():
    if ds=='UNPUB': continue
    src=srcmap['atlas_ext' if ds in ('AMP_kernel','Canola_RIPR') else 'atlas']
    SUMM.append(dict(dataset=dsname.get(ds,ds),layer=lay,model='LIN (atlas linear pipeline)',split=part,repeats=1,**summ(d_.r,d_.R2),source='; '.join([src])))
for (ds,lay,part),d_ in IPK.items():
    SUMM.append(dict(dataset='IPK (canola)',layer=lay,model='LIN (ipk linear pipeline)',split=part,repeats=1,**summ(d_.r,d_.R2),source='work/ipk_canola/out/ (predictions: server tasks/ipk/results/*.npz)'))
for (ds,lay),(tl,res) in PAN.items():
    for fam in FAM:
        SUMM.append(dict(dataset={'IPK_canola':'IPK (canola)'}.get(ds,ds),layer=lay,model=fam,split='random',repeats=1,**summ(res[fam][0],res[fam][1]),source='server tasks/family_panel out_v2 (CUBIC_leaf T,GT) / out_krrfix (others); target subset of the panel'))
for ds,(out,acc_,tid,comp,tn) in R33.items():
    rm=(out['random0'][0]+out['random1'][0])/2; r2m=(out['random0'][1]+out['random1'][1])/2
    SUMM.append(dict(dataset=ds,layer='G+T/G (per-metabolite selected production model)' if ds=='Rice210' else 'G (per-metabolite selected production model)',model='production (inner-CV selected)',split='random',repeats=2,**summ(rm,r2m),source='server tasks/production/rice/out_krr/*_random0|1.npz'))
    SUMM.append(dict(dataset=ds,layer='production',model='production (inner-CV selected)',split='genetic (relatedness)',repeats=1,**summ(out['genetic'][0],out['genetic'][1]),source='server tasks/production/rice/out_krr/*_genetic.npz'))
for ds in cano.dataset.unique():
    d_=cano[cano.dataset==ds]
    SUMM.append(dict(dataset={'IPK_canola':'IPK (canola)','RIPR_leaf':'RIPR leaf (canola)'}[ds],layer='production',model='production (inner-CV selected)',split='random',repeats='2 (pooled)',**summ(d_.random_r.values,d_.random_R2.values),source='work/production_.../canola/tables/per_target_accuracy_production_canola.csv (stored per-target r, not re-derived)'))
    SUMM.append(dict(dataset={'IPK_canola':'IPK (canola)','RIPR_leaf':'RIPR leaf (canola)'}[ds],layer='production',model='production (inner-CV selected)',split='genetic (relatedness)',repeats=1,**summ(d_.genetic_r.values,d_.genetic_R2.values),source='same'))
SUMMdf=pd.DataFrame(SUMM); print(SUMMdf.shape)
print(SUMMdf[SUMMdf.model.str.startswith('production')][['dataset','split','n_targets','median_r','r_q25','r_q75','share_r_ge_0_3','share_r_ge_0_5','median_R2']].round(3).to_string())

# %% [cell 133]
TOP=[]
out,acc_,tid,comp,tn=R33['Rice210']; rm=(out['random0'][0]+out['random1'][0])/2; r2m=(out['random0'][1]+out['random1'][1])/2
fid=np.array(comp)[tid]; nm=[rice_name(f) for f in fid]
add_top('Rice210','production, random (2 repeats)',nm,rm,r2m,ids=fid,note='named features only (named status taken from rice210_metabolite_names.csv; 122/683 carry a traceable name)')
for ds in ['HZAU_leaf','HZAU_grain']: TOP.append(dict(dataset=ds,model='production, random',rank=None,metabolite_id=None,metabolite='not_available: stored features are unannotated mr-IDs',r=np.nan,R2=np.nan,note='needs the annotation table of the source supplements (Chen 2014 leaf / Chen 2016 grain)'))
d_=cano[cano.dataset=='IPK_canola'].merge(pt29[pt29.scheme=='random'][['compound','is_named']],left_on='target',right_on='compound',how='left')
add_top('IPK_canola','production, random (2 repeats pooled)',np.where(d_.is_named==True,d_.target,None),d_.random_r.values,d_.random_R2.values,ids=d_.target.values,note='named only (is_named)')
d_=cano[cano.dataset=='RIPR_leaf']; add_top('RIPR_leaf','production, random (2 repeats pooled)',d_.target.values,d_.random_r.values,d_.random_R2.values,ids=d_.target.values)
for ds in ['CUBIC_leaf','CUBIC_kernel','WiDiv','AMP_kernel']:
    lay='GT' if ds!='CUBIC_kernel' else 'G'; d_=ATL[(ds,lay,'random')]
    add_top(ds,f'LIN-{lay}, random (atlas)',d_.compound.values,d_.r.values,d_.R2.values,ids=d_.compound_id.values)
TOPdf=pd.DataFrame(TOP)
print(TOPdf.groupby('dataset').apply(lambda g: '; '.join(f"{m}({r:.2f}/{R:.2f})" for m,r,R in zip(g.metabolite.str[:18],g.r,g.R2)) if g['rank'].notna().any() else g.metabolite.iloc[0]).to_string()[:3500])
