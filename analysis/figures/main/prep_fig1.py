
# prep_fig1.py -- builds small source tables for Figure 1 from stored result files (no model fitting)
import os, json, numpy as np, pandas as pd
W = r"work"
ATL = os.path.join(W,'atlas','out','results','base'); ATL2 = os.path.join(W,'atlas_ext','out','results','base')
R33 = os.path.join(W,'production_rice_canola_models','out'); OUT='figwork/source_tables'
def pr(a,b):
    m=np.isfinite(a)&np.isfinite(b)
    if m.sum()<3 or a[m].std()==0 or b[m].std()==0: return np.nan
    return np.corrcoef(a[m],b[m])[0,1]
def folds(dd,ds,scheme='random'):
    fl=sorted(f for f in os.listdir(dd) if f.startswith(f'{ds}_{scheme}_') and f.endswith('.npz'))
    return [np.load(os.path.join(dd,f),allow_pickle=True) for f in fl]
def per_target(dd,ds):
    zs=folds(dd,ds); tg=zs[0]['targets']; rows=[]
    y=np.concatenate([z['y'] for z in zs],axis=1)
    for L in [k for k in ['G','T','GT'] if k in zs[0].files]:
        p=np.concatenate([z[L] for z in zs],axis=1)
        for i,t in enumerate(tg): rows.append((ds,str(t),L,pr(y[i],p[i])))
    return rows
rows=[]
for dd,ds in [(ATL,'CUBIC_leaf'),(ATL,'CUBIC_kernel'),(ATL,'WiDiv'),(ATL2,'AMP_kernel'),(ATL,'Rice210'),(ATL2,'Canola_RIPR')]:
    rows+=per_target(dd,ds)
atl=pd.DataFrame(rows,columns=['dataset','target_id','layer','r'])
atl['source']='atlas/atlas_ext atlas base/*.npz: out-of-fold predictions pooled over 5 random folds; Pearson r per target'
ip=pd.read_csv(os.path.join(W,'ipk_canola','out','tables','per_target_arms_ipk.csv')); ip=ip[ip.scheme=='random']
ipr=pd.concat([pd.DataFrame({'dataset':'IPK','target_id':ip.compound,'layer':L,'r':ip['r_'+k]}) for L,k in [('G','G'),('T','T'),('GT','GT')]])
ipr['source']='ipk_canola/out/tables/per_target_arms_ipk.csv (random scheme; r_G, r_T, r_GT)'
hz=[]
for ds in ['HZAU_leaf','HZAU_grain']:
    x=pd.read_csv(os.path.join(R33,'rice','tables',ds+'_accuracy.csv'))
    hz.append(pd.DataFrame({'dataset':ds,'target_id':x.target,'layer':'G','r':x.r_random_mean}))
hz=pd.concat(hz); hz['source']='production_rice_canola_models/out/rice/tables/HZAU_*_accuracy.csv (r_random_mean; production model selected per metabolite, G only)'
allr=pd.concat([atl,ipr,hz],ignore_index=True)
allr.to_csv(f'{OUT}/S01_per_target_r.csv',index=False)
print(allr.groupby(['dataset','layer']).r.agg(['count','median']).round(4).to_string())
