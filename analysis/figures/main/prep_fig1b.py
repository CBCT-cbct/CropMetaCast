
# prep_fig1b.py -- dataset design table (1a), best named metabolites (1c), out-of-fold examples (1d)
exec(open('figwork/prep_fig1.py',encoding='utf-8').read().split("rows=[]")[0])  # helpers only
import glob
TRAIN = r"inputs/expectation_training_table_A1.csv"; BEST = r"inputs/_r_.csv"; RNM = r"inputs/rice210_names_with_Gong2013_S1_20261112.csv"; CMAP = os.path.join(W,'atlas','out','tables','class_mapping.csv')
tr=pd.read_csv(TRAIN); bt=pd.read_csv(BEST)
# --- S02 dataset design
nl={}
for dd,ds in [(ATL,'CUBIC_leaf'),(ATL,'CUBIC_kernel'),(ATL,'WiDiv'),(ATL2,'AMP_kernel'),(ATL,'Rice210'),(ATL2,'Canola_RIPR')]:
    nl[ds]=int(sum(z['y'].shape[1] for z in folds(dd,ds)))
rows=[]
meta={'CUBIC_leaf':('maize','CUBIC leaf',['G','T','M']),'CUBIC_kernel':('maize','CUBIC kernel',['G','M']),'WiDiv':('maize','WiDiv leaf',['G','T','M']),
      'AMP_kernel':('maize','AMP kernel',['G','T','M']),'Rice210':('rice','Rice210 flag leaf',['G','T','M']),'HZAU_leaf':('rice','HZAU leaf',['G','M']),
      'HZAU_grain':('rice','HZAU grain',['G','M']),'IPK':('canola','IPK shoot',['G','T','M']),'Canola_RIPR':('canola','RIPR leaf',['G','T','M'])}
for ds,(crop,lab,lay) in meta.items():
    key={'IPK':'IPK','Canola_RIPR':'Canola_RIPR'}.get(ds,ds)
    x=tr[tr.dataset==key]
    n_lines = nl.get(ds, int(x.N.max()))
    rows.append(dict(dataset=ds,label=lab,crop=crop,layers='+'.join(lay),n_lines=n_lines,n_lines_source='OOF predictions (atlas npz)' if ds in nl else 'max N over metabolites in expectation_training_table_A1.csv',
                     n_metabolites=int(len(x)),T_design=x.T_design.iloc[0]))
S02=pd.DataFrame(rows); S02.to_csv(f'{OUT}/S02_dataset_design.csv',index=False); print(S02.to_string())
# --- S03 best named (top 4 per dataset)
b=bt[bt.metabolite_id.notna()].copy(); b['rank']=b['rank'].astype(int); S03=b[b['rank']<=4][['dataset','model','rank','metabolite_id','metabolite','r','R2']]
S03.to_csv(f'{OUT}/S03_best_named_top4.csv',index=False)
# --- S04 OOF examples
rn=pd.read_csv(RNM).set_index('feature_id')['final_name']; cm=pd.read_csv(CMAP)
ex=[('Rice210','M00448','GT','Tricin O-malonylhexoside'),('CUBIC_leaf','M00023','GT','GABA')]
out=[]
for ds,t,L,nm in ex:
    zs=folds(ATL,ds); tg=list(zs[0]['targets']); i=tg.index(t)
    y=np.concatenate([z['y'][i] for z in zs]); p=np.concatenate([z[L][i] for z in zs]); fo=np.concatenate([np.full(z['y'].shape[1],k) for k,z in enumerate(zs)])
    out.append(pd.DataFrame(dict(dataset=ds,target_id=t,name=nm,layer=L,fold=fo,observed=y,predicted=p)))
S04=pd.concat(out); S04.to_csv(f'{OUT}/S04_oof_examples.csv',index=False)
for (ds,t,L,nm),g in S04.groupby(['dataset','target_id','layer','name']):
    ok=g.dropna(); print(ds,t,nm,len(g),len(ok),round(np.corrcoef(ok.observed,ok.predicted)[0,1],4))
