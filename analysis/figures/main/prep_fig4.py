
# prep_fig4.py -- source tables for Figure 4
import pandas as pd, numpy as np, re
OUT='figwork/source_tables'
S01=pd.read_csv(f'{OUT}/S01_per_target_r.csv'); tr=pd.read_csv(r"inputs/expectation_training_table_A1.csv"); mt=pd.read_csv(r"inputs/_r_.csv")
w=S01.pivot_table(index=['dataset','target_id'],columns='layer',values='r').reset_index()
w['gain_GT_minus_G']=w['GT']-w['G']
rows=[]
for ds in ['Rice210','IPK','CUBIC_leaf']:
    x=tr[tr.dataset==ds][['compound_id','compound','class3','class_label']]
    key='target_id'; 
    g=w[w.dataset==ds].copy()
    g=g.merge(x,left_on='target_id',right_on='compound_id' if ds!='IPK' else 'compound',how='left')
    rows.append(g)
S31=pd.concat(rows); S31.to_csv(f'{OUT}/S31_gain_by_class.csv',index=False)
print(S31.groupby(['dataset','class3']).gain_GT_minus_G.agg(['median','count']).round(3).to_string())
# differences with intervals (main table rows 73, 75; R2 and r)
m=mt.copy(); m.index=m.index+1
def parse(s):
    mm=re.match(r'\s*([-+−0-9.]+)\s*\[\s*([-+−0-9.]+),\s*([-+−0-9.]+)\]',str(s).replace('−','-')); return [float(v) for v in mm.groups()]
rows=[]
for i,ds in [(73,'Rice210'),(75,'IPK')]:
    for metric,col in [('R2','R2_in_draft'),('r','r_counterpart')]:
        e,lo,hi=parse(m.loc[i,col]); rows.append(dict(dataset=ds,metric=metric,diff=e,lo=lo,hi=hi,main_table_row=i))
pd.DataFrame(rows).to_csv(f'{OUT}/S32_primary_minus_specialised.csv',index=False); print(pd.DataFrame(rows))
