
# prep_fig6.py -- source tables for Figure 6 (resource)
import os, json, ast, pandas as pd, numpy as np
W = r"work"; R33=os.path.join(W,'production_rice_canola_models','out'); OUT='figwork/source_tables'
man=pd.read_csv(os.path.join(R33,'rice','tables','ALL_model_manifest.csv')); cn=pd.read_csv(os.path.join(R33,'canola','tables','per_target_accuracy_production_canola.csv'))
a=man.groupby(['dataset','family']).size().reset_index(name='n_models'); b=cn.groupby(['dataset','final_selected_family']).size().reset_index(name='n_models').rename(columns={'final_selected_family':'family'})
S61=pd.concat([a,b]); S61['source']=['ALL_model_manifest.csv']*len(a)+['per_target_accuracy_production_canola.csv']*len(b)
cdir=os.path.join(R33,'rice','cards'); fb=0
for f in os.listdir(cdir):
    if f.startswith('production_Rice210_'):
        c=json.load(open(os.path.join(cdir,f),encoding='utf-8')); x=c.get('fallbacks'); x=ast.literal_eval(x) if isinstance(x,str) else x; fb+=1 if x else 0
S61=pd.concat([S61,pd.DataFrame([dict(dataset='Rice210',family='G-only fallback',n_models=fb,source='production rice cards: non-empty fallbacks entry')])]); S61.to_csv(f'{OUT}/S61_model_counts.csv',index=False); print(S61.n_models.sum(), fb)
rows=[]
for ds in ['Rice210','HZAU_leaf','HZAU_grain']:
    c=pd.read_csv(os.path.join(R33,'rice','tables',ds+'_conformal.csv')); rows.append(pd.DataFrame(dict(set=ds,kind='internal',coverage=c.coverage)))
for ds in ['IPK_canola','RIPR_leaf']: rows.append(pd.DataFrame(dict(set=ds,kind='internal',coverage=cn[cn.dataset==ds].conformal_coverage)))
fl=pd.read_csv(r"inputs/expectation_A4_flagleaf_blind.csv")
for tr_,nm in [('WW','Flagleaf_WW'),('WL','Flagleaf_WL'),('DELTA','Flagleaf_response')]: rows.append(pd.DataFrame(dict(set=nm,kind='blind',coverage=fl[fl.trait==tr_].blind_cover90.values)))
S62=pd.concat(rows); S62.to_csv(f'{OUT}/S62_interval_coverage.csv',index=False); print(S62.groupby('set').coverage.agg(['count','median']).round(3))

# S63 (pooled blind coverage) was copied from expectation_validation_estimands.csv, estimand C1_coverage90, statistic pooled_coverage_over_metabolites_x_lines
