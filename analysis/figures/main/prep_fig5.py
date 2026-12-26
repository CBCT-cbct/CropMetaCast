
# prep_fig5.py -- source tables for Figure 5 (biology of the signal)
import os, json, numpy as np, pandas as pd
W = r"work"; OUT='figwork/source_tables'
RR = r"maize_project/reports/step17_20261104"
A32=os.path.join(W,'pathway_refined','out','A','tables'); B32=os.path.join(W,'pathway_refined','out','B','tables')
# 5a pathway genes vs random gene sets (scored in R2)
a2=pd.read_csv(os.path.join(A32,'A2_C1_jh3_per_compound.csv')); a2s=pd.read_csv(os.path.join(A32,'A2_C1_jh3_summary.csv'))
bm=pd.read_csv(os.path.join(B32,'B3_jh3_maize.csv')); br=pd.read_csv(os.path.join(B32,'B3_jh3_rice.csv')); bs=json.load(open(os.path.join(B32,'B3_jh3_summary.json')))
rows=[]
for _,r in a2.iterrows(): rows.append(dict(set='canola_RIPR_glucosinolates',compound=r.compound,class_=r.class_,pathway_R2=r.pathway_R2,random_median=r.random_R2_median,random_q95=r.random_R2_q95,excess=r.pathway_R2-r.random_R2_median,exceeds_q95=bool(r.exceeds_q95)))
for nm,b in [('maize_CUBIC_leaf',bm),('rice_Rice210',br)]:
    for _,r in b.iterrows(): rows.append(dict(set=nm,compound=r.compound,class_='',pathway_R2=r.real_R2,random_median=r.random_R2_median,random_q95=r.random_R2_q95,excess=r.delta,exceeds_q95=bool(r.exceeds_q95)))
S51=pd.DataFrame(rows); S51.to_csv(f'{OUT}/S51_pathway_vs_random.csv',index=False)
summ=[dict(set='canola_RIPR_glucosinolates',delta=float(a2s.loc[a2s.scope=='overall_14_compounds','delta'].iloc[0]),p=float(a2s.loc[a2s.scope=='overall_14_compounds','p'].iloc[0])),
      dict(set='maize_CUBIC_leaf',delta=bs['maize_CUBIC_leaf']['delta'],p=bs['maize_CUBIC_leaf']['p']),dict(set='rice_Rice210',delta=bs['rice_Rice210_leaf']['delta'],p=bs['rice_Rice210_leaf']['p'])]
pd.DataFrame(summ).to_csv(f'{OUT}/S52_pathway_vs_random_summary.csv',index=False); print(pd.DataFrame(summ))
# 5b maize kernel segments
sg=pd.read_csv(os.path.join(RR,'interpretation','out','kernel_segment_results.csv'))
sg=sg[sg.scheme.eq('random')&sg.target.isin(['Raffinose','log2(Oleic/Linoleic)','Methionine'])][['target','scheme','R2_full','seg_id','chrom','v5_start','v5_end','loss','boot_lo','boot_hi','p_emp','null_q95','flag','known_genes']]
sg.to_csv(f'{OUT}/S53_kernel_segments_random.csv',index=False)
kg=pd.read_csv(os.path.join(RR,'interpretation','out','kernel_known_genes_segments.csv')); kg=kg[kg.symbol.isin(['aga1','fad1'])]
fc=pd.read_csv(os.path.join(RR,'region_literature','flagged_candidates.csv')); print(list(fc.columns)[:14])
fcm=fc[fc.astype(str).apply(lambda c:c.str.contains('Zm00001eb043480')).any(axis=1)]; print(fcm.iloc[:, :9].to_string()[:600])
kg.to_csv(f'{OUT}/S54_known_gene_positions_kernel.csv',index=False); fcm.to_csv(f'{OUT}/S54b_ZmMGL_candidate_row.csv',index=False)
# 5c canola RIPR accuracy + enzyme-product checks
cn=pd.read_csv(os.path.join(W,'production_rice_canola_models','out','canola','tables','per_target_accuracy_production_canola.csv')); print(cn.dataset.unique())
cn=cn[cn.dataset.str.contains('RIPR')][['dataset','target','final_selected_family','random_r','random_R2']].merge(a2[['compound','class_','pathway_R2','random_R2_median','exceeds_q95']],left_on='target',right_on='compound',how='left')
cn.to_csv(f'{OUT}/S55_RIPR_glucosinolate_accuracy.csv',index=False); print(len(cn), cn.class_.isna().sum())
pd.read_csv(os.path.join(A32,'A5_enzyme_product_checks.csv')).to_csv(f'{OUT}/S56_enzyme_product_checks.csv',index=False)
# 5d rice flavone glycoside loci
Rr=os.path.join(W,'locus_rice_canola_biology','out','rice','tables'); al=pd.read_csv(os.path.join(Rr,'I3_Rice210_all_loci.csv'))
bt=pd.read_csv(r"inputs/_r_.csv"); top=bt[(bt.dataset=='Rice210')&bt.metabolite_id.notna()].sort_values('rank').head(10)
cm=pd.read_csv(os.path.join(W,'atlas','out','tables','class_mapping.csv')); cm=cm[cm.dataset=='Rice210'].set_index('compound')['compound_id']
rows=[]
for _,r in top.iterrows():
    cid=cm[r.metabolite_id]; s=al[al.mcode==cid].copy(); s['metabolite_id']=r.metabolite_id; s['name']=r.metabolite; s['r_production']=r.r; s['rank']=r['rank']; rows.append(s)
S57=pd.concat(rows); S57.to_csv(f'{OUT}/S57_rice_flavone_loci.csv',index=False); print(S57.groupby('name').size().to_dict()); print(S57.chrom.value_counts().to_dict())
