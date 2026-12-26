
# prep_fix.py -- additional / revised source tables after the audit (figure revision)
import os, json, re, numpy as np, pandas as pd
OUT='figwork/source_tables'; W = r"work"; A32=os.path.join(W,'pathway_refined','out','A','tables')
P = dict(estim=r"inputs/expectation_validation_estimands.csv", valid=r"inputs/expectation_validation_table.csv", flag=r"inputs/expectation_A4_flagleaf_blind.csv", train=r"inputs/expectation_training_table_A1.csv", dsum=r"inputs/_r_.csv", main=r"inputs/_r_.csv", maize50=r"inputs/_r_1250.csv")
es=pd.read_csv(P['estim']); va=pd.read_csv(P['valid']); fl=pd.read_csv(P['flag']); tr=pd.read_csv(P['train']); ds=pd.read_csv(P['dsum']); mt=pd.read_csv(P['main']); m50=pd.read_csv(P['maize50'])
# ---- S07 relatedness vs random (Fig 1c)
rows=[]
for _,r in ds.iterrows():
    prod = str(r.model).startswith('production')
    lin_leaf_G = (r.dataset=='CUBIC leaf (maize)' and r.layer=='G' and str(r.model).startswith('LIN'))
    if (prod or lin_leaf_G) and r.split in ('random','genetic','genetic (relatedness)'):
        rows.append(dict(dataset=r.dataset, model=('production model' if prod else 'linear G'), split='random' if r.split=='random' else 'relatedness', median_r=r.median_r, r_q25=r.r_q25, r_q75=r.r_q75, n_targets=r.n_targets))
S07=pd.DataFrame(rows); S07.to_csv(f'{OUT}/S07_random_vs_relatedness_medians.csv',index=False)
# ---- S12/S13 validation, flag leaf on the LIN-G target (R2_G definition of the section)
POPS=['Matsuda175','Katz_GM','Flagleaf_WW','Flagleaf_WL','Flagleaf_WLminusWW','G282_tip','G282_base','G282_kernel_GM']
v=va[va.dataset.isin(POPS)].copy(); isf=v.dataset.str.startswith('Flagleaf')
v['Y_G_used']=np.where(isf, v.blind_R2_LING, v.Y_G); v['Y_G_used_kind']=np.where(isf,'held-out R2 of LIN-G on 100 held-out lines (blind_R2_LING)','pooled outer random 5-fold R2 of LIN-G')
v['blind_R2_selected_model']=np.where(isf, v.Y_G, np.nan)
v[['dataset','compound_id','compound','N','h2','M_e','E_D','Y_G_used','Y_G_used_kind','blind_R2_selected_model','pred_A1']].to_csv(f'{OUT}/S12_validation_expectation_vs_R2G.csv',index=False)
stat1=['spearman_rho(E_D, Y_G)','spearman_rho(E_D, blind R2)']
rows=[]
for p in POPS:
    f = p.startswith('Flagleaf')
    e1 = es[(es.population==p)&(es.estimand==('V1_LING' if f else 'V1'))&es.statistic.isin(stat1)].iloc[0]
    rows.append(dict(population=p,quantity='rho',rule='E_D',target='LIN-G',estimate=e1.estimate,ci_lo=e1.ci_lo,ci_hi=e1.ci_hi,n=e1.n))
    for rule in ['A1','A0']:
        e2=es[(es.population==p)&(es.estimand==('V2_LING' if f else 'V2'))&(es.rule==rule)&(es.statistic=='calibration_slope(obs on pred)')].iloc[0]
        rows.append(dict(population=p,quantity='slope',rule=rule,target='LIN-G',estimate=e2.estimate,ci_lo=e2.ci_lo,ci_hi=e2.ci_hi,n=e2.n))
    d=es[(es.population==p)&(es.estimand==('secondary_A1_vs_A0_LING' if f else 'secondary_A1_vs_A0'))&(es.statistic=='mae_difference')]
    if len(d): d=d.iloc[0]; rows.append(dict(population=p,quantity='mae_difference',rule='A1-A0',target='LIN-G',estimate=d.estimate,ci_lo=d.ci_lo,ci_hi=d.ci_hi,n=d.n))
S13=pd.DataFrame(rows); S13.to_csv(f'{OUT}/S13_validation_rho_slope.csv',index=False); print(S13[S13.population.str.startswith('Flag')].round(3).to_string())
# ---- S23 maize 50 primary tests
m50[['test_index','family','tissue','target','scheme','arm_A','arm_B','n','r_A','r_B','dr','dr_lo','dr_hi','verdict_r','dR2','dR2_lo','dR2_hi','verdict']].to_csv(f'{OUT}/S23_maize_50_tests.csv',index=False)
print(m50.verdict_r.value_counts().to_dict(), m50.verdict.value_counts().to_dict())
# ---- S33 class contrasts (bootstrap over metabolites), S34 T_R - T_G
S31=pd.read_csv(f'{OUT}/S31_gain_by_class.csv')
t=tr[tr.dataset=='Rice210'][['compound_id','class3','class_label','Y_G','R2_GT']].copy(); t['gain_R2']=t.R2_GT-t.Y_G
g=S31[S31.dataset=='Rice210'].merge(t[['compound_id','gain_R2']],on='compound_id'); g=g[g.class3.isin(['primary','secondary'])]
g['grp']=np.where(g.class3=='primary','primary',np.where(g.class_label=='flavonoid','flavonoid','other specialised'))
ip=S31[(S31.dataset=='IPK')&S31.class3.isin(['primary','secondary'])].copy()
irn=tr[tr.dataset=='IPK'][['compound','R2_GT','Y_G']].copy(); irn['gain_R2']=irn.R2_GT-irn.Y_G; ip=ip.merge(irn[['compound','gain_R2']],on='compound'); ip['grp']=np.where(ip.class3=='primary','primary','phenylpropanoid')
rng=np.random.RandomState(20261119); rows=[]
def boot(a,b,B=2000):
    d=[np.median(rng.choice(a,len(a)))-np.median(rng.choice(b,len(b))) for _ in range(B)]; return np.percentile(d,[2.5,97.5])
for ds_,df,pairs in [('Rice210',g,[('primary','flavonoid'),('primary','other specialised'),('other specialised','flavonoid')]),('IPK',ip,[('primary','phenylpropanoid')])]:
    for a_,b_ in pairs:
        for met,col in [('r','gain_GT_minus_G'),('R2','gain_R2')]:
            A_=df[df.grp==a_][col].dropna().values; B_=df[df.grp==b_][col].dropna().values; lo,hi=boot(A_,B_)
            rows.append(dict(dataset=ds_,contrast=f'{a_} - {b_}',metric=met,n_a=len(A_),n_b=len(B_),median_a=np.median(A_),median_b=np.median(B_),diff=np.median(A_)-np.median(B_),lo=lo,hi=hi))
S33=pd.DataFrame(rows); S33.to_csv(f'{OUT}/S33_class_contrasts_bootstrap.csv',index=False); print(S33.round(3).to_string())
g.to_csv(f'{OUT}/S31b_rice_gain_r_and_R2.csv',index=False)
# T_R - T_G (r)  canola per metabolite + rice summary values from main-table row M84
a=pd.read_csv(os.path.join(W,'ipk_canola','out','tables','per_target_arms_ipk.csv')); a=a[a.scheme=='random'].merge(tr[tr.dataset=='IPK'][['compound','class3']],on='compound')
a['TR_minus_TG']=a.r_TR-a.r_TG; a[a.class3.isin(['primary','secondary'])][['compound','class3','r_TG','r_TR','TR_minus_TG']].to_csv(f'{OUT}/S34_IPK_TR_minus_TG.csv',index=False)
print(a.groupby('class3').TR_minus_TG.median().round(3).to_dict()); print(mt.iloc[[82,83]][['evidence_row','sentence_excerpt','r_counterpart']].to_string())
# ---- S51 extra rows: aliphatic / indolic summaries
a2s=pd.read_csv(os.path.join(A32,'A2_C1_jh3_summary.csv')); a2s.to_csv(f'{OUT}/S52b_canola_class_summary.csv',index=False)
# ---- S64 flag leaf internal vs held-out R2 (selected model) + T1 transfer
f2=fl[['trait','compound','class3','h2','internal_R2_selected','blind_R2','internal_R2_LING','blind_R2_LING','final_candidate']]; f2.to_csv(f'{OUT}/S64_flagleaf_internal_vs_blind.csv',index=False)
es[(es.estimand=='T1_transfer')][['population','statistic','n','estimate','ci_lo','ci_hi']].to_csv(f'{OUT}/S65_T1_transfer.csv',index=False)

# S35 (T_R minus T_G summary) parsed from main table rows M83 and M84 (columns r_counterpart); see Figure 4d
