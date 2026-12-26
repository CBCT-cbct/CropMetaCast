
# prep_fig2.py -- source tables for Figure 2 (expectation): copies of selected columns from stored tables
import os, pandas as pd, numpy as np
OUT='figwork/source_tables'; W = r"work"
tr=pd.read_csv(r"inputs/expectation_training_table_A1.csv"); va=pd.read_csv(r"inputs/expectation_validation_table.csv"); es=pd.read_csv(r"inputs/expectation_validation_estimands.csv")
t=tr[tr.has_valid_G.astype(bool)&tr.E_D.notna()][['dataset','species','compound_id','compound','N','h2','M_e','E_D','Y_G']]
t.to_csv(f'{OUT}/S11_training_expectation_vs_R2G.csv',index=False)
v=va[va.dataset.isin(['Matsuda175','Katz_GM','Flagleaf_WW','Flagleaf_WL','Flagleaf_WLminusWW','G282_tip','G282_base','G282_kernel_GM'])][['dataset','compound_id','compound','N','h2','M_e','E_D','Y_G','pred_A1','Y_G_kind']]
v.to_csv(f'{OUT}/S12_validation_expectation_vs_R2G.csv',index=False)
keep=es[es.estimand.isin(['V1','V2'])&es.population.isin(['Matsuda175','Katz_GM','Flagleaf_WW','Flagleaf_WL','Flagleaf_WLminusWW','G282_tip','G282_base','G282_kernel_GM'])]
keep=keep[keep.statistic.isin(['spearman_rho(E_D, Y_G)','spearman_rho(E_D, blind R2)','calibration_slope(obs on pred)'])]
keep.to_csv(f'{OUT}/S13_validation_rho_slope.csv',index=False)
lo=pd.read_csv(os.path.join(W,'expectation_predictability_rule','stage2','expectation_lopo.csv')); lo=lo[lo.rule.isin(['A0','A1'])&(lo.dataset!='pooled')]; lo.to_csv(f'{OUT}/S14b_LOPO_stage2_rho_slope.csv',index=False)
print(t.groupby('dataset').size().to_dict(), len(v), len(keep), len(lo)); print(lo[lo.rule=='A0'][['held_out','n','rho','rho_lo','rho_hi','slope']].round(3).to_string())
print(v.groupby('dataset').agg(n=('E_D','size'),med=('Y_G','median'),Ykind=('Y_G_kind','first')).round(3).to_string())
