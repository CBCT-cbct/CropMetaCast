
# prep_fig3.py -- source tables for Figure 3
import json, pandas as pd
OUT='figwork/source_tables'
c66=pd.read_csv(r"inputs/_r_30P66.csv"); c66.to_csv(f'{OUT}/S21_66_comparisons.csv',index=False)
js=json.load(open(r"inputs/family_panel_full_summary_v2.json"))
rows=[]
for u,d in js.items():
    for fam,v in d['optimism'].items():
        if v is not None and v==v: rows.append(dict(unit=u,family=fam,optimism_R2=v,median_R2=d['median_r2'].get(fam)))
pd.DataFrame(rows).to_csv(f'{OUT}/S22_inner_optimism_R2.csv',index=False); print(len(rows))
