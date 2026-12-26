"""Export pooled counterfactual stack (uncentred KRR, rerun components) per unit."""
import os, json
import numpy as np
ROOT='/work/stackfix_20261125'
os.makedirs(os.path.join(ROOT,'exports_cf'),exist_ok=True)
tasks=[l.split() for l in open(os.path.join(ROOT,'tasks.tsv')) if l.strip()]
units=sorted(set((t[1],t[2]) for t in tasks))
st={}
for ds,lay in units:
    Y=np.load(os.path.join('/work/data',ds+'.npz'))['Y']; n,T=Y.shape
    cf=np.full((n,T),np.nan); kp=np.full((n,T),np.nan); w=np.full((5,T,6),np.nan)
    for tid,d_,l_,f,tg,en in tasks:
        if (d_,l_)!=(ds,lay): continue
        z=np.load(os.path.join(ROOT,'out_cf',tid+'.npz')); rows=z['test_rows']
        for k,t in enumerate(z['target_idx']):
            cf[rows,t]=z['cf_STACK_pred'][k]; kp[rows,t]=z['KRRunc_pred'][k]; w[int(f),t]=z['cf_STACK_weights'][k]
    np.savez_compressed(os.path.join(ROOT,'exports_cf',f'{ds}_{lay}.npz'),cf_STACK=cf,KRRunc=kp,cf_w=w)
    st[f'{ds}_{lay}']=int(np.isnan(cf).sum())
print(json.dumps(st))
