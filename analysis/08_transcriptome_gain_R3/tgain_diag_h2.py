import numpy as np, json, sys
sys.path.insert(0,'/work/code'); sys.path.insert(0,'/tasks/pnl/code')
import tgain_engine as E
from scipy.stats import spearmanr
res={}
for ds in ['Canola_RIPR','CUBIC_leaf','IPK','AMP_kernel','WiDiv','Rice210','SWEET']:
    D=E.load(ds); n=D['n']; K=(D['K']+D['K'].T)/2
    st=E.state_for(D,np.arange(n)); cols=np.flatnonzero(st['keep'])
    rng=np.random.default_rng(1); sub=np.sort(rng.choice(cols,min(5000,len(cols)),replace=False))
    X=E.fmat(D,np.arange(n),st,sub)
    dk=np.sqrt(np.diag(K)); Kc=K/np.outer(dk,dk)
    h_raw=E.Spectral(K,0).h2(X)[0]; h_cor=E.Spectral(Kc,0).h2(X)[0]
    raw=np.asarray(D['X'][:,cols],float)
    det=(raw>(0 if D['kind']!='tpm' else E.pe.LOG1P_01)).mean(1)
    Xf=E.fmat(D,np.arange(n),st,cols); u,s,vt=np.linalg.svd(Xf-Xf.mean(0),full_matrices=False)
    pcs=u[:,:3]
    res[ds]=dict(median_h2_raw_sub=float(np.nanmedian(h_raw)),median_h2_corrK_sub=float(np.nanmedian(h_cor)),
      rho_diagK_detection=float(spearmanr(np.diag(K),det)[0]),
      rho_diagK_exprPC=[float(abs(spearmanr(np.diag(K),pcs[:,i])[0])) for i in range(3)],
      exprPC_var_share=[float(x) for x in (s[:3]**2/np.sum(s**2))],
      h2_of_exprPC=[float(x) for x in E.Spectral(K,0).h2(pcs)[0]])
    print(ds, json.dumps(res[ds]), flush=True)
json.dump(res,open('/work/out/RIPR_h2_diagnostics.json','w'),indent=1)
