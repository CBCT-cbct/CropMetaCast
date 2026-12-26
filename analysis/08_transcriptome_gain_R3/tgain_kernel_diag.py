import numpy as np, json, sys
sys.path.insert(0,'/tasks/pnl/code'); import gene_panel_engine as pe
S={'CUBIC_leaf':'/tasks/ag/out/setup/CUBIC_leaf','WiDiv':'/tasks/ag/out/setup/WiDiv','Rice210':'/tasks/ag/out/setup/Rice210','Canola_RIPR':'/tasks/ag/out/setup/Canola_RIPR','AMP_kernel':'/tasks/ag/out/setup/AMP_kernel','SWEET':'/tasks/swc/out/setup/SWEET_GTM'}
out={}
for ds,f in list(S.items())+[('IPK',None)]:
    K=pe.grm(np.load('/tasks/ipk/data/G_maf.npy').astype(float)) if ds=='IPK' else np.load(f+'/K.npy')
    K=(K+K.T)/2; n=len(K); d=np.linalg.eigvalsh(K); dm=np.mean(np.diag(K)); off=K[~np.eye(n,dtype=bool)]
    out[ds]=dict(n=n,diag_mean=float(dm),diag_sd=float(np.std(np.diag(K))),off_mean=float(off.mean()),off_sd=float(off.std()),
      eig_min=float(d.min()),eig_q05=float(np.quantile(d,0.05)),eig_q50=float(np.median(d)),eig_max=float(d.max()),
      share_var_top5=float(np.sort(d)[::-1][:5].sum()/d.sum()), eff_rank=float(d.sum()**2/(d**2).sum()))
    print(ds, json.dumps(out[ds]))
json.dump(out,open('/work/out/K_diagnostics.json','w'),indent=1)
