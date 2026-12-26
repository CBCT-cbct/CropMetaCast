"""Standalone loader for mature-production G-only prediction bundles.

Input NPZ: G (samples x markers, 0/1/2; NaN missing), marker_names, ids.
No MS order, acquisition time or leaf RNA-seq is an input.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_key]='6'
import json
from pathlib import Path
import numpy as np

def load(bundle_dir):
    path=Path(bundle_dir)
    card=json.loads((path/'model_card.json').read_text(encoding='utf-8'))
    with np.load(path/'model.npz',allow_pickle=False) as z: model={k:z[k] for k in z.files}
    with np.load(path/card['shared_genotype_reference'],allow_pickle=False) as z: shared={k:z[k] for k in z.files}
    return dict(model=model,shared=shared,card=card)

def cross_kernel(G_new,shared,train_rows):
    G_new=np.asarray(G_new); tr=np.asarray(train_rows,int)
    if G_new.ndim!=2 or G_new.shape[1]!=len(shared['marker_names']): raise ValueError('Expected sample x frozen-marker matrix')
    raw=shared['G']; keep=shared['keep']; mu=shared['mu']; sd=shared['sd']
    result=np.zeros((len(G_new),len(tr)),float); diagonal=np.zeros(len(G_new))
    for j in range(0,G_new.shape[1],1024):
        ii=np.flatnonzero(keep[j:j+1024])+j
        if not len(ii): continue
        A=np.asarray(raw[np.ix_(tr,ii)],float); N=np.asarray(G_new[:,ii],float)
        if int(shared['missing_code'])==-9: A[A==-9]=np.nan
        A=np.where(np.isfinite(A),A,mu[ii]); N=np.where(np.isfinite(N),N,mu[ii])
        A=(A-mu[ii])/sd[ii]; N=(N-mu[ii])/sd[ii]
        result+=N@A.T; diagonal+=np.sum(N*N,axis=1)
    # Frozen r7.vanraden stores float32 GRMs; use that same convention.
    return (result/float(shared['gower_sum_scale'])).astype(np.float32).astype(float), (diagonal/float(shared['gower_sum_scale'])).astype(np.float32).astype(float)

def component_predict(cross,diagonal,model,prefix):
    raw=cross
    if prefix=='rkhs':
        dist=np.maximum(diagonal[:,None]+model['train_diagonal'][None,:]-2*cross,0)
        raw=np.exp(-float(model['rkhs_h'])*dist/float(model['rkhs_median_distance']))
    centered=(raw-raw.mean(1,keepdims=True)-model[prefix+'_center_mean'][None,:]+float(model[prefix+'_center_grand']))/float(model[prefix+'_trace_scale'])
    c=centered[:,model[prefix+'_label_mask']]
    c=c-c.mean(1,keepdims=True)-model[prefix+'_ridge_mean'][None,:]+float(model[prefix+'_ridge_grand'])
    label_mean=float(model[prefix+'_label_mean']) if prefix+'_label_mean' in model else 0.0
    return label_mean+c@model[prefix+'_dual']

def fe_predict(cross,G_rows,model):
    """Fixed-effect component of the A3 bundles (bundle_type kernel_fe): GBLUP on the same kernel plus unpenalised effects of
    the lead markers (columns fe_lead_columns of the frozen marker grid, standardised by fe_lead_mu and fe_lead_sd; a missing
    dosage takes the training mean). Same operations as analysis/26_maize_kernel_fatty_acid_confirmation/kernel_ffa_deploy.py."""
    base=component_predict(cross,None,model,'fe')
    raw=np.asarray(G_rows[:,model['fe_lead_columns']],float)
    raw=np.where(np.isfinite(raw),raw,model['fe_lead_mu'])
    Xe=np.column_stack([np.ones(len(raw)),(raw-model['fe_lead_mu'])/model['fe_lead_sd']])
    return base+Xe@model['fe_beta']

def components_of(cross,diagonal,model,G_rows=None):
    parts=[component_predict(cross,diagonal,model,'gblup'),component_predict(cross,diagonal,model,'rkhs')]; names=['GBLUP','RKHS']
    if 'fe_dual' in model:
        if G_rows is None: raise ValueError('The fixed-effect component needs the genotype rows')
        parts.append(fe_predict(cross,G_rows,model)); names.append('GBLUP_FE')
    return np.column_stack(parts),names

def predict(loaded,G_new,marker_names=None,return_details=False):
    model=loaded['model']; shared=loaded['shared']; G=np.asarray(G_new)
    coverage=1.
    if marker_names is not None:
        names=np.asarray(marker_names).astype(str)
        if len(set(names))!=len(names): raise ValueError('Duplicate marker names')
        lookup={v:i for i,v in enumerate(names)}
        matched=np.array([v in lookup for v in shared['marker_names']]); coverage=float(matched.mean())
        if coverage<.9: raise ValueError('Marker coverage below 90%')
        aligned=np.full((len(G),len(matched)),np.nan,dtype=np.float32)
        aligned[:,matched]=G[:,[lookup[v] for v in shared['marker_names'][matched]]]; G=aligned
    finite=G[np.isfinite(G)]
    if len(finite) and (finite.min()<0 or finite.max()>2): raise ValueError('Genotype dosage must lie in [0,2]')
    cross,diag=cross_kernel(G,shared,model['train_rows'])
    components,_names=components_of(cross,diag,model,G)
    pred=float(model['stack_intercept'])+components@model['stack_weights']
    if not return_details: return pred
    rawcenter=cross-cross.mean(1,keepdims=True)-model['pc_kernel_mean'][None,:]+float(model['pc_kernel_grand'])
    pcs=rawcenter@model['pc_vectors']/np.sqrt(model['pc_eigenvalues'])[None,:]
    delta=pcs-model['pc_mean']; md=np.sqrt(np.einsum('ij,jk,ik->i',delta,model['pc_cov_inverse'],delta))
    maxrel=cross.max(1); radius=float(model['conformal_radius90'])
    return dict(prediction=pred,lower90=pred-radius,upper90=pred+radius,components=components,
                marker_coverage=coverage,warn_marker_coverage=coverage<.98,mahalanobis=md,max_relatedness=maxrel,
                warn_mahalanobis=md>float(model['pc_loo_distance99']),warn_relatedness=maxrel<float(model['loo_maxrel05']),
                interval_note='Calibrated on residuals of the relatedness-based cross-validation; internal cross-validation only, not a validation in an independent population or a guaranteed split-conformal interval.')

if __name__=='__main__':
    import argparse
    import pandas as pd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True); parser.add_argument('--input',required=True); parser.add_argument('--output',required=True)
    args=parser.parse_args(); loaded=load(args.bundle)
    with np.load(args.input,allow_pickle=False) as data:
        output=predict(loaded,data['G'],data['marker_names'],True)
        table=pd.DataFrame(dict(line=data['ids'].astype(str),prediction=output['prediction'],lower90=output['lower90'],upper90=output['upper90'],
            marker_coverage=output['marker_coverage'],warn_marker_coverage=output['warn_marker_coverage'],
            mahalanobis=output['mahalanobis'],max_relatedness=output['max_relatedness'],warn_mahalanobis=output['warn_mahalanobis'],warn_relatedness=output['warn_relatedness']))
    table.to_csv(args.output,index=False,encoding='utf-8-sig')
