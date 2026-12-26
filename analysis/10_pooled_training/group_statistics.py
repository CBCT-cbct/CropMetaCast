"""Paired target-line bootstrap of average-of-metrics (never ensemble predictions)."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import hashlib
import json
import numpy as np
from scipy.stats import beta, rankdata

def seed(base, *tokens):
    return int.from_bytes(hashlib.sha256(json.dumps([int(base),*tokens],ensure_ascii=False,separators=(',',':')).encode('utf-8')).digest()[:4],'little')

def cohort_key(source, target):
    return hashlib.sha256(json.dumps({'source':sorted(source),'target':sorted(target)},ensure_ascii=False,separators=(',',':'),sort_keys=True).encode('utf-8')).hexdigest()

def pearson(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    ok=np.isfinite(y)&np.isfinite(p)
    if ok.sum()<3:return np.nan
    y=y[ok]-y[ok].mean();p=p[ok]-p[ok].mean()
    if np.dot(y,y)<=1e-15:return np.nan
    if np.dot(p,p)<=1e-15:return 0.0   # constant prediction: r = 0 (Methods; release v1.1)
    d=np.sqrt(np.dot(y,y)*np.dot(p,p))
    return float(np.dot(y,p)/d)

def metrics(y,p):
    ok=np.isfinite(y)&np.isfinite(p)
    if ok.sum()<3:return dict(r=None,R2=None,oracle_centred_R2=None,rho=None,n=int(ok.sum()))
    y=np.asarray(y)[ok];p=np.asarray(p)[ok];den=np.sum((y-y.mean())**2)
    if den<=1e-15:return dict(r=None,R2=None,oracle_centred_R2=None,rho=None,n=len(y))
    r=pearson(y,p);rho=pearson(rankdata(y),rankdata(p))
    return dict(r=None if not np.isfinite(r) else r,R2=float(1-np.sum((y-p)**2)/den),
        oracle_centred_R2=float(1-np.sum((y-(p-p.mean()+y.mean()))**2)/den),
        rho=None if not np.isfinite(rho) else rho,n=len(y))

def averaged_r(pred,y,counts):
    """pred=(metric repetitions,lines,layers); counts=(bootstrap,lines).

    One r per repeated OOF/draw vector, then arithmetic mean. Complete scalar
    simulation responses are common across repeats. Missing/constant vectors
    invalidate the corresponding statistic, rather than silently dropping draws.
    """
    pred=np.asarray(pred,float);y=np.asarray(y,float)
    if pred.ndim==2:pred=pred[None,:,:]
    b=len(counts);out=np.zeros((b,pred.shape[2]),float)
    if y.ndim==1:y=np.broadcast_to(y,(pred.shape[0],len(y)))
    elif y.shape[0]!=pred.shape[0] and pred.shape[0]%y.shape[0]==0:
        y=np.repeat(y,pred.shape[0]//y.shape[0],axis=0)
    if y.shape!=(pred.shape[0],pred.shape[1]):raise ValueError('Common scoring responses must align with metric repetitions and target lines')
    for qi,q in enumerate(pred):
        yr=y[qi]
        for l in range(q.shape[1]):
            p=q[:,l];valid=np.isfinite(yr)
            if np.any(valid&~np.isfinite(p)):
                out[:,l]=np.nan
                continue
            w=counts[:,valid];yv=yr[valid];pv=p[valid]
            n=w.sum(1); sy=w@yv;sp=w@pv
            with np.errstate(divide='ignore',invalid='ignore'):
                cov=w@(yv*pv)-sy*sp/n
                vy=w@(yv*yv)-sy*sy/n;vp=w@(pv*pv)-sp*sp/n
                r=cov/np.sqrt(np.maximum(vy,0)*np.maximum(vp,0))
            r[(n<3)|(vy<=1e-15)|(vp<=1e-15)]=np.nan
            out[:,l]+=r/pred.shape[0]
    return out

def contrast_bootstrap(pred0,pred2,y,B,rng_seed):
    n=np.asarray(y).shape[-1];rng=np.random.default_rng(rng_seed)
    counts=rng.multinomial(n,np.full(n,1/n),size=B).astype(float)
    full=np.ones((1,n))
    a=averaged_r(pred0,y,np.vstack([full,counts]));b=averaged_r(pred2,y,np.vstack([full,counts]))
    c1=b-a;c2=c1[:,1]-c1[:,0]
    rows=[]
    for li,l in enumerate(('G','T','GT','PC')):
        rows.append(summarize('C1',l,c1[:,li],-1))
    rows.append(summarize('C2','T_minus_G',c2,1))
    return rows

def summarize(contrast,layer,v,direction):
    v=np.asarray(v,float);boot=v[1:];valid=np.isfinite(boot)
    # Invalid bootstrap draws count against rejection, preserving denominator B.
    wrong=(boot>=0) if direction<0 else (boot<=0)
    p=(1+np.count_nonzero(wrong|~valid))/(len(boot)+1)
    ci=np.quantile(boot[valid],[.025,.975]).tolist() if valid.all() else [None,None]
    return dict(contrast=contrast,layer=layer,estimate=float(v[0]) if np.isfinite(v[0]) else None,
        p=float(p) if np.isfinite(v[0]) else 1.,ci95=ci,invalid_bootstrap=int((~valid).sum()),
        bootstrap_B=len(boot))

def holm(ps):
    ps=np.asarray(ps,float);order=np.argsort(ps,kind='stable');out=np.ones(len(ps));current=0.
    for rank,j in enumerate(order):
        current=max(current,min(1.,(len(ps)-rank)*ps[j]));out[j]=current
    return out

def binomial_interval(k,n):
    return [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),
            1. if k==n else float(beta.ppf(.975,k+1,n-k))]
