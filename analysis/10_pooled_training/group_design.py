"""Outcome-blind deterministic common partitions and training draws."""
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from group_statistics import seed, cohort_key

def kinship_clusters(K,rows,ids):
    rows=np.array(sorted(rows,key=lambda i:ids[i]),int)
    k=np.asarray(K)[np.ix_(rows,rows)]
    diag=np.sqrt(np.maximum(np.diag(k),1e-15))
    cor=np.clip(k/np.outer(diag,diag),-1,1)
    d=np.sqrt(np.maximum(0,2-2*cor));np.fill_diagonal(d,0)
    z=linkage(squareform((d+d.T)/2,checks=False),method='average')
    c=cut_tree(z,n_clusters=[5])[:,0]
    return [rows[c==j] for j in range(5)]

def generate(ids,groups,eligible,direction,dataset,*,base=20261122,prefix=(),reduced=False,K=None):
    groups=np.asarray(groups);eligible=np.asarray(eligible,int)
    source=eligible[groups[eligible]==direction['source_group']]
    target=eligible[groups[eligible]==direction['target_group']]
    source=np.array(sorted(source,key=lambda i:ids[i]),int)
    target=np.array(sorted(target,key=lambda i:ids[i]),int)
    key=cohort_key([ids[i] for i in source],[ids[i] for i in target])
    name=direction['source_group']+'->'+direction['target_group']
    nstar=min(len(source),len(target)-int(np.ceil(len(target)/5)))
    if len(target)<5 or nstar<3: raise ValueError('Insufficient cohort: '+name)
    ndraw=5 if reduced else 20;nmix=3 if reduced else 10
    min_test=len(target)//5;min_train=len(target)-int(np.ceil(len(target)/5))
    applicable={k:k<=min_train and min_test>=15 for k in (10,20,40)}
    pos={int(v):i for i,v in enumerate(target)}
    def rng(*t):return np.random.default_rng(seed(base,*prefix,*t))
    fixed_source=[np.sort(rng('S2',dataset,key,d).choice(source,nstar,replace=False)) for d in range(ndraw)]
    records=[]
    def add(s,r,f,d,k,tr,te,ref):
        records.append(dict(scheme=s,repeat=r,fold=f,draw=d,k=k,train=np.sort(tr),test=np.asarray(te),
            target_pos=np.array([pos[int(i)] for i in te]),reference=np.sort(ref),
            inner_seed=seed(base,*prefix,'inner',dataset,key,sorted(ids[int(i)] for i in tr))))
    for r in range(5):
        perm=rng('outer',dataset,name,key,r).permutation(target)
        for f,te in enumerate(np.array_split(perm,5)):
            tr=np.setdiff1d(target,te)
            for d in range(5):add('S0',r,f,d,0,rng('S0',dataset,key,r,f,d).choice(tr,nstar,replace=False),te,tr)
            add('S0f',r,f,0,0,tr,te,tr)
            add('S1',r,f,0,0,source,te,tr)
            for d,src in enumerate(fixed_source):add('S2',r,f,d,0,src,te,tr)
            for k,ok in applicable.items():
                if not ok:continue
                for d in range(nmix):
                    local=rng('S3',dataset,key,r,f,k,d).choice(tr,k,replace=False)
                    add('S3',r,f,d,k,np.r_[source,local],te,tr)
                    add('S3L',r,f,d,k,local,te,tr)
    kinship_applicable=False
    if K is not None:
        clusters=kinship_clusters(K,target,ids)
        kinship_applicable=all(len(target)-len(c)>=nstar for c in clusters)
        if kinship_applicable:
            for r in range(5):
                for f,te in enumerate(clusters):
                    tr=np.setdiff1d(target,te)
                    sub=rng('S0k',dataset,key,r,f).choice(tr,nstar,replace=False)
                    add('S0k',r,f,0,0,sub,te,tr)
    return dict(records=records,source=source,target=target,cohort_key=key,direction=name,nstar=nstar,
        applicable_k=applicable,S0k_applicable=kinship_applicable,
        draw_counts={'S0':5,'S0f':1,'S0k':1,'S1':1,'S2':ndraw,'S3':nmix,'S3L':nmix})
