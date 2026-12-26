"""Training-only GRM adapters to unchanged workers. No source protocol is edited."""
from collections import OrderedDict
import pickle
import time

from segment_ext_common import *
import segment_data as rd
import cv_linear as rl
import segment_mlp_arm as rm
import segment_noise as rn
import segment_sens_convex as sc


class TrainingGRM:
    """Every supervised fit uses genotype means and marker QC from its observed training rows."""
    def __init__(self,G,max_cache=64):
        self.G=np.asarray(G,float)
        self.cache=OrderedDict()
        self.max_cache=max_cache
        self.active=None

    def reml(self,rows):
        rows=np.asarray(rows,int)
        key=rows.tobytes()
        if key not in self.cache:
            x=self.G[rows]
            count=np.isfinite(x).sum(0)
            mean=np.divide(np.nansum(x,0),count,out=np.zeros(x.shape[1]),where=count>0)
            p=mean/2
            keep=(count/len(rows)>=.9)&(np.minimum(p,1-p)>=.05)
            filled=np.where(np.isfinite(x[:,keep]),x[:,keep],mean[keep])
            sd=filled.std(0)
            if not np.any(keep) or np.any(sd<=0):
                raise RuntimeError('Degenerate training genotype kernel')
            z=(np.where(np.isfinite(self.G[:,keep]),self.G[:,keep],mean[keep])-mean[keep])/sd
            K=z@z.T/keep.sum()
            kt=K[np.ix_(rows,rows)]
            scale=(np.trace(kt)-kt.sum()/len(rows))/(len(rows)-1)
            K/=scale
            self.cache[key]=(K,rc.REMLX(K[np.ix_(rows,rows)]))
            if len(self.cache)>self.max_cache:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        self.active,R=self.cache[key]
        return R

    def __getitem__(self,item):
        if self.active is None:
            raise RuntimeError('Training genotype kernel requested before fitting its preprocessing')
        return self.active[item]


_source_feature_fit=rc.feature_fit
def feature_fit(x,kind):
    if kind!='tmm_log2':
        return _source_feature_fit(x,kind)
    x=np.asarray(x,float)
    assert np.isfinite(x).all()
    mean=x.mean(0)
    sd=x.std(0)
    keep=(sd>1e-6)&((x>1.).mean(0)>=.5)
    return dict(mean=mean,scale=np.where(sd>1e-6,sd,1.),keep=keep)


def load(scheme,fold,mode='real'):
    des=read(SETUP/f'design_{DS}.json')
    targets=read(SETUP/'targets_selected.json')['selected']
    meta=pd.read_csv(SETUP/'metabolite_metadata.csv')
    Y=np.load(OUT/'audit'/'Y_log2.npy')
    parts={s:[dict(outer=p['outer'],train=np.array(p['train']),test=np.array(p['test']),
             inner=[(np.array(a),np.array(b)) for a,b in p['inner']]) for p in des['partitions'][s]] for s in rc.SCHEMES}
    if mode=='permuted':
        tr=parts[scheme][fold]['train']
        perm=np.random.default_rng([20261111,rc.SCHEME_ID[scheme],fold]).permutation(tr)
        Y[tr]=Y[perm]
    elif mode!='real':
        raise ValueError('Unknown label mode')
    Ya=pd.DataFrame(Y,columns=meta.feature_id)
    K=TrainingGRM(np.load(OUT/'audit'/'G.npy'))
    return dict(dataset=DS,ids=np.array(read(OUT/'audit'/'ids.json')['samples']),K=K,
        X=np.log2(np.asarray(np.load(OUT/'audit'/'T_tmm.npy'),float)+1),x_kind='tmm_log2',has_T=True,
        Yall=Ya,Y=Ya[targets].copy(),targets=targets,label_rule='identity',design=des,parts=parts,
        ward25=np.array(des['ward25']),ward50=np.array(des['ward50']),_reml_cache=K.reml,
        arows=np.isfinite(Ya[targets].to_numpy()).all(1),_rank_cache={})


def rank_blups(D,rows):
    """Same auxiliary eligibility and REML grid as segment; missing labels never mean-filled.
    Fit each missingness-mask group on its observed rows, then predict genetic BLUPs
    on the current training rows only. Reuse ranks across targets sharing those rows.
    """
    key=np.asarray(rows).tobytes()
    if key in D['_rank_cache']:
        return D['_rank_cache'][key]
    Y=D['Yall'].to_numpy()[rows]
    finite=np.isfinite(Y)
    eligible=(finite.mean(0)>=rc.MT_MIN_FINITE)&(np.nanvar(Y,axis=0)>0)
    names=np.array(D['Yall'].columns)[eligible]
    YY=Y[:,eligible]
    masks=finite[:,eligible]
    groups={}
    for j in range(YY.shape[1]):
        groups.setdefault(masks[:,j].tobytes(),[]).append(j)
    blups=np.zeros_like(YY)
    for maskbytes,js in groups.items():
        mask=np.frombuffer(maskbytes,dtype=bool)
        rows_obs=rows[mask]
        R=D['_reml_cache'](rows_obs)
        Kcross=D['K'][np.ix_(rows,rows_obs)]
        Yg=YY[np.ix_(mask,js)]
        yt=R.U.T@Yg
        h=R.U.T@np.ones(len(rows_obs))
        best=np.full(len(js),-np.inf)
        g=np.zeros((len(rows),len(js)))
        for ld in rc.LOG_DELTA:
            w=1/(R.d+10.**ld)
            A=float(np.sum(h*h*w))
            beta=(h*w)@yt/A
            r=yt-h[:,None]*beta
            Q=np.sum(r*r*w[:,None],0)
            ll=-.5*((len(rows_obs)-1)*np.log(np.maximum(Q,1e-300)/(len(rows_obs)-1))+
                     np.sum(np.log(R.d+10.**ld))+np.log(A))
            better=ll>best
            if np.any(better):
                g[:,better]=Kcross@(R.U@(w[:,None]*r[:,better]))
                best[better]=ll[better]
        blups[:,js]=g
    D['_rank_cache'][key]=(names,blups)
    return names,blups


def a4_fit(D,levels,target,lf_all,cand_names):
    sse={m:0. for m in rc.MT_M}
    cnt=0
    recs=[]
    def one_level(a,b,ms):
        ya,yb=lf_all[target](a,b)
        fa=np.isfinite(ya)
        rows=a[fa]
        names,G=rank_blups(D,rows)
        ti=int(np.flatnonzero(names==target)[0])
        candidate=np.flatnonzero(names!=target)
        gt,gc=G[:,ti],G[:,candidate]
        r=np.array([abs(np.corrcoef(gt,gc[:,j])[0,1]) if gc[:,j].std()>0 and gt.std()>0 else 0. for j in range(gc.shape[1])])
        order=np.argsort(-r,kind='stable')
        preds,fits={},{}
        for m in ms:
            if m==0:
                fit=D['_reml_cache'](rows).fit(ya[fa],np.ones((len(rows),1)))
                preds[0]=fit['beta'][0]+D['K'][np.ix_(b,rows)]@fit['alpha']
                continue
            aux=names[candidate[order[:m]]].tolist()
            Aa=D['Yall'][aux].to_numpy()[rows]
            complete=np.isfinite(Aa).all(1)
            pred,fit=rl.mt_predict(D,rows[complete],np.column_stack([ya[fa][complete],Aa[complete]]),b)
            preds[m]=pred
            fits[m]=dict(aux=aux,n_rows=int(complete.sum()),em_iter=fit['em_iter'],polish_success=fit['polish_success'],
                polish_gain=fit['polish_gain'],rg=float(fit['Sg'][0,1]/np.sqrt(fit['Sg'][0,0]*fit['Sg'][1,1])))
        return preds,yb,fits
    for a,b in levels[:-1]:
        pred,yb,fits=one_level(a,b,rc.MT_M)
        mb=np.isfinite(yb)
        for m in rc.MT_M:
            sse[m]+=float(np.sum((pred[m][mb]-yb[mb])**2))
        cnt+=int(mb.sum())
        recs.append(fits)
    mse={m:sse[m]/cnt for m in rc.MT_M}
    best=min(rc.MT_M,key=lambda m:(round(mse[m],12),m))
    pred,yb,fits=one_level(*levels[-1],sorted({0,best}))
    return dict(MT=pred[best],ST=pred[0],info=dict(m=best,inner_mse=mse,outer=fits.get(best),inner=recs))


def configure(scheme,fold,mode):
    rc.features.__globals__['feature_fit']=feature_fit
    rc.OUT=OUT/('dryrun' if mode=='permuted' else 'results')
    rc.LOGS=OUT/'logs'/mode
    rc.LOGS.mkdir(exist_ok=True)
    rd.load=lambda ds:load(scheme,fold,mode)
    rl.a4_fit=a4_fit
    rl.stack=sc.stack_both


def run(kind,scheme,fold,mode):
    verify_freeze()
    if mode=='real':
        assert read(OUT/'gates'/'permutation_dryrun.json')['status']=='PASS'
    configure(scheme,fold,mode)
    {'linear':rl,'noise':rn,'mlp':rm}[kind].run(DS,scheme,fold,synthetic=False)
    print(json.dumps(dict(stage='unit_complete',kind=kind,scheme=scheme,fold=fold,mode=mode)))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
