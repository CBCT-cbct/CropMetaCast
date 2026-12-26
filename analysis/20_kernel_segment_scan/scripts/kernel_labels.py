from kernel_common import *

def labels(d, targets, train, evaluation, scale='L1'):
    """Return train/evaluation labels using ONLY the stated training rows.

    AA_index is a complete-case arithmetic mean of all 18 prescribed AAs.
    Missing AA components produce a missing index (no varying denominator).
    """
    train=np.asarray(train,int); evaluation=np.asarray(evaluation,int)
    cols={v:i for i,v in enumerate(d['compounds'])}
    def one(name):
        if name=='log2(Oleic/Linoleic)':
            raw=d['Y'][:,cols['Oleic acid']]-d['Y'][:,cols['Linoleic acid']]
        else: raw=d['Y'][:,cols[name]]
        if scale=='L0': return raw[train],raw[evaluation]
        a,b=cc.order_residual_labels(raw,d['order'])(train,evaluation)
        return a[train],b[evaluation]
    outtr=[]; outev=[]
    for target in targets:
        if target=='AA_index':
            pairs=[one(v) for v in AA]
            A=np.column_stack([p[0] for p in pairs]); E=np.column_stack([p[1] for p in pairs])
            mu=np.nanmean(A,axis=0); sd=np.nanstd(A,axis=0)
            assert np.all(sd>1e-12)
            a=np.mean((A-mu)/sd,axis=1); b=np.mean((E-mu)/sd,axis=1)
        else: a,b=one(target)
        outtr.append(a); outev.append(b)
    return np.column_stack(outtr),np.column_stack(outev)

def all_labels(d,targets,scale='L1'):
    ix=np.arange(len(d['ids']))
    return labels(d,targets,ix,ix,scale)[0]
