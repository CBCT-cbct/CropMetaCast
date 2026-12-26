"""Offline CUBIC-grid training-line selection; locked algorithms.

The project calls this its VanRaden GRM: reference-only call/MAF filter,
empirical marker-SD standardisation and Gower scaling, exactly cubic_core.grm.
No labels, network access, or fitting of reference statistics on query lines.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

DEFAULT_GRID = Path('data/cubic/geno/cubic_grid20kb.npz')
DEFAULT_STATS = Path(__file__).resolve().with_name('cubic_reference_stats.npz')
N_MARKERS = 90256
SEED = 20261018


def validate_genotypes(ids, G, markers=None):
    ids = np.asarray(ids).astype(str)
    G = np.asarray(G)
    if G.ndim != 2 or G.shape != (len(ids), N_MARKERS):
        raise ValueError(f'Expected n x {N_MARKERS} genotypes; got {G.shape}')
    if len(set(ids)) != len(ids) or any(not x.strip() or x.lower() == 'nan' for x in ids):
        raise ValueError('Line IDs must be unique and nonempty within each input')
    if np.isinf(G).any() or not np.isin(G[np.isfinite(G)], [0, 1, 2]).all():
        raise ValueError('Genotypes must be 0/1/2; NaN is allowed for missing calls')
    if markers is not None and (len(markers) != N_MARKERS or len(set(markers)) != N_MARKERS):
        raise ValueError('Marker names must identify exactly 90,256 unique markers')
    return ids, G


def load_genotypes(path, expected_markers=None, trusted_reference=False):
    path = Path(path)
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=trusted_reference) as z:
            if not {'ids','G'}.issubset(z.files):
                raise ValueError('NPZ requires ids and G arrays')
            try:
                ids, G = z['ids'].astype(str), z['G']
                markers = z['marker_names'].astype(str) if 'marker_names' in z.files else None
            except ValueError as e:
                raise ValueError('NPZ ids/marker_names must be Unicode string arrays, not pickled objects') from e
    elif path.suffix.lower() == '.csv':
        df = pd.read_csv(path, dtype={0:str})
        if df.columns[0] not in ('line','id','ids'):
            raise ValueError('CSV first column must be named line (or id/ids)')
        ids = df.iloc[:,0].astype(str).to_numpy()
        G = df.iloc[:,1:].to_numpy(dtype=np.float32)
        markers = df.columns[1:].to_numpy(dtype=str)
    else:
        raise ValueError('Input must be CSV or NPZ')
    ids, G = validate_genotypes(ids,G,markers)
    if markers is not None and expected_markers is not None:
        positions = {s:i for i,s in enumerate(markers)}
        if set(positions) != set(expected_markers):
            raise ValueError('Marker names do not match the locked CUBIC grid')
        order = np.array([positions[x] for x in expected_markers])
        if not np.array_equal(order, np.arange(N_MARKERS)):
            G = G[:,order]
    return ids,G,markers


def fit_reference(G, ids, marker_names):
    """Unchanged locked cc.grm algebra, also return deployable reference parameters."""
    ids,G = validate_genotypes(ids,G,marker_names)
    if len(ids) != 1379:
        raise ValueError('Reference frequencies must use the 1,379 CUBIC lines')
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G,0) / 2
    keep = (call >= 0.9) & (np.minimum(p,1-p) >= 0.05)
    Z = G[:,keep].astype(np.float64)
    mu = np.nanmean(Z,0)
    Z = np.where(np.isfinite(Z),Z,mu)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.
    Z = (Z-mu)/sd
    K = Z @ Z.T / Z.shape[1]
    n = len(K)
    P = np.eye(n)-1./n
    gower = float(np.trace(P @ K @ P)/(n-1))
    stats = dict(ids=ids,marker_names=np.asarray(marker_names,dtype=str),keep=keep,
                 allele_frequencies=p,call_rates=call,mu=mu,sd=sd,gower=np.array(gower),
                 grm_storage_dtype=np.array('float32'),
                 method=np.array('fixed CUBIC cc.grm: call>=0.9, MAF>=0.05, empirical-SD, Gower'))
    # grm_1379.npy is float32; r6.grm() casts that stored matrix back to float64.
    return stats,(K/gower).astype(np.float32).astype(np.float64)


def read_stats(path):
    with np.load(path,allow_pickle=False) as z:
        stats = {k:z[k] for k in z.files}
    if len(stats['ids']) != 1379 or len(stats['marker_names']) != N_MARKERS:
        raise ValueError('Invalid CUBIC reference statistics')
    return stats


def reference_grm(G, stats):
    Z = np.asarray(G)[:,stats['keep']].astype(np.float64)
    Z = np.where(np.isfinite(Z),Z,stats['mu'])
    Z = (Z-stats['mu'])/stats['sd']
    K = (Z @ Z.T / Z.shape[1]) / float(stats['gower'])
    return K.astype(np.float32).astype(np.float64)


def choose(K,target_idx,train_idx,cand_idx,m,method,seed=SEED,lam=1.):
    """Preserve the locked helper's returned order, not a post-hoc score sort."""
    t,T,c = [np.asarray(v,dtype=int) for v in (target_idx,train_idx,cand_idx)]
    if len(t) == 0 or not 0 <= m <= len(c):
        raise ValueError('Need nonempty targets and 0 <= budget <= eligible candidates')
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError('lambda must be finite and positive')
    if method in ('maxrel','meanrel'):
        relationships = K[np.ix_(c,t)]
        scores = relationships.max(1) if method == 'maxrel' else relationships.mean(1)
        order = np.lexsort((c,-scores))
        chosen = np.sort(c[order[:m]])
        lookup = {int(v):float(s) for v,s in zip(c,scores)}
        return chosen,np.array([lookup[int(v)] for v in chosen]),None
    if method == 'random':
        chosen = np.sort(np.random.default_rng(seed).choice(c,size=m,replace=False))
        scores = K[np.ix_(chosen,t)].mean(1)
        return chosen,scores,None
    if method != 'cdmean':
        raise ValueError(method)
    U = np.concatenate([t,c])
    KUT = K[np.ix_(U,T)]
    A = K[np.ix_(T,T)] + lam*np.eye(len(T))
    C = K[np.ix_(U,U)] - KUT @ np.linalg.solve(A,KUT.T)
    nt = len(t)
    kt = np.diag(K)[t]
    if (kt <= 0).any():
        raise ValueError('Target GRM diagonal must be positive for CDmean')
    available = np.ones(len(c),dtype=bool)
    chosen,scores,cumulative = [],[],[]
    for _ in range(int(m)):
        gain = (C[:nt,nt:]**2/kt[:,None]).sum(0)/(np.diag(C)[nt:]+lam)
        gain[~available] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        scores.append(float(gain[j]/nt))
        available[j] = False
        column = C[:,nt+j].copy()
        C -= np.outer(column,column)/(column[nt+j]+lam)
        cumulative.append(float(np.mean(1.-np.diag(C)[:nt]/kt)))
    return c[np.asarray(chosen,dtype=int)],np.array(scores),np.array(cumulative)


def select_arrays(target,candidates,existing,stats,m,method,seed=SEED,lam=1.):
    tid,tg = target
    cid,cg = candidates
    eid,eg = existing
    tid,tg = validate_genotypes(tid,tg)
    cid,cg = validate_genotypes(cid,cg)
    eid,eg = validate_genotypes(eid,eg)
    # Reject inconsistent genotypes for the same ID before resolving overlap.
    lookup = {}
    for ids,G in [(tid,tg),(eid,eg),(cid,cg)]:
        for i,line in enumerate(ids):
            if line in lookup and not np.array_equal(G[i],lookup[line],equal_nan=True):
                raise ValueError(f'Conflicting genotypes for duplicate line ID: {line}')
            lookup[line] = G[i]
    target_set = set(tid)
    keep_existing = np.array([s not in target_set for s in eid],dtype=bool)
    excluded_training_targets = int((~keep_existing).sum())
    eid,eg = eid[keep_existing],eg[keep_existing]
    blocked = target_set | set(eid)
    eligible = np.array([s not in blocked for s in cid],dtype=bool)
    excluded = int((~eligible).sum())
    cid,cg = cid[eligible],cg[eligible]
    # Known CUBIC candidates use the locked all-index order, also when input files are shuffled.
    canonical = {str(s):i for i,s in enumerate(stats['ids'])}
    order = sorted(range(len(cid)),key=lambda i:canonical.get(cid[i],1379+i))
    cid,cg = cid[order],cg[order]
    allids = np.concatenate([tid,eid,cid])
    G = np.concatenate([tg,eg,cg],axis=0)
    nt,ne = len(tid),len(eid)
    K = reference_grm(G,stats)
    chosen,scores,cumulative = choose(K,np.arange(nt),np.arange(nt,nt+ne),
                                    np.arange(nt+ne,len(allids)),m,method,seed,lam)
    output = pd.DataFrame(dict(rank=np.arange(1,m+1),line=allids[chosen],score=scores))
    if cumulative is not None:
        output['cumulative_mean_CD'] = cumulative
    audit = dict(method=method,budget=m,seed=seed,lambda_value=lam,n_targets=nt,n_existing=ne,
                 eligible_candidates=len(cid),excluded_candidates=excluded,
                 target_lines_removed_from_existing=excluded_training_targets,
                 reference_n=1379,grid_markers=N_MARKERS,retained_markers=int(stats['keep'].sum()),
                 output_order='fixed helper return order; CDmean greedy, other methods canonical index',
                 score_definition=('incremental mean CD' if method == 'cdmean' else
                                   'maximum target relationship' if method == 'maxrel' else 'mean target relationship'))
    return output,audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets',required=True,type=Path,help='Target NPZ or CSV on the 90,256-marker grid')
    parser.add_argument('--candidates',required=True,type=Path,help='Candidate NPZ or CSV')
    parser.add_argument('--existing',help='Existing training NPZ/CSV; "none" for none; default CUBIC 1,379')
    parser.add_argument('--budget','-m',required=True,type=int)
    parser.add_argument('--method',required=True,choices=['random','maxrel','meanrel','cdmean'])
    parser.add_argument('--lambda',dest='lam',type=float,default=1.)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--reference-genotypes',type=Path,default=DEFAULT_GRID,
                        help='CUBIC grid file, used only when --existing is omitted')
    parser.add_argument('--stats',type=Path,default=DEFAULT_STATS)
    args = parser.parse_args(argv)
    with threadpool_limits(6):
        stats = read_stats(args.stats)
        marker_names = stats['marker_names']
        target = load_genotypes(args.targets,marker_names)[:2]
        candidates = load_genotypes(args.candidates,marker_names)[:2]
        if args.existing == 'none':
            existing = (np.array([],dtype=str),np.empty((0,N_MARKERS),dtype=np.float32))
        elif args.existing:
            existing = load_genotypes(args.existing,marker_names)[:2]
        else:
            ids,G,_ = load_genotypes(args.reference_genotypes,marker_names,trusted_reference=True)
            positions = {s:i for i,s in enumerate(ids)}
            existing = (stats['ids'],G[[positions[s] for s in stats['ids']]])
        output,audit = select_arrays(target,candidates,existing,stats,args.budget,args.method,args.seed,args.lam)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        output.to_csv(args.output,index=False,encoding='utf-8')
        args.output.with_suffix('.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Selected {len(output)} lines; saved {args.output}')


if __name__ == '__main__':
    main()
