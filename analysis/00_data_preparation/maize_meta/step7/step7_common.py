"""step7 setup API. Import defines constants/functions only; all I/O is lazy.

Default CUBIC row order is r5.metabolome1379().index; expression uses locked
a390 order. Matrices have explicit ID accessors. No real association is run here.
The function named vanraden deliberately follows the locked cc.full_grm
convention (empirical-SD marker scaling, Gower normalisation), not VanRaden I.
See setup/methods.json for provenance, missingness, and implementation details.
"""

SEED = 20261021
THREADS = 6
PROTOCOL_SHA256 = '5cfe00e733185407b5d50b99f036dff9f1a773d9d63c52b1236c1cec9120d84f'
DATA = r'data/cubic'
PROJECT = r'maize_project'
R6DIR = DATA + r'/meta/step6'
R7DIR = DATA + r'/meta/step7'
PROTOCOL = R7DIR + r'/protocol_step7.json'
OUT = PROJECT + r'/reports/step7_20261021/setup'
CACHE = OUT + r'\cache'
GENO = DATA + r'\geno\cubic_grid20kb.npz'
WIDIV_GENO = DATA + r'\external\external\aligned\widiv653_on_cubic_grid.npz'
SHARED_T = PROJECT + r'/reports/step4_20261009/final_models/shared_T_training.npz'
GFF3 = DATA + r'\external\pretrain\annotation\Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3.gz'
GO_MEMBERSHIP = PROJECT + r'\data\dl_graph\gene_go_membership.tsv.gz'
V4_V5_MAP = DATA + r'\external\pretrain\annotation\B73v4_to_B73v5.tsv'
CHAIN34 = DATA + r'\external\external\chain\AGPv3_to_B73_RefGen_v4.chain.gz'
CHAIN45 = DATA + r'\external\external\chain\B73_RefGen_v4_to_Zm-B73-REFERENCE-NAM-5.0.chain.gz'
TARGETS = ('log2(Glc/Suc)', 'log2(Fru/Suc)', 'D-glucose', 'Fructose', 'Sucrose',
           'log2(Hex/Suc)', 'D-malic acid')


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_protocol():
    import json
    actual = sha256(PROTOCOL)
    if actual != PROTOCOL_SHA256:
        raise RuntimeError('Locked step7 protocol SHA256 mismatch: ' + actual)
    with open(PROTOCOL, encoding='utf-8') as f:
        return json.load(f)


def frozen():
    """Lazy, read-only import of r6; its own imports expose r5/r4/cc/pcm."""
    import sys
    check_protocol()
    sys.dont_write_bytecode = True
    if R6DIR not in sys.path:
        sys.path.insert(0, R6DIR)
    import step6_common as r6
    return r6


def cubic_ids():
    return frozen().r5.metabolome1379().index.astype(str).to_numpy()


def expr_ids():
    import numpy as np
    with np.load(SHARED_T, allow_pickle=False) as z:
        return z['ids'].astype(str)


def kept_genes():
    import numpy as np
    with np.load(SHARED_T, allow_pickle=False) as z:
        names = z['gene_names'].astype(str)[z['keep']]
    genes = np.array([x.split('_T')[0] for x in names])
    if len(set(genes)) != len(genes):
        raise ValueError('Multiple kept transcripts per gene; no silent aggregation')
    return genes


def marker_table():
    import numpy as np
    import pandas as pd
    with np.load(GENO, allow_pickle=False) as z:
        cp = z['chrom_pos']
        return pd.DataFrame({'marker': z['marker_names'].astype(str),
                             'chrom': cp[:, 0], 'pos_v3': cp[:, 1]})


def load_geno(ids=None, chrom=None):
    """Float32 0/1/2; defaults to the 1,379 metabolome rows.

    An explicit ids sequence is a subset of those lines, returned in requested
    order. chrom restricts columns but preserves original marker order. Reading
    uses an extracted read-only memmap when setup/cache/cubic_raw_G.npy exists.
    """
    import numpy as np
    from pathlib import Path
    allowed = cubic_ids()
    ids = allowed if ids is None else np.asarray(ids, dtype=str)
    if len(set(ids)) != len(ids) or not set(ids).issubset(set(allowed)):
        raise ValueError('ids must be unique members of the 1,379 CUBIC lines')
    with np.load(GENO, allow_pickle=False) as z:
        source = {v: i for i, v in enumerate(z['ids'].astype(str))}
        rows = np.array([source[v] for v in ids])
        col = (np.arange(len(z['marker_names'])) if chrom is None else
               np.flatnonzero(z['chrom_pos'][:, 0] == int(str(chrom).removeprefix('chr'))))
        if not len(col):
            raise ValueError('No markers for chromosome')
        path = Path(CACHE) / 'cubic_raw_G.npy'
        G = np.load(path, mmap_mode='r') if path.exists() else z['G']
        return np.asarray(G[np.ix_(rows, col)], dtype=np.float32)


def _grm_sum(G, chunk=1024):
    """Unnormalised empirical-SD crossproduct with locked QC, bounded memory."""
    import numpy as np
    G = np.asarray(G)
    S = np.zeros((len(G), len(G)), dtype=np.float64)
    count = 0
    for j in range(0, G.shape[1], chunk):
        raw = G[:, j:j + chunk]
        call = np.isfinite(raw).mean(0)
        # Match cc.full_grm: frequency QC uses source dtype; scaling uses float64.
        p = np.nanmean(raw, axis=0) / 2
        keep = (call >= .9) & (np.minimum(p, 1-p) >= .05)
        Z = raw[:, keep].astype(np.float64)
        if not Z.shape[1]:
            continue
        mu = np.nanmean(Z, axis=0)
        np.copyto(Z, np.broadcast_to(mu, Z.shape), where=~np.isfinite(Z))
        sd = Z.std(0)
        sd[sd < 1e-12] = 1
        Z -= mu
        Z /= sd
        S += Z @ Z.T
        count += Z.shape[1]
    if count == 0:
        raise ValueError('No QC-passing markers for GRM')
    return S, count


def _gower(S):
    import numpy as np
    scale = (np.trace(S) - S.sum() / len(S)) / (len(S) - 1)
    if not scale > 0:
        raise ValueError('Degenerate GRM')
    return np.asarray(S / scale, dtype=np.float32)


def vanraden(G):
    """Locked empirical-SD/Gower GRM, float32; MAF>=.05, call>=.9.

    Missing genotype values are mean-imputed within the supplied cohort.
    This reproduces the step6 GRM definition, rather than relabelling a new
    allele-frequency-weighted matrix as identical to the locked matrix.
    """
    return _gower(_grm_sum(G)[0])


def full_grm():
    """Full cached GRM in cubic_ids() order."""
    import numpy as np
    from pathlib import Path
    return np.load(Path(CACHE) / 'grm_full.npy', mmap_mode='r')


def loco_grm(chrom):
    import numpy as np
    from pathlib import Path
    chrom = int(str(chrom).removeprefix('chr'))
    if chrom not in range(1, 11):
        raise ValueError(chrom)
    return np.load(Path(CACHE) / f'grm_loco_chr{chrom}.npy', mmap_mode='r')


def grm390():
    import numpy as np
    ix = {v: i for i, v in enumerate(cubic_ids())}
    rows = [ix[v] for v in expr_ids()]
    return np.array(full_grm()[np.ix_(rows, rows)], dtype=np.float32)


def widiv_ids():
    import numpy as np
    with np.load(WIDIV_GENO, allow_pickle=False) as z:
        return z['ids'].astype(str)


def widiv_grm():
    """Common-grid WiDiv GRM in widiv_ids() order, as mandated by step7."""
    import numpy as np
    from pathlib import Path
    path = Path(CACHE) / 'grm_widiv.npy'
    if path.exists():
        return np.load(path, mmap_mode='r')
    with np.load(WIDIV_GENO, allow_pickle=False) as z:
        return vanraden(z['G'])


def L1_all(target):
    """Float64 Series, all 1,379 rows; locked order spline fitted once to all.

    Exactly cc.order_residual_labels, with quantiles .2/.4/.6/.8, truncated
    cubic basis, intercept and np.linalg.lstsq(rcond=None); no ridge penalty.
    Hex numerator is log2(2**Glucose + 2**Fructose), never sum of log2 values.
    """
    import numpy as np
    import pandas as pd
    r6 = frozen()
    tab = r6.r5.metabolome1379()
    if target in r6.RATIOS:
        y = r6.ratio_from_table(tab, target)
    elif target == 'log2(Hex)':
        y = np.log2(np.power(2.0, tab[['Glucose', 'Fructose']].to_numpy(float)).sum(1))
    else:
        y = tab[r6.r5.cubic_name(target)].to_numpy(float)
    idx = np.arange(len(tab))
    out, _ = r6.cc.order_residual_labels(y, tab.sample_no.to_numpy(float))(idx, idx)
    return pd.Series(out, index=tab.index.astype(str), name=target)


def expr390(kind='t5'):
    """Float32 DataFrame in expr_ids() order with unique v5 gene columns.

    Standard T is the saved locked X. T5 applies r5.t5_hook to that X on all
    390 rows (no phenotype used), then re-centres/scales each residual column.
    Hook operations are column independent and executed in bounded chunks.
    """
    import numpy as np
    import pandas as pd
    from pathlib import Path
    if kind not in ('t5', 'standard'):
        raise ValueError(kind)
    cp = Path(CACHE) / f'expr390_{kind}.npy'
    if cp.exists():
        return pd.DataFrame(np.load(cp, mmap_mode='r'), index=expr_ids(), columns=kept_genes())
    with np.load(SHARED_T, allow_pickle=False) as z:
        X = z['X'].astype(np.float32)
    if kind == 't5':
        r6 = frozen()
        if not np.array_equal(r6.r4.cubic()['ids'], expr_ids()):
            raise ValueError('Locked expression row mismatch')
        hook = r6.r5.t5_hook()
        idx = np.arange(len(X))
        for j in range(0, X.shape[1], 1024):
            part = X[:, j:j + 1024].astype(float)
            clean, _ = hook(part, part, idx, idx)
            sd = clean.std(0)
            if np.any(sd < 1e-12):
                raise ValueError('T5 generated a constant kept gene')
            X[:, j:j + 1024] = (clean-clean.mean(0)) / sd
    return pd.DataFrame(X, index=expr_ids(), columns=kept_genes())


def widiv_data(target):
    """Return dict(ids, genes, expression, y, K, covariates, X, metadata).

    Uses r3c.load_widiv (the exact panel_widiv source), its 16-column C and
    r3c.technical_label_fn (all-row OLS, finite labels only). T: same locked
    CUBIC kept genes, WiDiv mean imputation/standardisation, then the locked
    WiDiv T5 hook (flowcell + collection-order spline), restandardised.
    X is an intercept plus a full-rank basis of standardised C; redundant
    batch dummies are dropped without changing the fixed-effect column space.
    y retains missing values; lmm_null/gls_scan mask these identically.
    """
    import numpy as np
    import pandas as pd
    from pathlib import Path
    r6 = frozen()
    w = r6.r3c.load_widiv(with_G=False)
    ids = widiv_ids()
    lookup = {v: i for i, v in enumerate(w['ids'])}
    rows = np.array([lookup[v] for v in ids])
    Y = w['Y']
    if target in r6.RATIOS:
        tab = Y.rename(columns={'D-glucose': 'Glucose'})
        raw = r6.ratio_from_table(tab, target)
    else:
        raw = Y[target].to_numpy(float)
    idx = np.arange(len(w['ids']))
    y, _ = r6.r3c.technical_label_fn(w, raw)(idx, idx)
    cp = Path(CACHE) / 'expr_widiv_t5.npy'
    if cp.exists():
        E = np.load(cp, mmap_mode='r')
    else:
        genes = kept_genes()
        gidx = {v.split('_T')[0]: i for i, v in enumerate(w['co'].gene_names)}
        E = np.empty((len(ids), len(genes)), dtype=np.float32)
        hook = r6.r3c.compose(r6.r3c.batch_hook(w['flowcell']), r6.r3c.order_hook(w['order']))
        for j in range(0, len(genes), 1024):
            part = np.array(w['co'].T[:, [gidx[g] for g in genes[j:j+1024]]], dtype=float)
            mu = np.nanmean(part, 0)
            mu[~np.isfinite(mu)] = 0
            np.copyto(part, np.broadcast_to(mu, part.shape), where=~np.isfinite(part))
            sd = part.std(0)
            sd[sd < 1e-6] = 1
            part = (part-mu)/sd
            clean, _ = hook(part, part, idx, idx)
            sd = clean.std(0)
            sd[sd < 1e-12] = 1
            E[:, j:j+1024] = ((clean-clean.mean(0))/sd)[rows]
    C = w['C'].iloc[rows].copy()
    C.index = ids
    X = fixed_design(C.to_numpy(float))
    return dict(ids=ids, genes=kept_genes(), expression=E, y=y[rows], K=widiv_grm(),
                covariates=C, X=X,
                metadata={'label':'step3 technical_label_fn, all rows',
                          'expression':'same CUBIC kept genes; WiDiv T5; within-cohort scaling',
                          'GRM':'step7 mandated WiDiv on CUBIC grid',
                          'target':target})


def fixed_design(C):
    import numpy as np
    from scipy.linalg import qr
    C = np.asarray(C, dtype=float)
    sd = C.std(0)
    keep = sd > 1e-12
    A = np.column_stack([np.ones(len(C)), (C[:, keep]-C[:, keep].mean(0))/sd[keep]])
    _, R, piv = qr(A, mode='economic', pivoting=True)
    rank = np.linalg.matrix_rank(R)
    return A[:, np.sort(piv[:rank])]


def lmm_null(y, K, X):
    """REML for V=sigma2_g*K+sigma2_e*I, eigendecomposition, no marker tests.

    Missing y rows are dropped, K/X must be finite. Redundant X columns are
    reduced by pivoted QR. Optimises h in [0,1) on a coarse grid and refines
    all local minima; h=0 is included exactly. Results include rotation and
    covariance for repeated P3D scans. No jitter except clipping tiny negative
    eigenvalues (relative tolerance 1e-6 for stored float32 GRMs).
    """
    import hashlib
    import numpy as np
    from scipy.linalg import eigh, qr
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    K = np.asarray(K, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if K.shape != (len(y), len(y)) or X.shape[0] != len(y):
        raise ValueError('LMM shape mismatch')
    if not np.isfinite(K).all() or not np.isfinite(X).all():
        raise ValueError('K and X must be finite')
    mask = np.isfinite(y)
    yy, A, KK = y[mask], X[mask], K[np.ix_(mask, mask)]
    _, R, piv = qr(A, mode='economic', pivoting=True)
    rank = np.linalg.matrix_rank(R)
    columns = np.sort(piv[:rank])
    A = A[:, columns]
    n, p = A.shape
    if n <= p + 1 or np.std(yy) < 1e-14:
        raise ValueError('Insufficient residual observations/phenotype variation')
    eig, U = eigh((KK+KK.T)*.5, check_finite=False, driver='evr')
    if eig.min() < -1e-6 * max(1., eig.max()):
        raise ValueError('K is not positive semidefinite')
    eig = np.maximum(eig, 0)
    uy, ux = U.T @ yy, U.T @ A
    df = n-p
    def profile(h, detail=False):
        d = (1-h) + h*eig
        w = 1/d
        AA = ux.T @ (ux*w[:, None])
        sign, ld = np.linalg.slogdet(AA)
        if sign <= 0:
            return float('inf')
        b = np.linalg.solve(AA, ux.T @ (w*uy))
        r = uy-ux@b
        s2 = float(np.dot(r*w, r)/df)
        if s2 <= 0:
            return float('inf')
        obj = .5*(df*np.log(s2)+np.log(d).sum()+ld)
        return (obj,s2,b,d) if detail else obj
    grid = np.unique(np.r_[np.linspace(0, .99, 61), .999, .9999, .99999, 1-1e-8])
    vals = np.array([profile(h) for h in grid])
    choices = [(float(vals[i]), float(grid[i])) for i in (0, len(grid)-1)]
    for i in range(1, len(grid)-1):
        if vals[i] <= vals[i-1] and vals[i] <= vals[i+1]:
            opt = minimize_scalar(profile, bounds=(grid[i-1],grid[i+1]),
                                  method='bounded', options={'xatol':1e-11})
            choices.append((float(opt.fun),float(opt.x)))
    best = int(np.argmin(vals))
    choices.append((float(vals[best]), float(grid[best])))
    _, h = min(choices)
    obj, s2, b, d = profile(h, True)
    return dict(h2=h, sigma2_g=s2*h, sigma2_e=s2*(1-h), sigma2=s2,
                beta_fixed=b, reml_objective=obj, U=U, eigenvalues=eig,
                variance=s2*d, mask=mask, X_columns=columns, X=A,
                y=yy, n=n, df=df, X_original=X.copy(),
                K_sha256=hashlib.sha256(np.ascontiguousarray(K).tobytes()).hexdigest())


def gls_scan(y, M, K, X, null=None):
    """Vectorised P3D/EMMAX Wald tests, blocks of 512 columns.

    Variance components stay fixed at the REML null. A marker missing in any
    retained sample is mean-imputed on those rows; constant/aliased markers
    yield NaN, not artificial p=1. Returns dict of beta,se,z,p arrays.
    Passing null fitted to different y/K/X is rejected.
    """
    import hashlib
    import numpy as np
    from scipy.special import ndtr
    if null is None:
        null = lmm_null(y, K, X)
    mask = null['mask']
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if not np.array_equal(np.isfinite(y), mask) or not np.allclose(y[mask], null['y'], rtol=0, atol=0):
        raise ValueError('Null model belongs to a different phenotype')
    if not np.array_equal(X, null['X_original']):
        raise ValueError('Null model belongs to different covariates')
    K = np.asarray(K, dtype=float)
    if K.shape != (len(y), len(y)) or hashlib.sha256(np.ascontiguousarray(K).tobytes()).hexdigest() != null['K_sha256']:
        raise ValueError('Null model belongs to a different kinship matrix')
    M = np.asarray(M)
    if M.ndim == 1:
        M = M[:, None]
    if len(M) != len(y):
        raise ValueError('Marker rows do not align to y')
    wroot = 1/np.sqrt(null['variance'])
    U = null['U']
    yy = (U.T @ null['y'])*wroot
    A = (U.T @ null['X'])*wroot[:, None]
    Q, _ = np.linalg.qr(A, mode='reduced')
    ry = yy-Q@(Q.T@yy)
    out = {name:np.full(M.shape[1],np.nan) for name in ('beta','se','z','p')}
    for j in range(0, M.shape[1], 512):
        B = np.array(M[mask, j:j+512], dtype=float)
        mu = np.nanmean(B,0)
        np.copyto(B,np.broadcast_to(mu,B.shape),where=~np.isfinite(B))
        W = (U.T@B)*wroot[:, None]
        W -= Q@(Q.T@W)
        den = (W*W).sum(0)
        usable = np.isfinite(den) & (den > 1e-12)
        beta = np.full(len(den), np.nan)
        se = beta.copy()
        beta[usable] = (W[:,usable].T@ry)/den[usable]
        se[usable] = 1/np.sqrt(den[usable])
        z = beta/se
        for name,val in [('beta',beta),('se',se),('z',z),('p',2*ndtr(-np.abs(z)))]:
            out[name][j:j+len(den)] = val
    return out


def _chain_index(path):
    """Compact UCSC chain aligned blocks; 0-based half-open internally."""
    import gzip
    import numpy as np
    if not hasattr(_chain_index, '_cache'):
        _chain_index._cache = {}
    if path in _chain_index._cache:
        return _chain_index._cache[path]
    blocks = {}
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'chain':
                _, score, tc, tsz, strand, ts, te, qc, qsz, qs, qstart, qe, cid = fields
                if strand != '+':
                    raise ValueError('Unexpected source strand in chain')
                tc, qc = tc.removeprefix('chr'), qc.removeprefix('chr')
                t, q, qsz = int(ts), int(qstart), int(qsz)
                strand_sign = 1 if qs == '+' else -1
                continue
            size = int(fields[0])
            # Store query base at source block start, and orientation.
            qbase = q if strand_sign == 1 else qsz-q-1
            blocks.setdefault(tc, []).append((t,t+size,qc,qbase,strand_sign))
            if len(fields)==3:
                t += size+int(fields[1]); q += size+int(fields[2])
    result={}
    for c,rows in blocks.items():
        a=np.array(rows,dtype=[('start','i8'),('end','i8'),('qc','U32'),('qbase','i8'),('strand','i1')])
        a.sort(order='start')
        result[c]=(a,np.maximum.accumulate(a['end']))
    _chain_index._cache[path]=result
    return result


def lift_chain(chrom, pos, path):
    """(chromosome, 1-based position) or (NaN, NaN); ambiguous hits fail."""
    import numpy as np
    c=str(chrom).removeprefix('chr')
    if c.endswith('.0'): c=c[:-2]
    index=_chain_index(path)
    if c not in index or not np.isfinite(float(pos)) or int(pos)<1:
        return np.nan,np.nan
    p=int(pos)-1
    a,ends=index[c]
    hi=np.searchsorted(a['start'],p,side='right')
    lo=np.searchsorted(ends,p,side='right')
    hits=set()
    for r in a[lo:hi]:
        if r['start']<=p<r['end']:
            hits.add((str(r['qc']),int(r['qbase']+r['strand']*(p-r['start'])+1)))
    return next(iter(hits)) if len(hits)==1 else (np.nan,np.nan)


def lift_v3_to_v5(chrom, pos):
    """Two-step chain liftover. Input/output positions are 1-based.

    Returns (chrom_v5,pos_v5); either unmapped or ambiguous step returns
    (NaN,NaN). Never picks an arbitrary highest-scoring multi-map.
    """
    import numpy as np
    c,p=lift_chain(chrom,pos,CHAIN34)
    return lift_chain(c,p,CHAIN45) if np.isfinite(p) else (np.nan,np.nan)


def v5_genes():
    import gzip
    import pandas as pd
    from urllib.parse import unquote
    rows=[]
    with gzip.open(GFF3,'rt',encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'): continue
            a=line.rstrip('\n').split('\t')
            if len(a)!=9 or a[2]!='gene': continue
            attr={k:unquote(v) for k,v in (s.split('=',1) for s in a[8].split(';') if '=' in s)}
            gid=attr.get('ID','').removeprefix('gene:')
            if not gid.startswith('Zm00001eb'): continue
            rows.append(dict(gene_id=gid,chrom=a[0].removeprefix('chr'),start=int(a[3]),end=int(a[4]),
                             strand=a[6],name=attr.get('Name',''),
                             description=attr.get('description',attr.get('Note',''))))
    return pd.DataFrame(rows)


def gene_sets():
    """Verified fixed TSV sets; no downloads or gene-set construction."""
    import json
    import pandas as pd
    from pathlib import Path
    with open(Path(OUT)/'gene_set_manifest.json',encoding='utf-8') as f:
        manifest=json.load(f)
    result={}
    for spec in manifest['sets']:
        p=Path(OUT)/spec['file']
        if sha256(p)!=spec['sha256']:
            raise RuntimeError('Fixed gene set changed: '+spec['name'])
        result[spec['name']]=set(pd.read_csv(p,sep='\t').gene_id.astype(str))
    return result


def camera(z, sets, inter_gene_corr):
    """Directional CAMERA competitive test on pre-ranked signed z scores.

    Wu & Smyth 2012: VIF=1+(m-1)*mean(rho); compare in-set and out-set
    means with SE=sqrt(pooled_var*(VIF/m+1/(N-m))). This is the parametric
    CAMERA-PR form (t reference with df=N-2); pooled_var uses N-2 degrees of
    freedom. Nonnegative rho is used, as in limma's default allow.neg.cor=FALSE.
    inter_gene_corr is scalar or dict keyed by set name. No full p-by-p matrix
    is required. For estimated rho, callers can pass {'rho':value,'df':n-p}
    per set, which uses min(n-p,N-2) degrees of freedom and reports that df.
    z must be a gene-indexed pandas Series (or dict), not an unlabeled array.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import norm, t
    if not isinstance(z,(pd.Series,dict)):
        raise TypeError('z requires gene IDs (Series or dict)')
    z=pd.Series(z,dtype=float)
    if z.index.has_duplicates: raise ValueError('Duplicate gene IDs')
    z=z[np.isfinite(z)]
    N=len(z)
    rows=[]
    for name,members in sets.items():
        inside=z.index.isin(members)
        m=int(inside.sum())
        if m<2 or N-m<2: continue
        cor=inter_gene_corr[name] if isinstance(inter_gene_corr,dict) else inter_gene_corr
        df=float(N-2)
        if isinstance(cor,dict): df=min(float(cor.get('df',df)),df);cor=cor['rho']
        if not df > 0: raise ValueError('CAMERA degrees of freedom must be positive')
        rawrho=float(cor)
        if not np.isfinite(rawrho) or rawrho>1 or rawrho < -1/(m-1)-1e-10:
            raise ValueError('Invalid average correlation: '+name)
        rho=max(0.,rawrho)
        a,b=z.to_numpy()[inside],z.to_numpy()[~inside]
        delta=a.mean()-b.mean()
        pooled=((a-a.mean())@(a-a.mean())+(b-b.mean())@(b-b.mean()))/(N-2)
        vif=1+(m-1)*rho
        se=np.sqrt(pooled*(vif/m+1/(N-m)))
        stat=delta/se if se>0 else np.nan
        p=2*(norm.sf(abs(stat)) if np.isinf(df) else t.sf(abs(stat),df))
        rows.append(dict(set=name,n_genes=m,N=N,mean_in=float(a.mean()),mean_out=float(b.mean()),
                         mean_difference=float(delta),rho_input=rawrho,rho=rho,vif=vif,
                         statistic=stat,df=df,p=float(p),direction='Up' if delta>=0 else 'Down'))
    return pd.DataFrame(rows)
