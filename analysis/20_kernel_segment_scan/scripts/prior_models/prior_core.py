"""step16, track prior GBLUP: PlantCaduceus zero-shot prior for kernel two-kernel REML GBLUP (numpy only).

Label-free parts (marker standardisation, PlantCAD window weights, prior sets, circular-shift nulls, kernels) and the
fitting routine shared by prior_models_gate.py (baseline) and prior_models_run.py (prior arms). Fixed protocol: protocol_prior_models_prior_gblup.md/json.
"""
import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R = Path(r'maize_project/reports')
R8K = R / 'step8_20261023' / 'kernel' / 'setup'
K8S = R / 'step8_20261023' / 'kernel' / 'scripts'
GRID = Path(r'data/cubic/geno/cubic_grid20kb.npz')
LIFT = R / 'step7_20261021' / 'setup' / 'marker_liftover.csv'
EXT = Path(r'data/cubic/external/step16/plantcad')
PCAD = EXT / 'Maize_Hapmap3_Exclude_TE_PlantCAD_Zero_Shot_Scores.tsv'
KDIR = EXT / 'kernels'
BUNDLE = EXT / 'prior_models_bundle.npz'

sys.path.insert(0, str(HERE))
import prior_gblup as pg  # noqa: E402  (step14 module, sha256 3fb071e7...)

TAU = 0.6772802784188465
TARGETS = ['Sucrose', 'Raffinose', 'Oleic acid', 'Linoleic acid', 'Palmitic acid', 'log2(Oleic/Linoleic)',
           'Lysine', 'Methionine', 'AA_index']
R14_TARGETS = ['Lysine', 'Methionine', 'AA_index', 'Oleic acid', 'log2(Oleic/Linoleic)', 'Sucrose', 'Raffinose']
SCHEMES = ('random', 'genetic')
DEFS = ('P1', 'P2')                       # P1 = top-10% marker set; P2 = continuous-weight kernel
W_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
W_EXT = (0.95, 1.0)                       # evaluated only when REML selects the base-grid upper edge 0.9
WIN = 10_000                              # +/- bp around each grid marker (B73 v5)
TOP_Q = 0.99                              # genome-wide quantile of |PlantCAD| defining 'most constrained 1%'
TOP_FRAC = 0.10                           # P1 size as a fraction of the standardised markers
N_NULL = 100
SEED = 20261104
SHIFT_LO, SHIFT_HI = 0.05, 0.95           # circular-shift offsets drawn uniformly in [0.05 m_c, 0.95 m_c]


def slug(t):
    return {'log2(Oleic/Linoleic)': 'ratio_OL', 'Oleic acid': 'Oleic', 'Linoleic acid': 'Linoleic',
            'Palmitic acid': 'Palmitic'}.get(t, t)


def sha256f(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for ch in iter(lambda: fh.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


# ----------------------------------------------------------------------------- kernel cohort data (step8)
def load_kernel_inputs():
    d8 = {k: v for k, v in np.load(R8K / 'kernel_data.npz', allow_pickle=True).items()}
    grm8 = np.load(R8K / 'grm_kernel.npy').astype(np.float64)
    parts = {s: json.load(open(R8K / f'partitions_kernel_{s}.json', encoding='utf-8')) for s in SCHEMES}
    ids = d8['ids'].astype(str)
    assert all(parts[s]['ids'] == ids.tolist() for s in parts)
    return d8, grm8, parts, ids


def fold_data(kl, d8, grm8, target, scheme, f_):
    """Identical to run_r14.fold_data: genetic scheme drops training lines with max GRM to any test line > TAU;
    training labels use the post-filter rows, test labels the pre-filter training rows (step8 convention)."""
    tr0 = np.array(f_['train']); te = np.array(f_['test'])
    tr = tr0
    if scheme == 'genetic':
        tr = tr0[grm8[np.ix_(tr0, te)].max(axis=1) <= TAU]
    ytr = kl.labels(d8, [target], tr, te, scale='L1')[0][:, 0]
    yte = kl.labels(d8, [target], tr0, te, scale='L1')[1][:, 0]
    a, b = np.isfinite(ytr), np.isfinite(yte)
    return tr[a], ytr[a], te[b], yte[b]


# ----------------------------------------------------------------------------- markers (step14 convention)
def build_markers(ids):
    """MAF >= 0.05 on the kernel lines; columns standardised with all-line mean/sd (label-free), as
    prior_gblup.std_markers but chunked. Returns float32 Z, float64 Kz = Z Z'/m, kept column indices, names, chrom_pos (v3)."""
    z = np.load(GRID, allow_pickle=True)
    gid = z['ids'].astype(str)
    pos = {g: i for i, g in enumerate(gid)}
    rows = np.array([pos[i] for i in ids])
    G = z['G'][rows]
    p = G.astype(np.float64).mean(0) / 2.0
    keep = np.where(np.minimum(p, 1.0 - p) >= 0.05)[0]
    Z = np.empty((G.shape[0], keep.size), dtype=np.float32)
    Kz = np.zeros((G.shape[0], G.shape[0]))
    for j0 in range(0, keep.size, 10000):
        X = G[:, keep[j0:j0 + 10000]].astype(np.float64)
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-12] = 1.0
        X = (X - mu) / sd
        Kz += X @ X.T
        Z[:, j0:j0 + 10000] = X.astype(np.float32)
    Kz /= keep.size
    names = z['marker_names'].astype(str)
    cp = z['chrom_pos']
    a2_freq = p   # frequency of the dosage allele (hmp second allele) on the kernel lines
    return Z, Kz, keep, names, cp, a2_freq


# ----------------------------------------------------------------------------- PlantCAD window weights
def read_plantcad(path=PCAD):
    import pandas as pd
    pc = pd.read_csv(path, sep='\t', dtype={'CHR': 'category', 'POS': np.int64, 'REF': 'category', 'ALT': 'category',
                                            'MAF': np.float32, 'PlantCAD': np.float64})
    pc['CHR'] = pc.CHR.cat.rename_categories([str(c) for c in pc.CHR.cat.categories])
    return pc


def window_weights(pc, lift):
    """Per grid marker (all 90,256): exact v5 match; n_win = scored SNPs within +/-WIN; constraint u = -PlantCAD
    (ALT vs B73-REF log-likelihood ratio, sign flipped so that larger = more constrained); k_top = window SNPs in the
    genome-wide top 1% of u (the 1% most negative PlantCAD scores), s_top = sum of u over those, maxc = max u in the
    window (tie-break only). k_abs = window SNPs in the top 1% of |PlantCAD| (descriptive comparison only).
    Unmapped markers get zeros."""
    import pandas as pd
    chroms = [str(c) for c in range(1, 11)]
    pc = pc[pc.CHR.isin(chroms)]
    u_all = -pc.PlantCAD.to_numpy()
    t99 = float(np.quantile(u_all, TOP_Q))
    t99_abs = float(np.quantile(np.abs(u_all), TOP_Q))
    M = len(lift)
    out = dict(exact=np.zeros(M, bool), n_win=np.zeros(M, np.int64), k_top=np.zeros(M, np.int64),
               s_top=np.zeros(M), maxc=np.zeros(M), k_abs=np.zeros(M, np.int64), ex_ref=np.full(M, '', object),
               ex_alt=np.full(M, '', object), ex_score=np.full(M, np.nan), ex_maf=np.full(M, np.nan),
               ex_dup=np.zeros(M, np.int64))
    mapped = (lift.status.to_numpy() == 'mapped')
    cv5 = lift.chrom_v5.astype(str).str.replace(r'\.0$', '', regex=True).to_numpy()
    pv5 = lift.pos_v5.to_numpy()
    for c in chroms:
        sub = pc[pc.CHR == c]
        o = np.argsort(sub.POS.to_numpy(), kind='stable')
        P = sub.POS.to_numpy()[o]
        S = sub.PlantCAD.to_numpy()[o]
        U = -S
        REF = sub.REF.astype(str).to_numpy()[o]; ALT = sub.ALT.astype(str).to_numpy()[o]
        MAF = sub.MAF.to_numpy()[o]
        top = U >= t99
        ct = np.r_[0, np.cumsum(top)]
        cs = np.r_[0.0, np.cumsum(np.where(top, U, 0.0))]
        ca = np.r_[0, np.cumsum(np.abs(S) >= t99_abs)]
        j = np.flatnonzero(mapped & (cv5 == c))
        x = pv5[j].astype(np.int64)
        lo = np.searchsorted(P, x - WIN, 'left'); hi = np.searchsorted(P, x + WIN, 'right')
        out['n_win'][j] = hi - lo
        out['k_top'][j] = ct[hi] - ct[lo]
        out['s_top'][j] = cs[hi] - cs[lo]
        out['k_abs'][j] = ca[hi] - ca[lo]
        out['maxc'][j] = [U[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi)]
        e0 = np.searchsorted(P, x, 'left'); e1 = np.searchsorted(P, x, 'right')
        hit = e1 > e0
        jj, ee = j[hit], e0[hit]
        out['exact'][jj] = True
        out['ex_ref'][jj] = REF[ee]; out['ex_alt'][jj] = ALT[ee]
        out['ex_score'][jj] = S[ee]; out['ex_maf'][jj] = MAF[ee]
        out['ex_dup'][jj] = (e1 - e0)[hit]
    return out, dict(u_q99=t99, abs_q99=t99_abs), int(len(pc))


def prior_sets(k_top, s_top, maxc):
    """Inputs restricted to the standardised (MAF >= 0.05) markers. P1: top TOP_FRAC by k_top, ties by s_top, maxc,
    then column index. P2: continuous weights v = k_top."""
    m = k_top.size
    n1 = int(round(TOP_FRAC * m))
    order = np.lexsort((np.arange(m), -maxc, -s_top, -k_top))
    ind = np.zeros(m, bool); ind[order[:n1]] = True
    v = k_top.astype(np.float64)
    return ind, v


# ----------------------------------------------------------------------------- circular-shift nulls
def chrom_segments(chrom_of_col):
    segs = []
    for c in np.unique(chrom_of_col):
        idx = np.flatnonzero(chrom_of_col == c)
        assert np.all(np.diff(idx) == 1), 'columns of a chromosome must be contiguous'
        segs.append((int(c), idx[0], idx[-1] + 1))
    return segs


def shift_offsets(segs, n_null=N_NULL, seed=SEED):
    rng = np.random.default_rng(seed)
    offs = np.zeros((n_null + 1, len(segs)), dtype=np.int64)          # row 0 = real prior (no shift)
    for r in range(1, n_null + 1):
        for i, (_, a, b) in enumerate(segs):
            m_c = b - a
            offs[r, i] = rng.integers(int(np.ceil(SHIFT_LO * m_c)), int(np.floor(SHIFT_HI * m_c)) + 1)
    return offs


def shifted(vec, segs, offs_row):
    out = vec.copy()
    for i, (_, a, b) in enumerate(segs):
        out[a:b] = np.roll(vec[a:b], int(offs_row[i]))
    return out


# ----------------------------------------------------------------------------- kernels
def subset_kernel(Z, cols, chunk=6000):
    K = np.zeros((Z.shape[0], Z.shape[0]))
    for j0 in range(0, cols.size, chunk):
        X = Z[:, cols[j0:j0 + chunk]].astype(np.float64)
        K += X @ X.T
    return K / cols.size


def weighted_kernel(Z, v, chunk=6000):
    nz = np.flatnonzero(v > 0)
    K = np.zeros((Z.shape[0], Z.shape[0]))
    for j0 in range(0, nz.size, chunk):
        c = nz[j0:j0 + chunk]
        X = Z[:, c].astype(np.float64)
        K += (X * v[c]) @ X.T
    return K / float(v[nz].sum())


def kernel_pairs(Kz, M, kern):
    """From a stored kernel file: P1 -> (K_rest, K_prior, w0); P2 -> (K_all, K_v, 0)."""
    Kp, mS = kern['Kp'], int(kern['mS'])
    Kr = (Kz * M - Kp * mS) / (M - mS)
    return {'P1': (Kr, Kp, mS / M), 'P2': (Kz, kern['Kv'], 0.0)}


# ----------------------------------------------------------------------------- fitting
def fit_two_kernel(KA, KB, w0, members, w_grid=W_GRID, w_ext=W_EXT):
    """members: list of (target, trk, ytr, tek, yte) sharing identical trk. K_w = (1-w) KA + w KB.
    w on sorted({w0} U w_grid) by REML (pg.EigenREML, delta profiled on pg.LOG_DELTA); a target whose best w is the
    base-grid upper edge max(w_grid) is re-selected over the grid extended by w_ext. Returns dict target -> result."""
    trk = members[0][1]
    base = sorted(set([float(w0)] + [float(x) for x in w_grid]))
    fits = {m[0]: {} for m in members}

    def eval_w(w):
        Kw = (1.0 - w) * KA + w * KB
        eg = pg.EigenREML(Kw[np.ix_(trk, trk)])
        for (t, _, ytr, _, _) in members:
            fits[t][w] = eg.reml(ytr)

    for w in base:
        eval_w(w)
    best = {t: max(base, key=lambda w: fits[t][w]['loglik']) for t in fits}
    if any(np.isclose(best[t], max(w_grid)) for t in fits):
        for w in w_ext:
            eval_w(w)
    res = {}
    for (t, _, ytr, tek, yte) in members:
        grid_t = base + list(w_ext) if np.isclose(best[t], max(w_grid)) else base
        w = max(grid_t, key=lambda x: fits[t][x]['loglik'])
        f = fits[t][w]
        Kw = (1.0 - w) * KA + w * KB
        pred = f['beta'] + Kw[np.ix_(tek, trk)] @ f['alpha']
        wb = best[t]; fb = fits[t][wb]
        pred_b = pred if wb == w else fb['beta'] + ((1.0 - wb) * KA + wb * KB)[np.ix_(tek, trk)] @ fb['alpha']
        res[t] = dict(pred=pred, w=float(w), delta=float(f['delta']), h2=float(f['h2']), loglik=float(f['loglik']),
                      loglik_w0=float(fits[t][float(w0)]['loglik']), delta_edge=bool(f['edge']),
                      w_base_edge=bool(np.isclose(best[t], max(w_grid))), w_final_edge=bool(np.isclose(w, 1.0)),
                      n_grid=len(grid_t), w0=float(w0), w_base_best=float(wb), pred_base_grid=pred_b,
                      grid_w=np.array(grid_t, float), grid_loglik=np.array([fits[t][x]['loglik'] for x in grid_t]))
    return res


def group_by_rows(fold_items):
    groups = {}
    for it in fold_items:
        groups.setdefault(it[1].tobytes(), []).append(it)
    return list(groups.values())
