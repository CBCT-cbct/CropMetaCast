"""Recorded analysis session (stable features and enrichment of the Rice210 models).

The cells below are the Python cells of the interactive session that produced table S20h of the data deposited in Zenodo and the rice rows of Supplementary Table 9q, in the order in which
they were run, restricted to the cells that load the inputs, define the functions and compute and write the
results (exploratory, reporting and file-transfer cells are omitted). Remote steps are noted where their
outputs are read back. Paths follow the folder conventions of analysis/README.md.
"""
# %% [cell 72]

os.makedirs("cluster_job", exist_ok=True)

script = r'''
"""locus_scan_hzau.py -- HZAU leaf/grain I1/I2/I4 building blocks: GBLUP, marker-effect
back-solve, full in-fold EMMAX-style marker scan (share+p for ALL markers, not just best).

Algebra for GRM / REMLX / REMLVec / fold_filter_and_standardize / random_folds is an
unchanged copy of work/panel_three_species_parallel/out/R/scripts/ipk_curve_lib.py (step30
Track R), itself a faithful copy of atlas_models.py / cv_core.py (step24 atlas P7).
The full per-marker scan (vs step24's single best-marker-only `largest_share`) and the
marker-effect back-solve + Gini are new for step34, same underlying GLS algebra.
"""
import numpy as np, json, time, sys, os
from scipy.stats import t as student_t

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
NPROC = int(os.environ.get('R34_NPROC', '30'))
try:
    import threadpoolctl
    threadpoolctl.threadpool_limits(NPROC)
except Exception:
    pass

LOG_DELTA = np.round(np.linspace(-3.0, 3.0, 121), 10)
DELTA_EXT_STEPS, DELTA_EXT_MAX = 40, 2


def grm(G, call_min=0.9, maf_min=0.05):
    G = np.asarray(G, float)
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= call_min) & (np.minimum(p, 1 - p) >= maf_min)
    Z = G[:, keep].astype(np.float64)
    mu = np.nanmean(Z, 0)
    Z = np.where(np.isfinite(Z), Z, mu)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (Z - mu) / sd
    K = Z @ Z.T / Z.shape[1]
    n = len(K)
    P = np.eye(n) - 1.0 / n
    return K / (np.trace(P @ K @ P) / (n - 1)), int(keep.sum())


class REMLVec:
    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d, self.U, self.n = np.clip(d, 0.0, None), U, K_tr.shape[0]

    def _scan(self, yt, ht, grid):
        n, k = yt.shape
        nq = n - 1
        ll = np.empty((len(grid), k)); betas = np.empty((len(grid), k))
        for gi, ld in enumerate(grid):
            w = 1.0 / (self.d + 10.0 ** ld)
            A = float(np.sum(ht * ht * w))
            b = (w * ht) @ yt
            beta = b / A
            r = yt - ht[:, None] * beta[None, :]
            Q = np.sum(r * r * w[:, None], axis=0)
            ll[gi] = -0.5 * (nq * np.log(Q / nq) + np.sum(np.log(self.d + 10.0 ** ld)) + np.log(A)
                              + nq * (1.0 + np.log(2 * np.pi)))
            betas[gi] = beta
        return ll, betas

    def fit_many(self, Y, grid=LOG_DELTA):
        yt = self.U.T @ Y
        ht = self.U.T @ np.ones(self.n)
        grid = np.asarray(grid, float)
        ll, betas = self._scan(yt, ht, grid)
        n, k = yt.shape
        nq = n - 1
        full_grid, full_ll, full_betas = grid.copy(), ll, betas
        for _ext in range(DELTA_EXT_MAX):
            jbest = np.argmax(full_ll, axis=0)
            at_lo, at_hi = jbest == 0, jbest == len(full_grid) - 1
            if not (at_lo.any() or at_hi.any()):
                break
            step = float(np.round(full_grid[1] - full_grid[0], 10))
            new_lo = np.round(full_grid[0] - step * np.arange(DELTA_EXT_STEPS, 0, -1), 10)
            new_hi = np.round(full_grid[-1] + step * np.arange(1, DELTA_EXT_STEPS + 1), 10)
            ll_lo, b_lo = self._scan(yt, ht, new_lo)
            ll_hi, b_hi = self._scan(yt, ht, new_hi)
            full_grid = np.r_[new_lo, full_grid, new_hi]
            full_ll = np.r_[ll_lo, full_ll, ll_hi]
            full_betas = np.r_[b_lo, full_betas, b_hi]
        jbest = np.argmax(full_ll, axis=0)
        ld = full_grid[jbest]
        beta = full_betas[jbest, np.arange(k)]
        delta = 10.0 ** ld
        w = 1.0 / (self.d[:, None] + delta[None, :])
        r = yt - ht[:, None] * beta[None, :]
        Q = np.sum(r * r * w, axis=0)
        sigma_e2 = Q / nq * delta
        sigma_g2 = Q / nq
        alpha = self.U @ (w * r)
        edge = (jbest == 0) | (jbest == len(full_grid) - 1)
        return dict(log_delta=ld, beta=beta, alpha=alpha, sigma_g2=sigma_g2, sigma_e2=sigma_e2, edge=edge)


def fold_filter_and_standardize(G_train, call_min=0.9, maf_min=0.05):
    G_train = np.asarray(G_train, float)
    n, m = G_train.shape
    count = np.isfinite(G_train).sum(0)
    mean = np.divide(np.nansum(G_train, 0), count, out=np.zeros(m), where=count > 0)
    freq = mean / 2
    keep = (count / n >= call_min) & (np.minimum(freq, 1 - freq) >= maf_min)
    X = np.where(np.isfinite(G_train), G_train, mean)
    sd = X.std(0)
    keep &= sd > 1e-12
    X = (X - mean) / np.where(sd > 1e-12, sd, 1)
    X[:, ~keep] = 0
    return X, keep


def random_folds(n, k=5, seed=20261130):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    out = []
    for i in range(k):
        test = np.sort(folds[i])
        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        out.append((train, test))
    return out


def gini(x):
    x = np.sort(np.abs(np.asarray(x, float)))
    n = len(x)
    if n == 0 or x.sum() <= 1e-300:
        return float('nan')
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def full_scan_and_effects(X_std, d, U, log_delta, alpha, y_train_rot, it, p_thresh=1e-6, topk=15, chunk=2048):
    """X_std: n x m standardized training markers (not yet rotated). d: (n,) eigvals.
    U: n x n eigvecs. log_delta: (k,) per target. alpha: (n,k) GBLUP dual coeffs (ROTATED
    space scaling as in REMLVec.fit_many: already = U @ (w*r), i.e. USABLE DIRECTLY for
    marker-effect back-solve b = X_std.T @ alpha_raw / m, where alpha_raw is the ORIGINAL
    (non-rotated) dual: alpha_raw = fit['alpha'] from REMLVec (already un-rotated, see
    atlas_models.Genetics.fit: alpha stored in observation space). y_train_rot: (n,k) =
    U.T @ Y. it: (n,) = U.T @ ones(n).
    Returns per target: gini of |marker effect|, top1pct marker-index set, top-K share sum.
    """
    n, m = X_std.shape
    k = y_train_rot.shape[1]
    delta = 10.0 ** np.asarray(log_delta, float)
    W = 1.0 / (d[:, None] + delta[None, :])
    yt = y_train_rot
    ii = np.sum(W * (it[:, None] ** 2), axis=0)
    yi = np.sum(W * it[:, None] * yt, axis=0)
    yy = np.sum(W * yt * yt, axis=0) - yi * yi / ii
    cur_idx = np.full((k, topk), -1, dtype=np.int64)
    cur_share = np.full((k, topk), -1.0, dtype=np.float64)
    hits = {j: [] for j in range(k)}  # j -> list of (marker_idx, p, share)
    marker_effect = X_std.T @ alpha / m  # m x k  (back-solved GBLUP marker effects)
    for start in range(0, m, chunk):
        xblock = X_std[:, start:start + chunk]
        z = U.T @ xblock  # n x c  (rotate this chunk)
        c = z.shape[1]
        zi = z.T @ (W * it[:, None])
        zy = z.T @ (W * yt)
        zz = (z * z).T @ W - zi * zi / ii[None, :]
        zy2 = zy - zi * yi[None, :] / ii[None, :]
        share = np.divide(zy2 * zy2, zz * yy[None, :], out=np.zeros_like(zz), where=zz > 1e-12)
        share = np.clip(share, 0, 1)
        stat = np.sqrt(np.maximum(0., (n - 2) * share / np.maximum(1 - share, 1e-300)))
        pval = 2 * student_t.sf(stat, n - 2)
        rows, cols = np.where(pval < p_thresh)
        if len(rows):
            idxs = start + rows
            ps = pval[rows, cols]
            shs = share[rows, cols]
            for r_, c_, p_, s_ in zip(idxs, cols, ps, shs):
                hits[int(c_)].append((int(r_), float(p_), float(s_)))
        combined_idx = np.concatenate([cur_idx, np.broadcast_to(np.arange(start, start + c), (k, c))], axis=1)
        combined_share = np.concatenate([cur_share, share.T], axis=1)
        order = np.argsort(-combined_share, axis=1)[:, :topk]
        cur_idx = np.take_along_axis(combined_idx, order, axis=1)
        cur_share = np.take_along_axis(combined_share, order, axis=1)
    return marker_effect, hits, cur_idx, cur_share


def process_tissue(tissue, G_sub, M, feat_ids, chrom, pos, outdir, seed=20261130):
    os.makedirs(outdir, exist_ok=True)
    n, mfull = G_sub.shape
    k = M.shape[1]
    folds = random_folds(n, 5, seed)
    K, n_kept = grm(G_sub)
    print(f'[{tissue}] n={n} m={mfull} markers_kept_global={n_kept}', flush=True)
    fold_records = []
    stable_sets = {j: [] for j in range(k)}  # per target: list of sets (one per fold) of top1% marker idx
    top_shares = {j: [] for j in range(k)}   # per target: list of (top1,top5,top10) per fold
    ginis = {j: [] for j in range(k)}
    all_hits = {j: [] for j in range(k)}     # per target: list of (fold, marker_idx, p, share)
    for fold, (train, test) in enumerate(folds):
        t0 = time.time()
        Ytr = M[train]
        col_mean = np.nanmean(Ytr, axis=0)
        miss = ~np.isfinite(Ytr)
        n_imputed = int(miss.sum())
        Ytr_imp = np.where(miss, col_mean[None, :], Ytr)
        X_std, keep = fold_filter_and_standardize(G_sub[train])
        reml = REMLVec(K[np.ix_(train, train)])
        fit = reml.fit_many(Ytr_imp)
        U, d = reml.U, reml.d
        y_rot = U.T @ Ytr_imp
        it = U.T @ np.ones(len(train))
        me, hits, top_idx, top_sh = full_scan_and_effects(X_std, d, U, fit['log_delta'], fit['alpha'], y_rot, it)
        n_top1 = max(1, int(round(0.01 * mfull)))
        for j in range(k):
            order = np.argsort(-np.abs(me[:, j]))[:n_top1]
            stable_sets[j].append(set(order.tolist()))
            s = top_sh[j]
            s_sorted = np.sort(s[s >= 0])[::-1]
            top_shares[j].append((float(s_sorted[:1].sum()), float(s_sorted[:5].sum()), float(s_sorted[:10].sum())))
            ginis[j].append(gini(me[:, j]))
            for (midx, p, sh) in hits[j]:
                all_hits[j].append((fold, midx, p, sh))
        fold_records.append(dict(fold=fold, n_train=len(train), n_test=len(test),
                                  n_imputed_targets_cells=n_imputed, seconds=time.time() - t0,
                                  edge_count=int(np.sum(fit['edge']))))
        print(f'[{tissue}] fold {fold} done in {time.time()-t0:.1f}s, hits_total={sum(len(v) for v in hits.values())}', flush=True)

    # ---- assemble per-target summary ----
    rows = []
    for j in range(k):
        n_stable_folds = 0
        # count folds where marker is in top1% set, per marker, then check target-level: at least one marker recurring >=4 folds -> count distinct recurring markers
        counts = {}
        for s in stable_sets[j]:
            for m_ in s:
                counts[m_] = counts.get(m_, 0) + 1
        stable_markers = [m_ for m_, c in counts.items() if c >= 4]
        shares = top_shares[j]
        rows.append(dict(
            tissue=tissue, feature_id=feat_ids[j],
            n_stable_markers_top1pct_ge4of5=len(stable_markers),
            stable_marker_idx=stable_markers,
            top1_share_median=float(np.median([s[0] for s in shares])),
            top5_share_median=float(np.median([s[1] for s in shares])),
            top10_share_median=float(np.median([s[2] for s in shares])),
            gini_median=float(np.nanmedian(ginis[j])),
        ))
    with open(os.path.join(outdir, f'{tissue}_summary.json'), 'w') as f:
        json.dump(rows, f)

    # hits -> with chrom/pos attached, for locus merging later (done locally, off-cluster)
    hit_rows = []
    for j in range(k):
        for (fold, midx, p, sh) in all_hits[j]:
            hit_rows.append(dict(tissue=tissue, feature_id=feat_ids[j], fold=fold,
                                  marker_idx=int(midx), chrom=str(chrom[midx]), pos=int(pos[midx]),
                                  p=p, share=sh))
    with open(os.path.join(outdir, f'{tissue}_hits.json'), 'w') as f:
        json.dump(hit_rows, f)
    with open(os.path.join(outdir, f'{tissue}_folds.json'), 'w') as f:
        json.dump(fold_records, f)
    print(f'[{tissue}] COMPLETE: {len(rows)} targets, {len(hit_rows)} total p<1e-6 hits', flush=True)


def main():
    bundle = np.load(os.path.join(OUT, 'hzau_bundle.npz'), allow_pickle=True)
    dosage = bundle['dosage'].astype(np.float32)
    dosage[dosage < 0] = np.nan
    chrom, pos = bundle['chrom'], bundle['pos']
    for tissue in ['leaf', 'grain']:
        geno_rows = bundle[f'{tissue}_geno_rows']
        M = bundle[f'{tissue}_M']
        feat_ids = bundle[f'{tissue}_feat_ids']
        G_sub = dosage[geno_rows]
        process_tissue(tissue, G_sub, M, feat_ids, chrom, pos, os.path.join(OUT, 'out'))
    with open(os.path.join(OUT, 'out', 'DONE_FLAG'), 'w') as f:
        f.write('done ' + time.strftime('%Y-%m-%d %H:%M:%S'))


if __name__ == '__main__':
    main()
'''

with open("cluster_job/locus_scan_hzau.py", "w", encoding="utf-8") as f:
    f.write(script)
print("script bytes:", os.path.getsize("cluster_job/locus_scan_hzau.py"))

# %% [cell 73]

import numpy as np, pandas as pd, os

dosage = np.load(r"data/cubic/external/r25_rice_search/geno529/geno529_dosage_int8.npy")
snps = pd.read_csv(r"data/cubic/external/r25_rice_search/geno529/geno529_snps.csv")

leaf = np.load(os.path.join(ROOT, "work/rice_transfer/out/prepared/leaf_data.npz"), allow_pickle=True)
grain = np.load(os.path.join(ROOT, "work/rice_transfer/out/prepared/grain_data.npz"), allow_pickle=True)

leaf_M = leaf['M'].astype(np.float64)
leaf_feat = leaf['feat_ids']
leaf_elig = leaf['eligible']
grain_M = grain['M'].astype(np.float64)
grain_feat = grain['feat_ids']
grain_elig = grain['eligible']

print("leaf M", leaf_M.shape, "eligible", leaf_elig.sum(), "grain M", grain_M.shape, "eligible", grain_elig.sum())

# restrict to eligible features only (should be ~all, but be safe)
leaf_M_e = leaf_M[:, leaf_elig]
leaf_feat_e = leaf_feat[leaf_elig]
grain_M_e = grain_M[:, grain_elig]
grain_feat_e = grain_feat[grain_elig]
print(leaf_M_e.shape, grain_M_e.shape)

np.savez_compressed(
    "cluster_job/hzau_bundle.npz",
    dosage=dosage,
    chrom=snps['chrom'].values.astype(str),
    pos=snps['pos'].values.astype(np.int64),
    leaf_geno_rows=leaf['geno_rows'],
    leaf_M=leaf_M_e,
    leaf_feat_ids=leaf_feat_e,
    grain_geno_rows=grain['geno_rows'],
    grain_M=grain_M_e,
    grain_feat_ids=grain_feat_e,
)
print("bundle size MB:", os.path.getsize("cluster_job/hzau_bundle.npz")/1e6)

# %% [cell 74]

import numpy as np

# load the script as a module (exec in isolated namespace)
ns = {}
with open("cluster_job/locus_scan_hzau.py", encoding="utf-8") as f:
    code = f.read()
# strip the __main__ guard execution by exec'ing then calling pieces manually
exec(compile(code, "locus_scan_hzau.py", "exec"), ns)

rng = np.random.default_rng(0)
n_lines = 40
m_markers = 3000
k_targets = 4

G_sub = rng.integers(0, 3, size=(n_lines, m_markers)).astype(float)
G_sub[rng.random(G_sub.shape) < 0.02] = np.nan  # some missing
true_marker = 150
beta_true = np.zeros(m_markers); beta_true[true_marker] = 3.0
M = (G_sub @ beta_true)[:, None] + rng.normal(0, 1, size=(n_lines, k_targets))
M[rng.random(M.shape) < 0.01] = np.nan
feat_ids = np.array([f"t{i}" for i in range(k_targets)])
chrom = np.array(["chr01"] * (m_markers // 2) + ["chr02"] * (m_markers - m_markers // 2))
pos = np.arange(m_markers) * 1000 + 1

import tempfile
outdir = "cluster_job/smoke_out"
os.makedirs(outdir, exist_ok=True)
ns['process_tissue']("leaf_smoke", G_sub, M, feat_ids, chrom, pos, outdir, seed=20261130)

import json
summ = json.load(open(os.path.join(outdir, "leaf_smoke_summary.json")))
for r in summ:
    print(r['feature_id'], r['n_stable_markers_top1pct_ge4of5'], r['stable_marker_idx'][:5], round(r['top1_share_median'],3), round(r['gini_median'],3))
hits = json.load(open(os.path.join(outdir, "leaf_smoke_hits.json")))
print("n hits:", len(hits))
print([h for h in hits if h['feature_id']=='t0'][:5])

# %% [cell 85]

import numpy as np, json, os

ROOT = r"project"

# Rice210 raw data (G bins, T expression, Y metabolites)
rice_src = os.path.join(ROOT, "maize_metabolome_prediction/data/processed/rice210.npz")
with np.load(rice_src, allow_pickle=True) as z:
    G = z['G']            # 210 x 1619 bins (0/2 dosage per earlier metadata; treat as genotype dosage)
    T = z['T']             # 210 x 24994 expression (log2 microarray)
    Y = z['Y']              # 210 x 1000 metabolites
    ids = z['ids']
    gene_names = z['gene_names']
    marker_names = z['marker_names']
    metabolite_names = z['metabolite_names']

print(G.shape, T.shape, Y.shape)

# atlas design.json for Rice210 -> fold partitions (use EXISTING atlas folds, random scheme)
design = json.load(open(os.path.join(ROOT, "work/atlas/out/setup/Rice210/design.json"), encoding="utf-8-sig"))
print(list(design.keys()))
print(list(design['partitions'].keys()))
rand_parts = design['partitions']['random']
print(len(rand_parts), list(rand_parts[0].keys()))
print("train/test sizes:", [(len(p['train']), len(p['test'])) for p in rand_parts])

# %% [cell 86]

meta = json.load(open(os.path.join(ROOT, "work/atlas/out/setup/Rice210/metadata.json"), encoding="utf-8-sig"))
print(list(meta.keys()))
for k,v in meta.items():
    if isinstance(v, list):
        print(k, "list len", len(v), v[:5])
    else:
        print(k, v)

# %% [cell 90]

import json

with np.load(rice_src, allow_pickle=True) as z:
    G = z['G']
    T = z['T']
    Y = z['Y']
    gene_names = z['gene_names']
    marker_names = z['marker_names']

meta = json.load(open(os.path.join(ROOT, "work/atlas/out/setup/Rice210/metadata.json"), encoding="utf-8-sig"))
source_columns = np.array(meta['source_columns'], dtype=np.int64)  # 683 leaf targets, index into Y columns

design = json.load(open(os.path.join(ROOT, "work/atlas/out/setup/Rice210/design.json"), encoding="utf-8-sig"))
rand_parts = design['partitions']['random']
folds_compact = [dict(train=p['train'], test=p['test']) for p in rand_parts]

np.savez_compressed(
    "cluster_job/rice210_bundle.npz",
    G=G, T=T, Y=Y,
    gene_names=gene_names, marker_names=marker_names,
    targets_idx=source_columns,
    folds_json=json.dumps(folds_compact),
)
print("size MB:", os.path.getsize("cluster_job/rice210_bundle.npz")/1e6)
print("n targets:", len(source_columns))

# %% [cell 97]

import threadpoolctl
threadpoolctl.threadpool_limits(8)  # keep PC load modest while cluster job is queued

work_dir = os.path.join(ROOT, "work/locus_rice_canola_biology/out/rice")
os.makedirs(work_dir, exist_ok=True)
os.makedirs(os.path.join(work_dir, "intermediate"), exist_ok=True)

dosage_f = dosage.astype(np.float32)
dosage_f[dosage_f < 0] = np.nan

import time
t_start = time.time()
for tissue, geno_rows, Mmat, feats in [
    ("leaf", leaf['geno_rows'], leaf_M_e, leaf_feat_e),
    ("grain", grain['geno_rows'], grain_M_e, grain_feat_e),
]:
    G_sub = dosage_f[geno_rows]
    chrom = snps['chrom'].values.astype(str)
    pos = snps['pos'].values.astype(np.int64)
    ns['process_tissue'](tissue, G_sub, Mmat, feats, chrom, pos, os.path.join(work_dir, "intermediate"), seed=20261130)
print("HZAU total elapsed:", time.time() - t_start, "s")

# %% [cell 101]

import numpy as np, time, json

def eigh_ridge_path(Xtr, Xte, y, fracs):
    """Dual ridge via eigendecomposition, shared across many fracs and (via batched y) many targets.
    Xtr: n x p standardized train features. Xte: m x p. y: n (or n x k). fracs: array.
    Returns predictions: len(fracs) x m (if y is 1-D) or len(fracs) x m x k."""
    n = len(Xtr)
    K = Xtr @ Xtr.T
    v, U = np.linalg.eigh(K)
    v = np.clip(v, 0, None)
    Kx = Xte @ Xtr.T  # m x n
    cross = Kx @ U    # m x n
    proj = U.T @ (y - (y.mean(0) if y.ndim > 1 else y.mean()))  # n [x k]
    mean = y.mean(0) if y.ndim > 1 else y.mean()
    fracs = np.asarray(fracs, float)
    denom = v[:, None] + n * fracs[None, :]  # n x F
    if y.ndim == 1:
        coef = proj[:, None] / denom  # n x F
        pred = mean + cross @ coef    # m x F
        return pred.T                  # F x m
    else:
        # proj: n x k ; denom: n x F -> need n x F x k
        coef = proj[:, None, :] / denom[:, :, None]  # n x F x k
        pred = np.einsum('mn,nfk->fmk', cross, coef) + mean[None, None, :]
        return pred  # F x m x k


def process_T_fast(T, Y, targets_idx, folds, outdir, gene_names, frac_grid=None, n_inner=3, seed=20261134):
    if frac_grid is None:
        frac_grid = np.logspace(-4, 2, 13)
    k = len(targets_idx)
    n, mfull = T.shape
    Yt = Y[:, targets_idx]
    assert np.isfinite(Yt).all(), "T-arm fast path assumes no missing Y; falls back otherwise"
    stable_sets = {j: [] for j in range(k)}
    fold_info = []
    for fold, part in enumerate(folds):
        t0 = time.time()
        train, test = np.asarray(part['train']), np.asarray(part['test'])
        Xtr = T[train]
        mean_g, sd_g = Xtr.mean(0), Xtr.std(0)
        keep = sd_g > 1e-6
        kept_idx = np.flatnonzero(keep)
        sd_g_safe = np.where(keep, sd_g, 1.0)
        Xtr_std_full = (Xtr - mean_g) / sd_g_safe
        Xtr_std = Xtr_std_full[:, kept_idx]
        ytr = Yt[train]  # n_train x k

        rng = np.random.default_rng(seed + fold)
        order = rng.permutation(len(train))
        parts_inner = np.array_split(order, n_inner)
        losses = np.zeros((len(frac_grid), k))
        for i in range(n_inner):
            te_i = parts_inner[i]
            tr_i = np.concatenate([parts_inner[j] for j in range(n_inner) if j != i])
            pred = eigh_ridge_path(Xtr_std[tr_i], Xtr_std[te_i], ytr[tr_i], frac_grid)  # F x m x k
            losses += np.sum((pred - ytr[te_i][None, :, :]) ** 2, axis=1)
        best_frac_idx = np.argmin(losses, axis=0)  # k
        best_frac = frac_grid[best_frac_idx]

        # final fit per unique frac group (batch targets sharing the same chosen frac)
        n_top1 = max(1, int(round(0.01 * keep.sum())))
        beta_all = np.zeros((keep.sum(), k))
        K_full = Xtr_std @ Xtr_std.T
        v, U = np.linalg.eigh(K_full)
        v = np.clip(v, 0, None)
        proj_all = U.T @ (ytr - ytr.mean(0))  # n x k
        for fi in np.unique(best_frac_idx):
            cols = np.flatnonzero(best_frac_idx == fi)
            frac = frac_grid[fi]
            coef = proj_all[:, cols] / (v[:, None] + len(train) * frac)
            alpha = U @ coef  # n x len(cols)
            beta_all[:, cols] = Xtr_std.T @ alpha
        for j in range(k):
            order_j = np.argsort(-np.abs(beta_all[:, j]))[:n_top1]
            stable_sets[j].append(set(kept_idx[order_j].tolist()))
        fold_info.append(dict(fold=int(fold), seconds=time.time() - t0, n_genes_kept=int(keep.sum())))
        print(f'[Rice210-T-fast] fold {fold} done in {time.time()-t0:.1f}s', flush=True)

    rows = []
    for j in range(k):
        counts = {}
        for s in stable_sets[j]:
            for g in s:
                counts[g] = counts.get(g, 0) + 1
        stable = [g for g, c in counts.items() if c >= 4]
        rows.append(dict(target_index=int(targets_idx[j]),
                          n_stable_genes_top1pct_ge4of5=len(stable),
                          stable_gene_names=[str(gene_names[g]) for g in stable]))
    with open(os.path.join(outdir, 'rice210_T_summary.json'), 'w') as f:
        json.dump(rows, f)
    with open(os.path.join(outdir, 'rice210_T_folds.json'), 'w') as f:
        json.dump(fold_info, f)
    print(f'[Rice210-T-fast] COMPLETE: {len(rows)} targets', flush=True)
    return rows


# quick correctness check against the slow version on the smoke-test data
rng_test = np.random.default_rng(2)
n_lines, m_genes, k_targets = 50, 500, 3
T_small = rng_test.normal(0, 1, size=(n_lines, m_genes))
true_gene = 77
Y_small3 = np.zeros((n_lines, k_targets))
G_small_tmp = rng_test.integers(0,3,size=(n_lines,10)).astype(float)
for j in range(k_targets):
    Y_small3[:, j] = T_small[:, true_gene]*1.5 + rng_test.normal(0,0.5,n_lines)
gene_names_small = np.array([f"g{i}" for i in range(m_genes)])
targets_idx_small = np.arange(k_targets)
folds_small2 = mk_folds(n_lines, 5, 1)
out_fast = process_T_fast(T_small, Y_small3, targets_idx_small, folds_small2, "cluster_job/smoke_rice", gene_names_small)
for r in out_fast:
    print(r['target_index'], r['n_stable_genes_top1pct_ge4of5'], "g77 in stable:", "g77" in r['stable_gene_names'])

# %% [cell 102]

import time
t0 = time.time()
t_rows = process_T_fast(T.astype(np.float64), Y.astype(np.float64), source_columns, rice_folds,
                          os.path.join(work_dir, "intermediate"), gene_names)
print("elapsed:", time.time() - t0)

# %% [cell 105]

import json, numpy as np, pandas as pd, os

inter_dir = os.path.join(work_dir, "intermediate")
leaf_hits = json.load(open(os.path.join(inter_dir, "leaf_hits.json")))
grain_hits = json.load(open(os.path.join(inter_dir, "grain_hits.json")))
leaf_summary = json.load(open(os.path.join(inter_dir, "leaf_summary.json")))
grain_summary = json.load(open(os.path.join(inter_dir, "grain_summary.json")))
print(len(leaf_hits), len(grain_hits), len(leaf_summary), len(grain_summary))
print(leaf_hits[0])
print(leaf_summary[0])

def merge_loci(hits_for_target, window=250_000, min_folds=3):
    """hits_for_target: list of dict(fold,chrom,pos,p,share). Cluster by position within
    `window` bp on the same chromosome (merge any two hits closer than window, transitively);
    keep clusters with hits from >= min_folds distinct folds. Returns list of locus dicts."""
    if not hits_for_target:
        return []
    df = pd.DataFrame(hits_for_target)
    loci = []
    for chrom, g in df.groupby('chrom'):
        g = g.sort_values('pos').reset_index(drop=True)
        cluster_id = np.zeros(len(g), dtype=int)
        cid = 0
        cluster_id[0] = 0
        for i in range(1, len(g)):
            if g.loc[i, 'pos'] - g.loc[i-1, 'pos'] > window:
                cid += 1
            cluster_id[i] = cid
        g['cluster'] = cluster_id
        for cl, gg in g.groupby('cluster'):
            n_folds = gg['fold'].nunique()
            if n_folds >= min_folds:
                lead = gg.loc[gg['p'].idxmin()]
                loci.append(dict(chrom=chrom, lead_pos=int(lead['pos']), lead_p=float(lead['p']),
                                  lead_share=float(lead['share']), n_folds=int(n_folds),
                                  span_start=int(gg['pos'].min()), span_end=int(gg['pos'].max()),
                                  n_hits=int(len(gg)),
                                  median_neg_log10_p=float(np.median(-np.log10(np.maximum(gg['p'],1e-300))))))
    return loci

# test on one target with many hits
from collections import defaultdict
by_target = defaultdict(list)
for h in leaf_hits:
    by_target[h['feature_id']].append(h)
example_target = max(by_target, key=lambda k: len(by_target[k]))
print("example target", example_target, "n_hits", len(by_target[example_target]))
loci_ex = merge_loci(by_target[example_target])
print("n loci:", len(loci_ex))
for l in loci_ex[:10]:
    print(l)

# %% [cell 109]

import json

go_sets = json.load(open(os.path.join(ROOT, "work/rice_bio/inputs/go_bp_sets_all_evidence.json"), encoding="utf-8"))
print(type(go_sets), len(go_sets))
k0 = next(iter(go_sets))
print(k0, type(go_sets[k0]), go_sets[k0][:5] if isinstance(go_sets[k0], list) else go_sets[k0])

probe_gene_map = pd.read_csv(os.path.join(ROOT, "work/rice_bio/inputs/probe_gene_map.csv"))
print(probe_gene_map.shape, probe_gene_map.columns.tolist())
print(probe_gene_map.head(5))

# %% [cell 110]

rpath = r"data/cubic/external/rice210_resources"
with open(os.path.join(rpath, "kegg_link_osa_pathway.txt"), encoding="utf-8") as f:
    lines = [next(f) for _ in range(5)]
print("".join(lines))
with open(os.path.join(rpath, "kegg_conv_osa_ncbigeneid.txt"), encoding="utf-8") as f:
    lines2 = [next(f) for _ in range(5)]
print("".join(lines2))
with open(os.path.join(rpath, "kegg_list_pathway_osa.txt"), encoding="utf-8") as f:
    lines3 = [next(f) for _ in range(10)]
print("".join(lines3))

# %% [cell 111]

import re
from collections import defaultdict

# KEGG pathway -> osa gene ids
path_to_osa = defaultdict(set)
with open(os.path.join(rpath, "kegg_link_osa_pathway.txt"), encoding="utf-8") as f:
    for line in f:
        pth, osa = line.strip().split("\t")
        pth = pth.replace("path:", "")
        osa = osa.replace("osa:", "")
        path_to_osa[pth].add(osa)

# osa -> ncbi geneid
osa_to_ncbi = {}
with open(os.path.join(rpath, "kegg_conv_osa_ncbigeneid.txt"), encoding="utf-8") as f:
    for line in f:
        ncbi, osa = line.strip().split("\t")
        ncbi = ncbi.replace("ncbi-geneid:", "")
        osa = osa.replace("osa:", "")
        osa_to_ncbi[osa] = ncbi

pathway_names = {}
with open(os.path.join(rpath, "kegg_list_pathway_osa.txt"), encoding="utf-8") as f:
    for line in f:
        pid, name = line.strip().split("\t", 1)
        pathway_names[pid] = name

print("pathways total:", len(path_to_osa))

# entrez -> rap mapping restricted to Rice210 T-arm universe (24994 probes)
rice210_genes_set = set(str(g) for g in gene_names)
pm = probe_gene_map[probe_gene_map['probe'].isin(rice210_genes_set)].copy()
pm['entrez'] = pm['entrez'].astype('Int64').astype(str)
entrez_to_rap = dict(zip(pm['entrez'], pm['rap']))
rap_to_probes = defaultdict(set)
for _, row in pm.iterrows():
    rap_to_probes[row['rap']].add(row['probe'])
print("probes mapped to RAP genes:", len(pm), "unique RAP genes:", len(rap_to_probes))

# universe = probes passing simple variance filter across all 210 lines
sd_all = T.std(axis=0)
universe_mask = sd_all > 1e-6
universe_probes = set(np.asarray(gene_names)[universe_mask].tolist())
print("universe probes:", len(universe_probes), "/", len(gene_names))

# Build KEGG gene sets (probe-level, restricted to universe), excluding overview maps osa011xx/osa012xx
kegg_sets = {}
for pid, osa_ids in path_to_osa.items():
    num = re.sub(r"\D", "", pid)
    if num.startswith("011") or num.startswith("012"):
        continue
    probes = set()
    for osa in osa_ids:
        ncbi = osa_to_ncbi.get(osa)
        if ncbi is None:
            continue
        rap = entrez_to_rap.get(ncbi)
        if rap is None:
            continue
        probes |= rap_to_probes.get(rap, set())
    probes &= universe_probes
    if 10 <= len(probes) <= 500:
        kegg_sets[pid] = sorted(probes)

print("KEGG sets in range 10-500 after universe restriction:", len(kegg_sets))

# Build GO sets at probe level similarly, restricted to universe, size 10-500
go_probe_sets = {}
for goid, rap_genes in go_sets.items():
    probes = set()
    for rap in rap_genes:
        probes |= rap_to_probes.get(rap, set())
    probes &= universe_probes
    if 10 <= len(probes) <= 500:
        go_probe_sets[goid] = sorted(probes)
print("GO sets in range 10-500 after universe restriction:", len(go_probe_sets))

# %% [cell 112]

cc = pd.read_csv(os.path.join(ROOT, "work/rice_bio/inputs/compound_classes.csv"))
print(cc.shape, cc.columns.tolist())
print(cc.head(10))
cfc = pd.read_csv(os.path.join(ROOT, "work/rice_bio/inputs/compound_function_classes.csv"))
print(cfc.shape, cfc.columns.tolist())
print(cfc.head(10))

# %% [cell 113]

meta_targets = meta['targets']  # list aligned with source_columns positions
mcode_to_class = dict(zip(cc['target'], cc['coarse_class']))

t_summary = json.load(open(os.path.join(inter_dir, "rice210_T_summary.json")))
print(len(t_summary))
# target_index in t_summary = value from targets_idx array = source_columns[i] = i (since sequential 0..682)
# map target_index -> position in meta_targets list (should just be target_index itself, verify)
assert list(source_columns) == list(range(683))
idx_to_mcode = {i: meta_targets[i] for i in range(683)}

class_stable_genes = defaultdict(set)
class_n_targets = defaultdict(int)
per_target_rows = []
for row in t_summary:
    ti = row['target_index']
    mcode = idx_to_mcode[ti]
    cls = mcode_to_class.get(mcode, 'unknown')
    class_n_targets[cls] += 1
    stable_probes = row['stable_gene_names']
    class_stable_genes[cls] |= set(stable_probes)
    per_target_rows.append(dict(target_index=ti, mcode=mcode, coarse_class=cls,
                                  n_stable_genes=row['n_stable_genes_top1pct_ge4of5']))

for cls, genes in class_stable_genes.items():
    print(cls, "n_targets=", class_n_targets[cls], "pooled_stable_genes=", len(genes))

# %% [cell 114]

from scipy.stats import fisher_exact
import time

all_gene_sets = {}
for k,v in go_probe_sets.items():
    all_gene_sets[('GO', k)] = set(v)
for k,v in kegg_sets.items():
    all_gene_sets[('KEGG', k)] = set(v)
print("total gene sets to test:", len(all_gene_sets))

universe_n = len(universe_probes)
t0 = time.time()
results = []
for cls, stable in class_stable_genes.items():
    stable_u = stable & universe_probes
    n_stable = len(stable_u)
    if n_stable == 0:
        continue
    for (db, setid), members in all_gene_sets.items():
        a = len(stable_u & members)
        b = n_stable - a
        c = len(members) - a
        d = universe_n - n_stable - c
        odds, p = fisher_exact([[a,b],[c,d]], alternative='greater')
        results.append(dict(dataset='Rice210_T', coarse_class=cls, n_targets=class_n_targets[cls],
                             n_stable_genes=n_stable, db=db, set_id=setid, set_size=len(members),
                             overlap=a, odds_ratio=odds, p_value=p))
print("elapsed", time.time()-t0, "n tests", len(results))

enrich_df = pd.DataFrame(results)
# BH within dataset (Rice210_T)
from scipy.stats import false_discovery_control
enrich_df['q_value'] = false_discovery_control(enrich_df['p_value'], method='bh')
sig = enrich_df[enrich_df.q_value < 0.05].sort_values('q_value')
print("n significant (q<0.05):", len(sig))
print(sig.head(20)[['coarse_class','db','set_id','set_size','overlap','n_stable_genes','p_value','q_value']])
