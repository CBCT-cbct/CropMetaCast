"""Stage 1, lane step 1: effective number of chromosome segments M_e per training dataset.

M_e = 1 / var(off-diagonal elements of K / mean(diag K)), where K is the genomic relationship matrix used by that
dataset's production G predictions and REML h2 (h2_from_fit scales sigma_g2 by mean(diag K), so dividing K by its mean
diagonal puts M_e on the same scale as h2). Runs inside the container (lane_exec expectation), /work = tasks/expectation.
Also counts observed lines per IPK metabolite (N for E_D). No phenotype-based model is fitted here."""
import json, os, sys, time, hashlib
import numpy as np

IN = '/work/inputs'
OUT = '/work/res'
os.makedirs(OUT, exist_ok=True)


def grm_segment(G):
    """Byte-for-byte logic of cv_core.grm (VanRaden, call >= 0.9, MAF >= 0.05, standardised markers, Gower-scaled)."""
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= 0.9) & (np.minimum(p, 1 - p) >= 0.05)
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


def grm_vanraden1(G):
    """ipk_lib.grm (VanRaden method 1, unstandardised) -- the K behind IPK's GBLUP predictions (record only)."""
    G = np.asarray(G, float)
    p = np.clip(G.mean(axis=0) / 2.0, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    return (Z @ Z.T) / (2.0 * np.sum(p * (1 - p)))


def me_stats(K):
    K = np.asarray(K, np.float64)
    n = len(K)
    d = np.diag(K)
    P = np.eye(n) - 1.0 / n
    gower = float(np.trace(P @ K @ P) / (n - 1))
    iu = np.triu_indices(n, 1)
    off = (K / d.mean())[iu]
    off_g = (K / gower)[iu]
    return dict(n=n, mean_diag=float(d.mean()), gower_factor=gower, mean_offdiag_scaled=float(off.mean()),
                var_offdiag_scaled=float(off.var()), M_e=float(1.0 / off.var()),
                M_e_gower_scaled=float(1.0 / off_g.var()), symmetric_maxdiff=float(np.max(np.abs(K - K.T))))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


t0 = time.time()
res = {}
# atlas / atlas_ext production K matrices (as used by the atlas G arm and P1 h2)
for ds in ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'Rice210', 'AMP_kernel']:
    p = f'{IN}/K_{ds}.npy'
    K = np.load(p)
    r = me_stats(K)
    r.update(K_source=('atlas/out/setup/%s/K.npy' % ds) if ds != 'AMP_kernel' else 'atlas_ext/out/setup/AMP_kernel/K.npy',
             K_sha256=sha(p), K_dtype=str(K.dtype), construction='production K of the atlas run (atlas_prepare_data / atlas_ext_prepare)')
    res[ds] = r

# HZAU: segment grm on geno529 for the lines of each tissue (R atlas definition)
G = np.load(f'{IN}/geno529_dosage_int8.npy').astype(np.float64)
bad = ~np.isin(G, [0.0, 1.0, 2.0])
G[bad] = np.nan
import csv
for tis in ['leaf', 'grain']:
    rows = [int(r['geno_row']) for r in csv.DictReader(open(f'{IN}/hzau_{tis}_lines.csv'))]
    K, nk = grm_segment(G[rows])
    r = me_stats(K)
    r.update(K_source='segment grm on tasks/transfer/data/geno529_dosage_int8.npy rows of hzau_%s_lines.csv' % tis,
             markers_kept=nk, genotype_cells_set_missing=int(bad[rows].sum()), construction='cv_core.grm (R atlas definition)')
    res[f'HZAU_{tis}'] = r

# IPK: segment grm on the MAF-filtered array SNPs (R atlas definition); VanRaden-1 recorded too
Gi = np.load(f'{IN}/ipk_G_maf.npy').astype(np.float64)
K, nk = grm_segment(Gi)
r = me_stats(K)
r.update(K_source='segment grm on tasks/ipk/data/G_maf.npy (477 lines)', markers_kept=nk, construction='cv_core.grm (R atlas definition)')
r['vanraden1_record'] = me_stats(grm_vanraden1(Gi))
res['IPK'] = r
M = np.load(f'{IN}/ipk_M.npy')
lines = json.load(open(f'{IN}/ipk_lines.json'))
ids = json.load(open(f'{IN}/ipk_M_ids.json'))
res['IPK']['N_per_metabolite_by_column'] = [int(np.isfinite(M[:, j]).sum()) for j in range(M.shape[1])]
res['IPK']['M_ids'] = ids
res['IPK']['n_lines_json'] = len(lines)
res['IPK']['M_shape'] = list(M.shape)

out = dict(created_unix=time.time(), seconds=time.time() - t0,
           definition='M_e = 1/var(offdiag(K/mean(diag K))); var with ddof=0 over i<j pairs; M_e_gower_scaled uses K/Gower factor instead',
           datasets=res)
json.dump(out, open(f'{OUT}/expectation_me.json', 'w'), indent=1)
print(json.dumps({k: dict(n=v['n'], M_e=round(v['M_e'], 2), Me_g=round(v['M_e_gower_scaled'], 2), mean_diag=round(v['mean_diag'], 4),
                          gower=round(v['gower_factor'], 4)) for k, v in res.items()}, indent=0))
