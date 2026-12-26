"""Recorded analysis session (stable features of the canola T and G models).

The cells below are the Python cells of the interactive session that produced Supplementary Table 9o-s and tables S20c,d of the data deposited in Zenodo, in the order in which
they were run, restricted to the cells that load the inputs, define the functions and compute and write the
results (exploratory, reporting and file-transfer cells are omitted). Remote steps are noted where their
outputs are read back. Paths follow the folder conventions of analysis/README.md.
"""
# %% [cell 42]

import os

locus_root = os.path.join(root, "work", "locus_rice_canola_biology")
out_canola = os.path.join(locus_root, "out", "canola")
for sub in ["tables", "figures", "gates", "scripts", "audit"]:
    os.makedirs(os.path.join(out_canola, sub), exist_ok=True)

print(os.listdir(os.path.join(locus_root, "out")))
print(os.listdir(out_canola))

# %% [cell 94]

import os, sys, json, time, pickle
import numpy as np
import pandas as pd

root = r"project"
ipk = os.path.join(root, "work", "ipk_canola", "out")
ipk_scripts = os.path.join(ipk, "scripts")
if ipk_scripts not in sys.path:
    sys.path.insert(0, ipk_scripts)
import ipk_lib as L29

data_dir = os.path.join(ipk, "data")
G_maf = np.load(os.path.join(data_dir, "G_maf.npy")).astype(float)
T_log2 = np.load(os.path.join(data_dir, "T_log2.npy")).astype(float)
M = np.load(os.path.join(data_dir, "M.npy")).astype(float)
with open(os.path.join(data_dir, "lines.json"), encoding="utf-8") as f:
    lines = json.load(f)
with open(os.path.join(data_dir, "M_ids.json"), encoding="utf-8") as f:
    m_ids = json.load(f)
with open(os.path.join(data_dir, "M_classes.json"), encoding="utf-8") as f:
    m_classes = json.load(f)
with open(os.path.join(data_dir, "G_maf_ids.json"), encoding="utf-8") as f:
    g_ids = json.load(f)
with open(os.path.join(data_dir, "T_ids.json"), encoding="utf-8") as f:
    t_ids = json.load(f)

K = L29.grm(G_maf)
folds = L29.random_folds(len(lines), k=5, seed=20261129)
p_global = np.clip(G_maf.mean(axis=0) / 2.0, 1e-6, 1 - 1e-6)
denom_global = 2.0 * np.sum(p_global * (1 - p_global))

with open("ipk_ckpt/gwas_results.pkl", "rb") as f:
    gwas = pickle.load(f)
print("gwas keys:", list(gwas.keys()))

# locate the downloaded ridge npz files (search workspace since they're under hpc/scp-.../ipk_ckpt/)
found = {}
for dirpath, dirnames, filenames in os.walk("hpc"):
    for fn in filenames:
        if fn.startswith("ridge_fold_") and fn.endswith(".npz"):
            fold_num = int(fn.replace("ridge_fold_", "").replace(".npz", ""))
            found[fold_num] = os.path.join(dirpath, fn)
print("found ridge files:", found)

# %% [cell 95]

ridge_data = {}
for fold, path in found.items():
    z = np.load(path)
    ridge_data[fold] = dict(frac=z['frac'], top_idx=z['top_idx'], top_val=z['top_val'], k_top=int(z['k_top']))
    print(fold, "k_top=", ridge_data[fold]['k_top'], "frac sample:", ridge_data[fold]['frac'][:5])

n_targets = M.shape[1]
n_folds = 5
k_top = ridge_data[0]['k_top']
print("k_top (T arm top1% count):", k_top, "/", T_log2.shape[1])

# Build per-target per-fold top-1% T-arm gene index SETS
T_top1pct_sets = [[None]*n_folds for _ in range(n_targets)]
for f in range(n_folds):
    for j in range(n_targets):
        T_top1pct_sets[j][f] = ridge_data[f]['top_idx'][j]

# frac distribution overall
all_fracs = np.concatenate([ridge_data[f]['frac'] for f in range(n_folds)])
print("frac distribution: min edge count:", (all_fracs <= L29.GRID_FRACTIONS[0]).sum(),
      "max edge count:", (all_fracs >= L29.GRID_FRACTIONS[-1]).sum(), "/", len(all_fracs))

# %% [cell 96]

from collections import Counter

def stable_features(sets_per_target, n_folds=5, min_folds=4):
    """sets_per_target: list over targets of list over folds of index arrays.
    Returns list over targets of (stable_idx_array, counter)."""
    out = []
    for fold_sets in sets_per_target:
        c = Counter()
        for f in range(n_folds):
            c.update(fold_sets[f].tolist())
        stable = np.array(sorted([idx for idx, cnt in c.items() if cnt >= min_folds]), dtype=int)
        out.append((stable, c))
    return out

T_stable = stable_features(T_top1pct_sets)
G_stable = stable_features(gwas['G_top1pct_sets'])

n_stable_T = np.array([len(s) for s, c in T_stable])
n_stable_G = np.array([len(s) for s, c in G_stable])
print("T arm: targets with >=1 stable gene:", (n_stable_T > 0).sum(), "/", n_targets,
      "  median n_stable (incl 0):", np.median(n_stable_T), " max:", n_stable_T.max())
print("G arm: targets with >=1 stable marker:", (n_stable_G > 0).sum(), "/", n_targets,
      "  median n_stable (incl 0):", np.median(n_stable_G), " max:", n_stable_G.max())

print("\nDistribution of n_stable_T:")
print(pd.Series(n_stable_T).value_counts().sort_index())
print("\nDistribution of n_stable_G:")
print(pd.Series(n_stable_G).value_counts().sort_index())

# %% [cell 102]

ripr_setup = os.path.join(root, "work", "atlas_ext", "out", "setup", "Canola_RIPR")
X_ripr = np.load(os.path.join(ripr_setup, "X.npy")).astype(float)
Y_ripr = np.load(os.path.join(ripr_setup, "Y.npy")).astype(float)
with open(os.path.join(ripr_setup, "metadata.json"), encoding="utf-8") as f:
    ripr_meta = json.load(f)
with open(os.path.join(ripr_setup, "design.json"), encoding="utf-8") as f:
    ripr_design = json.load(f)

print("X_ripr", X_ripr.shape, "Y_ripr", Y_ripr.shape, "n=", ripr_meta['n'], "targets=", ripr_meta['targets'])
print("Y ripr missing:", np.isnan(Y_ripr).sum())

ripr_parts = ripr_design['partitions']
print("schemes:", list(ripr_parts.keys()), "n folds random:", len(ripr_parts['random']))
ripr_folds = [(np.array(p['train'], int), np.array(p['test'], int)) for p in ripr_parts['random']]
print("fold sizes:", [(len(tr), len(te)) for tr, te in ripr_folds])

# %% [cell 103]

from collections import OrderedDict

class LevelPrep:
    __slots__ = ("a_full", "b_full")
    def __init__(self, Xa, Xb):
        mean = Xa.mean(axis=0)
        a, b = Xa - mean, Xb - mean
        energy = np.mean(np.sum(a * a, axis=1))
        self.a_full = a / np.sqrt(energy)
        self.b_full = b / np.sqrt(energy)

def eigh_cache_get(cache, key, a_full, mask):
    if key in cache:
        return cache[key]
    if len(cache) >= 300:
        cache.popitem(last=False)
    a = a_full[mask]
    m_ = a.mean(axis=0)
    a = a - m_
    N, p = a.shape
    if p >= N:
        v, U = np.linalg.eigh(a @ a.T); wide = True
    else:
        v, U = np.linalg.eigh(a.T @ a); wide = False
    entry = dict(a=a, v=np.maximum(v, 0), U=U, N=N, wide=wide)
    cache[key] = entry
    return entry

def fast_ridge_fold(T, M, tr, te, fold_idx, seed=20261129, topfrac=0.01):
    inner = L29.inner_folds(tr, k=5, seed=seed, fold_offset=fold_idx)
    levels = inner + [(tr, te)]
    nlev = len(levels)
    grid = L29.GRID_FRACTIONS
    level_prep, level_cols, level_rows = [], [], []
    for a_idx, b_idx in levels:
        st = L29.feature_state(T[a_idx])
        cols = np.flatnonzero(st['keep'])
        if len(cols) == 0:
            cols = np.arange(T.shape[1]); st = dict(mean=np.zeros(T.shape[1]), scale=np.ones(T.shape[1]))
        Xa = L29.feature_matrix(T, a_idx, st, cols)
        Xb = L29.feature_matrix(T, b_idx, st, cols)
        level_prep.append(LevelPrep(Xa, Xb)); level_cols.append(cols); level_rows.append((a_idx, b_idx))
    caches = [OrderedDict() for _ in range(nlev)]
    ntgt = M.shape[1]
    out_frac = np.full(ntgt, np.nan); out_beta = [None]*ntgt
    for j in range(ntgt):
        y = M[:, j]
        loss = np.zeros(len(grid)); count = 0
        for li in range(nlev - 1):
            a_idx, b_idx = level_rows[li]
            ya, yb = y[a_idx], y[b_idx]
            ma, mb = np.isfinite(ya), np.isfinite(yb)
            if ma.sum() < 3 or not mb.any():
                raise ValueError('insufficient inner labels')
            prep = level_prep[li]
            dec = eigh_cache_get(caches[li], ma.tobytes(), prep.a_full, ma)
            yv = ya[ma] - float(np.mean(ya[ma]))
            if dec['wide']:
                proj = dec['U'].T @ yv
                cross = (prep.b_full @ dec['a'].T) @ dec['U']
            else:
                proj = dec['U'].T @ (dec['a'].T @ yv)
                cross = prep.b_full @ (dec['a'] @ dec['U'])
            denom = dec['v'][:, None] + dec['N'] * grid[None, :]
            P = (float(np.mean(ya[ma])) + cross @ (proj[:, None] / denom)).T
            loss += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
            count += int(mb.sum())
        j_best = int(np.argmin(loss)); frac = float(grid[j_best])
        a_idx, b_idx = level_rows[-1]
        ya = y[a_idx]; ma = np.isfinite(ya)
        prep = level_prep[-1]
        dec = eigh_cache_get(caches[-1], ma.tobytes(), prep.a_full, ma)
        yv = ya[ma] - float(np.mean(ya[ma]))
        if dec['wide']:
            proj = dec['U'].T @ yv
            dual_alpha = dec['U'] @ (proj / (dec['v'] + dec['N'] * frac))
            beta_scaled = dec['a'].T @ dual_alpha
        else:
            proj = dec['U'].T @ (dec['a'].T @ yv)
            dual_alpha = proj / (dec['v'] + dec['N'] * frac)
            beta_scaled = dec['a'] @ (dec['U'] @ dual_alpha)
        full_beta = np.zeros(T.shape[1]); full_beta[level_cols[-1]] = beta_scaled
        out_frac[j] = frac; out_beta[j] = full_beta
    return out_frac, out_beta

t0 = time.time()
ripr_ridge = {}
for f, (tr, te) in enumerate(ripr_folds):
    fracs, betas = fast_ridge_fold(X_ripr, Y_ripr, tr, te, f)
    ripr_ridge[f] = (fracs, betas)
    print(f"fold {f} done at {time.time()-t0:.1f}s, frac sample: {fracs[:5]}")
print("TOTAL:", time.time() - t0)

# %% [cell 104]

ripr_gene_names = ripr_meta['gene_names']
ripr_top1pct_k = max(1, int(round(0.01 * X_ripr.shape[1])))
print("RIPR top1% k:", ripr_top1pct_k, "/", X_ripr.shape[1])

ripr_top1pct_sets = [[None]*5 for _ in range(14)]
for f in range(5):
    fracs, betas = ripr_ridge[f]
    for j in range(14):
        order = np.argsort(-np.abs(betas[j]))[:ripr_top1pct_k]
        ripr_top1pct_sets[j][f] = order

ripr_stable = stable_features(ripr_top1pct_sets, n_folds=5, min_folds=4)
n_stable_ripr = np.array([len(s) for s, c in ripr_stable])
print("RIPR stable counts per target:", n_stable_ripr)

# Compound names for RIPR targets
ripr_compounds = ripr_meta['compounds']
print(list(zip(ripr_meta['targets'], ripr_compounds)))

# ---- Build I1 summary table ----
rows = []
for j in range(n_targets):
    rows.append(dict(dataset="IPK", arm="T", target=m_ids[j], chemical_class=m_classes.get(m_ids[j], np.nan),
                      n_candidates_per_fold=k_top, n_stable=int(n_stable_T[j])))
    rows.append(dict(dataset="IPK", arm="G", target=m_ids[j], chemical_class=m_classes.get(m_ids[j], np.nan),
                      n_candidates_per_fold=TOP1PCT_G if 'TOP1PCT_G' in dir() else 125, n_stable=int(n_stable_G[j])))
for j in range(14):
    rows.append(dict(dataset="RIPR", arm="T", target=ripr_compounds[j], chemical_class="glucosinolate",
                      n_candidates_per_fold=ripr_top1pct_k, n_stable=int(n_stable_ripr[j])))

i1_summary = pd.DataFrame(rows)
print(i1_summary.shape)
print(i1_summary.head(10))

# %% [cell 105]

classes = ["amino_acid", "carbohydrate", "organic_acid", "phenylpropanoid", "other"]
class_targets = {c: [j for j in range(n_targets) if m_classes.get(m_ids[j]) == c] for c in classes}
print({c: len(v) for c, v in class_targets.items()})

def recurrent_in_class(stable_list, targets_j, top_n=10):
    """stable_list: list over ALL targets of (stable_idx_array, counter). targets_j: indices for this class."""
    rec = Counter()
    for j in targets_j:
        for idx in stable_list[j][0]:
            rec[idx] += 1
    return rec.most_common(top_n)

recurrent_rows = []
for c in classes:
    tj = class_targets[c]
    if not tj:
        continue
    recT = recurrent_in_class(T_stable, tj)
    recG = recurrent_in_class(G_stable, tj)
    for idx, cnt in recT:
        if cnt >= 2:
            recurrent_rows.append(dict(dataset="IPK", arm="T", chemical_class=c, n_targets_in_class=len(tj),
                                        feature_id=t_ids[idx], feature_index=int(idx), n_targets_stable_in=cnt))
    for idx, cnt in recG:
        if cnt >= 2:
            recurrent_rows.append(dict(dataset="IPK", arm="G", chemical_class=c, n_targets_in_class=len(tj),
                                        feature_id=g_ids[idx], feature_index=int(idx), n_targets_stable_in=cnt))

recurrent_df = pd.DataFrame(recurrent_rows).sort_values(["chemical_class", "arm", "n_targets_stable_in"], ascending=[True, True, False])
print(recurrent_df.shape)
print(recurrent_df.to_string())
