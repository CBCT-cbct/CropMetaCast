"""family_panel_data.py -- dataset loaders for Track P (read-only access to earlier analyses'
prepared data; never writes into those folders)."""
from __future__ import annotations
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import family_panel_lib as L

R24_SETUP = "work/atlas/out/setup"
R27_PREP = "work/rice_transfer/out/prepared"
HZAU_GENO = "data/cubic/external/r25_rice_search/geno529"
R29_DATA = "work/ipk_canola/out/data"
SEED = 20261130


def _read_json(p):
    with open(p, encoding='utf-8-sig') as f:
        return json.load(f)


def load_cubic_leaf():
    base = os.path.join(R24_SETUP, 'CUBIC_leaf')
    meta = _read_json(os.path.join(base, 'metadata.json'))
    design = _read_json(os.path.join(base, 'design.json'))
    Y = np.load(os.path.join(base, 'Y.npy'))
    X = np.load(os.path.join(base, 'X.npy'))  # T layer: gene expression (390 x 39756), tpm
    K = np.load(os.path.join(base, 'K.npy'))
    grows = _read_json(os.path.join(base, 'genotype_rows.json'))
    Graw = np.load(grows['file'], mmap_mode='r')
    rows = np.asarray(grows['rows'], int)
    G = np.asarray(Graw[rows, :], dtype=np.float32)  # G layer: raw SNP dosage (390 x 90256)
    outer = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in design['partitions']['random']]
    return dict(name='CUBIC_leaf', n=meta['n'], X=X, G=G, K=K, Y=Y, targets=meta['targets'],
                outer_folds=outer, has_T=True, has_G=True)


def load_rice210(n_targets=100, seed=SEED):
    base = os.path.join(R24_SETUP, 'Rice210')
    meta = _read_json(os.path.join(base, 'metadata.json'))
    design = _read_json(os.path.join(base, 'design.json'))
    Y = np.load(os.path.join(base, 'Y.npy'))
    X = np.load(os.path.join(base, 'X.npy'))
    K = np.load(os.path.join(base, 'K.npy'))
    grows = _read_json(os.path.join(base, 'genotype_rows.json'))
    Graw = np.load(grows['file'], mmap_mode='r')
    rows = np.asarray(grows['rows'], int)
    G = np.asarray(Graw[rows, :], dtype=np.float32)
    outer = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in design['partitions']['random']]
    targets = list(meta['targets'])
    if len(targets) > n_targets:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(targets), size=n_targets, replace=False))
        Y = Y[:, sel]
        targets = [targets[i] for i in sel]
    return dict(name='Rice210', n=meta['n'], X=np.asarray(X, dtype=np.float32), G=G, K=K, Y=Y,
                targets=targets, outer_folds=outer, has_T=True, has_G=True)


def load_hzau(tissue, n_features=100, seed=SEED):
    assert tissue in ('leaf', 'grain')
    z = np.load(os.path.join(R27_PREP, f'{tissue}_data.npz'), allow_pickle=True)
    M = np.asarray(z['M'], float)          # (n_lines, n_feat_total)
    geno_rows = np.asarray(z['geno_rows'], int)   # maps M-row -> genotype-panel row (0..528)
    feat_ids = [str(x) for x in z['feat_ids']]
    dosage = np.load(os.path.join(HZAU_GENO, 'geno529_dosage_int8.npy'), mmap_mode='r')
    n_panel = dosage.shape[0]
    # whole-panel eligibility: <=20% missing over the 529-line panel (lines absent from M count as missing), nonzero variance
    n_total_feat = M.shape[1]
    present = np.zeros((n_panel, n_total_feat), bool)
    vals = np.full((n_panel, n_total_feat), np.nan)
    present[geno_rows, :] = np.isfinite(M)
    vals[geno_rows, :] = M
    miss_frac = 1.0 - present.mean(axis=0)
    var_ok = np.nanvar(vals, axis=0) > 1e-8
    eligible = (miss_frac <= 0.20) & var_ok
    elig_idx = np.flatnonzero(eligible)
    rng = np.random.default_rng(seed)
    if len(elig_idx) > n_features:
        elig_idx = np.sort(rng.choice(elig_idx, size=n_features, replace=False))
    # GRM built over the full 529-line panel (more stable), then reindexed to the M-row order via
    # geno_rows so that all downstream code can index K/G directly with M-row positions (0..n_lines).
    Gfull = np.asarray(dosage, dtype=np.float32)
    Gfull = np.where(Gfull < 0, np.nan, Gfull)
    K_full = L.grm(Gfull)
    K_aligned = K_full[np.ix_(geno_rows, geno_rows)]
    G_aligned = Gfull[geno_rows, :]
    targets = [feat_ids[i] for i in elig_idx]
    Yfull = M[:, elig_idx]   # n_lines (M-row count) x n_features
    n_lines = M.shape[0]
    outer = L.random_folds(n_lines, k=5, seed=seed)
    return dict(name=f'HZAU_{tissue}', n=n_lines, X=None, G=G_aligned, K=K_aligned, geno_rows=geno_rows,
                Y=Yfull, targets=targets, outer_folds=outer, has_T=False, has_G=True,
                n_eligible=int(eligible.sum()), n_total_feat=n_total_feat)


def load_staged(name, data_dir):
    """Load a bundle written by family_panel_stage.py: <data_dir>/<name>.npz + <name>.json."""
    meta = _read_json(os.path.join(data_dir, f'{name}.json'))
    z = np.load(os.path.join(data_dir, f'{name}.npz'))
    outer = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in meta['outer_folds']]
    out = dict(name=meta['name'], n=meta['n'], targets=meta['targets'], outer_folds=outer,
               has_T=meta['has_T'], has_G=meta['has_G'], Y=z['Y'])
    out['X'] = z['X'] if 'X' in z.files else None
    out['G'] = z['G'] if 'G' in z.files else None
    out['K'] = z['K'] if 'K' in z.files else None
    if 'geno_rows' in z.files:
        out['geno_rows'] = z['geno_rows']
    return out


def load_ipk_named64(folds_path):
    """folds_path: npz file written by an earlier analysis stage (random_<fold>.npz) OR a directory holding them.
    Requires the earlier analysis stage to have finished; raises FileNotFoundError otherwise."""
    lines = _read_json(os.path.join(R29_DATA, 'lines.json'))
    m_ids = _read_json(os.path.join(R29_DATA, 'M_ids.json'))
    m_classes = _read_json(os.path.join(R29_DATA, 'M_classes.json'))
    M = np.load(os.path.join(R29_DATA, 'M.npy'))
    T = np.load(os.path.join(R29_DATA, 'T_log2.npy'))
    G = np.load(os.path.join(R29_DATA, 'G_maf.npy'))
    named_idx = [i for i, mid in enumerate(m_ids) if mid in m_classes]
    assert len(named_idx) == 64, f'expected 64 named metabolites, found {len(named_idx)}'
    Y = M[:, named_idx]
    targets = [m_ids[i] for i in named_idx]
    K = L.grm(np.where(np.asarray(G) < 0, np.nan, G))
    outer = []
    for fold in range(5):
        fp = os.path.join(folds_path, f'random_{fold}.npz')
        z = np.load(fp)
        # the fold's own train/test row indices are not stored in the npz (only `test`); recover
        # train as complement, consistent with ipk_lib.random_folds(seed=20261129).
        test = np.asarray(z['test'], int)
        all_idx = np.arange(len(lines))
        train = np.sort(np.setdiff1d(all_idx, test))
        outer.append((train, np.sort(test)))
    return dict(name='IPK_canola', n=len(lines), X=np.asarray(T, dtype=np.float32), G=np.asarray(G, dtype=np.float32),
                K=K, Y=Y, targets=targets, outer_folds=outer, has_T=True, has_G=True,
                named_idx=named_idx)
