
"""segment_bootstrap_rice210.py -- bootstrap stable-gene definition
for Rice210 T arm (B=200 Ward-50 cluster bootstrap per outer fold), for direct
comparability with maize (an earlier analysis used the same B_STAB=200 Ward-50 cluster
bootstrap, top-200 selection frequency f and sign-consistency c). Requested by the
2026-11-13 so rice is comparable with maize on this definition, alongside
a simpler top-1%-in->=4-of-5-folds definition (already computed separately).
"""
import numpy as np, json, time, sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
NPROC = int(os.environ.get('R34_NPROC', '20'))
try:
    import threadpoolctl
    threadpoolctl.threadpool_limits(NPROC)
except Exception:
    pass


def eigh_ridge_path(Xtr, Xte, y, fracs):
    n = len(Xtr)
    K = Xtr @ Xtr.T
    v, U = np.linalg.eigh(K)
    v = np.clip(v, 0, None)
    Kx = Xte @ Xtr.T
    cross = Kx @ U
    mean = y.mean(0) if y.ndim > 1 else y.mean()
    proj = U.T @ (y - mean)
    fracs = np.asarray(fracs, float)
    denom = v[:, None] + n * fracs[None, :]
    if y.ndim == 1:
        coef = proj[:, None] / denom
        pred = mean + cross @ coef
        return pred.T
    else:
        coef = proj[:, None, :] / denom[:, :, None]
        pred = np.einsum('mn,nfk->fmk', cross, coef) + mean[None, None, :]
        return pred


def process_T_step17_bootstrap(T, Y, targets_idx, folds, gene_names, ward_labels, frac_grid=None,
                                  n_inner=3, seed=20261134, B=200, top_n=200):
    if frac_grid is None:
        frac_grid = np.logspace(-4, 2, 13)
    k = len(targets_idx)
    n, mfull = T.shape
    Yt = Y[:, targets_idx]
    fold_f, fold_c, fold_sign, fold_kept_idx = [], [], [], []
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
        ytr = Yt[train]

        rng = np.random.default_rng(seed + fold)
        order = rng.permutation(len(train))
        parts_inner = np.array_split(order, n_inner)
        losses = np.zeros((len(frac_grid), k))
        for i in range(n_inner):
            te_i = parts_inner[i]
            tr_i = np.concatenate([parts_inner[j] for j in range(n_inner) if j != i])
            pred = eigh_ridge_path(Xtr_std[tr_i], Xtr_std[te_i], ytr[tr_i], frac_grid)
            losses += np.sum((pred - ytr[te_i][None, :, :]) ** 2, axis=1)
        best_frac_idx = np.argmin(losses, axis=0)

        K_full = Xtr_std @ Xtr_std.T
        v, U = np.linalg.eigh(K_full)
        v = np.clip(v, 0, None)
        proj_all = U.T @ (ytr - ytr.mean(0))
        beta_point = np.zeros((len(kept_idx), k))
        for fi in np.unique(best_frac_idx):
            cols = np.flatnonzero(best_frac_idx == fi)
            frac = frac_grid[fi]
            coef = proj_all[:, cols] / (v[:, None] + len(train) * frac)
            alpha = U @ coef
            beta_point[:, cols] = Xtr_std.T @ alpha
        sign_point = np.sign(beta_point)

        train_clusters = ward_labels[train]
        uniq_clusters = np.unique(train_clusters)
        n_draw = len(uniq_clusters)
        rng_b = np.random.default_rng(seed + 1000 * fold)
        f_count = np.zeros((len(kept_idx), k))
        c_count = np.zeros((len(kept_idx), k))
        for b in range(B):
            draws = rng_b.choice(uniq_clusters, size=n_draw, replace=True)
            vals, cnts = np.unique(draws, return_counts=True)
            cluster_weight = dict(zip(vals.tolist(), cnts.tolist()))
            weight = np.array([cluster_weight.get(c_, 0) for c_ in train_clusters])
            rep_idx = np.repeat(np.arange(len(train)), weight)
            if len(rep_idx) < 5:
                continue
            Xb = Xtr_std[rep_idx]
            yb = ytr[rep_idx]
            Kb = Xb @ Xb.T
            vb, Ub = np.linalg.eigh(Kb)
            vb = np.clip(vb, 0, None)
            projb = Ub.T @ (yb - yb.mean(0))
            beta_b = np.zeros((len(kept_idx), k))
            for fi in np.unique(best_frac_idx):
                cols = np.flatnonzero(best_frac_idx == fi)
                frac = frac_grid[fi]
                coefb = projb[:, cols] / (vb[:, None] + len(rep_idx) * frac)
                alphab = Ub @ coefb
                beta_b[:, cols] = Xb.T @ alphab
            order_top_b = np.argsort(-np.abs(beta_b), axis=0)[:top_n, :]
            top_mask_b = np.zeros((len(kept_idx), k), dtype=bool)
            for j in range(k):
                top_mask_b[order_top_b[:, j], j] = True
            f_count += top_mask_b
            c_count += (np.sign(beta_b) == sign_point)
            if (b + 1) % 50 == 0:
                print(f'  fold {fold} resample {b+1}/{B} done, {time.time()-t0:.1f}s elapsed', flush=True)
        fold_f.append((f_count / B).tolist())
        fold_c.append((c_count / B).tolist())
        fold_sign.append(sign_point.tolist())
        fold_kept_idx.append(kept_idx.tolist())
        print(f'[Rice210-T-R17boot] fold {fold} done in {time.time()-t0:.1f}s (B={B}, n_draw={n_draw})', flush=True)
    return fold_f, fold_c, fold_sign, fold_kept_idx


def main():
    bundle = np.load(os.path.join(OUT, 'rice210_r17boot_bundle.npz'), allow_pickle=True)
    T = bundle['T'].astype(np.float64)
    Y = bundle['Y'].astype(np.float64)
    gene_names = bundle['gene_names']
    targets_idx = bundle['targets_idx']
    ward50 = bundle['ward50']
    folds = json.loads(bundle['folds_json'].item())
    outdir = os.path.join(OUT, 'out')
    os.makedirs(outdir, exist_ok=True)
    fold_f, fold_c, fold_sign, fold_kept_idx = process_T_step17_bootstrap(
        T, Y, targets_idx, folds, gene_names, ward50, B=200)
    with open(os.path.join(outdir, 'rice210_T_r17boot.json'), 'w') as f:
        json.dump(dict(fold_f=fold_f, fold_c=fold_c, fold_sign=fold_sign, fold_kept_idx=fold_kept_idx), f)
    with open(os.path.join(outdir, 'DONE_FLAG_R17BOOT'), 'w') as f:
        f.write('done ' + time.strftime('%Y-%m-%d %H:%M:%S'))
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
