"""family_panel_models.py -- per-target model-family fitting for the analysis.

Families: LIN (inherited-style GBLUP/ridge/NNLS-stack), ENET, RF, GBM, KRR, MLP, STACK.
One call per (unit = dataset x layer x outer_fold), vectorised over all targets in `Y`.
"""
from __future__ import annotations
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import family_panel_lib as L

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
import xgboost as xgb

# mlp MLP reuse: bundled copy of mlp_model.py (byte-identical to the fixed
# module; copied locally so this driver has no local folder path dependency on the server).
import mlp_reference as mm  # noqa: E402

MLP_Q = (32, 128)
MLP_H = (16, 64)
MLP_WD = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
MLP_LR = (1e-3, 1e-2)
MLP_EXT = ((0.3, 1e-2), (1.0, 1e-2), (1e-2, 3e-2), (1e-1, 3e-2), (0.3, 3e-2), (1.0, 3e-2))
MLP_SEEDS = (0, 1, 2)
MLP_EPOCHS, MLP_CKPT, MLP_BATCH = 150, 10, 32
RF_PCA_Q = 200   # fixed engineering cap for RF/GBM PCA reduction (see family_panel_lib module docstring)
N_JOBS = int(os.environ.get('R30P_NJOBS', '1'))   # threads for RF (n_jobs) / GBM (nthread) only


def mlp_configs_b0():
    out = []
    for q in MLP_Q:
        for h in MLP_H:
            for wd in MLP_WD:
                for lr in MLP_LR:
                    out.append(dict(q=q, h=h, wd=wd, lr=lr, alpha=0.0, ext=False))
    for h in MLP_H:
        for wd, lr in MLP_EXT:
            out.append(dict(q=128, h=h, wd=wd, lr=lr, alpha=0.0, ext=True))
    return out


CFG_B0 = mlp_configs_b0()


def mlp_select(losses, cfgs, ckpts):
    best = None
    for i, c in enumerate(cfgs):
        for j, ep in enumerate(ckpts):
            key = (round(float(losses[i, j]), 12), ep, -c['wd'], c['h'], c['q'], c['lr'])
            if best is None or key < best[0]:
                best = (key, i, j)
    return best[1], best[2]


# ------------------------------------------------------------------ ENET --

def _enet_path_fit(Xobs, yobs, grid_desc, l1_ratio, max_iter=600, tol=1e-2):
    """Fit ElasticNet along a DESCENDING alpha grid with warm starts (coef_ reuse); returns the
    list of fitted models in grid order."""
    models = []
    coef = None
    for al in grid_desc:
        m = ElasticNet(alpha=float(al), l1_ratio=l1_ratio, max_iter=max_iter, tol=tol,
                        warm_start=True)
        if coef is not None:
            m.coef_ = coef.copy()
            m.intercept_ = 0.0
        m.fit(Xobs, yobs)
        coef = m.coef_
        models.append(m)
    return models


def enet_fit_predict(levels, lf, feature_of, n_alpha=6, l1_ratio=0.5):
    """Elastic net, l1_ratio fixed, 6 log-spaced alphas: largest -> all-zero model, smallest = 1e-3x it.
    Fit along the alpha path with warm starts (descending alpha) for tractable speed at high p."""
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    Xa_full, Xb_full = feature_of(len(levels) - 1)
    Xa_full, Xb_full = L.standardize(Xa_full, Xb_full)
    Xa_obs = Xa_full[ma]
    yobs = ya[ma] - ya[ma].mean()
    alpha_max = np.max(np.abs(Xa_obs.T @ yobs)) / (max(len(yobs), 1) * l1_ratio)
    alpha_max = max(alpha_max, 1e-8)
    grid = np.geomspace(alpha_max, alpha_max * 1e-3, n_alpha)  # descending

    loss, count = np.zeros(n_alpha), 0
    items = []
    for li, (ai, bi) in enumerate(levels[:-1]):
        yai, ybi = lf(ai, bi)
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        Xai, Xbi = feature_of(li)
        Xai, Xbi = L.standardize(Xai, Xbi)
        models = _enet_path_fit(Xai[mai], yai[mai], grid, l1_ratio)
        preds = np.vstack([m.predict(Xbi) for m in models])
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    best_alpha = float(grid[j])
    final_models = _enet_path_fit(Xa_obs, ya[ma], grid, l1_ratio)
    pred_test = final_models[j].predict(Xb_full)
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)), alpha=best_alpha)


# -------------------------------------------------------------------- RF --

def _pca_project_levels(levels, feature_of, qmax=RF_PCA_Q):
    """Precompute PCA-reduced (train,test) feature matrices for every level, fit on that level's
    training rows only."""
    out = []
    for li in range(len(levels)):
        Xa, Xb = feature_of(li)
        Xa_s, Xb_s = L.standardize(Xa, Xb)
        S_tr, U, s, d = L.pca_fit(Xa_s, qmax=min(qmax, Xa_s.shape[0] - 2, Xa_s.shape[1]))
        S_ev = L.pca_project(Xb_s, Xa_s, U, s)
        q = S_tr.shape[1]
        Str_sc, (Sev_sc,) = L.pca_scaled(S_tr, [S_ev], d, q)
        out.append((Str_sc, Sev_sc))
    return out


def rf_fit_predict(levels, lf, feature_of, grid_mf=(0.1, 0.33), grid_msl=(1, 5), n_estimators=500, seed=0):
    pca_levels = _pca_project_levels(levels, feature_of)
    combos = [(mf, msl) for mf in grid_mf for msl in grid_msl]
    loss, count = np.zeros(len(combos)), 0
    items = []
    for li, (ai, bi) in enumerate(levels[:-1]):
        yai, ybi = lf(ai, bi)
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        Xai, Xbi = pca_levels[li]
        preds = np.full((len(combos), len(bi)), np.nan)
        for ci, (mf, msl) in enumerate(combos):
            m = RandomForestRegressor(n_estimators=n_estimators, max_features=mf, min_samples_leaf=msl,
                                       n_jobs=N_JOBS, random_state=seed)
            m.fit(Xai[mai], yai[mai])
            preds[ci] = m.predict(Xbi)
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    mf, msl = combos[j]
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    Xa, Xb = pca_levels[-1]
    model = RandomForestRegressor(n_estimators=n_estimators, max_features=mf, min_samples_leaf=msl,
                                   n_jobs=N_JOBS, random_state=seed)
    model.fit(Xa[ma], ya[ma])
    pred_test = model.predict(Xb)
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)), max_features=mf, min_samples_leaf=msl)


# ------------------------------------------------------------------- GBM --

def gbm_fit_predict(levels, lf, feature_of, grid_depth=(3, 6), grid_colsample=(0.1, 0.3),
                     lr=0.05, n_rounds=1000, early_stop=50, seed=0):
    pca_levels = _pca_project_levels(levels, feature_of)
    combos = [(d, cs) for d in grid_depth for cs in grid_colsample]
    loss, count = np.zeros(len(combos)), 0
    items = []
    for li, (ai, bi) in enumerate(levels[:-1]):
        yai, ybi = lf(ai, bi)
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        Xai, Xbi = pca_levels[li]
        Xai_obs, yai_obs = Xai[mai], yai[mai]
        n_val = max(1, int(0.2 * len(yai_obs)))
        rng = np.random.default_rng(seed + 1000 * li)
        perm = rng.permutation(len(yai_obs))
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        dtr = xgb.DMatrix(Xai_obs[fit_idx], label=yai_obs[fit_idx])
        dval = xgb.DMatrix(Xai_obs[val_idx], label=yai_obs[val_idx])
        dtest = xgb.DMatrix(Xbi)
        preds = np.full((len(combos), len(bi)), np.nan)
        for ci, (depth, cs) in enumerate(combos):
            params = dict(tree_method='hist', max_depth=depth, eta=lr, colsample_bytree=cs, subsample=0.8,
                          nthread=N_JOBS, objective='reg:squarederror', seed=seed)
            bst = xgb.train(params, dtr, num_boost_round=n_rounds, evals=[(dval, 'val')],
                             early_stopping_rounds=early_stop, verbose_eval=False)
            preds[ci] = bst.predict(dtest, iteration_range=(0, bst.best_iteration + 1))
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    depth, cs = combos[j]
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    Xa, Xb = pca_levels[-1]
    Xa_obs, ya_obs = Xa[ma], ya[ma]
    n_val = max(1, int(0.2 * len(ya_obs)))
    rng = np.random.default_rng(seed + 99999)
    perm = rng.permutation(len(ya_obs))
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    dtr = xgb.DMatrix(Xa_obs[fit_idx], label=ya_obs[fit_idx])
    dval = xgb.DMatrix(Xa_obs[val_idx], label=ya_obs[val_idx])
    dtest = xgb.DMatrix(Xb)
    params = dict(tree_method='hist', max_depth=depth, eta=lr, colsample_bytree=cs, subsample=0.8,
                  nthread=N_JOBS, objective='reg:squarederror', seed=seed)
    bst = xgb.train(params, dtr, num_boost_round=n_rounds, evals=[(dval, 'val')],
                     early_stopping_rounds=early_stop, verbose_eval=False)
    pred_test = bst.predict(dtest, iteration_range=(0, bst.best_iteration + 1))
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)), max_depth=depth, colsample_bytree=cs)


# ------------------------------------------------------------------- KRR --

def krr_fit_predict(levels, lf, feature_of, grid_gamma_mult=(0.5, 1, 2), grid_alpha=(0.01, 0.1, 1, 10, 100)):
    """BUG B FIX (see deviations.json): sklearn's KernelRidge has no intercept term. Fitting it on
    raw (uncentred) y pulls every RBF-kernel prediction toward 0 whenever E[y] != 0 (here y is a raw
    metabolite/expression trait, essentially never centred) -- this alone produced the previously
    reported strongly-negative KRR R2 on several units. Fix: subtract the TRAINING mean from y before
    every fit (inner and final) and add it back to every prediction."""
    loss, count = None, 0
    combos = None
    items = []
    for li, (ai, bi) in enumerate(levels[:-1]):
        yai, ybi = lf(ai, bi)
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        Xai, Xbi = feature_of(li)
        Xai_s, Xbi_s = L.standardize(Xai, Xbi)
        p = Xai_s.shape[1]
        if combos is None:
            combos = [(gm / p, al) for gm in grid_gamma_mult for al in grid_alpha]
            loss = np.zeros(len(combos))
        y_mean = float(yai[mai].mean()) if mai.any() else 0.0
        preds = np.full((len(combos), len(bi)), np.nan)
        for ci, (gamma, al) in enumerate(combos):
            m = KernelRidge(kernel='rbf', gamma=gamma, alpha=al)
            m.fit(Xai_s[mai], yai[mai] - y_mean)
            preds[ci] = m.predict(Xbi_s) + y_mean
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    gamma, al = combos[j]
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    Xa, Xb = feature_of(len(levels) - 1)
    Xa_s, Xb_s = L.standardize(Xa, Xb)
    y_mean = float(ya[ma].mean()) if ma.any() else 0.0
    model = KernelRidge(kernel='rbf', gamma=gamma, alpha=al)
    model.fit(Xa_s[ma], ya[ma] - y_mean)
    pred_test = model.predict(Xb_s) + y_mean
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)), gamma=gamma, alpha=al)


# ------------------------------------------------------------------- MLP --

def mlp_fit_predict_many(levels, Y, feature_of, tag=0):
    """Batched over ALL targets (columns of Y, shape n_total x n_targets). Returns per-target
    dict(pred, oof, inner_mse)."""
    nT = Y.shape[1]
    n_ck = MLP_EPOCHS // MLP_CKPT
    QH = [(q, h) for q in MLP_Q for h in MLP_H]
    loss = np.zeros((nT, len(CFG_B0), n_ck))
    cnt = np.zeros(nT)
    stores = []
    for li, (a, b) in enumerate(levels[:-1]):
        Xa, Xb = feature_of(li)
        Xa_s, Xb_s = L.standardize(Xa, Xb)
        qmax = max(min(max(MLP_Q), Xa_s.shape[0] - 2, Xa_s.shape[1]), 2)
        S_tr, U, s, d = L.pca_fit(Xa_s, qmax=qmax)
        S_ev = L.pca_project(Xb_s, Xa_s, U, s)
        Ya = Y[a, :].T
        Yb = Y[b, :].T
        mu, sd = np.nanmean(Ya, axis=1), np.nanstd(Ya, axis=1)
        sd = np.where(sd > 1e-8, sd, 1.0)
        Ystd = np.where(np.isfinite(Ya), (Ya - mu[:, None]) / sd[:, None], 0.0)
        mb = np.isfinite(Yb)
        cnt += mb.sum(axis=1)
        b0pred = np.full((len(CFG_B0), n_ck, nT, len(MLP_SEEDS), len(b)), np.nan)
        for q, h in QH:
            # when the inner-fold training rank is below q (small folds), clamp to the available
            # rank rather than skipping the config outright (keeps every config represented).
            q_eff = min(q, S_tr.shape[1])
            Xq, (Xbq,) = L.pca_scaled(S_tr, [S_ev], d, q_eff)
            idx = [i for i, c in enumerate(CFG_B0) if c['q'] == q and c['h'] == h]
            nets = [dict(target=ti, h=h, wd=CFG_B0[i]['wd'], lr=CFG_B0[i]['lr'], seed=s_, alpha=0.0)
                    for i in idx for ti in range(nT) for s_ in MLP_SEEDS]
            out, ck = mm.train_fast(Xq, Ystd, nets, [Xbq], MLP_EPOCHS, MLP_CKPT, batch=MLP_BATCH,
                                     tag=int(tag) * 100 + li)
            P = out[0].astype(np.float64)
            P = P.reshape(P.shape[0], len(idx), nT, len(MLP_SEEDS), P.shape[-1])
            P = P * sd[None, None, :, None, None] + mu[None, None, :, None, None]
            ens = P.mean(axis=3)
            for ti in range(nT):
                for k2, ii in enumerate(idx):
                    e = ens[:, k2, ti, :][:, mb[ti]] - Yb[ti, mb[ti]][None, :]
                    loss[ti, ii, :] += np.sum(e * e, axis=1)
            for k2, ii in enumerate(idx):
                b0pred[ii] = P[:, k2]
        stores.append(dict(a=a, b=b, b0pred=b0pred, mb=mb))
    ckpts = np.arange(MLP_CKPT, MLP_EPOCHS + 1, MLP_CKPT)
    sel = []
    for ti in range(nT):
        i, j = mlp_select(loss[ti] / max(cnt[ti], 1), CFG_B0, ckpts)
        sel.append(dict(cfg_idx=i, ckpt_idx=j, epochs=int(ckpts[j]), inner_mse=float(loss[ti, i, j] / max(cnt[ti], 1)),
                        **{k: CFG_B0[i][k] for k in ('q', 'h', 'wd', 'lr')}))
    # inner OOF at the SELECTED config/epoch (approx: use the per-target chosen checkpoint directly from stores)
    oof = np.full((nT, len(levels[-1][0])), np.nan)
    pos = {int(r): i for i, r in enumerate(levels[-1][0])}
    for st_ in stores:
        for ti in range(nT):
            i, j = sel[ti]['cfg_idx'], sel[ti]['ckpt_idx']
            pr = st_['b0pred'][i, j, ti, :, :].mean(axis=0)
            for k2, r in enumerate(st_['b']):
                oof[ti, pos[int(r)]] = pr[k2]
    # final refit on outer train, predict outer test
    a, b = levels[-1]
    Xa, Xb = feature_of(len(levels) - 1)
    Xa_s, Xb_s = L.standardize(Xa, Xb)
    qmax = max(min(max(MLP_Q), Xa_s.shape[0] - 2, Xa_s.shape[1]), 2)
    S_tr, U, s, d = L.pca_fit(Xa_s, qmax=qmax)
    S_ev = L.pca_project(Xb_s, Xa_s, U, s)
    Ya = Y[a, :].T
    mu, sd_ = np.nanmean(Ya, axis=1), np.nanstd(Ya, axis=1)
    sd_ = np.where(sd_ > 1e-8, sd_, 1.0)
    Ystd = np.where(np.isfinite(Ya), (Ya - mu[:, None]) / sd_[:, None], 0.0)
    pred_test = np.full((nT, len(b)), np.nan)
    by_qh = {}
    for ti in range(nT):
        by_qh.setdefault((sel[ti]['q'], sel[ti]['h']), []).append(ti)
    for (q, h), tis in by_qh.items():
        q_eff = min(q, S_tr.shape[1])
        Xq, (Xbq,) = L.pca_scaled(S_tr, [S_ev], d, q_eff)
        nets = [dict(target=ti, h=sel[ti]['h'], wd=sel[ti]['wd'], lr=sel[ti]['lr'], seed=s_, alpha=0.0)
                for ti in tis for s_ in MLP_SEEDS]
        max_epoch = max(sel[ti]['epochs'] for ti in tis)
        out, ck = mm.train_fast(Xq, Ystd, nets, [Xbq], max_epoch, MLP_CKPT, batch=MLP_BATCH,
                                 tag=int(tag) * 100 + 99)
        P = out[0].astype(np.float64)
        P = P.reshape(P.shape[0], len(tis), len(MLP_SEEDS), P.shape[-1])
        for k2, ti in enumerate(tis):
            ckpt_pos = min(range(len(ck)), key=lambda z: abs(int(ck[z]) - sel[ti]['epochs']))
            pr = P[ckpt_pos, k2, :, :].mean(axis=0) * sd_[ti] + mu[ti]
            pred_test[ti, :] = pr
    results = []
    for ti in range(nT):
        results.append(dict(pred=pred_test[ti], oof=oof[ti], inner_mse=sel[ti]['inner_mse'], cfg=sel[ti]))
    return results
