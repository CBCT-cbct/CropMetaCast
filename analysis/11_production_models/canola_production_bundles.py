"""canola_production_bundles.py -- build deployable per-target bundles + shared G/T reference files from
the 'final' (refit-on-all-lines) results, and a standalone reference predictor that recomputes
a prediction from a bundle + shared references + new G/T input (mirrors the maize tool layer's
shared_G_path / shared_T_path / bundle_path convention in registry.py / predictor.py).

Revision note (post-delivery fix, see deviations.json): the first version of this module
built bundles that omitted fields a real deployment consumer would need (ENET bundles had no
train_rows, so the feature standardisation/PCA recipe used at fit time could not be replayed;
LIN-T bundles had no coefficient vector and ridge prediction is undefined without y_train),
and its "self-consistency verification" re-used in-memory fit objects (the live sklearn
ElasticNet, the original full-precision G/T, final_payload's dicts) instead of genuinely
reloading the saved bundle + shared-reference files from disk. Both are fixed below: bundles
now carry everything needed to recompute a prediction from nothing but the files on disk, and
verify_bundles_from_disk() reloads every one of those files via np.load/json.load before
recomputing -- the only input still sourced from the training run is the ground-truth
prediction being checked AGAINST (final_payload[...]['pred']; the bundle does not store its
own training-time prediction, so something has to supply the target of the comparison).
"""
from __future__ import annotations
import os
import sys
import json
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import canola_production_lib as L


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_shared_references(G, T, out_dir, tag):
    """Shared, dataset-level reference data every per-target bundle points at (never
    duplicated per target). Mirrors maize's shared_G_path / shared_T_path.

    Saved at full float64 precision (changed from an earlier float32 cast): a reviewer
    finding established that the self-consistency check needs to recompute from exactly
    these on-disk files, and float32 truncation of G/T would have silently loosened the
    protocol's <=1e-9 tolerance for no real benefit (disk cost is modest -- see
    deviations.json)."""
    os.makedirs(out_dir, exist_ok=True)
    g_path = os.path.join(out_dir, f'{tag}_shared_G.npz')
    t_path = os.path.join(out_dir, f'{tag}_shared_T.npz')
    np.savez_compressed(g_path, G=np.asarray(G, dtype=np.float64))
    np.savez_compressed(t_path, T=np.asarray(T, dtype=np.float64))
    return dict(G=dict(path=g_path, sha256=sha256_file(g_path)),
                T=dict(path=t_path, sha256=sha256_file(t_path)))


def build_target_bundle(fam, res, n_g_full, n_t_full, train_rows_full=None, y_train_raw=None):
    """fam: selected family name. res: the full_results[fam] dict from canola_production_run.py. Returns a
    dict of plain-numpy-serialisable fields describing exactly how to reproduce `pred` from
    nothing but these fields + the shared G/T reference (see recompute_from_bundle).

    train_rows_full: the FULL outer-train index for this split (final_payload['train_idx']);
    required for ENET, whose own fit result does not carry it (gt_concat_feature_of's feature
    standardisation/PCA is fit on this full set, not the finite-y-masked subset).
    y_train_raw: the target's raw metabolite column restricted to res['train_rows'] (NaNs kept,
    same row order); required for LIN-T, since ridge coefficients are a function of y_train and
    no coefficient vector is cached anywhere upstream.
    """
    out = dict(family=fam)
    if fam in ('LIN-G', 'WK'):
        out.update(alpha=np.asarray(res['alpha'], dtype=np.float64).ravel(),
                    beta0=float(res['beta0']), train_rows=np.asarray(res['train_rows'], dtype=np.int64))
        if fam == 'WK':
            out['w'] = float(res['w'])
    elif fam == 'LIN-T':
        if y_train_raw is None:
            raise ValueError('build_target_bundle(LIN-T) requires y_train_raw')
        out.update(frac=float(res['frac']), feature_cols=np.asarray(res['feature_cols'], dtype=np.int64),
                    train_rows=np.asarray(res['train_rows'], dtype=np.int64),
                    y_train=np.asarray(y_train_raw, dtype=np.float64))
    elif fam == 'ENET':
        if train_rows_full is None:
            raise ValueError('build_target_bundle(ENET) requires train_rows_full')
        model = res['model']
        out.update(coef=np.asarray(model.coef_, dtype=np.float64), intercept=float(model.intercept_),
                    pca_reduced=bool(res.get('pca_reduced', False)), q_max=int(res.get('q_max', 0) or 0),
                    train_rows=np.asarray(train_rows_full, dtype=np.int64))
    elif fam == 'KRR':
        # already fully self-sufficient as returned by krr_fit() -- dual_coef_ + the exact
        # rows it was fit against + the feature standardisation stats used, not a function of
        # y at serve time (unlike LIN-T, the dual solve already folds y in at fit time).
        out.update(dual_coef=np.asarray(res['dual_coef'], dtype=np.float64),
                    train_rows_used=np.asarray(res['train_rows_used'], dtype=np.int64),
                    feature_cols=np.asarray(res['feature_cols'], dtype=np.int64),
                    feature_mean=np.asarray(res['feature_mean'], dtype=np.float64),
                    feature_scale=np.asarray(res['feature_scale'], dtype=np.float64),
                    gamma=float(res['gamma']), alpha=float(res['alpha']), mean_y=float(res['mean_y']))
    elif fam == 'LIN-GT':
        out.update(w1=float(res['w1']), w2=float(res['w2']), b0=float(res['b0']))
    elif fam == 'BLEND':
        out.update(w=float(res['w']))
    return out


def build_all_bundles(final_payload, G, T, M, meta, out_dir, tag):
    """M: the full metabolite/phenotype matrix (n_lines x n_targets) -- needed to populate
    LIN-T's y_train field. train_rows_full comes from final_payload['train_idx']."""
    os.makedirs(out_dir, exist_ok=True)
    shared = save_shared_references(G, T, out_dir, tag)
    train_rows_full = np.asarray(final_payload['train_idx'], dtype=np.int64)
    manifest = dict(dataset=tag, n_lines=int(G.shape[0]), shared=shared, targets={})
    for ti_str, res in final_payload['results'].items():
        ti = int(ti_str) if isinstance(ti_str, str) else ti_str
        if res.get('error') is not None:
            manifest['targets'][meta['m_ids'][ti]] = dict(error=res['error'])
            continue
        fam = res['best']
        comp = res['full_results'][fam]

        def _bundle_of(sub_fam, sub_comp):
            if sub_fam == 'LIN-T':
                y_tr = M[np.asarray(sub_comp['train_rows'], dtype=np.int64), ti]
                return build_target_bundle(sub_fam, sub_comp, G.shape[1], T.shape[1], y_train_raw=y_tr)
            if sub_fam == 'ENET':
                return build_target_bundle(sub_fam, sub_comp, G.shape[1], T.shape[1],
                                            train_rows_full=train_rows_full)
            return build_target_bundle(sub_fam, sub_comp, G.shape[1], T.shape[1])

        # LIN-GT / BLEND reference their component G-only/T-only fits for deployment
        extra = {}
        if fam in ('LIN-GT', 'BLEND'):
            extra['component_G'] = _bundle_of('LIN-G', res['full_results']['LIN-G'])
            extra['component_T'] = _bundle_of('LIN-T', res['full_results']['LIN-T'])
        bundle = _bundle_of(fam, comp)
        bundle.update(extra)
        safe_name = meta['m_ids'][ti].replace(' ', '_').replace(',', '').replace('/', '-')
        bundle_path = os.path.join(out_dir, f'{tag}_{safe_name}.npz')
        flat = {}
        for k, v in bundle.items():
            if isinstance(v, np.ndarray):
                flat[k] = v
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, np.ndarray):
                        flat[f'{k}__{k2}'] = v2
        np.savez_compressed(bundle_path, **flat)
        meta_path = bundle_path + '.json'
        scalars = {k: v for k, v in bundle.items() if not isinstance(v, (np.ndarray, dict))}
        for k, v in bundle.items():
            if isinstance(v, dict):
                scalars[k] = {k2: v2 for k2, v2 in v.items() if not isinstance(v2, np.ndarray)}
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(dict(family=fam, target=meta['m_ids'][ti], target_idx=ti, scalars=scalars,
                            inner_mse=res['inner_mse']), f, ensure_ascii=False, indent=2)
        manifest['targets'][meta['m_ids'][ti]] = dict(
            family=fam, bundle_path=bundle_path, bundle_sha256=sha256_file(bundle_path),
            meta_path=meta_path, meta_sha256=sha256_file(meta_path), inner_mse=res['inner_mse'])
    manifest_path = os.path.join(out_dir, f'{tag}_manifest.json')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


# ============================================================ self-consistency verification ==
# Scope note: this analysis builds and verifies the per-target bundles (deployable fitted
# parameters + the shared G/T reference they point at). Serving a genuinely NEW external
# sample (coverage checks, G/T applicability refusal, species/tissue matching) is the
# omics_assistant-equivalent integration that the Current Task names as a SEPARATE packaging
# step after both species finish; it is not built here. What IS verified here: recomputing
# each target's prediction from nothing but the saved bundle file + the saved shared G/T
# reference FILE ON DISK reproduces the original fit-time prediction to the protocol's
# tolerance (max abs diff <= 1e-9).

def recompute_from_bundle(fam, scalars, G_shared, T_shared, eval_rows, cache=None):
    """Rebuild a prediction at eval_rows using ONLY the bundle's own stored fields + the
    (disk-reloaded) shared G/T reference arrays -- no access to any in-memory fit object.
    cache: optional dict to memoise grm(G_shared) / linear_kernel_global(T_shared) across many
    calls against the same dataset (recomputing a full-panel kernel per target is wasteful)."""
    cache = {} if cache is None else cache
    if fam in ('LIN-G', 'WK'):
        train_rows = np.asarray(scalars['train_rows'], dtype=np.int64)
        alpha, beta0 = np.asarray(scalars['alpha'], dtype=np.float64).ravel(), float(scalars['beta0'])
        if 'K_G' not in cache:
            cache['K_G'] = L.grm(G_shared)
        if fam == 'LIN-G':
            K = cache['K_G']
        else:
            if 'K_T' not in cache:
                cache['K_T'], _ = L.linear_kernel_global(T_shared)
            w = float(scalars['w'])
            K = w * cache['K_G'] + (1 - w) * cache['K_T']
        Kcross = K[np.ix_(np.asarray(eval_rows, dtype=np.int64), train_rows)]
        return L.gblup_predict(Kcross, alpha.reshape(-1, 1), np.array([beta0]))[:, 0]
    if fam == 'LIN-T':
        train_rows = np.asarray(scalars['train_rows'], dtype=np.int64)
        frac = float(scalars['frac'])
        ya = np.asarray(scalars['y_train'], dtype=np.float64)
        ma = np.isfinite(ya)
        st = L.feature_state(T_shared[train_rows])
        Xa, cols = L.feature_matrix(T_shared, train_rows, st)
        Xb, _ = L.feature_matrix(T_shared, np.asarray(eval_rows, dtype=np.int64), st, cols)
        path = L.DualRidgePath(Xa, Xb, ma)
        return path.path(ya[ma], [frac])[0]
    if fam == 'ENET':
        train_rows = np.asarray(scalars['train_rows'], dtype=np.int64)
        coef = np.asarray(scalars['coef'], dtype=np.float64)
        intercept = float(scalars['intercept'])
        eval_rows = np.asarray(eval_rows, dtype=np.int64)
        if scalars.get('pca_reduced'):
            q_max = int(scalars.get('q_max') or 300)
            _, Xb = L.gt_concat_feature_of_pca(G_shared, T_shared, train_rows, eval_rows, q_max=q_max)
        else:
            _, Xb = L.gt_concat_feature_of(G_shared, T_shared, train_rows, eval_rows)
        return Xb @ coef + intercept
    if fam == 'KRR':
        return L.krr_recompute_from_bundle(scalars, G_shared, eval_rows)
    raise RuntimeError(f'recompute_from_bundle: unsupported family for direct check: {fam}')


def _load_bundle_scalars(entry):
    """Reload one target's bundle .npz + .json FROM DISK and merge into one scalars dict
    (arrays from the npz, scalars from the json) keyed exactly as build_target_bundle emits,
    including nested component_G / component_T for LIN-GT / BLEND."""
    with open(entry['meta_path'], encoding='utf-8') as f:
        meta_doc = json.load(f)
    npz = np.load(entry['bundle_path'])
    flat_scalars = meta_doc['scalars']
    out = {}
    sub = {}
    for k, v in flat_scalars.items():
        if isinstance(v, dict):
            sub[k] = dict(v)
        else:
            out[k] = v
    for key in npz.files:
        if '__' in key:
            top, sk = key.split('__', 1)
            sub.setdefault(top, {})[sk] = npz[key]
        else:
            out[key] = npz[key]
    for top, d in sub.items():
        out[top] = d
    return out, meta_doc['family']


def verify_bundles_from_disk(manifest_path, final_payload, tol=1e-9, sample_targets=None):
    """The real self-consistency check: load the manifest + every bundle file + the shared
    G/T reference FILES from disk (nothing from final_payload except the ground-truth
    prediction to diff against -- the bundle does not store its own training-time
    prediction, so this is the one unavoidable external input), recompute purely from those
    disk-loaded values, and diff against the original fit-time prediction."""
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)
    G_shared = np.load(manifest['shared']['G']['path'])['G']
    T_shared = np.load(manifest['shared']['T']['path'])['T']
    assert sha256_file(manifest['shared']['G']['path']) == manifest['shared']['G']['sha256']
    assert sha256_file(manifest['shared']['T']['path']) == manifest['shared']['T']['sha256']
    cache = {}
    results = []
    mids = sample_targets if sample_targets is not None else list(manifest['targets'].keys())
    for mid in mids:
        entry = manifest['targets'].get(mid)
        if entry is None or 'error' in entry:
            continue
        assert sha256_file(entry['bundle_path']) == entry['bundle_sha256']
        assert sha256_file(entry['meta_path']) == entry['meta_sha256']
        scalars, fam = _load_bundle_scalars(entry)
        ti = None
        with open(entry['meta_path'], encoding='utf-8') as f:
            ti = json.load(f)['target_idx']
        orig_pred = np.asarray(final_payload['results'][ti]['pred'], dtype=float)
        eval_rows = np.asarray(final_payload['test_idx'], dtype=np.int64)
        try:
            if fam in ('LIN-GT', 'BLEND'):
                pred_g = recompute_from_bundle('LIN-G', scalars['component_G'], G_shared, T_shared,
                                                eval_rows, cache=cache)
                pred_t = recompute_from_bundle('LIN-T', scalars['component_T'], G_shared, T_shared,
                                                eval_rows, cache=cache)
                if fam == 'LIN-GT':
                    recomputed = float(scalars['b0']) + float(scalars['w1']) * pred_g + float(scalars['w2']) * pred_t
                else:
                    w = float(scalars['w'])
                    recomputed = w * pred_g + (1 - w) * pred_t
            else:
                recomputed = recompute_from_bundle(fam, scalars, G_shared, T_shared, eval_rows, cache=cache)
            max_abs_diff = float(np.max(np.abs(recomputed - orig_pred)))
            results.append(dict(target=mid, family=fam, max_abs_diff=max_abs_diff, passed=max_abs_diff <= tol))
        except Exception as e:  # noqa: BLE001
            results.append(dict(target=mid, family=fam, error=repr(e), passed=False))
    return results
