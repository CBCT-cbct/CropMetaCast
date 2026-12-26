"""canola_production_cards.py -- applicability reference builder, model-card builder and deployable bundle
writer for canola models. Mirrors the conventions of the maize tool layer
(maize_metabolome_prediction/assistant/omics_assistant/applicability.py, conformal.py,
registry.py -- read-only reference, not imported/modified) adapted to canola's heterogeneous
per-target family selection (LIN-G / LIN-T / LIN-GT / ENET / WK / BLEND can each be selected
for any target, unlike maize's fixed-bundle-type cards).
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


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ============================================================ applicability reference ==

def build_g_reference(G, K_G, qmax=40):
    """PCA (on the standardised G, Gram trick) for Mahalanobis distance + leave-one-out
    max-relatedness 5th percentile, both computed over ALL lines (consistent with K_G being
    a global kernel) -- mirrors applicability.py's kernel_G.json role."""
    st = L.feature_state(G)
    cols = np.flatnonzero(st['keep'])
    Xs, _ = L.feature_matrix(G, np.arange(G.shape[0]), st, cols)
    q = min(qmax, Xs.shape[0] - 2, Xs.shape[1])
    S_tr, U, s = L._pca_fit(Xs, qmax=q)
    pc_mean = S_tr.mean(axis=0)
    pc_cov = np.cov(S_tr, rowvar=False) + 1e-8 * np.eye(S_tr.shape[1])
    pc_cov_inv = np.linalg.pinv(pc_cov)
    # leave-one-out Mahalanobis distance (recompute PCA scores for held-out line via the fixed
    # projection -- approximate LOO: use the full-sample PCA, which is the same simplification
    # applicability.py's fixed reference makes (a fixed training PCA, not refit per line).
    delta = S_tr - pc_mean[None, :]
    maha = np.sqrt(np.maximum(0, np.einsum('ij,jk,ik->i', delta, pc_cov_inv, delta)))
    loo_distance99 = float(np.percentile(maha, 99))
    # leave-one-out max relatedness: for each line, its max K_G to any OTHER line
    K = K_G.copy()
    np.fill_diagonal(K, -np.inf)
    loo_max_rel = K.max(axis=1)
    loo_maxrel05 = float(np.percentile(loo_max_rel, 5))
    return dict(kind='G', n_features_kept=int(len(cols)), feature_cols=cols,
                mean=st['mean'], scale=st['scale'], keep=st['keep'],
                pc_mean=pc_mean, pc_cov_inv=pc_cov_inv, pc_loo_distance99=loo_distance99,
                loo_maxrel05=loo_maxrel05, n_pcs=int(q), training_n=int(G.shape[0]))


def build_t_reference(T, qmax=40):
    st = L.feature_state(T)
    cols = np.flatnonzero(st['keep'])
    Xs, _ = L.feature_matrix(T, np.arange(T.shape[0]), st, cols)
    q = min(qmax, Xs.shape[0] - 2, Xs.shape[1])
    S_tr, U, s = L._pca_fit(Xs, qmax=q)
    pc_mean = S_tr.mean(axis=0)
    pc_cov = np.cov(S_tr, rowvar=False) + 1e-8 * np.eye(S_tr.shape[1])
    pc_cov_inv = np.linalg.pinv(pc_cov)
    delta = S_tr - pc_mean[None, :]
    maha = np.sqrt(np.maximum(0, np.einsum('ij,jk,ik->i', delta, pc_cov_inv, delta)))
    loo_distance99 = float(np.percentile(maha, 99))
    return dict(kind='T', n_features_kept=int(len(cols)), feature_cols=cols,
                mean=st['mean'], scale=st['scale'], keep=st['keep'],
                pc_mean=pc_mean, pc_cov_inv=pc_cov_inv, pc_loo_distance99=loo_distance99,
                n_pcs=int(q), training_n=int(T.shape[0]))


def save_reference(ref, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(out_dir, f'{name}.npz')
    arrays = {k: v for k, v in ref.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(data_path, **arrays)
    data_sha256 = sha256_file(data_path)
    manifest = {k: v for k, v in ref.items() if not isinstance(v, np.ndarray)}
    manifest.update(reference_id=name, data_path=f'{name}.npz', data_sha256=data_sha256)
    manifest_path = os.path.join(out_dir, f'{name}.json')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest_path, data_path


# ============================================================ model card ==

FAMILY_LABEL_ZH = {
    'LIN-G': 'Genomic best linear unbiased prediction (GBLUP)',
    'LIN-T': 'Transcriptome ridge regression',
    'LIN-GT': 'Genome+transcriptome linear stacking (NNLS)',
    'ENET': 'Genome+transcriptome elastic net',
    'WK': 'Genome-transcriptome weighted kernel GBLUP',
    'BLEND': 'Convex combination of best genomic model and best transcriptomic model',
}

FAMILY_LAYERS = {
    'LIN-G': ['G'], 'LIN-T': ['T'], 'LIN-GT': ['G', 'T'],
    'ENET': ['G', 'T'], 'WK': ['G', 'T'], 'BLEND': ['G', 'T'],
}


def build_model_card(dataset_tag, target, target_idx, acc_row, final_result, bundle_path,
                      bundle_sha256, g_ref_path, t_ref_path, training_n, species_meta,
                      limitations_extra=None, dependencies=None):
    family = acc_row.get('final_selected_family') or (final_result or {}).get('best')
    card = dict(
        id=f'{dataset_tag}_{target}'.replace(' ', '_').replace(',', ''),
        card_version='2026-11-13.production.1',
        species=species_meta['species'],
        population=species_meta['population'],
        tissue=species_meta['tissue'],
        stage=species_meta.get('stage', species_meta['tissue']),
        target=target,
        model_label_zh=FAMILY_LABEL_ZH.get(family, family),
        selected_family=family,
        input_layers=FAMILY_LAYERS.get(family, ['G', 'T']),
        feature_namespace=species_meta['feature_namespace'],
        reference=species_meta['reference'],
        normalization=species_meta['normalization'],
        external_validation='No independent external population validation yet.',
        applicability_thresholds=dict(
            T_coverage_refuse_below=0.90, T_coverage_warn_below=0.98,
            G_coverage_refuse_below=0.90, G_coverage_warn_below=0.98,
            mahalanobis_loo_percentile=99, relatedness_loo_percentile=5),
        applicability_reference=dict(G=g_ref_path, T=t_ref_path),
        output_unit=species_meta['output_unit'],
        bundle_path=bundle_path,
        bundle_sha256=bundle_sha256,
        training_n=training_n,
        cv_metrics=dict(
            random=dict(R2=acc_row.get('random_R2'), R2_lo=acc_row.get('random_R2_lo'),
                        R2_hi=acc_row.get('random_R2_hi'), source='canola_production_aggregate.py pooled 5x2 random CV'),
            genetic=dict(R2=acc_row.get('genetic_R2'), R2_lo=acc_row.get('genetic_R2_lo'),
                        R2_hi=acc_row.get('genetic_R2_hi'), source='canola_production_aggregate.py pooled genetic 5-fold CV')),
        conformal=acc_row.get('random_conformal'),
        limitations_zh=(species_meta.get('limitations_zh', []) + (limitations_extra or [])) or ['None'],
        dependencies=dependencies or [],
    )
    return card


if __name__ == '__main__':
    print('canola_production_cards module loaded OK')
