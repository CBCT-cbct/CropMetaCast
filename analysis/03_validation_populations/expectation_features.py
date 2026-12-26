"""Feature pipeline (stage-1 draft, not locked).

For one population it computes, with the production code and without any tuning on that population:
  predictors  h2 (REML, property P1), N, M_e, E_D (Daetwyler), s1 (largest-locus share / h2), class (primary /
              secondary / unannotated) and the specialised-pathway flag;
  outcomes    Y_G = pooled outer random 5-fold R2 of the production LIN-G arm (GBLUP, segment REMLX) and
              Y_T = R2(LIN-GT) - R2(LIN-G), LIN-GT = the atlas G+T arm (cv_linear.stack of ridge-T and GBLUP).
The prediction code is the portable atlas runtime, vendored unchanged under <ROOT>/out/scripts and
<ROOT>/out/vendor (ROOT = the folder that holds 'out'); this module only binds it, replaces its freeze-hash
check by an expectation manifest check and uses identity labels (no label cleaning exists for new populations).
Runs inside the container on the server lane (never on the PC)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

QC_MISSING_MAX = 0.20            # protocol section 9: drop metabolites with missing fraction > 20 % or zero variance
SEED_PARTITION_DEFAULT = None    # set per population before the freeze (atlas_ext used one fixed seed per dataset)

# ------------------------------------------------------------------------------------------------ class mapping
PRIMARY = {
    'atlas': {'amino acids and derivatives', 'organic acids', 'sugars and sugar alcohols', 'fatty acids and lipids',
            'nucleotides and bases'},
    'rice_bio': {'amino_acid', 'organic_acid', 'sugar', 'nucleotide', 'lipid'},
    'ipk': {'amino_acid', 'organic_acid', 'carbohydrate'},
    'chen': {'amino acid', 'fatty acid', 'nucleic acid', 'nucleic acid derivative', 'saccharides', 'polyol',
             'organic acid', 'lysopc', 'phosphatidylcholine'},
    'gsl': set(),
}
SECONDARY = {
    'atlas': {'phenylpropanoids and other secondary metabolites'},
    'rice_bio': {'flavonoid', 'phenolic', 'terpene', 'amine'},
    'ipk': {'phenylpropanoid'},
    'chen': {'flavonoid', 'anthocyanin', 'polyphenol', 'ployphenol', 'phenylpropanoids', 'phenols', 'phenolamine',
             'terpene', 'terpenoid', 'alkaloid', 'carotene'},
    'gsl': {'glucosinolate'},
}


def class3(scheme: str, label) -> str:
    """Map a source class label to primary / secondary / unannotated (expectation class table)."""
    lab = str(label).strip().lower() if isinstance(label, str) else ''
    if lab in PRIMARY[scheme]:
        return 'primary'
    if lab in SECONDARY[scheme]:
        return 'secondary'
    return 'unannotated'


def class_from_name(name) -> str:
    """Name-based chemical class with the vendored classifier (as atlas_ext_properties applies it);
    needs bind_runtime() first so that atlas_vendor is importable. Map the result with class3('atlas', ...)."""
    import re as _re
    import atlas_vendor as V
    return V.classify(_re.sub(r'^(Hydrolysed )| \((oil percentage|absolute oil)\)$', '', str(name)))


def specialised_pathway(c3: str) -> int:
    """All secondary classes in the expectation table have dedicated biosynthetic pathways."""
    return int(c3 == 'secondary')


# ------------------------------------------------------------------------------------------------ runtime binding
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def runtime_files(root):
    root = Path(root)
    files = sorted(list((root / 'out' / 'scripts').glob('*.py')) + list((root / 'out' / 'vendor').rglob('*.py')))
    return {str(p.relative_to(root)).replace('\\', '/'): sha256(p) for p in files}


def verify_manifest(root, manifest: dict):
    now = runtime_files(root)
    bad = {k: (v, now.get(k)) for k, v in manifest.items() if now.get(k) != v}
    if bad:
        raise RuntimeError('vendored runtime differs from manifest: %s' % sorted(bad))
    return True


def bind_runtime(root, manifest: dict | None = None):
    """Import the vendored atlas_ext runtime (atlas_common, atlas_models) with ROOT=root and apply the expectation bindings."""
    root = Path(root)
    if manifest is not None:
        verify_manifest(root, manifest)
    sys.path.insert(0, str(root / 'out' / 'scripts'))
    import atlas_common as C
    import atlas_models as Mo

    def identity_labels(D, j):
        y = np.asarray(D['Y'][:, j], float)
        return lambda a, b: (y[a], y[b])

    Mo.verify_freeze = lambda: None   # expectation manifest check above replaces the freeze-record hash check
    Mo.labels = identity_labels       # identical to atlas_ext labels() for its new cohorts; no label cleaning
    return C, Mo


# ------------------------------------------------------------------------------------------------ population setup
def prepare_population(C, ds, ids, names, Y, G, X=None, genes=None, kind=None, K=None, seed=None, boot_seed=None,
                       extra=None):
    """atlas_ext_prepare.save_dataset logic plus the protocol QC rule. K defaults to the segment GRM of G (atlas definition).
    Returns the eligibility record. Partitions: 5 outer x 3 inner random folds (rc.make_partitions)."""
    rc = C.rc
    Y = np.asarray(Y, float)
    with np.errstate(invalid='ignore'):
        miss = 1 - np.isfinite(Y).mean(0)
        var = np.nanvar(Y, axis=0)
    keep = (miss <= QC_MISSING_MAX + 1e-12) & (var > 0)
    names = [n for n, k in zip(names, keep) if k]
    Y = Y[:, keep]
    if K is None:
        K, _ = rc.grm(np.asarray(G, float))
    assert seed is not None and boot_seed is not None, 'fix the partition and bootstrap seeds before the freeze'
    folder = C.OUT / 'setup' / ds
    folder.mkdir(parents=True, exist_ok=True)
    groups, _ = rc.ward_clusters(K, n_pcs=10, ks=(25, 50))
    parts = {s: rc.make_partitions(len(ids), seed, groups=None if s == 'random' else groups[25], n_outer=5, n_inner=3)
             for s in ('random', 'genetic')}
    targets = [f'M{i + 1:05d}' for i in range(len(names))]
    arrays = dict(Y=Y, K=K, G=np.asarray(G, np.float32))
    if X is not None:
        arrays['X'] = X
    for name, a in arrays.items():
        np.save(folder / f'{name}.npy', a)
    C.write(folder / 'design.json', dict(partitions=parts, bootstrap_groups=groups[50], partition_seed=seed, bootstrap_seed=boot_seed))
    C.write(folder / 'metadata.json', dict(name=ds, n=len(ids), ids=list(map(str, ids)), compounds=list(names), targets=targets,
            source_columns=list(np.flatnonzero(keep)), has_T=X is not None, gene_names=list(genes or []), x_kind=kind, **(extra or {})))
    C.write(folder / 'genotype_rows.json', dict(file='G.npy', rows=list(range(len(ids)))))
    C.write(folder / 'pathway_sets.json', {t: [] for t in targets})
    return dict(eligible=int(keep.sum()), excluded=int((~keep).sum()))


# ------------------------------------------------------------------------------------------------ predictors
def m_e(K) -> dict:
    """M_e = 1 / var(off-diagonal of K / mean(diag K)) (scale consistent with rc.h2_from_fit)."""
    K = np.asarray(K, np.float64)
    iu = np.triu_indices(len(K), 1)
    off = (K / np.mean(np.diag(K)))[iu]
    return dict(M_e=float(1.0 / off.var()), mean_diag=float(np.mean(np.diag(K))), n=len(K))


def reml_h2(C, Mo, D) -> list:
    """Property P1 (atlas_ext_properties): REMLX on K over the observed lines, rc.h2_from_fit."""
    g = Mo.Genetics(D)
    out = []
    for j in range(len(D['targets'])):
        y = np.asarray(D['Y'][:, j], float)
        finite = np.isfinite(y)
        rows = np.flatnonzero(finite)
        eig, K = g.eigen(rows)
        fit = eig.fit(y[finite], np.ones((len(rows), 1)))
        out.append(dict(h2=float(C.rc.h2_from_fit(fit, K[np.ix_(rows, rows)])), h2_log_delta=float(fit['log_delta']),
                        h2_at_grid_edge=bool(fit['edge']), N=int(finite.sum())))
    return out


def expected_r2(h2, N, Me):
    """Daetwyler expectation of R2 for G prediction: E_D = h2 * N h2 / (N h2 + M_e)."""
    h2, N = np.asarray(h2, float), np.asarray(N, float)
    return h2 * (N * h2) / (N * h2 + Me)


def s1_from(P7, h2):
    """s1 = largest single-locus share of variance (P7, in-fold mean) / h2, clipped to [0, 1]; NaN if h2 <= 0."""
    P7, h2 = np.asarray(P7, float), np.asarray(h2, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.clip(P7 / h2, 0, 1)
    return np.where(np.isfinite(h2) & (h2 > 0), s, np.nan)


# ------------------------------------------------------------------------------------------------ production CV
def run_fold(root, ds, fold, scheme='random', manifest=None):
    """One outer fold of the production arms (G, T, GT, PC10) and the in-fold largest-locus scan."""
    C, Mo = bind_runtime(root, manifest)
    Mo.run_base(ds, scheme, int(fold))
    return fold


def pooled_r2(y, p):
    """Point estimate of atlas_aggregate.scores: 1 - SSE/SST over pooled out-of-fold predictions (finite pairs)."""
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    v = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / v) if v > 0 else np.nan, int(m.sum())


def aggregate(C, ds, scheme='random', results_dir=None):
    D = C.load(ds)
    rd = Path(results_dir) if results_dir else C.OUT / 'results' / 'base'
    nt, n = len(D['targets']), D['n']
    arms = ['G', 'T', 'GT', 'PC10'] if D['has_T'] else ['G']
    y = np.full((nt, n), np.nan)
    pred = {a: np.full((nt, n), np.nan) for a in arms}
    p7 = []
    for fold in range(len(D['parts'][scheme])):
        z = np.load(rd / f'{ds}_{scheme}_{fold}.npz')
        assert list(z['targets']) == list(D['targets'])
        y[:, z['test']] = z['y']
        for a in arms:
            pred[a][:, z['test']] = z[a]
        p7.append(z['p7'])
    p7 = np.mean(p7, axis=0)
    rows = []
    for j, t in enumerate(D['targets']):
        r = dict(compound_id=t, compound=D['compounds'][j], P7=float(p7[j]))
        for a in arms:
            r['R2_' + a], r['n_observed'] = pooled_r2(y[j], pred[a][j])
        rows.append(r)
    return rows, dict(y=y, pred=pred, p7=p7)


def feature_table(C, Mo, ds, class_scheme=None, class_labels=None, T_design=None, scheme='random'):
    """Predictors + outcomes for every eligible metabolite of a prepared population (after run_fold for all folds)."""
    D = C.load(ds)
    h = reml_h2(C, Mo, D)
    me = m_e(D['K'])
    agg, _ = aggregate(C, ds, scheme)
    out = []
    for j, (hh, a) in enumerate(zip(h, agg)):
        lab = class_labels[j] if class_labels is not None else None
        c3 = class3(class_scheme, lab) if class_scheme else 'unannotated'
        r = dict(dataset=ds, **a, N=hh['N'], h2=hh['h2'], h2_at_grid_edge=hh['h2_at_grid_edge'], M_e=me['M_e'],
                 class_label=lab, class3=c3, specialised_pathway=specialised_pathway(c3), T_design=T_design)
        r['E_D'] = float(expected_r2(r['h2'], r['N'], me['M_e']))
        r['s1'] = float(s1_from(r['P7'], r['h2']))
        r['Y_G'] = r['R2_G']
        r['Y_T'] = r['R2_GT'] - r['R2_G'] if 'R2_GT' in r else np.nan
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ rules (apply after freeze)
def apply_rules(rows, fits):
    """Rule A, A0 and B predictions from fixed coefficients (fits = expectation_rule_fits.json 'full' block)."""
    a, b, c = (fits['rule_A'][k] for k in ('a', 'b', 'c'))
    d0, d1, d2, d3 = (fits['rule_B'][k] for k in ('d0', 'd1', 'd2', 'd3'))
    for r in rows:
        r['pred_A'] = a * r['E_D'] + b * r['s1'] + c
        r['pred_A0'] = r['E_D']
        if r.get('T_design') in ('matched', 'unmatched') and r['class3'] in ('primary', 'secondary'):
            pm, mt = int(r['class3'] == 'primary'), int(r['T_design'] == 'matched')
            r['pred_B'] = d0 + d1 * pm + d2 * mt + d3 * pm * mt
    return rows


def rule_C(train_R2, train_E_D, new_E_D):
    """Rule C (atlas transfer): training-population R2 of the same compound scaled by E_D(new) / E_D(training)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.asarray(train_R2, float) * np.asarray(new_E_D, float) / np.asarray(train_E_D, float)
