"""Stage 2 (v2; amendments A1 + A2): training-side recomputation, freeze, blind validation, estimands.

Runs inside the container (lane_exec expectation; /work = node003_lane/tasks/expectation). Subcommands:
  train            CUBIC-leaf M_e rebuilt on its 390 lines (production segment GRM, A1 item 5); A1 = a*E_D + c refit with
                   equal total weight per dataset; LOPO (CUBIC leaf+kernel and HZAU leaf+grain held out together) and
                   descriptive LODO for A0 and A1; bootstrap 95% CIs over metabolites (B = 2,000).
  freeze           writes stage2/freeze/expectation_frozen_rules.json (never rewritten). The freeze job script then copies it, the
                   feature code, this driver and the protocol texts to ~/hg/prereg/expectation with sha256 sums.
  runpop POP NP    blind validation of one population (separate PBS job per population): read inputs by the fixed
                   reading rules, genotype QC/thinning, prepare_population (protocol QC), production outer random 5-fold
                   CV split into fold x target-chunk units over NP processes, merge, REML h2 / M_e / E_D table.
  estimands        V1, V2, V3/V4, Rule C, A1 vs A0 per population (no pooling across populations).
load_frozen() (rule file present and equal to its pre-specified hash) is called before any validation file is opened.
"""
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path('/work')
S2 = W / 'stage2'
INP, OUT, FRZ = S2 / 'inputs', S2 / 'out', S2 / 'freeze'
for _p in (S2 / 'pylib', S2 / 'pylib_h5'):
    if _p.exists():
        sys.path.append(str(_p))
sys.path.insert(0, str(W / 'expectation_feature_pipeline'))

SEED, NBOOT = 20261137, 2000
CALL_MIN, MAF_MIN, GENO_MAX = 0.9, 0.05, 200000
POP = {'CUBIC_leaf': 'CUBIC', 'CUBIC_kernel': 'CUBIC', 'WiDiv': 'WiDiv', 'AMP_kernel': 'AMP', 'Rice210': 'Rice210',
       'HZAU_leaf': 'HZAU', 'HZAU_grain': 'HZAU', 'IPK': 'IPK'}
SIBLING = ('CUBIC_leaf', 'CUBIC_kernel', 'HZAU_leaf', 'HZAU_grain')
VALID = {
    'G282_tip': dict(species='maize', lines='Goodman 282 lines with Zhou 2019 leaf-tip M, Kremling 2018 L3Tip T and G',
                     T_design='matched', partition_seed=2026113704, bootstrap_seed=2026113714, n_chunks=16, available=True),
    'G282_base': dict(species='maize', lines='Goodman 282 lines with Zhou 2019 leaf-base M, Kremling 2018 L3Base T and G',
                      T_design='matched', partition_seed=2026113705, bootstrap_seed=2026113715, n_chunks=16, available=True),
    'Katz_GM': dict(species='Arabidopsis', lines='accessions with Katz 2021 emmeans and 1001 Genomes v3.1 imputed SNPs',
                    T_design=None, partition_seed=2026113702, bootstrap_seed=2026113712, n_chunks=2, available=True),
    'Katz_GTM': dict(species='Arabidopsis', lines='Katz_GM accessions also in GSE80744 (Kawakatsu 2016 rosette)',
                     T_design='unmatched', partition_seed=2026113703, bootstrap_seed=2026113713, n_chunks=2, available=True),
    'Matsuda175': dict(species='rice', lines='Matsuda 2015 accessions with Table S3 means and Yonemaru 2012 Table S2 calls',
                       T_design=None, partition_seed=2026113701, bootstrap_seed=2026113711, n_chunks=2, available=True),
    'HZAU505_2017': dict(species='canola', lines='Li 2023 Table S3 (2017) lines with an unambiguous genotype sample',
                         T_design=None, partition_seed=2026113706, bootstrap_seed=2026113716, n_chunks=8, available=False,
                         reason='downloaded bna2311 VCFs are sites-only (no sample genotype columns)'),
    'HZAU505_2018': dict(species='canola', lines='Li 2023 Table S4 (2018) lines with an unambiguous genotype sample',
                         T_design=None, partition_seed=2026113707, bootstrap_seed=2026113717, n_chunks=8, available=False,
                         reason='downloaded bna2311 VCFs are sites-only (no sample genotype columns)'),
}
READING = {
    'all': 'Metabolite values as provided by the source table (no transformation, as in training); blank or non-numeric '
           'cells = missing; numeric values kept as given. Metabolite QC = protocol rule (missing fraction > 0.20 or zero '
           'variance dropped; expectation_features.prepare_population). Genotype QC within the analysis lines: call >= 0.9 and '
           'MAF >= 0.05; if more than 200,000 SNPs pass, every k-th passing SNP in genome order is kept, '
           'k = ceil(n_pass / 200,000) (amendment A2, applied to every population). K = rc.grm(G) on the population own '
           'lines; M_e = expectation_features.m_e(K).',
    'Matsuda175': 'M = Table S3 (tpj0081-0013-sd7.xls) accession means, 342 peaks; G = Yonemaru 2012 Table S2 calls '
                  '(A/C/G/T valid, other codes missing; major allele 0, minor allele 2); cultivars matched on lowercase '
                  'alphanumeric names; Rule C key = Annotation text before "_<CAS>"; classes by the atlas name classifier.',
    'Katz': 'M = sheet "D. GSLs_data emmeans", the 23 columns 3OHP..8MTder; CS -> ecotype_id by the mapping csv '
            '(first ecotype per CS, first CS per ecotype); G = 1001 Genomes v3.1 imputed_snps_binary.hdf5 (0/1 -> dosage '
            '0/2); T (Katz_GTM) = GSE80744 UQ/gNorm normalised counts, column X<ecotype_id>, x_kind amp_fpkm; class gsl. '
            'Katz_GM = all accessions with M and G (V1/V2); Katz_GTM = those also with T (V4; its V1/V2 descriptive).',
    'G282': 'M = Zhou 2019 Supplemental Datasets 1 (positive) and 2 (negative), log10 sample-normalised intensities as '
            'given; columns Tip<line> / Base<line>; B73 control columns (ctrl/control) excluded; line names normalised as '
            'in that mapping (uppercase alphanumerics; 282set_ prefix and Goodman-Buckler suffix removed); duplicate columns '
            'of a line averaged; positive and negative features pooled into one target set per tissue. T = Kremling 2018 '
            'DESeq2 FPM, rows of tissue L3Tip / L3Base, replicate samples averaged per line, x_kind amp_fpkm. G = Kremling '
            '2018 RNA-set HapMap 3.2.1 (MAF > 0.05, KNNi) chromosomes 1-10, IUPAC homozygotes 0/2 (first/second allele of '
            'the alleles column), heterozygote codes 1, N missing. Analysis lines = lines with M (either mode), T and G. '
            'Classes: Dataset 4 library matches (negative mode) joined to Dataset 2 features by |delta m/z| <= 0.005 and '
            '|delta RT| <= 6 s (closest RT, then m/z), atlas name classifier; Rule C key = normalised library name.',
    'HZAU505': 'Amendment A2: 19 chromosome VCFs only (not scaffold, not Darmor random); sample mapping accession_information_'
               '2311_1.xlsx (Accession name, Germplasm name) against Li 2023 Table S1 (Sample ID, Germplasm name) and the '
               'metabolite table column IDs (X<id>); lines without an unambiguous match dropped and counted; 2017 (Table '
               'S3) and 2018 (Table S4) analysed as two separate sets, never pooled; no T (V1, V2 only); no Rule B classes; '
               'no Rule C pair. NOT AVAILABLE in this freeze: the downloaded VCFs carry no sample genotype columns.',
}
CV_SETTING = ('Production atlas run_base (LIN-G, LIN-T, LIN-GT stack, PC10) via expectation_features bindings; outer random 5-fold x '
              'inner 3 (rc.make_partitions with the population seeds); identity labels. Each target is fitted independently, '
              'so targets are split into contiguous chunks per fold for parallel execution and the chunk outputs are '
              'concatenated back into the production per-fold files (equivalence is checked on Matsuda175 fold 0). The '
              'in-fold largest-locus scan (P7, only used for s1) is skipped, because amendment A1 dropped s1.')
ESTIMANDS = {
    'V1': 'Spearman rho(E_D, observed Y_G) per population',
    'V2': 'calibration slope of observed on predicted (cov(p, o) / var(p)) and median absolute error, for A1 and for A0',
    'V3': 'G282 tip and base (matched T): median Y_T(primary) - median Y_T(secondary), annotated metabolites only, '
          'class-stratified bootstrap; descriptive if fewer than 10 per class',
    'V4': 'Katz_GTM (unmatched T): median Y_T',
    'secondary': ['Rule C Spearman rho per pair set (CI only if n >= 10)', 'A1 minus A0 (slope and MAE differences, paired)'],
    'katz_primary_population': 'Katz_GM for V1/V2; Katz_GTM V1/V2 descriptive',
    'bootstrap': 'B = 2,000 resamples of metabolites, numpy default_rng([20261137, key]), percentile 95% CI',
    'interpretation': 'rule supported in a population if the V1 95% CI excludes 0; no pooling across populations',
}


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def log(msg, **kw):
    OUT.mkdir(parents=True, exist_ok=True)
    rec = json.dumps(dict(t=now(), pid=os.getpid(), msg=msg, **kw), default=str)
    with open(OUT / 'driver_log.jsonl', 'a') as f:
        f.write(rec + '\n')
    print(rec, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def jdump(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(obj, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))
    t.replace(p)


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def every_k(n):
    k = max(1, math.ceil(n / GENO_MAX))
    return np.arange(0, n, k)


# ------------------------------------------------------------------------------------------------ statistics
def wls(X, y, w):
    s = np.sqrt(w)
    return np.linalg.lstsq(X * s[:, None], np.asarray(y, float) * s, rcond=None)[0]


def wts(d):
    return (1.0 / d.dataset.map(d.dataset.value_counts())).to_numpy(float)


def XA(d):
    return np.c_[d.E_D.to_numpy(float), np.ones(len(d))]


def met(o, p):
    """rho (Spearman), calibration slope of observed on predicted, median absolute error, median bias (pred - obs)."""
    o, p = np.asarray(o, float), np.asarray(p, float)
    vp, vo = np.var(p), np.var(o)
    rho = stats.spearmanr(p, o)[0] if vp > 0 and vo > 0 else np.nan
    slope = np.cov(p, o, bias=True)[0, 1] / vp if vp > 0 else np.nan
    return np.array([rho, slope, float(np.median(np.abs(o - p))), float(np.median(p - o))])


def boot(o, preds, key, strata=None):
    rng = np.random.default_rng([SEED, int(key)])
    o = np.asarray(o, float)
    groups = [np.arange(len(o))] if strata is None else [np.flatnonzero(np.asarray(strata) == s) for s in pd.unique(np.asarray(strata))]
    P = {k: np.asarray(v, float) for k, v in preds.items()}
    out = {k: np.full((NBOOT, 4), np.nan) for k in P}
    for b in range(NBOOT):
        i = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        for k in P:
            out[k][b] = met(o[i], P[k][i])
    return out


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5], axis=0)


def metric_rows(base, est, lohi):
    r = dict(base)
    for k, nm in enumerate(['rho', 'slope', 'mae', 'bias']):
        r[nm], r[nm + '_lo'], r[nm + '_hi'] = est[k], lohi[0, k], lohi[1, k]
    return r


# ------------------------------------------------------------------------------------------------ step 1: training side
def cmd_train():
    import expectation_features as F
    C, Mo = F.bind_runtime(str(W), None)
    od = OUT / 'train'
    od.mkdir(parents=True, exist_ok=True)
    G8 = np.load(INP / 'cubic_leaf_G390_int8.npy')
    gm = json.load(open(INP / 'cubic_leaf_G390_meta.json'))
    assert G8.shape[0] == 390 and gm['ids_match'] is True, (G8.shape, gm.get('ids_match'))
    G = G8.astype(np.float64)
    G[G8 < 0] = np.nan
    K, _ = C.rc.grm(G)
    me_new = F.m_e(K)
    n = len(K)
    Pm = np.eye(n) - 1.0 / n
    me_new['gower_factor'] = float(np.trace(Pm @ K @ Pm) / (n - 1))
    T = pd.read_csv(INP / 'expectation_training_table_stage1.csv')
    for col in ('in_rule_A', 'in_rule_B', 'has_valid_G'):
        T[col] = T[col].astype(str).str.lower().eq('true')
    leaf = T.dataset.eq('CUBIC_leaf')
    me_old = float(T.loc[leaf, 'M_e'].iloc[0])
    T.loc[leaf, 'M_e'] = me_new['M_e']
    T.loc[leaf, 'src_M_e'] = 'expectation stage 2: rc.grm on the 390 CUBIC-leaf lines (atlas genotypes/CUBIC.npy rows); amendment A1 item 5'
    nh = T.N * T.h2
    T['E_D'] = T.h2 * nh / (nh + T.M_e)
    T['in_rule_A'] = T.in_rule_A & np.isfinite(T.E_D) & np.isfinite(T.Y_G)
    T['population'] = T.dataset.map(POP)
    T.to_csv(od / 'expectation_training_table_A1.csv', index=False)
    A = T[T.in_rule_A].copy()
    a, c = wls(XA(A), A.Y_G, wts(A))
    rows, preds, coefs = [], [], {}
    for k, pop in enumerate(dict.fromkeys(A.population)):
        tr, te = A[A.population != pop], A[A.population == pop]
        cc = wls(XA(tr), tr.Y_G, wts(tr))
        coefs[pop] = dict(a=float(cc[0]), c=float(cc[1]), n_train=int(len(tr)), datasets_train=sorted(tr.dataset.unique()))
        units = [(ds, te[te.dataset == ds], None) for ds in dict.fromkeys(te.dataset)]
        if te.dataset.nunique() > 1:
            units.append(('pooled', te, te.dataset.to_numpy()))
        for j, (ds, d, strata) in enumerate(units):
            o, p1, p0 = d.Y_G.to_numpy(float), XA(d) @ cc, d.E_D.to_numpy(float)
            bt = boot(o, {'A1': p1, 'A0': p0}, 100 * (k + 1) + j, strata)
            e1, e0 = met(o, p1), met(o, p0)
            base = dict(scheme='LOPO', held_out_population=pop, dataset=ds, n=len(d), a_fold=cc[0], c_fold=cc[1])
            rows.append(metric_rows(dict(base, rule='A1'), e1, ci(bt['A1'])))
            rows.append(metric_rows(dict(base, rule='A0'), e0, ci(bt['A0'])))
            rows.append(metric_rows(dict(base, rule='A1_minus_A0', note='paired bootstrap' + ('; stratified by dataset' if strata is not None else '')),
                                    e1 - e0, ci(bt['A1'] - bt['A0'])))
            if ds != 'pooled':
                preds.append(pd.DataFrame(dict(population=pop, dataset=ds, compound_id=d.compound_id.values, compound=d.compound.values,
                                               Y_G=o, E_D=p0, pred_A1_lopo=p1)))
    pd.DataFrame(rows).to_csv(od / 'expectation_lopo.csv', index=False)
    pd.concat(preds).to_csv(od / 'expectation_lopo_predictions.csv', index=False)
    lrows = []
    for k, ds in enumerate(dict.fromkeys(A.dataset)):
        tr, te = A[A.dataset != ds], A[A.dataset == ds]
        cc = wls(XA(tr), tr.Y_G, wts(tr))
        o, p1, p0 = te.Y_G.to_numpy(float), XA(te) @ cc, te.E_D.to_numpy(float)
        bt = boot(o, {'A1': p1, 'A0': p0}, 5000 + k)
        base = dict(scheme='LODO_descriptive', held_out_population=POP[ds], dataset=ds, n=len(te), a_fold=cc[0], c_fold=cc[1],
                    sibling_in_training=ds in SIBLING)
        lrows += [metric_rows(dict(base, rule='A1'), met(o, p1), ci(bt['A1'])), metric_rows(dict(base, rule='A0'), met(o, p0), ci(bt['A0']))]
    pd.DataFrame(lrows).to_csv(od / 'expectation_lodo_A1_descriptive.csv', index=False)
    Bt = T[T.T_design.isin(['matched', 'unmatched']) & T.class3.isin(['primary', 'secondary']) & np.isfinite(T.Y_T)]
    med = Bt.groupby(['dataset', 'T_design', 'class3']).Y_T.agg(['median', 'size']).reset_index().to_dict('records')
    fits = dict(rule_A1=dict(form='Y_G = a*E_D + c', a=float(a), c=float(c), n_metabolites=int(len(A)),
                             n_per_dataset=A.dataset.value_counts().to_dict(),
                             weighting='weighted least squares, w = 1/n_dataset (equal total weight per dataset)'),
                rule_A0=dict(form='Y_G = E_D (no fitted parameters)'),
                M_e=T.groupby('dataset').M_e.first().dropna().to_dict(), CUBIC_leaf_M_e=dict(stage1=me_old, rebuilt=me_new),
                lopo_coefficients=coefs, rule_B_training_class_medians=med, bootstrap=dict(B=NBOOT, seed=SEED), created_utc=now())
    jdump(fits, od / 'expectation_rule_fits_A1.json')
    log('train done', a=float(a), c=float(c), M_e_CUBIC_leaf_stage1=me_old, M_e_CUBIC_leaf_rebuilt=me_new['M_e'], n=int(len(A)))


# ------------------------------------------------------------------------------------------------ step 2: freeze
def cmd_freeze():
    import expectation_features as F
    assert not (FRZ / 'expectation_frozen_rules.json').exists(), 'fixed rule file exists; it is never rewritten'
    fits = json.load(open(OUT / 'train' / 'expectation_rule_fits_A1.json'))
    tab = OUT / 'train' / 'expectation_training_table_A1.csv'
    rule = dict(
        status='FROZEN', analysis='expectation (amendments A1 and A2)', created_utc=now(),
        statement='Written before any validation value was read. No later change to rules, coefficients, feature code or '
                  'production-pipeline settings.',
        rule_A0=dict(form='pred Y_G = E_D = h2 * N h2 / (N h2 + M_e)', parameters=None),
        rule_A1=dict(form='pred Y_G = a * E_D + c', a=fits['rule_A1']['a'], c=fits['rule_A1']['c'],
                     n_metabolites=fits['rule_A1']['n_metabolites'], n_per_dataset=fits['rule_A1']['n_per_dataset'],
                     weighting=fits['rule_A1']['weighting']),
        rule_B=dict(form='class-level prediction, not a per-metabolite ranking; unannotated features excluded',
                    matched_T='median Y_T(primary) > median Y_T(secondary)', unmatched_T='median Y_T about 0'),
        rule_C=dict(form='pred Y_G(new) = R2(training) * E_D(new) / E_D(training); E_D(new) uses the training h2 with N and M_e '
                         'of the new population', matching='normalised name (lowercase alphanumerics)',
                    pairs=[['CUBIC_leaf', 'G282_tip'], ['CUBIC_leaf', 'G282_base'], ['HZAU_leaf', 'Matsuda175'], ['Rice210', 'Matsuda175']],
                    no_pair='Arabidopsis, canola HZAU 505'),
        definitions=dict(E_D='h2 * N h2 / (N h2 + M_e)', h2='REML (segment REMLX) on K over observed lines (expectation_features.reml_h2)',
                         M_e='1 / var(off-diagonal of K / mean(diag K)), K built on the population own analysis lines',
                         N='lines with the metabolite measured', Y_G='pooled outer random 5-fold R2 of LIN-G (atlas run_base G arm)',
                         Y_T='R2(LIN-GT) - R2(LIN-G) on the same folds'),
        training=dict(M_e=fits['M_e'], CUBIC_leaf_M_e=fits['CUBIC_leaf_M_e'], table='stage2/out/train/expectation_training_table_A1.csv',
                      table_sha256=sha(tab), lopo='stage2/out/train/expectation_lopo.csv', lopo_sha256=sha(OUT / 'train' / 'expectation_lopo.csv')),
        validation=dict(populations=VALID, data_reading=READING, cv=CV_SETTING),
        estimands=ESTIMANDS,
        code=dict(expectation_features_py=sha(W / 'expectation_feature_pipeline' / 'expectation_features.py'), validation_populations_py=sha(S2 / 'validation_populations.py'),
                  runtime_manifest=F.runtime_files(W),
                  job_scripts={p.name: sha(p) for p in sorted(S2.glob('job_*.sh'))}))
    FRZ.mkdir(parents=True, exist_ok=True)
    jdump(rule, FRZ / 'expectation_frozen_rules.json')
    log('freeze written', sha256=sha(FRZ / 'expectation_frozen_rules.json'), a=rule['rule_A1']['a'], c=rule['rule_A1']['c'])


def load_frozen():
    fr, sums = FRZ / 'expectation_frozen_rules.json', FRZ / 'SHA256SUMS_prereg.txt'
    assert fr.exists() and sums.exists(), 'freeze/prereg step not completed: validation files must not be read'
    want = [ln.split()[0] for ln in sums.read_text().splitlines() if 'expectation_frozen_rules' in ln]
    assert want and want[0] == sha(fr), 'fixed rule file differs from its pre-specified hash'
    return json.load(open(fr))


# ------------------------------------------------------------------------------------------------ validation loaders
def qc_thin(G):
    G = np.asarray(G, np.float32)
    ok = np.isfinite(G)
    p = np.where(ok, G, 0).sum(0) / np.maximum(ok.sum(0), 1) / 2
    idx = np.flatnonzero((ok.mean(0) >= CALL_MIN) & (np.minimum(p, 1 - p) >= MAF_MIN))
    npass = len(idx)
    idx = idx[every_k(npass)]
    return G[:, idx], dict(markers_in=int(G.shape[1]), markers_pass_qc=int(npass), markers_used=int(len(idx)))


def code_alleles(A):
    A = np.asarray(A, dtype='<U8')
    n, m = A.shape
    bases = np.array(['A', 'C', 'G', 'T'])
    cnt = np.stack([(A == b).sum(0) for b in bases], 1)
    order = np.argsort(-cnt, axis=1, kind='stable')
    G = np.full((n, m), np.nan, np.float32)
    for j in range(m):
        if cnt[j, order[j, 0]] == 0:
            continue
        G[A[:, j] == bases[order[j, 0]], j] = 0
        if cnt[j, order[j, 1]] > 0:
            G[A[:, j] == bases[order[j, 1]], j] = 2
    return G


def safe_class(F, name):
    try:
        return F.class_from_name(name) if name else ''
    except Exception:
        return ''


def load_matsuda(F, nproc):
    import xlrd
    sh = xlrd.open_workbook(str(INP / 'matsuda_tpj0081-0013-sd7.xls')).sheet_by_index(0)
    hdr = [str(v).strip() for v in sh.row_values(1)]
    assert hdr[:2] == ['ID', 'Annotation'], hdr[:3]
    cult = [h for h in hdr[2:] if h]
    pid, ann, Y = [], [], []
    for i in range(2, sh.nrows):
        r = sh.row_values(i)
        if str(r[0]).strip() == '':
            continue
        pid.append(str(r[0]).strip())
        ann.append(str(r[1]).strip())
        Y.append([num(v) for v in r[2:2 + len(cult)]])
    Y = np.asarray(Y, float).T
    gs = xlrd.open_workbook(str(INP / 'yonemaru_pone.0032982.s004.xls')).sheet_by_index(0)
    gh = [str(v).strip() for v in gs.row_values(1)]
    assert gh[1] == 'chr', gh[:3]
    gcult = gh[6:]
    gidx = {norm(cn): k for k, cn in enumerate(gcult) if cn}
    calls = []
    for i in range(2, gs.nrows):
        r = gs.row_values(i)
        if str(r[0]).strip() == '' or not np.isfinite(num(r[1])):
            continue
        calls.append([str(v).strip().upper() for v in r[6:6 + len(gcult)]])
    calls = np.asarray(calls, dtype=object)
    lines = [k for k, cn in enumerate(cult) if norm(cn) in gidx]
    G = code_alleles(calls[:, [gidx[norm(cult[k])] for k in lines]].T)
    nm = [re.split(r'_(?=\d)', a)[0].strip() if a and a.lower() not in ('nan', '-', 'unknown', 'n.d.') else '' for a in ann]
    return dict(ids=[cult[k] for k in lines], names=[f'{p}|{a}' if a else p for p, a in zip(pid, ann)], Y=Y[lines], G=G,
                X=None, genes=None, x_kind=None, keys=[norm(x) for x in nm], class_scheme='atlas',
                class_labels=[safe_class(F, x) for x in nm],
                info=dict(n_peaks=len(pid), n_cultivars_M=len(cult), n_matched_G=len(lines), n_snps_table=len(calls),
                          n_annotated=int(sum(bool(x) for x in nm))))


def katz_h5():
    hits = sorted((S2 / 'work' / 'katz_hdf5').rglob('imputed_snps_binary.hdf5'))
    assert hits, 'Katz HDF5 not extracted'
    return hits[0]


def katz_genotypes(hp, cols):
    import h5py
    cols = np.asarray(cols, int)
    order = np.argsort(cols)
    sc, inv, step = cols[order], np.argsort(order), 100000
    with h5py.File(hp, 'r') as f:
        ds = f['snps']
        m = ds.shape[0]
        passing = []
        for s in range(0, m, step):
            x = ds[s:min(m, s + step), :][:, sc]
            valid = (x == 0) | (x == 1)
            nv = valid.sum(1)
            p = np.where(valid, x, 0).sum(1) / np.maximum(nv, 1)
            passing.append(np.flatnonzero((nv / len(sc) >= CALL_MIN) & (np.minimum(p, 1 - p) >= MAF_MIN)) + s)
        passing = np.concatenate(passing)
        npass = len(passing)
        chosen = passing[every_k(npass)]
        G = np.full((len(sc), len(chosen)), np.nan, np.float32)
        pos = 0
        for s in range(0, m, step):
            sel = chosen[(chosen >= s) & (chosen < s + step)]
            if len(sel) == 0:
                continue
            x = ds[s:min(m, s + step), :][sel - s][:, sc].astype(np.float32)
            x[(x != 0) & (x != 1)] = np.nan
            G[:, pos:pos + len(sel)] = 2 * x.T
            pos += len(sel)
    log('katz genotypes', snps=int(m), passing=int(npass), used=int(len(chosen)), lines=int(len(cols)))
    return G[inv]


def load_katz(pop, F, nproc):
    import openpyxl
    import h5py
    wb = openpyxl.load_workbook(str(INP / 'katz_elife-67784-supp1-v2_GSLdata.xlsx'), read_only=True, data_only=True)
    rows = list(wb['D. GSLs_data emmeans'].iter_rows(values_only=True))
    wb.close()
    hdr = [str(v).strip() if v is not None else '' for v in rows[0]]
    i0, i1 = hdr.index('3OHP'), hdr.index('8MTder')
    gsl = hdr[i0:i1 + 1]
    body = [r for r in rows[1:] if r and r[0] not in (None, '')]
    cs = [str(r[0]).strip() for r in body]
    Yall = np.array([[num(v) for v in r[i0:i1 + 1]] for r in body], float)
    mpd = pd.read_csv(INP / 'katz_1001genomes_mapping.csv', dtype=str)
    cs2eco = {}
    for e, c_ in zip(mpd.ecotype_id.str.strip(), mpd.CS.str.strip()):
        cs2eco.setdefault(c_, e)
    hp = katz_h5()
    with h5py.File(hp, 'r') as f:
        acc = [a.decode() if isinstance(a, bytes) else str(a) for a in f['accessions'][:]]
    accidx = {a: k for k, a in enumerate(acc)}
    lines, seen = [], set()
    for k, c_ in enumerate(cs):
        e = cs2eco.get(c_)
        if e is not None and e in accidx and e not in seen:
            lines.append((k, e))
            seen.add(e)
    info = dict(n_M_rows=len(cs), n_GM=len(lines), n_gsl=len(gsl))
    X = genes = None
    if pop == 'Katz_GTM':
        tx = pd.read_csv(INP / 'katz_GSE80744_normCounts_k4.tsv.gz', sep='\t', index_col=0)
        tcol = {(str(cn)[1:] if str(cn).startswith('X') else str(cn)): cn for cn in tx.columns}
        lines = [(k, e) for k, e in lines if e in tcol]
        X = tx[[tcol[e] for k, e in lines]].T.to_numpy(np.float32)
        genes = [str(g) for g in tx.index]
        info.update(n_GTM=len(lines), n_genes=len(genes))
    ids = [e for k, e in lines]
    return dict(ids=ids, names=gsl, Y=Yall[[k for k, e in lines]], G=katz_genotypes(hp, [accidx[e] for e in ids]), X=X,
                genes=genes, x_kind='amp_fpkm' if X is not None else None, keys=[norm(g) for g in gsl], class_scheme='gsl',
                class_labels=['glucosinolate'] * len(gsl), info=info)


def g282_name(s):
    s = re.sub(r'^282set_', '', str(s).strip())
    s = re.sub(r'(?i)goodman-?buckler', '', s)
    return re.sub(r'[^A-Z0-9]', '', s.upper())


def hmp_files():
    fs = sorted(INP.glob('merged_flt_c*.hmp321.onlyRNAset_MAFover005.KNNi.hmp.txt.tar.gz'),
                key=lambda p: int(re.search(r'_c(\d+)\.', p.name).group(1)))
    assert len(fs) == 10, [p.name for p in fs]
    return fs


def hmp_taxa(path):
    import tarfile
    with tarfile.open(path, 'r|gz') as tf:
        for m in tf:
            if m.isfile():
                return tf.extractfile(m).readline().decode().rstrip('\n').split('\t')[11:]


def hmp_parse(args):
    """One chromosome: IUPAC -> 0 (first allele) / 2 (second) / 1 (het), N -> -1; QC on the analysis columns only."""
    import tarfile
    path, cols, out = args
    cols = np.asarray(cols, int)
    het = np.zeros(256, bool)
    het[list(b'RYSWKM')] = True
    res, nlines = [], 0
    with tarfile.open(path, 'r|gz') as tf:
        for m in tf:
            if not m.isfile():
                continue
            fh = tf.extractfile(m)
            fh.readline()
            for line in fh:
                nlines += 1
                parts = line.rstrip(b'\r\n').split(b'\t')
                al = parts[1].split(b'/')
                if len(al) != 2 or len(al[0]) != 1 or len(al[1]) != 1:
                    continue
                fl = parts[11:]
                joined = b''.join(fl)
                g = np.frombuffer(joined, dtype=np.uint8) if len(joined) == len(fl) else np.array([f[0] if f else 78 for f in fl], np.uint8)
                g = g[cols]
                code = np.full(len(g), -1, np.int8)
                code[het[g]] = 1
                code[g == al[0][0]] = 0
                code[g == al[1][0]] = 2
                ok = code >= 0
                nv = int(ok.sum())
                if nv < CALL_MIN * len(g):
                    continue
                p = code[ok].sum() / (2.0 * nv)
                if min(p, 1 - p) < MAF_MIN:
                    continue
                res.append(code)
            break
    A = np.asarray(res, np.int8) if res else np.zeros((0, len(cols)), np.int8)
    np.save(out, A)
    return str(out), int(len(res)), nlines


def load_g282(pop, F, nproc):
    import openpyxl
    tissue, ttis = ('Tip', 'L3Tip') if pop == 'G282_tip' else ('Base', 'L3Base')
    wb = openpyxl.load_workbook(str(INP / 'zhou2019_supplemental_datasets_1_13.xlsx'), read_only=True, data_only=True)
    blocks = {}
    for mode, sheet in (('pos', 'Supplemental Dataset 1'), ('neg', 'Supplemental Dataset 2')):
        rows = list(wb[sheet].iter_rows(values_only=True))
        hdr = rows[9]
        cols = {}
        for j, h in enumerate(hdr):
            if isinstance(h, str) and h.startswith(tissue) and not re.search(r'(?i)ctrl|control', h):
                cols.setdefault(g282_name(h[len(tissue):]), []).append(j)
        names = sorted(cols)
        lab, vals = [], []
        for r in rows[10:]:
            if r is None or r[0] is None or not str(r[0]).strip():
                continue
            lab.append(str(r[0]).strip())
            v = []
            for nm_ in names:
                x = [num(r[j]) for j in cols[nm_]]
                x = [y for y in x if np.isfinite(y)]
                v.append(float(np.mean(x)) if x else np.nan)
            vals.append(v)
        blocks[mode] = (lab, {nm_: i for i, nm_ in enumerate(names)}, np.asarray(vals, float), sum(len(v) > 1 for v in cols.values()))
    rows4 = list(wb['Supplemental Dataset 4'].iter_rows(values_only=True))
    wb.close()
    lib = []
    for r in rows4[11:]:
        if not r or r[0] is None:
            continue
        vv = [v for v in r if v is not None]
        if isinstance(vv[-1], str) and not re.fullmatch(r'\s*[0-9.]+\s*', vv[-1]):
            lib.append((num(r[0]) * 60.0, num(r[1]), vv[-1].strip()))
    labN = blocks['neg'][0]

    def mzrt(s):
        mm = re.match(r'^\s*\w+\s*/\s*([0-9.]+)\s*/\s*([0-9.]+)', s)
        return (float(mm.group(1)), float(mm.group(2))) if mm else (np.nan, np.nan)
    MZ = np.array([mzrt(s) for s in labN], float)
    name_of = {}
    for rt_s, mz, nm_ in lib:
        dmz, drt = np.abs(MZ[:, 0] - mz), np.abs(MZ[:, 1] - rt_s)
        ok = np.flatnonzero((dmz <= 0.005) & (drt <= 6.0))
        if len(ok):
            j = int(ok[np.lexsort((dmz[ok], drt[ok]))][0])
            name_of.setdefault(j, nm_)
    with gzip.open(INP / 'kremling2018_fpm_allTissues.txt.gz', 'rt') as f:
        genes = f.readline().split()[1:]
        acc = {}
        for line in f:
            sp = line.split(maxsplit=1)
            parts = sp[0].split('_')
            # sample names are <batch>[_<id>]_<tissue>_<line>_<barcode>: locate the tissue field (post-freeze bug fix)
            if ttis not in parts or parts.index(ttis) > len(parts) - 3:
                continue
            ti = parts.index(ttis)
            acc.setdefault(g282_name('_'.join(parts[ti + 1:-1])), []).append(np.array(sp[1].split(), np.float64))
    tl = {k: np.mean(v, 0) for k, v in acc.items()}
    gf = hmp_files()
    taxa = [g282_name(t) for t in hmp_taxa(gf[0])]
    Mlines = set(blocks['pos'][1]) | set(blocks['neg'][1])
    lines, gcols, seen = [], [], set()
    for j, t in enumerate(taxa):
        if t in Mlines and t in tl and t not in seen:
            lines.append(t)
            gcols.append(j)
            seen.add(t)
    gdir = OUT / 'valid' / pop / 'geno'
    gdir.mkdir(parents=True, exist_ok=True)
    for p_ in gf[1:]:
        assert [g282_name(t) for t in hmp_taxa(p_)] == taxa, 'taxa order differs in ' + p_.name
    with mp.get_context('fork').Pool(min(nproc, 10)) as pool:
        parts = pool.map(hmp_parse, [(str(p_), gcols, str(gdir / f'c{i + 1:02d}.npy')) for i, p_ in enumerate(gf)])
    total = sum(n for _, n, _ in parts)
    sel = every_k(total)
    G = np.empty((len(lines), len(sel)), np.float32)
    off = pos = 0
    for path_, n, _ in parts:
        A = np.load(path_)
        s = sel[(sel >= off) & (sel < off + n)] - off
        x = A[s].T.astype(np.float32)
        x[x < 0] = np.nan
        G[:, pos:pos + len(s)] = x
        pos += len(s)
        off += n
    Ys, names, keys, labels = [], [], [], []
    for mode in ('pos', 'neg'):
        lab, idx, vals, _ = blocks[mode]
        Yb = np.full((len(lines), len(lab)), np.nan)
        for i, l in enumerate(lines):
            if l in idx:
                Yb[i] = vals[:, idx[l]]
        Ys.append(Yb)
        names += lab
        for j in range(len(lab)):
            nm_ = name_of.get(j, '') if mode == 'neg' else ''
            keys.append(norm(nm_) if nm_ else '')
            labels.append(safe_class(F, nm_))
    X = np.stack([tl[l] for l in lines]).astype(np.float32)
    info = dict(tissue=tissue, n_M_lines_pos=len(blocks['pos'][1]), n_M_lines_neg=len(blocks['neg'][1]), n_T_lines=len(tl),
                n_G_taxa=len(taxa), n_lines=len(lines), n_features_pos=len(blocks['pos'][0]), n_features_neg=len(labN),
                n_duplicate_line_columns=dict(pos=blocks['pos'][3], neg=blocks['neg'][3]), n_library_matches=len(lib),
                n_features_annotated=len(name_of), snps_read=int(sum(nl for _, _, nl in parts)), snps_pass_qc=int(total),
                snps_used=int(len(sel)), n_genes=len(genes))
    return dict(ids=lines, names=names, Y=np.concatenate(Ys, 1), G=G, X=X, genes=genes, x_kind='amp_fpkm', keys=keys,
                class_scheme='atlas', class_labels=labels, info=info)


# ------------------------------------------------------------------------------------------------ step 3: validation
def _no_scan(self, rows, y, fit, eig, unit):
    return float('nan')


def run_unit(args):
    """One fold x target chunk of the production run_base (P7 scan skipped; locked CV setting)."""
    pop, fold, k, idx = args
    import expectation_features as F
    C, Mo = F.bind_runtime(str(W), None)
    Mo.Genetics.largest_share = _no_scan
    name = f'{pop}__c{k:03d}'
    dest = C.OUT / 'results' / 'base' / f'{name}_random_{fold}.npz'
    if dest.exists():
        return pop, fold, k, 'cached'
    base_load = C.load

    def load(ds):
        D = base_load(pop)
        D['Y'] = np.asarray(D['Y'][:, idx])
        D['targets'] = [D['targets'][i] for i in idx]
        D['compounds'] = [D['compounds'][i] for i in idx]
        D['name'] = ds
        return D
    Mo.load = load
    t0 = time.time()
    try:
        Mo.run_base(name, 'random', int(fold))
    except Exception as e:
        log('unit FAILED', pop=pop, fold=fold, chunk=k, error=repr(e), tb=traceback.format_exc()[-2000:])
        raise
    return pop, fold, k, round(time.time() - t0, 1)


def merge_chunks(C, pop, chunks, nfold=5):
    D = C.load(pop)
    nt = len(D['targets'])
    arms = ['y', 'G'] + (['T', 'GT', 'PC10'] if D['has_T'] else [])
    rb = C.OUT / 'results' / 'base'
    for fold in range(nfold):
        parts = [np.load(rb / f'{pop}__c{k:03d}_random_{fold}.npz') for k in range(len(chunks))]
        test = parts[0]['test']
        assert all(np.array_equal(p['test'], test) for p in parts)
        out = {a: np.full((nt, len(test)), np.nan) for a in arms}
        p7 = np.full(nt, np.nan)
        for p, idx in zip(parts, chunks):
            assert list(p['targets']) == [D['targets'][i] for i in idx]
            for a in arms:
                out[a][idx] = p[a]
            p7[idx] = p['p7']
        tmp = rb / f'{pop}_random_{fold}.tmp.npz'
        np.savez_compressed(tmp, **out, p7=p7, test=test, targets=np.asarray(D['targets']))
        tmp.replace(rb / f'{pop}_random_{fold}.npz')


def cmd_runpop(pop, nproc):
    frz = load_frozen()
    st = frz['validation']['populations'][pop]
    assert st['available'], st.get('reason')
    import expectation_features as F
    C, Mo = F.bind_runtime(str(W), None)
    od = OUT / 'valid' / pop
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loader = {'Matsuda175': load_matsuda, 'Katz_GM': load_katz, 'Katz_GTM': load_katz, 'G282_tip': load_g282, 'G282_base': load_g282}[pop]
    d = loader(F, nproc) if pop == 'Matsuda175' else loader(pop, F, nproc)
    G, gq = qc_thin(d['G'])
    log('loaded', pop=pop, n_lines=len(d['ids']), n_metabolites=len(d['names']), genotype_qc=gq, info=d['info'])
    elig = F.prepare_population(C, pop, d['ids'], d['names'], d['Y'], G, X=d['X'], genes=d['genes'], kind=d['x_kind'], K=None,
                                seed=st['partition_seed'], boot_seed=st['bootstrap_seed'],
                                extra=dict(expectation_population=pop, T_design=st['T_design']))
    md = C.read(C.OUT / 'setup' / pop / 'metadata.json')
    keep = [int(j) for j in md['source_columns']]
    jdump(dict(population=pop, eligibility=elig, genotype_qc=gq, info=d['info'], n_lines=len(d['ids']), keys=[d['keys'][j] for j in keep],
               class_labels=[d['class_labels'][j] for j in keep], class_scheme=d['class_scheme'], t_load=time.time() - t0), od / 'prep.json')
    del d, G
    nt = len(md['targets'])
    chunks = [list(map(int, c)) for c in np.array_split(np.arange(nt), max(1, min(st['n_chunks'], nt)))]
    units = [(pop, f, k, idx) for f in range(5) for k, idx in enumerate(chunks)]
    t1 = time.time()
    with mp.get_context('fork').Pool(max(1, min(nproc, len(units)))) as pool:
        done = pool.map(run_unit, units, chunksize=1)
    log('cv units done', pop=pop, n_units=len(units), seconds=round(time.time() - t1), slowest=max((u[3] for u in done if u[3] != 'cached'), default=0))
    merge_chunks(C, pop, chunks)
    eq = None
    if pop == 'Matsuda175':   # equivalence check of the chunked execution on one fold
        Mo.Genetics.largest_share = _no_scan
        base_load = C.load
        Mo.load = lambda ds: dict(base_load(pop), name=ds)
        Mo.run_base(f'{pop}__full', 'random', 0)
        a = np.load(C.OUT / 'results' / 'base' / f'{pop}__full_random_0.npz')
        b = np.load(C.OUT / 'results' / 'base' / f'{pop}_random_0.npz')
        eq = float(np.nanmax(np.abs(a['G'] - b['G'])))
        Mo.load = base_load
        log('chunk equivalence', pop=pop, fold=0, max_abs_diff_G=eq)
    pj = json.load(open(od / 'prep.json'))
    rows = F.feature_table(C, Mo, pop, class_scheme=pj['class_scheme'], class_labels=pj['class_labels'], T_design=st['T_design'])
    for r, j, kk in zip(rows, keep, pj['keys']):
        r.update(population=pop, compound_key=kk, source_column=j)
    df = pd.DataFrame(rows)
    df.to_csv(od / f'expectation_valid_{pop}.csv', index=False)
    jdump(dict(population=pop, n_lines=pj['n_lines'], n_metabolites=len(df), M_e=float(df.M_e.iloc[0]) if len(df) else None,
               eligibility=elig, genotype_qc=gq, info=pj['info'], chunk_equivalence_max_abs_diff=eq, n_units=len(units),
               seconds=round(time.time() - t0)), od / 'summary.json')
    log('valid done', pop=pop, n_rows=len(df), seconds=round(time.time() - t0))


# ------------------------------------------------------------------------------------------------ step 4: estimands
def cmd_estimands():
    frz = load_frozen()
    a, c = frz['rule_A1']['a'], frz['rule_A1']['c']
    parts = [pd.read_csv(OUT / 'valid' / p / f'expectation_valid_{p}.csv') for p in VALID if (OUT / 'valid' / p / f'expectation_valid_{p}.csv').exists()]
    if not parts:
        log('estimands: no validation table yet')
        return
    V = pd.concat(parts, ignore_index=True)
    V['pred_A0'], V['pred_A1'] = V.E_D, a * V.E_D + c
    V.to_csv(OUT / 'expectation_validation_table.csv', index=False)
    est = []

    def add(pop, estimand, rule, stat, n, value, lohi=(np.nan, np.nan), note=''):
        est.append(dict(population=pop, estimand=estimand, rule=rule, statistic=stat, n=int(n), estimate=float(value),
                        ci_lo=float(lohi[0]), ci_hi=float(lohi[1]), note=note))

    for k, pop in enumerate(V.population.unique()):
        dall = V[V.population == pop]
        d = dall[np.isfinite(dall.E_D) & np.isfinite(dall.Y_G)]
        n = len(d)
        add(pop, 'summary', '', 'n_metabolites_after_QC', len(dall), len(dall))
        if n < 3:
            continue
        for stat, val in (('M_e', d.M_e.iloc[0]), ('median_h2', d.h2.median()), ('median_E_D', d.E_D.median()), ('median_Y_G', d.Y_G.median()),
                          ('median_N', d.N.median())):
            add(pop, 'summary', '', stat, n, val)
        o, p0, p1 = d.Y_G.to_numpy(float), d.pred_A0.to_numpy(float), d.pred_A1.to_numpy(float)
        bt = boot(o, {'A0': p0, 'A1': p1}, 7000 + k)
        e0, e1 = met(o, p0), met(o, p1)
        note = 'descriptive (Katz primary V1/V2 population is Katz_GM)' if pop == 'Katz_GTM' else ''
        add(pop, 'V1', 'E_D', 'spearman_rho(E_D, Y_G)', n, e0[0], ci(bt['A0'][:, 0]), note)
        for rule, e, b in (('A1', e1, bt['A1']), ('A0', e0, bt['A0'])):
            add(pop, 'V2', rule, 'calibration_slope(obs on pred)', n, e[1], ci(b[:, 1]), note)
            add(pop, 'V2', rule, 'median_absolute_error', n, e[2], ci(b[:, 2]), note)
            add(pop, 'V2', rule, 'median_bias(pred - obs)', n, e[3], ci(b[:, 3]), note)
        dd, bd = e1 - e0, bt['A1'] - bt['A0']
        add(pop, 'secondary_A1_vs_A0', 'A1-A0', 'slope_difference', n, dd[1], ci(bd[:, 1]), note)
        add(pop, 'secondary_A1_vs_A0', 'A1-A0', 'mae_difference', n, dd[2], ci(bd[:, 2]), note)
        tdes = frz['validation']['populations'][pop]['T_design']
        dt = dall[np.isfinite(dall.Y_T)] if 'Y_T' in dall.columns else dall.iloc[0:0]
        if tdes == 'unmatched' and len(dt) >= 3:
            y = dt.Y_T.to_numpy(float)
            rng = np.random.default_rng([SEED, 8000 + k])
            bm = np.array([np.median(y[rng.integers(0, len(y), len(y))]) for _ in range(NBOOT)])
            add(pop, 'V4', 'B', 'median_Y_T', len(y), np.median(y), ci(bm), 'Rule B predicts about 0 (unmatched T)')
        if tdes == 'matched' and len(dt):
            add(pop, 'summary', '', 'median_Y_T_all_features', len(dt), dt.Y_T.median())
            dm = dt[dt.class3.isin(['primary', 'secondary'])]
            yp, ys = dm.Y_T[dm.class3 == 'primary'].to_numpy(float), dm.Y_T[dm.class3 == 'secondary'].to_numpy(float)
            for cls, yy in (('primary', yp), ('secondary', ys)):
                if len(yy):
                    add(pop, 'V3_parts', 'B', f'median_Y_T_{cls}', len(yy), np.median(yy))
            if len(yp) and len(ys):
                rng = np.random.default_rng([SEED, 9000 + k])
                b3 = np.array([np.median(yp[rng.integers(0, len(yp), len(yp))]) - np.median(ys[rng.integers(0, len(ys), len(ys))])
                               for _ in range(NBOOT)])
                add(pop, 'V3', 'B', 'median_Y_T_primary_minus_secondary', len(yp) + len(ys), np.median(yp) - np.median(ys), ci(b3),
                    'n primary %d, secondary %d%s' % (len(yp), len(ys), '; descriptive (< 10 per class)' if min(len(yp), len(ys)) < 10 else ''))
            else:
                add(pop, 'V3', 'B', 'median_Y_T_primary_minus_secondary', len(yp) + len(ys), np.nan, note='not estimable: n primary %d, secondary %d' % (len(yp), len(ys)))
    TT = pd.read_csv(OUT / 'train' / 'expectation_training_table_A1.csv')
    TT = TT[TT.has_valid_G.astype(str).str.lower().eq('true') & np.isfinite(TT.E_D) & np.isfinite(TT.Y_G)]
    TT = TT[~TT.compound.astype(str).str.match(r'(?i)^(m\d{4}-[ls]|mr\d+)$')].copy()
    TT['nkey'] = TT.compound.astype(str).map(norm)
    pairs = []
    for src, tgt in frz['rule_C']['pairs']:
        Ss = TT[TT.dataset == src]
        Tg = V[(V.population == tgt) & np.isfinite(V.Y_G) & (V.compound_key.fillna('').astype(str) != '')]
        for _, t in Tg.iterrows():
            hit = Ss[Ss.nkey == str(t.compound_key)]
            if not len(hit):
                continue
            s = hit.iloc[0]
            ed_new = s.h2 * (t.N * s.h2) / (t.N * s.h2 + t.M_e)
            pairs.append(dict(source=src, target=tgt, compound_source=s.compound, compound_target=t.compound, key=t.compound_key,
                              R2_source=s.Y_G, E_D_source=s.E_D, E_D_new=ed_new,
                              pred_C=s.Y_G * ed_new / s.E_D if s.E_D > 0 else np.nan, Y_G_target=t.Y_G))
    PCd = pd.DataFrame(pairs)
    PCd.to_csv(OUT / 'expectation_ruleC_validation_pairs.csv', index=False)
    for src, tgt in frz['rule_C']['pairs']:
        g = PCd[(PCd.source == src) & (PCd.target == tgt)] if len(PCd) else PCd
        g = g[np.isfinite(g.pred_C) & np.isfinite(g.Y_G_target)] if len(g) else g
        if tgt not in set(V.population):
            continue
        if len(g) >= 3:
            o, p = g.Y_G_target.to_numpy(float), g.pred_C.to_numpy(float)
            bt = boot(o, {'C': p}, 9500 + len(est))
            add(tgt, 'secondary_ruleC', f'C:{src}->{tgt}', 'spearman_rho(pred_C, Y_G)', len(g), met(o, p)[0],
                ci(bt['C'][:, 0]) if len(g) >= 10 else (np.nan, np.nan), '' if len(g) >= 10 else 'descriptive (n < 10)')
        else:
            add(tgt, 'secondary_ruleC', f'C:{src}->{tgt}', 'spearman_rho(pred_C, Y_G)', len(g), np.nan, note='fewer than 3 matched compounds')
    pd.DataFrame(est).to_csv(OUT / 'expectation_validation_estimands.csv', index=False)
    log('estimands done', n_rows=len(est), populations=list(V.population.unique()), rule_C_pairs=len(PCd))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'train':
            cmd_train()
        elif cmd == 'freeze':
            cmd_freeze()
        elif cmd == 'runpop':
            cmd_runpop(sys.argv[2], int(sys.argv[3]))
        elif cmd == 'estimands':
            cmd_estimands()
        else:
            raise SystemExit('unknown command ' + cmd)
    except Exception as e:
        log('FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        sys.exit(1)
