# -*- coding: utf-8 -*-
"""practical_analysis.py -- paper 1, practical value as numbers (2026-11-19). Local (PC) aggregation only.
Inputs: expectation tables (artifacts), S01_per_target_r.csv, per_target_arms_ipk.csv, the 66-comparison table, the accuracy main
table, and two files produced on the server by practical_run.py (pv_dl/per_metabolite_r_LING_stored.csv.gz, pv_dl/lc_per_target.csv.gz),
plus the stored learning-curve predictions (reports/step8_20261023)."""
import os, json, re, glob
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
B = "inputs/"
P = {'train': B + "expectation_training_table_A1.csv",
     'val': B + "expectation_validation_table.csv",
     'flag': B + "expectation_A4_flagleaf_blind.csv",
     'acc': B + "accuracy_main_table.csv",
     'c66': B + "comparison_66.csv"}
T = {k: pd.read_csv(p) for k, p in P.items()}
# S01_per_target_r.csv (per-target r and R2 of the atlas, Supplementary Table 2a source) and per_target_arms_ipk.csv (IPK arms, topic 15)
if 'S01_PATH' not in globals():
    S01_PATH = B + "S01_per_target_r.csv"
    R29_PATH = B + "per_target_arms_ipk.csv"
S01 = pd.read_csv(S01_PATH)
R29 = pd.read_csv(R29_PATH)
ST = pd.read_csv('pv_dl/per_metabolite_r_LING_stored.csv.gz', dtype={'target_id': str})
LC = pd.read_csv('pv_dl/lc_per_target.csv.gz').rename(columns={'in_r30p_panel': 'in_model_panel'})  # server column name of the model-panel flag
R8 = os.path.join("maize_project", "reports", "step8_20261023")
NB, SEED = 2000, 20261119
checks = {}

# ------------------------------------------------------------------ master table: expectation and LIN-G accuracy
rows = []
f = T['flag'].copy(); f['target_id'] = f.source_column.astype(str)
a = f.merge(ST[['dataset', 'target_id', 'r_LING', 'R2_LING']].rename(columns={'dataset': 'population'}), on=['population', 'target_id'], how='left')
checks['flagleaf_max_abs_R2_diff_vs_table'] = float(np.nanmax(np.abs(a.blind_R2_LING - a.R2_LING)))
for _, x in a.iterrows():
    rows.append((x.population, 'held-out lines (E_D from 171 lines, accuracy on 100 other lines)', x['compound'], x.E_D, x.h2, x.r_LING, x.R2_LING))
v = T['val']
VALS = ['Matsuda175', 'Katz_GM', 'G282_tip', 'G282_base', 'G282_kernel_GM']
vv = v[v.dataset.isin(VALS)].merge(ST[['dataset', 'target_id', 'r_LING', 'R2_LING']], left_on=['dataset', 'compound_id'], right_on=['dataset', 'target_id'], how='left')
checks['validation_max_abs_R2_diff_vs_table'] = float(np.nanmax(np.abs(vv.R2_G - vv.R2_LING)))
for _, x in vv.iterrows():
    rows.append((x.dataset, 'independent population (E_D and 5-fold accuracy from the same lines)', x.compound_id, x.E_D, x.h2, x.r_LING, x.R2_LING))
t = T['train']; t = t[t.E_D.notna()]
g = S01[S01.layer == 'G'][['dataset', 'target_id', 'r']]
for ds in ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel', 'Rice210']:
    d = t[t.dataset == ds].merge(g, left_on=['dataset', 'compound_id'], right_on=['dataset', 'target_id'], how='left')
    assert d.r.notna().all() and len(d) == (t.dataset == ds).sum()
    for _, x in d.iterrows():
        rows.append((ds, 'training dataset (E_D and 5-fold accuracy from the same lines)', x.compound_id, x.E_D, x.h2, x.r, x.Y_G))
d = t[t.dataset == 'IPK'].copy(); d['target_index'] = d.compound_id.str[3:].astype(int)
d = d.merge(R29[R29.scheme == 'random'][['target_index', 'r_G', 'R2_G']], on='target_index', how='left')
checks['IPK_max_abs_R2_diff_ipk_vs_training_table'] = float(np.abs(d.R2_G - d.Y_G).max())
for _, x in d.iterrows():
    rows.append(('IPK', 'training dataset (E_D and 5-fold accuracy from the same lines)', x.compound_id, x.E_D, x.h2, x.r_G, x.Y_G))
for ds in ['HZAU_leaf', 'HZAU_grain']:
    d = t[t.dataset == ds].merge(ST[ST.dataset == ds], left_on='compound_id', right_on='target_id', how='left')
    assert d.r_LING.notna().all()
    checks[ds + '_refit_vs_table_R2'] = dict(median_abs_diff=float(np.median(np.abs(d.Y_G - d.R2_LING))), max_abs_diff=float(np.abs(d.Y_G - d.R2_LING).max()),
                                             spearman=float(spearmanr(d.Y_G, d.R2_LING)[0]))
    for _, x in d.iterrows():
        rows.append((ds, 'training dataset (E_D and 5-fold accuracy from the same lines; LIN-G refitted for r)', x.compound_id, x.E_D, x.h2, x.r_LING, x.R2_LING))
M = pd.DataFrame(rows, columns=['dataset', 'design', 'target', 'E_D', 'h2', 'r', 'R2'])
assert M.r.notna().all() and M.E_D.notna().all()
M.to_csv('pv_out/per_metabolite_E_D_and_r.csv', index=False, encoding='utf-8-sig')
ORDER = ['Flagleaf_WW', 'Flagleaf_WL', 'Flagleaf_WLminusWW', 'Matsuda175', 'Katz_GM', 'CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel',
         'Rice210', 'HZAU_leaf', 'HZAU_grain', 'IPK', 'G282_tip', 'G282_base', 'G282_kernel_GM']
REQUESTED = ORDER[:13]

# ------------------------------------------------------------------ A. triage statistics
def auc(score, lab):
    n1 = int(lab.sum()); n0 = len(lab) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    R = rankdata(score)
    return float((R[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def topmask(E, q):
    k = int(np.ceil(q * len(E)))
    m = np.zeros(len(E), bool); m[np.argsort(-E, kind='stable')[:k]] = True
    return m

def pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (np.nan, np.nan, 0) if len(x) < 100 else (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), len(x))

QS = [('top10%', 0.10), ('top25%', 0.25), ('top50%', 0.50)]
ETHR = [0.10, 0.20, 0.30]
tri = []
for ds in ORDER:
    d = M[M.dataset == ds]
    E, r = d.E_D.values, d.r.values
    n = len(d)
    rng = np.random.default_rng([SEED, ORDER.index(ds)])
    idx = rng.integers(0, n, size=(NB, n))
    for thr in (0.3, 0.5):
        hit = r >= thr
        base = hit.mean()
        A = auc(E, hit)
        Ab = pct([auc(E[i], hit[i]) for i in idx])
        bot = ~topmask(E, 0.5)
        common = dict(block='enrichment', dataset=ds, design=d.design.iloc[0], requested=ds in REQUESTED, n_metabolites=n, r_threshold=thr,
                      share_all=base, n_reaching_all=int(hit.sum()), share_bottom_half=float(hit[bot].mean()), AUC=A, AUC_lo=Ab[0], AUC_hi=Ab[1])
        for lab, q in QS:
            m = topmask(E, q)
            sh = float(hit[m].mean())
            bs = []
            for i in idx:
                mi = topmask(E[i], q); hb = hit[i]
                bs.append(hb[mi].mean() / hb.mean() if hb.mean() > 0 else np.nan)
            lo, hi, nv = pct(bs)
            tri.append(dict(common, selection=lab, n_selected=int(m.sum()), share_selected=sh, n_reaching_selected=int(hit[m].sum()),
                            enrichment_ratio=(sh / base if base > 0 else np.nan), enr_lo=lo, enr_hi=hi, n_boot_valid=nv,
                            median_r_selected=float(np.median(r[m]))))
    for et in ETHR:
        m = E >= et
        bs_med, bs_sh = [], []
        for i in idx:
            mi = E[i] >= et
            if mi.sum() >= 3:
                bs_med.append(np.median(r[i][mi])); bs_sh.append((r[i][mi] >= 0.3).mean())
        lm, ls_ = pct(bs_med), pct(bs_sh)
        tri.append(dict(block='measurement_saved', dataset=ds, design=d.design.iloc[0], requested=ds in REQUESTED, n_metabolites=n, selection='E_D>=%.2f' % et,
                        E_D_threshold=et, n_predicted=int(m.sum()), frac_predicted=float(m.mean()),
                        median_r_predicted=(float(np.median(r[m])) if m.any() else np.nan), median_r_predicted_lo=lm[0], median_r_predicted_hi=lm[1],
                        share_r03_predicted=(float((r[m] >= 0.3).mean()) if m.any() else np.nan), share_r03_predicted_lo=ls_[0], share_r03_predicted_hi=ls_[1],
                        share_r05_predicted=(float((r[m] >= 0.5).mean()) if m.any() else np.nan),
                        n_measured=int((~m).sum()), median_r_measured=(float(np.median(r[~m])) if (~m).any() else np.nan),
                        share_r03_measured=(float((r[~m] >= 0.3).mean()) if (~m).any() else np.nan),
                        median_r_all=float(np.median(r)), share_r03_all=float((r >= 0.3).mean())))
TRI = pd.DataFrame(tri)
cols = ['block', 'dataset', 'design', 'requested', 'n_metabolites', 'r_threshold', 'selection', 'n_selected', 'n_reaching_selected', 'share_selected', 'share_all',
        'n_reaching_all', 'share_bottom_half', 'enrichment_ratio', 'enr_lo', 'enr_hi', 'n_boot_valid', 'AUC', 'AUC_lo', 'AUC_hi', 'median_r_selected',
        'E_D_threshold', 'n_predicted', 'frac_predicted', 'median_r_predicted', 'median_r_predicted_lo', 'median_r_predicted_hi', 'share_r03_predicted',
        'share_r03_predicted_lo', 'share_r03_predicted_hi', 'share_r05_predicted', 'n_measured', 'median_r_measured', 'share_r03_measured', 'median_r_all', 'share_r03_all']
TRI = TRI[cols]
TRI.to_csv('pv_out/practical_triage.csv', index=False, encoding='utf-8-sig')

# ------------------------------------------------------------------ B. learning curves (new fits, model-panel LIN models)
def boot_targets(n, key):
    return np.random.default_rng([SEED, 99, key]).integers(0, n, size=(NB, n))

lcrows = []
C66 = T['c66']; ACC = T['acc']
C66NAME = {'CUBIC_leaf': 'CUBIC_leaf', 'Rice210': 'Rice210', 'HZAU_leaf': 'HZAU_leaf', 'IPK': 'IPK_canola'}
key = 0
LCG = pd.read_csv('pv_dl/lc_genetic_per_target.csv.gz').rename(columns={'in_r30p_panel': 'in_model_panel'})
for split, LCx, src in [('random', LC, 'new fits 2026-11-19 (practical_run.py lc): 10 repeats x random 5-fold, nested subsets'),
                        ('relatedness', LCG, 'new fits 2026-11-19 (practical_run.py lcg): fixed relatedness-based 5 folds (genetic clusters kept together), 10 repeats of nested random subsets')]:
    tb = LCx.groupby(['dataset', 'layer', 'frac', 'target', 'in_model_panel'], as_index=False).agg(r=('r', 'mean'), R2=('R2', 'mean'), n_train=('n_train_mean', 'mean'))
    for ds in ['CUBIC_leaf', 'CUBIC_kernel', 'Rice210', 'HZAU_leaf', 'IPK']:
        for layer in ['G', 'T']:
            for tset in ['all', 'model panel']:
                d = tb[(tb.dataset == ds) & (tb.layer == layer)]
                if tset == 'model panel':
                    d = d[d.in_model_panel]
                if d.empty or (tset == 'model panel' and ds in ('CUBIC_leaf', 'CUBIC_kernel')):
                    continue
                key += 1
                piv = d.pivot(index='target', columns='frac', values='r'); pR2 = d.pivot(index='target', columns='frac', values='R2')
                ntr = d.groupby('frac').n_train.first()
                n = len(piv); idx = boot_targets(n, key)
                base = dict(source=src, dataset=ds, layer=layer, split=split,
                            target_set=tset, n_targets=n)
                for fr in [0.25, 0.5, 0.75, 1.0]:
                    x = piv[fr].values
                    lo, hi, _ = pct([np.median(x[i]) for i in idx])
                    lcrows.append(dict(base, row_type='curve', frac=fr, n_train=float(ntr[fr]), median_r=float(np.median(x)), median_r_lo=lo, median_r_hi=hi,
                                       share_r03=float((x >= 0.3).mean()), share_r05=float((x >= 0.5).mean()), median_R2=float(np.median(pR2[fr].values))))
                for f0, f1 in [(0.5, 1.0), (0.25, 0.5)]:
                    x0, x1 = piv[f0].values, piv[f1].values
                    dm = np.median(x1) - np.median(x0); mp = np.median(x1 - x0)
                    l1, h1, _ = pct([np.median(x1[i]) - np.median(x0[i]) for i in idx]); l2, h2, _ = pct([np.median((x1 - x0)[i]) for i in idx])
                    lcrows.append(dict(base, row_type='gain_doubling', gain_label='%d%% -> %d%% of training lines (n %.0f -> %.0f)' % (f0 * 100, f1 * 100, ntr[f0], ntr[f1]),
                                       frac=f1, n_train=float(ntr[f1]), gain_diff_of_medians=float(dm), gain_dm_lo=l1, gain_dm_hi=h1, gain_median_paired=float(mp),
                                       gain_mp_lo=l2, gain_mp_hi=h2, share_targets_positive=float((x1 > x0).mean()),
                                       gain_median_R2=float(np.median(pR2[f1].values) - np.median(pR2[f0].values))))
                if split == 'random' and (tset == 'model panel' or ds == 'CUBIC_leaf'):
                    c = C66[(C66.dataset == C66NAME[ds]) & (C66.layer == layer)]
                    b = c.loc[c.dr.idxmax()]
                    lcrows.append(dict(base, row_type='gain_flexible', target_set='model panel', n_targets=int(b.n), gain_label='best of ENET/RF/GBM/KRR/MLP/STACK minus linear (66-comparison table)',
                                       flexible_family=b.family, gain_median_paired=float(b.dr), gain_mp_lo=float(b.dr_lo), gain_mp_hi=float(b.dr_hi),
                                       gain_diff_of_medians=float(b.medr_fam - b.medr_LIN), median_r=float(b.medr_LIN),
                                       n_families_with_CI_above_0=int((c.dr_lo > 0).sum()), gain_median_R2=float(b.dR2)))
                if split == 'random' and ds == 'CUBIC_kernel':
                    for i_, lab in [(2, 'tuned/stacked model minus baseline, 18 pre-specified tests (accuracy main table row 3)'),
                                    (3, 'tuned/stacked model minus baseline, 12 confirmatory tests (accuracy main table row 4)')]:
                        mm = re.match(r'\s*(-?[\d.]+)\s*\[(-?[\d.]+),\s*(-?[\d.]+)\]', ACC.r_counterpart.iloc[i_])
                        lcrows.append(dict(base, row_type='gain_flexible', target_set='maize tuning tests', n_targets=int(ACC.n_targets.iloc[i_]), split='random+genetic', gain_label=lab,
                                           flexible_family='Stack12 (tuned)', gain_median_paired=float(mm.group(1)), gain_mp_lo=float(mm.group(2)), gain_mp_hi=float(mm.group(3))))
# check: repeat 0, 100 %, panel targets must reproduce the linear medians of the 66-comparison table
chk = LC[(LC.repeat == 0) & (LC.frac == 1.0) & LC.in_model_panel].groupby(['dataset', 'layer']).r.median()
checks['lc_rep0_full_vs_66table_medr_LIN'] = {('%s_%s' % k): dict(lc=float(val), table=float(C66[(C66.dataset == C66NAME[k[0]]) & (C66.layer == k[1])].medr_LIN.iloc[0]))
                                              for k, val in chk.items() if k[0] in C66NAME}
checks['CUBIC_kernel_rep0_full_medr_vs_S01'] = dict(lc=float(LC[(LC.repeat == 0) & (LC.frac == 1.0) & (LC.dataset == 'CUBIC_kernel')].r.median()),
                                                   S01=float(S01[(S01.dataset == 'CUBIC_kernel') & (S01.layer == 'G')].r.median()))

# ------------------------------------------------------------------ B2. stored predictions re-expressed as r
def pr(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return np.corrcoef(y[m], p[m])[0, 1]
cur = pd.read_csv(os.path.join(R8, 'learning_curve', 'curves.csv'))
maxd = 0.0
for scheme in ['random', 'genetic']:
    acc_ = {}
    for fr in ['0.25', '0.5', '0.75', '1.0']:
        fs = glob.glob(os.path.join(R8, 'learning_curve', 'repeat_preds', 'A1_%s_%s_r*.npz' % (scheme, fr)))
        per = []
        for fn in fs:
            z = np.load(fn, allow_pickle=True)
            per.append([[pr(z['y'][:, j], z['pred'][mi, :, j]) for j in range(z['y'].shape[1])] for mi in range(len(z['models']))])
            models, targets, ntr8 = [str(m) for m in z['models']], [str(x) for x in z['targets']], float(z['n_train'].mean())
        acc_[fr] = (np.mean(per, axis=0), ntr8, len(fs))
        for mi, mo in enumerate(models):
            for j, tg in enumerate(targets):
                ref = cur[(cur.design == 'A1') & (cur.scheme == scheme) & (cur.parameter == fr) & (cur.model == mo) & (cur.target == tg)]
                if len(ref):
                    maxd = max(maxd, abs(float(ref.r.iloc[0]) - acc_[fr][0][mi, j]))
    for mi, mo in enumerate(models):
        base = dict(source='stored predictions (reports/step8_20261023/learning_curve/repeat_preds), r recomputed', dataset='CUBIC_leaf (8 targets)',
                    layer={'T': 'T', 'G390': 'G', 'GT390': 'GT'}[mo], split=scheme, target_set='targets', n_targets=len(targets))
        for fr in acc_:
            x = acc_[fr][0][mi]
            lcrows.append(dict(base, row_type='curve', frac=float(fr), n_train=acc_[fr][1], median_r=float(np.median(x)), share_r03=float((x >= 0.3).mean()), n_repeats=acc_[fr][2]))
        x0, x1 = acc_['0.5'][0][mi], acc_['1.0'][0][mi]
        lcrows.append(dict(base, row_type='gain_doubling', gain_label='50%% -> 100%% of training lines (n %.0f -> %.0f)' % (acc_['0.5'][1], acc_['1.0'][1]), frac=1.0,
                           gain_diff_of_medians=float(np.median(x1) - np.median(x0)), gain_median_paired=float(np.median(x1 - x0)), share_targets_positive=float((x1 > x0).mean())))
checks['step8_leaf_max_abs_r_diff_vs_curves_csv'] = maxd
z = np.load(os.path.join(R8, 'kernel', 'checkpoints', 'learning_predictions.npz'), allow_pickle=True)
rep8 = pd.read_csv(os.path.join(R8, 'kernel', 'learning_curve_repeats.csv'))
fr8 = [float(x) for x in z['fractions']]; tg8 = [str(x) for x in z['targets']]
maxd = 0.0
for si, scheme in enumerate(['random', 'genetic']):
    rr = np.array([[[pr(z['truth'][si][:, j], z['pred'][si, fi, k][:, j]) for j in range(len(tg8))] for k in range(z['pred'].shape[2])] for fi in range(len(fr8))])
    ref = rep8[(rep8.scheme == scheme)].pivot_table(index=['fraction', 'repeat'], columns='target', values='r')
    for fi, fr in enumerate(fr8):
        for k in range(rr.shape[1]):
            maxd = max(maxd, float(np.max(np.abs(ref.loc[(fr, k)][tg8].values - rr[fi, k]))))
    xm = rr.mean(axis=1)
    base = dict(source='stored predictions (reports/step8_20261023/kernel/checkpoints/learning_predictions.npz), r recomputed',
                dataset='CUBIC_kernel (9 targets)', layer='G', split=scheme, target_set='targets', n_targets=len(tg8))
    for fi, fr in enumerate(fr8):
        lcrows.append(dict(base, row_type='curve', frac=fr, n_train=float(z['n_train'][si, fi].mean()), median_r=float(np.median(xm[fi])), share_r03=float((xm[fi] >= 0.3).mean()), n_repeats=rr.shape[1]))
    for f0, f1 in [(0.5, 1.0), (0.25, 0.5), (0.125, 0.25)]:
        x0, x1 = xm[fr8.index(f0)], xm[fr8.index(f1)]
        lcrows.append(dict(base, row_type='gain_doubling', gain_label='%g%% -> %g%% of training lines' % (f0 * 100, f1 * 100), frac=f1,
                           gain_diff_of_medians=float(np.median(x1) - np.median(x0)), gain_median_paired=float(np.median(x1 - x0)), share_targets_positive=float((x1 > x0).mean())))
checks['step8_kernel_max_abs_r_diff_vs_repeats_csv'] = maxd
LCS = pd.DataFrame(lcrows)
lcols = ['source', 'dataset', 'layer', 'split', 'target_set', 'n_targets', 'row_type', 'frac', 'n_train', 'n_repeats', 'median_r', 'median_r_lo', 'median_r_hi', 'share_r03', 'share_r05',
         'median_R2', 'gain_label', 'flexible_family', 'gain_diff_of_medians', 'gain_dm_lo', 'gain_dm_hi', 'gain_median_paired', 'gain_mp_lo', 'gain_mp_hi',
         'share_targets_positive', 'n_families_with_CI_above_0', 'gain_median_R2']
LCS = LCS[lcols]
LCS.to_csv('pv_out/practical_training_size_curves.csv', index=False, encoding='utf-8-sig')
json.dump(checks, open('pv_out/pv_checks.json', 'w'), indent=1)
