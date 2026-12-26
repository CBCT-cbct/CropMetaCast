"""Track A (canola RIPR glucosinolates): A2 (C1 pathway-vs-random J-H3 style,
C2 D_bal), A3 (weighted two-kernel T model), A4 (gene x compound contribution matrix +
Sankey-feeding null), A5 (known enzyme-product rank checks).

Runs on the compute-node lane, task key pathway. Pure numpy/scipy (canola_pathway_engine.py),
no OS-specific code. Inputs: canola_data.npz (X,Y), canola_meta.json (folds, A1 gene sets).
"""
import json, os, sys, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # avoid BLAS-thread x worker-process oversubscription on the lane
import numpy as np
from multiprocessing import Pool
import canola_pathway_engine as ce

T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def pmap(func, items, nproc):
    """multiprocessing.Pool with a serial fallback (some sandboxes deny the named pipes
    Pool needs on Windows; the target lane is Linux and does not hit this, but keep the
    script runnable everywhere for local smoke-testing)."""
    items = list(items)
    if nproc <= 1 or len(items) <= 1:
        return [func(x) for x in items]
    try:
        with Pool(min(nproc, len(items))) as pool:
            return pool.map(func, items)
    except PermissionError as exc:
        log(f"multiprocessing.Pool unavailable ({exc!r}); falling back to serial map")
        return [func(x) for x in items]

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, "canola_data.npz"))
X = np.asarray(data['X'], dtype=np.float64)
Y = np.asarray(data['Y'], dtype=np.float64)
meta = json.load(open(os.path.join(HERE, "canola_meta.json"), encoding="utf-8"))

gene_names = meta['gene_names']
targets = meta['targets']
compounds = meta['compounds']
compound_class = meta['compound_class']
pathway_cols_per_target = {k: np.asarray(v, int) for k, v in meta['pathway_cols_per_target'].items()}
aliphatic_specific_cols = np.asarray(meta['aliphatic_specific_cols'], int)
indolic_specific_cols = np.asarray(meta['indolic_specific_cols'], int)
core_cols = np.asarray(meta['core_cols'], int)
per_gene_members = {k: np.asarray(v, int) for k, v in meta['per_gene_members'].items()}
gene_class = meta['gene_class']
gene_agi = meta['gene_agi']
SEED = int(meta['seed_step32'])
N, NGENES = X.shape
NPROC = int(os.environ.get("R32_NPROC", "20"))

def parts_as_arrays(parts):
    out = []
    for p in parts:
        out.append(dict(outer=p['outer'], train=np.asarray(p['train'], int), test=np.asarray(p['test'], int),
                         inner=[(np.asarray(a, int), np.asarray(b, int)) for a, b in p['inner']]))
    return out

PARTS = parts_as_arrays(meta['parts_random'])

def levels_for(p):
    return p['inner'] + [(p['train'], p['test'])]

def pooled_r2(pred, truth):
    ok = np.isfinite(pred) & np.isfinite(truth)
    if ok.sum() < 2:
        return np.nan
    y, p = truth[ok], pred[ok]
    sst = np.sum((y - y.mean()) ** 2)
    if not (sst > 0):
        return np.nan
    return 1.0 - np.sum((y - p) ** 2) / sst

log(f"loaded X{X.shape} Y{Y.shape}; {NPROC} worker processes")


# =========================================================================================
# A2 C1: J-H3-style pathway-vs-random (joint-randomisation design, sizing)
# =========================================================================================
def a2_c1_one_target(t_idx):
    t = targets[t_idx]
    y = Y[:, t_idx]
    real_cols = pathway_cols_per_target[t]
    rng = np.random.default_rng([SEED, 1, t_idx])
    priorities = np.array([rng.permutation(NGENES) for _ in range(201)], dtype=np.int32)
    preds = np.full((202, N), np.nan)
    min_size_seen = 10 ** 9
    for p in PARTS:
        levels = levels_for(p)
        states = [ce.feature_state_canola(X[a]) for a, b in levels]
        sizes = [int(st['keep'][real_cols].sum()) for st in states]
        min_size_seen = min(min_size_seen, min(sizes))
        for r in range(202):
            if r == 0:
                cols_per_level = [real_cols[states[li]['keep'][real_cols]] for li in range(len(levels))]
            else:
                pr = priorities[r - 1]
                cols_per_level = [pr[states[li]['keep'][pr]][:sizes[li]] for li in range(len(levels))]

            def lf(a, b, y=y):
                return y[a], y[b]

            def factory(li, mask, cols_per_level=cols_per_level, states=states, levels=levels):
                a, b = levels[li]
                c = cols_per_level[li]
                return ce.FastRidge(ce.feature_matrix(X, a, states[li], c), ce.feature_matrix(X, b, states[li], c), mask)

            res = ce.tune_predict(levels, lf, factory)
            preds[r, p['test']] = res['pred']
    r2 = np.array([pooled_r2(preds[r], y) for r in range(202)])
    return dict(target=t, r2=r2.tolist(), min_pathway_size_any_fold=int(min_size_seen))


def run_a2_c1():
    log("A2 C1: starting (14 targets x 202 reps x 5 folds)")
    results = pmap(a2_c1_one_target, range(len(targets)), NPROC)
    by_target = {r['target']: r for r in results}
    real = np.array([by_target[t]['r2'][0] for t in targets])
    panels = np.array([[by_target[t]['r2'][r] for t in targets] for r in range(1, 201)])  # (200,14)
    overall = ce.joint_statistic(real, panels)
    aliphatic_idx = [i for i, c in enumerate(compounds) if compound_class[c] == 'aliphatic']
    indolic_idx = [i for i, c in enumerate(compounds) if compound_class[c] == 'indolic']
    aromatic_idx = [i for i, c in enumerate(compounds) if compound_class[c] == 'aromatic']
    by_class = {}
    for name, idx in [('aliphatic', aliphatic_idx), ('indolic', indolic_idx)]:
        if len(idx) >= 2:
            by_class[name] = ce.joint_statistic(real[idx], panels[:, idx])
    # aromatic: single compound, descriptive only (no joint stat possible with k=1)
    if aromatic_idx:
        arom = aromatic_idx[0]
        n_panels_arom = panels.shape[0]
        arom_delta = float(real[arom] - np.median(panels[:, arom]))
        arom_p = float((1 + np.sum(panels[:, arom] - np.median(panels[:, arom]) >= arom_delta)) / (n_panels_arom + 1))
    else:
        arom_delta, arom_p = None, None
    per_compound = []
    null_q95 = np.quantile(panels, .95, axis=0)
    for i, t in enumerate(targets):
        per_compound.append(dict(target=t, compound=compounds[i], class_=compound_class[compounds[i]],
                                  pathway_R2=float(real[i]), random_R2_median=float(np.median(panels[:, i])),
                                  random_R2_q95=float(null_q95[i]), exceeds_q95=bool(real[i] > null_q95[i]),
                                  min_pathway_size_any_fold=by_target[t]['min_pathway_size_any_fold']))
    out = dict(overall=overall, by_class=by_class, aromatic_descriptive=dict(delta=arom_delta, p=arom_p),
               per_compound=per_compound, n_random_panels=200)
    log(f"A2 C1 done: overall delta={overall['delta']:.4f} p={overall['p']:.4f}")
    return out


# =========================================================================================
# A2 C2: D_bal class-matched association (aliphatic-specific vs indolic-specific
# gene sets only; core not used; aromatic excluded -- matches C2 definition)
# =========================================================================================
def run_a2_c2():
    log("A2 C2: starting (D_bal, 10000 permutations)")
    E_state = ce.feature_state_canola(X)
    E_cols = np.flatnonzero(E_state['keep'])
    aliphatic_in_E = np.isin(E_cols, aliphatic_specific_cols)
    indolic_in_E = np.isin(E_cols, indolic_specific_cols)
    rows, labels, used = [], [], []
    for ti, (t, c) in enumerate(zip(targets, compounds)):
        cls = compound_class[c]
        if cls == 'aromatic':
            continue
        y = Y[:, ti]
        s = ce.abs_r(X[:, E_cols], y)
        rows.append([float(s[aliphatic_in_E].mean() - s.mean()), float(s[indolic_in_E].mean() - s.mean())])
        labels.append(0 if cls == 'aliphatic' else 1)
        used.append(dict(target=t, compound=c, class_=cls))
    a_md = np.asarray(rows)
    labels = np.asarray(labels)
    stat, class_rows, A = ce.dbal_test(a_md, labels, ['aliphatic', 'indolic'], np.random.default_rng([SEED, 2]))
    per_compound = [dict(**used[i], aliphatic_set_score=float(a_md[i, 0]), indolic_set_score=float(a_md[i, 1]))
                     for i in range(len(used))]
    log(f"A2 C2 done: D_bal={stat['D_bal']:.4f} p={stat['p']:.4f}")
    return dict(stat=stat, class_rows=class_rows, per_compound=per_compound,
                n_expressed_pool=int(len(E_cols)),
                aliphatic_specific_in_pool=int(aliphatic_in_E.sum()), indolic_specific_in_pool=int(indolic_in_E.sum()))


# =========================================================================================
# A3: weighted two-kernel T model. K_w = w*K_pathway + (1-w)*K_genome, both kernels
# pre-scaled to mean-diagonal 1 by block_kernel/center_trace. w and the ridge fraction are
# chosen jointly over W_GRID x WIDE by inner-CV MSE (direct grid argmin; WIDE's 1e-11..1e7
# span makes the fixed edge-extension search for FRACS unnecessary here -- documented
# simplification, see deviations). w=0 and w=1 arms reuse the SAME inner-loss matrix's
# rows 0 and -1, so they are directly nested-CV-tuned baselines, not post-hoc slices.
# =========================================================================================
W_GRID = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])

def _kernels_for_level(a, b, state, path_cols, genome_cols):
    pc = path_cols[state['keep'][path_cols]]
    Xa_p, Xb_p = ce.feature_matrix(X, a, state, pc), ce.feature_matrix(X, b, state, pc)
    Xa_g, Xb_g = ce.feature_matrix(X, a, state, genome_cols), ce.feature_matrix(X, b, state, genome_cols)
    return ce.block_kernel(Xa_p, Xb_p), ce.block_kernel(Xa_g, Xb_g), len(pc), len(genome_cols)


def a3_one_target(t_idx):
    t = targets[t_idx]
    y = Y[:, t_idx]
    path_cols = pathway_cols_per_target[t]
    preds = {arm: np.full(N, np.nan) for arm in ('T_w0', 'pathway_w1', 'joint')}
    fold_choices = []
    for p in PARTS:
        levels = levels_for(p)
        states = [ce.feature_state_canola(X[a]) for a, b in levels]
        genome_cols_per_level = [np.flatnonzero(st['keep']) for st in states]
        kernels = [_kernels_for_level(levels[li][0], levels[li][1], states[li], path_cols, genome_cols_per_level[li])
                   for li in range(len(levels))]
        loss = np.zeros((len(W_GRID), len(ce.WIDE)))
        count = 0
        for li in range(len(levels) - 1):
            a, b = levels[li]
            ya, yb = y[a], y[b]
            ma, mb = np.isfinite(ya), np.isfinite(yb)
            (kp, cp), (kg, cg), _, _ = kernels[li]
            for wi, w in enumerate(W_GRID):
                kw, cw = w * kp + (1 - w) * kg, w * cp + (1 - w) * cg
                krr = ce.KRR(kw, cw, ma)
                P = krr.path(ya[ma], ce.WIDE)
                loss[wi] += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
            count += int(mb.sum())
        mse = loss / max(count, 1)
        f0 = float(ce.WIDE[np.argmin(mse[0])])
        f1 = float(ce.WIDE[np.argmin(mse[-1])])
        flat = int(np.argmin(mse))
        wi_star, fi_star = divmod(flat, mse.shape[1])
        w_star, frac_star = float(W_GRID[wi_star]), float(ce.WIDE[fi_star])
        fold_choices.append(dict(outer=p['outer'], w_star=w_star, frac_star=frac_star, frac_w0=f0, frac_w1=f1,
                                  n_pathway_genes_final=int(kernels[-1][2]), n_genome_genes_final=int(kernels[-1][3])))
        a, b = levels[-1]
        ya, yb = y[a], y[b]
        ma = np.isfinite(ya)
        (kp, cp), (kg, cg), _, _ = kernels[-1]
        for arm, w, frac in [('T_w0', 0.0, f0), ('pathway_w1', 1.0, f1), ('joint', w_star, frac_star)]:
            kw, cw = w * kp + (1 - w) * kg, w * cp + (1 - w) * cg
            krr = ce.KRR(kw, cw, ma)
            preds[arm][p['test']] = krr.path(ya[ma], [frac])[0]
    r2 = {arm: pooled_r2(preds[arm], y) for arm in preds}
    return dict(target=t, r2=r2, fold_choices=fold_choices,
                preds={arm: preds[arm].tolist() for arm in preds}, truth=y.tolist())


def run_a3():
    log("A3: starting (14 targets x 7 w-values x WIDE grid x 5 folds)")
    results = pmap(a3_one_target, range(len(targets)), NPROC)
    by_target = {r['target']: r for r in results}
    rng = np.random.default_rng([SEED, 3])
    B = 2000
    boot_idx = rng.integers(0, N, size=(B, N))
    summary = []
    for t in targets:
        r = by_target[t]
        preds = {arm: np.asarray(r['preds'][arm]) for arm in r['preds']}
        truth = np.asarray(r['truth'])
        diffs_vs_T, diffs_vs_path = [], []
        for bi in range(B):
            idx = boot_idx[bi]
            yt = truth[idx]
            ok = np.isfinite(yt)
            if ok.sum() < 5:
                continue
            r2_joint = pooled_r2(preds['joint'][idx], yt)
            r2_T = pooled_r2(preds['T_w0'][idx], yt)
            r2_path = pooled_r2(preds['pathway_w1'][idx], yt)
            if np.isfinite(r2_joint) and np.isfinite(r2_T):
                diffs_vs_T.append(r2_joint - r2_T)
            if np.isfinite(r2_joint) and np.isfinite(r2_path):
                diffs_vs_path.append(r2_joint - r2_path)
        diffs_vs_T, diffs_vs_path = np.asarray(diffs_vs_T), np.asarray(diffs_vs_path)
        summary.append(dict(
            target=t, compound=compounds[targets.index(t)],
            R2_T_w0=r['r2']['T_w0'], R2_pathway_w1=r['r2']['pathway_w1'], R2_joint=r['r2']['joint'],
            median_diff_joint_minus_T=float(np.median(diffs_vs_T)) if len(diffs_vs_T) else None,
            ci95_diff_joint_minus_T=[float(np.quantile(diffs_vs_T, .025)), float(np.quantile(diffs_vs_T, .975))] if len(diffs_vs_T) else None,
            median_diff_joint_minus_pathway=float(np.median(diffs_vs_path)) if len(diffs_vs_path) else None,
            ci95_diff_joint_minus_pathway=[float(np.quantile(diffs_vs_path, .025)), float(np.quantile(diffs_vs_path, .975))] if len(diffs_vs_path) else None,
            w_choice_per_fold=[fc['w_star'] for fc in r['fold_choices']],
            fold_choices=r['fold_choices'],
        ))
    log("A3 done")
    return dict(per_compound=summary, w_grid=W_GRID.tolist(), bootstrap_B=B)


# =========================================================================================
# A4: gene x compound contribution matrix (pathway-only model: standardised ridge
# coefficient via FastRidge.coef_path, + in-fold |r|, both meaned over the 5 outer
# training sets) and a null of 1,000 random same-size gene sets (fixed identity per
# compound, reused across folds) for the per-compound 90th-percentile Sankey threshold.
# =========================================================================================
N_RANDOM_A4 = 1000

def a4_one_target(t_idx):
    t = targets[t_idx]
    y = Y[:, t_idx]
    path_cols = pathway_cols_per_target[t]
    rng = np.random.default_rng([SEED, 4, t_idx])
    coef_by_col, absr_by_col = {int(c): [] for c in path_cols}, {int(c): [] for c in path_cols}
    # fixed random-set identities for this compound (drawn from path_cols-sized subsets of all genes)
    size_real = len(path_cols)
    random_sets = [rng.choice(NGENES, size=size_real, replace=False) for _ in range(N_RANDOM_A4)]
    null_coef_by_rep = [dict() for _ in range(N_RANDOM_A4)]
    for p in PARTS:
        a_train, b_test = p['train'], p['test']
        state = ce.feature_state_canola(X[a_train])
        ytr = y[a_train]
        ma = np.isfinite(ytr)
        # real pathway-only fit at this fold, own inner-CV-tuned fraction (same procedure as A2 C1 r=0)
        levels = levels_for(p)
        states_all = [ce.feature_state_canola(X[a]) for a, b in levels]

        def lf(aa, bb, y=y):
            return y[aa], y[bb]

        def factory_real(li, mask, states_all=states_all, levels=levels, path_cols=path_cols):
            aa, bb = levels[li]
            c = path_cols[states_all[li]['keep'][path_cols]]
            return ce.FastRidge(ce.feature_matrix(X, aa, states_all[li], c), ce.feature_matrix(X, bb, states_all[li], c), mask)

        res = ce.tune_predict(levels, lf, factory_real)
        frac = res['final_frac']
        cols_final = path_cols[state['keep'][path_cols]]
        model = ce.FastRidge(ce.feature_matrix(X, a_train, state, cols_final), ce.feature_matrix(X, b_test, state, cols_final), ma)
        coefs = model.coef_path(ytr[ma], [frac])[:, 0]
        for gi, col in enumerate(cols_final):
            coef_by_col[int(col)].append(float(coefs[gi]))
        r_vals = ce.abs_r(X[a_train][:, cols_final], ytr)
        for gi, col in enumerate(cols_final):
            absr_by_col[int(col)].append(float(r_vals[gi]))
        # null: each random set gets its own inner-CV-tuned fraction (same tune_predict
        # procedure as the real pathway set; an earlier draft reused the real set's frac,
        # which let unrelated/weakly-shrunk random sets blow up numerically -- see deviations)
        for rep in range(N_RANDOM_A4):
            rcols_all = random_sets[rep]
            rcols_final = rcols_all[state['keep'][rcols_all]]
            if len(rcols_final) < 5:
                continue

            def factory_rand(li, mask, states_all=states_all, levels=levels, rcols_all=rcols_all, rcols_final=rcols_final):
                aa, bb = levels[li]
                c = rcols_all[states_all[li]['keep'][rcols_all]]
                if len(c) < 5:
                    c = rcols_final
                return ce.FastRidge(ce.feature_matrix(X, aa, states_all[li], c), ce.feature_matrix(X, bb, states_all[li], c), mask)

            rres = ce.tune_predict(levels, lf, factory_rand)
            rfrac = rres['final_frac']
            rmodel = ce.FastRidge(ce.feature_matrix(X, a_train, state, rcols_final), ce.feature_matrix(X, b_test, state, rcols_final), ma)
            rcoefs = rmodel.coef_path(ytr[ma], [rfrac])[:, 0]
            d = null_coef_by_rep[rep]
            for gi, col in enumerate(rcols_final):
                d.setdefault(int(col), []).append(float(rcoefs[gi]))
    mean_coef = {c: float(np.mean(v)) for c, v in coef_by_col.items() if v}
    mean_absr = {c: float(np.mean(v)) for c, v in absr_by_col.items() if v}
    null_pool_abs_coef = []
    for d in null_coef_by_rep:
        for c, v in d.items():
            null_pool_abs_coef.append(abs(float(np.mean(v))))
    thresh90 = float(np.quantile(null_pool_abs_coef, 0.90)) if null_pool_abs_coef else np.nan
    return dict(target=t, mean_coef=mean_coef, mean_absr=mean_absr, threshold90=thresh90,
                n_null_pool=len(null_pool_abs_coef), n_pathway_genes=size_real)


def run_a4():
    log(f"A4: starting (14 targets x {N_RANDOM_A4} random sets x 5 folds)")
    results = pmap(a4_one_target, range(len(targets)), NPROC)
    by_target = {r['target']: r for r in results}
    # assemble gene x compound long table
    rows = []
    for sym, cols in per_gene_members.items():
        for t, c in zip(targets, compounds):
            r = by_target[t]
            vals_coef = [r['mean_coef'][str(int(col))] if str(int(col)) in r['mean_coef'] else r['mean_coef'].get(int(col))
                         for col in cols]
            vals_coef = [v for v in vals_coef if v is not None]
            if not vals_coef:
                continue  # this gene's members are not part of this compound's pathway set
            vals_absr = [r['mean_absr'].get(int(col), r['mean_absr'].get(str(int(col)))) for col in cols]
            vals_absr = [v for v in vals_absr if v is not None]
            gene_mean_coef = float(np.mean(vals_coef))
            gene_mean_absr = float(np.mean(vals_absr)) if vals_absr else None
            rows.append(dict(gene_symbol=sym, gsl_class=gene_class[sym], agi=gene_agi[sym], target=t, compound=c,
                              compound_class=compound_class[c], n_ripr_members_in_pathway_set=len(vals_coef),
                              mean_std_ridge_coef=gene_mean_coef, mean_infold_abs_r=gene_mean_absr,
                              abs_coef=abs(gene_mean_coef), exceeds_null_q90=bool(abs(gene_mean_coef) > by_target[t]['threshold90']),
                              null_q90_threshold=by_target[t]['threshold90']))
    log("A4 done")
    return dict(long_table=rows, per_target_meta={t: dict(threshold90=by_target[t]['threshold90'],
                n_null_pool=by_target[t]['n_null_pool'], n_pathway_genes=by_target[t]['n_pathway_genes']) for t in targets})


# =========================================================================================
# A5: known enzyme-product checks. For each (gene, expected-compounds, other-compounds)
# triple: rank the gene's |mean standardised ridge coefficient| across expected+other
# compounds (from A4's long table), compare mean rank(expected) - mean rank(other) to a
# 10,000-permutation null of the same statistic under random expected/other relabelling.
# =========================================================================================
from scipy.stats import rankdata

ENZYME_PAIRS = [
    dict(name="MAM1_vs_MAM3_chain_length", genes=["MAM1", "MAM3"],
         expected={"MAM1": ["Gluconapin", "Progoitrin", "Glucoraphanin", "Glucoerucin"],
                   "MAM3": ["Glucobrassicanapin", "Gluconapoleiferin", "Glucoalyssin"]},
         other={"MAM1": ["Glucobrassicanapin", "Gluconapoleiferin", "Glucoalyssin"],
                "MAM3": ["Gluconapin", "Progoitrin", "Glucoraphanin", "Glucoerucin"]}),
    dict(name="GS-OH_hydroxylation", genes=["GS-OH"],
         expected={"GS-OH": ["Progoitrin", "Gluconapoleiferin"]},
         other={"GS-OH": ["Gluconapin", "Glucobrassicanapin"]}),
    dict(name="CYP81F_IGMT_indole_modification", genes=["CYP81F1", "CYP81F2", "CYP81F3", "CYP81F4", "IGMT1", "IGMT2"],
         expected={g: ["4-Hydroxybrassicin", "4-Methoxyglucobrassicin", "Neoglucobrassicin"] for g in
                   ["CYP81F1", "CYP81F2", "CYP81F3", "CYP81F4", "IGMT1", "IGMT2"]},
         other={g: ["Glucobrassicin"] for g in ["CYP81F1", "CYP81F2", "CYP81F3", "CYP81F4", "IGMT1", "IGMT2"]}),
    dict(name="CYP79F_CYP83A1_aliphatic_vs_indolic", genes=["CYP79F1", "CYP79F2", "CYP83A1"],
         expected={g: [c for c in compounds if compound_class[c] == 'aliphatic'] for g in ["CYP79F1", "CYP79F2", "CYP83A1"]},
         other={g: [c for c in compounds if compound_class[c] == 'indolic'] for g in ["CYP79F1", "CYP79F2", "CYP83A1"]}),
    dict(name="CYP79B_CYP83B1_indolic_vs_aliphatic", genes=["CYP79B2", "CYP79B3", "CYP83B1"],
         expected={g: [c for c in compounds if compound_class[c] == 'indolic'] for g in ["CYP79B2", "CYP79B3", "CYP83B1"]},
         other={g: [c for c in compounds if compound_class[c] == 'aliphatic'] for g in ["CYP79B2", "CYP79B3", "CYP83B1"]}),
]
NPERM_A5 = 10000

def run_universal_absr():
    """In-fold |r| (mean over the 5 outer TRAINING sets) for every (named gene, compound)
    pair, with NO pathway-model class restriction: a gene's RIPR members are correlated
    against every compound directly, so aliphatic-specific and indolic-specific genes both
    get a defined score for ALL 14 compounds. This -- not A4's class-restricted ridge
    coefficient -- is what A5 ranks on, because A5's 'aliphatic vs indolic' pairs need a
    cross-class-comparable metric (documented deviation from reusing A4's own metric verbatim)."""
    log("A5 support: universal in-fold |r| for every (gene, compound) pair")
    rows = []
    for sym, cols in per_gene_members.items():
        cols = np.asarray(cols, int)
        per_fold_vals = {t: [] for t in targets}
        for p in PARTS:
            a_train = p['train']
            Xtr = X[a_train][:, cols]
            for ti, t in enumerate(targets):
                y = Y[a_train, ti]
                r = ce.abs_r(Xtr, y)
                per_fold_vals[t].append(float(np.mean(r)))
        for ti, (t, c) in enumerate(zip(targets, compounds)):
            rows.append(dict(gene_symbol=sym, target=t, compound=c, compound_class=compound_class[c],
                              mean_infold_abs_r_unrestricted=float(np.mean(per_fold_vals[t]))))
    return rows


def run_a5(universal_absr_table):
    log("A5: starting (enzyme-product rank checks, 10000 permutations each)")
    import pandas as pd
    df = pd.DataFrame(universal_absr_table)
    rng = np.random.default_rng([SEED, 5])
    out_rows = []
    for pair in ENZYME_PAIRS:
        for g in pair['genes']:
            if g not in set(df.gene_symbol):
                out_rows.append(dict(pair=pair['name'], gene=g, status='gene_has_no_members_in_pathway_set'))
                continue
            exp_c = pair['expected'][g]
            oth_c = pair['other'][g]
            sub = df[(df.gene_symbol == g) & (df.compound.isin(exp_c + oth_c))].copy()
            universe = exp_c + oth_c
            sub = sub.set_index('compound').reindex(universe)
            if sub['mean_infold_abs_r_unrestricted'].isna().any():
                out_rows.append(dict(pair=pair['name'], gene=g, status='missing_compound_in_universe',
                                      missing=[c for c in universe if c not in sub.index or sub.loc[c, 'mean_infold_abs_r_unrestricted'] != sub.loc[c, 'mean_infold_abs_r_unrestricted']]))
                continue
            vals = sub['mean_infold_abs_r_unrestricted'].to_numpy(float)
            ranks = rankdata(vals)  # 1 = smallest contribution
            is_expected = np.array([c in exp_c for c in universe])
            obs = float(ranks[is_expected].mean() - ranks[~is_expected].mean())
            null = np.empty(NPERM_A5)
            n_exp = int(is_expected.sum())
            for i in range(NPERM_A5):
                perm = rng.permutation(len(universe))
                mask = np.zeros(len(universe), bool)
                mask[perm[:n_exp]] = True
                null[i] = ranks[mask].mean() - ranks[~mask].mean()
            p_two_sided = float((1 + np.sum(np.abs(null) >= abs(obs))) / (NPERM_A5 + 1))
            out_rows.append(dict(pair=pair['name'], gene=g, agi=gene_agi.get(g), n_expected=n_exp,
                                  n_other=len(universe) - n_exp, observed_rank_diff=obs,
                                  mean_rank_expected=float(ranks[is_expected].mean()),
                                  mean_rank_other=float(ranks[~is_expected].mean()),
                                  p_perm_two_sided=p_two_sided, status='ok',
                                  expected_compounds=exp_c, other_compounds=oth_c,
                                  mean_abs_r_by_compound={c: float(v) for c, v in zip(universe, vals)}))
    log("A5 done")
    return out_rows


def main():
    out = {}
    out['A2_C1'] = run_a2_c1()
    json.dump(out, open(os.path.join(HERE, "r32A_results_partial.json"), "w"), default=str)
    out['A2_C2'] = run_a2_c2()
    json.dump(out, open(os.path.join(HERE, "r32A_results_partial.json"), "w"), default=str)
    out['A3'] = run_a3()
    json.dump(out, open(os.path.join(HERE, "r32A_results_partial.json"), "w"), default=str)
    out['A4'] = run_a4()
    json.dump(out, open(os.path.join(HERE, "r32A_results_partial.json"), "w"), default=str)
    universal_absr = run_universal_absr()
    out['universal_absr_table'] = universal_absr
    json.dump(out, open(os.path.join(HERE, "r32A_results_partial.json"), "w"), default=str)
    out['A5'] = run_a5(universal_absr)
    json.dump(out, open(os.path.join(HERE, "r32A_results.json"), "w"), default=str)
    log("ALL DONE -> r32A_results.json")


if __name__ == "__main__":
    main()

