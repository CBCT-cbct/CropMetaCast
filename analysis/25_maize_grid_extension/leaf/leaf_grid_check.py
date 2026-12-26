"""leaf_grid_check.py -- fold-by-fold check of a v1.1 maize leaf run against the v1.0 grids, and the
model changes it implies.

The v1.1 outputs are read from --v11 and the v1.0 outputs from --v10 (two output trees of the leaf pipeline).
For every target, scheme and outer fold of the nested runs:
  T ridge (panel_T_ridge, ratio_T): the pooled standardised inner loss of every v1.0 alpha is recomputed with
    the frozen functions on the cached T blocks, once with the v1.0 alpha list and once with the v1.1 list;
    the two must agree, the v1.0-list choice and its loss must equal the stored v1.0 selection and the
    v1.1-list choice must equal the selection of the v1.1 run.
  GBLUP / RKHS (GE4, GE5): the inner-CV MSE grid of the v1.1 run restricted to the v1.0 alphas and
    bandwidths must equal the stored v1.0 grid.
Deployment models: selected hyperparameters of v1.0 and v1.1; when they agree, the model files must agree.
Accuracy of the deployed stack (panel_GT, ratio_GT): r and R2 of the pooled outer-test predictions per
partition, v1.0 and v1.1.

Usage:
  python leaf_grid_check.py --pipeline-code CODE_DIR --panel-refit-module PANEL_REFIT --ratio-module RATIO_HELPERS \
      --panel-dir PANEL_SUBDIR --ratio-dir RATIO_SUBDIR --v10 OUT_V1_0 --v11 OUT_V1_1 --dest PREFIX [--tolerance 1e-10]
CODE_DIR holds the leaf pipeline and leaf_grid_run.py; PANEL_REFIT / RATIO_HELPERS are the module names of the
pipeline's panel deployment refit and ratio helpers; PANEL_SUBDIR / RATIO_SUBDIR are the track directories
relative to each output tree.
Writes PREFIX_folds.csv, PREFIX_models.csv and PREFIX.json.
--old-grid / --new-grid (default v1.0 / v1.1) name the grid configurations of the --v10 (old) and --v11 (new)
trees (leaf_grid_run.EXTENSIONS); column suffixes follow --old-label / --new-label (default v1_0 / v1_1), e.g.
the second-round check: --old-grid v1.1 --new-grid v1.2a --old-label v1_1 --new-label v1_2a.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

FAMILIES = {"panel": ("panel_T_ridge", "panel_GE4", "panel_GE5", "panel_GT"),
            "ratio": ("ratio_T", "ratio_GE4", "ratio_GE5", "ratio_GT")}


def close(a, b, tol):
    d = abs(float(a) - float(b))
    s = max(abs(float(a)), abs(float(b)))
    return d <= tol or (s > 0 and d / s <= tol), d


def t_losses(mod, target, scheme, blocks, alphas):
    cu = mod.r4.cubic()
    y = mod.r5.labels_any(target)
    lab = mod.cc.order_residual_labels(y, cu["order"])
    all_alphas = sorted(set(alphas))
    res = {}
    for part in cu["parts"][scheme]:
        k = int(part["outer"])
        loss, count = np.zeros(len(all_alphas)), 0
        for j, (tr, va) in enumerate(part["inner"]):
            K, C = blocks[(scheme, k, j)]
            ytr_full, yva_full = lab(tr, va)
            ytr = np.asarray(ytr_full, dtype=np.float64)[tr]
            scale = mod.cc._nanstd_scale(ytr)
            truth = np.asarray(yva_full, dtype=np.float64)[va]
            m = np.isfinite(truth)
            p, _ = mod.cc.masked_ridge(K, C, ytr, all_alphas)
            loss += np.sum(((p[:, m] - truth[m]) / scale) ** 2, axis=1)
            count += int(m.sum())
        lv = {a: loss[i] / count for i, a in enumerate(all_alphas)}
        best = min([(lv[a], 0.0, 0.0, i, a) for i, a in enumerate(alphas)], key=lambda t: t[:4])
        res[k] = dict(loss=lv, alpha=best[4], best_loss=best[0])
    return res


TRACK_DIR = {}


def selections(root, kind, family, target, scheme, mod):
    fn = os.path.join(root, TRACK_DIR[kind], "preds", f"{family}__{mod.r5.file_name(target)}__{scheme}__L1__selections.csv")
    return pd.read_csv(fn).set_index("outer_fold")


def preds(root, kind, family, target, scheme, mod):
    fn = os.path.join(root, TRACK_DIR[kind], "preds", f"{family}__{mod.r5.file_name(target)}__{scheme}__L1.csv")
    return pd.read_csv(fn)


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--pipeline-code", "--panel-refit-module", "--ratio-module", "--panel-dir", "--ratio-dir",
                "--v10", "--v11", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--tolerance", type=float, default=1e-10)
    ap.add_argument("--old-grid", default="v1.0")
    ap.add_argument("--new-grid", default="v1.1")
    ap.add_argument("--old-label", default="v1_0")
    ap.add_argument("--new-label", default="v1_1")
    a = ap.parse_args()
    lo, ln = a.old_label, a.new_label
    tol = a.tolerance
    sys.path.insert(0, a.pipeline_code)
    panel = importlib.import_module("panel_core")
    ratio = importlib.import_module("ratio_panel_core")
    refit = {"panel": importlib.import_module(a.panel_refit_module), "ratio": importlib.import_module("ratio_refit")}
    r6 = importlib.import_module(a.ratio_module)
    EXTENSIONS = importlib.import_module("leaf_grid_run").EXTENSIONS
    TRACK_DIR.update(panel=a.panel_dir, ratio=a.ratio_dir)
    new_root = a.v11
    ext_old, ext_new = EXTENSIONS[a.old_grid], EXTENSIONS[a.new_grid]

    def extend(base, ext, low, high):
        return list(base) if ext is None else list(ext[low]) + list(base) + list(ext[high])
    fold_rows, model_rows, mism = [], [], []
    for kind, mod, targets in (("panel", panel, panel.panel20()), ("ratio", ratio, list(r6.RATIOS))):
        famT, fam4, fam5, famS = FAMILIES[kind]
        base_t = [float(x) for x in mod.cc.ALPHAS]
        base_g = [float(x) for x in mod.r4.FINE_ALPHAS]
        alphas10 = extend(base_t, ext_old, "t_low", "t_high")
        alphas11 = extend(base_t, ext_new, "t_low", "t_high")
        g10 = extend(base_g, ext_old, "g_low", "g_high")
        g11 = extend(base_g, ext_new, "g_low", "g_high")
        pos10 = [g11.index(x) for x in g10]
        blocks = mod.build_t_blocks("std")
        for target in targets:
            for scheme in mod.SCHEMES:
                l10 = t_losses(mod, target, scheme, blocks, alphas10)
                l11 = t_losses(mod, target, scheme, blocks, alphas11)
                s10 = selections(a.v10, kind, famT, target, scheme, mod)
                s11 = selections(new_root, kind, famT, target, scheme, mod)
                g10s = {f: selections(a.v10, kind, f, target, scheme, mod) for f in (fam4, fam5)}
                g11s = {f: selections(new_root, kind, f, target, scheme, mod) for f in (fam4, fam5)}
                for k in sorted(l10):
                    dmax = max(abs(l11[k]["loss"][x] - l10[k]["loss"][x]) for x in alphas10)
                    ok_grid = all(close(l11[k]["loss"][x], l10[k]["loss"][x], tol)[0] for x in alphas10)
                    ok_sel10 = close(l10[k]["alpha"], s10.loc[k, "alpha"], tol)[0] and \
                        close(l10[k]["best_loss"], s10.loc[k, "inner_loss_std"], tol)[0]
                    ok_sel11 = close(l11[k]["alpha"], s11.loc[k, "alpha"], tol)[0]
                    gdiff, ok_g = 0.0, True
                    for f in (fam4, fam5):
                        old = json.loads(g10s[f].loc[k, "inner_mse_grid"])
                        new = json.loads(g11s[f].loc[k, "inner_mse_grid"])
                        for cfg, vals in old.items():
                            nv = new[cfg]
                            for i, v in enumerate(vals):
                                okv, dv = close(nv[pos10[i]], v, tol)
                                gdiff = max(gdiff, dv)
                                ok_g &= okv
                    row = dict(kind=kind, target=target, scheme=scheme, outer_fold=k,
                               **{f"T_alpha_{lo}": l10[k]["alpha"], f"T_alpha_{ln}": float(s11.loc[k, "alpha"])},
                               T_max_abs_loss_diff_old_grid=dmax, T_old_grid_losses_equal=ok_grid,
                               **{f"T_{lo}_selection_reproduced": ok_sel10, f"T_{ln}_selection_reproduced": ok_sel11,
                                  f"GE4_alpha_{lo}": float(g10s[fam4].loc[k, "alpha"]),
                                  f"GE4_alpha_{ln}": float(g11s[fam4].loc[k, "alpha"]),
                                  f"GE5_alpha_{lo}": float(g10s[fam5].loc[k, "alpha"]),
                                  f"GE5_alpha_{ln}": float(g11s[fam5].loc[k, "alpha"]),
                                  f"GE5_h_{lo}": float(g10s[fam5].loc[k, "h"]), f"GE5_h_{ln}": float(g11s[fam5].loc[k, "h"])},
                               G_max_abs_mse_diff_old_grid=gdiff, G_old_grid_mse_equal=ok_g)
                    fold_rows.append(row)
                    if not (ok_grid and ok_sel10 and ok_sel11 and ok_g):
                        mism.append(row)
        # deployment models and outer accuracy of the deployed stack
        for target in targets:
            name = refit[kind].r5.file_name(target)
            dep10 = np.load(os.path.join(a.v10, TRACK_DIR[kind], "deployment", name, "model.npz"), allow_pickle=True)
            dep11 = np.load(os.path.join(new_root, TRACK_DIR[kind], "deployment", name, "model.npz"), allow_pickle=True)
            hp = {}
            for key in ("alpha_T", "alpha_G4", "alpha_G5", "h_G5"):
                if key in dep10.files:
                    hp[key + "_" + lo] = float(np.asarray(dep10[key]).ravel()[0])
                    hp[key + "_" + ln] = float(np.asarray(dep11[key]).ravel()[0])
            changed = any(hp[k + "_" + lo] != hp[k + "_" + ln] for k in ("alpha_T", "alpha_G4", "alpha_G5", "h_G5")
                          if k + "_" + lo in hp)
            same_files = None
            if not changed:
                diffs = [float(np.max(np.abs(np.asarray(dep10[f], float) - np.asarray(dep11[f], float))))
                         for f in dep10.files if dep10[f].dtype.kind in "fiu" and dep10[f].size]
                same_files = bool(max(diffs, default=0.0) <= tol)
                if not same_files:
                    mism.append(dict(kind=kind, target=target, issue="unchanged selection but deployment files differ"))
            acc = {}
            for scheme in mod.SCHEMES:
                for tag, root in ((lo, a.v10), (ln, new_root)):
                    p = preds(root, kind, famS, target, scheme, mod)
                    p = p[(p.role == "test") & np.isfinite(p.y_eval)]
                    y, yh = p.y_eval.to_numpy(float), p.pred.to_numpy(float)
                    acc[f"r_{scheme}_{tag}"] = float(np.corrcoef(y, yh)[0, 1])
                    acc[f"R2_{scheme}_{tag}"] = float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
            model_rows.append(dict(kind=kind, target=target, deployment_changed=changed,
                                   deployment_files_identical_when_unchanged=same_files, **hp, **acc))
    folds = pd.DataFrame(fold_rows)
    models = pd.DataFrame(model_rows)
    folds.to_csv(a.dest + "_folds.csv", index=False)
    models.to_csv(a.dest + "_models.csv", index=False)
    summary = dict(old_grid=a.old_grid, new_grid=a.new_grid, old_tree=a.v10, new_tree=new_root,
                   tolerance=tol, n_target_scheme_folds=len(folds), n_mismatches=len(mism), mismatches=mism[:200],
                   T_max_abs_loss_diff_old_grid=float(folds.T_max_abs_loss_diff_old_grid.max()),
                   G_max_abs_mse_diff_old_grid=float(folds.G_max_abs_mse_diff_old_grid.max()),
                   n_fold_T_selection_changed=int((folds[f"T_alpha_{lo}"] != folds[f"T_alpha_{ln}"]).sum()),
                   n_fold_GE4_changed=int((folds[f"GE4_alpha_{lo}"] != folds[f"GE4_alpha_{ln}"]).sum()),
                   n_fold_GE5_changed=int(((folds[f"GE5_alpha_{lo}"] != folds[f"GE5_alpha_{ln}"]) |
                                           (folds[f"GE5_h_{lo}"] != folds[f"GE5_h_{ln}"])).sum()),
                   n_deployment_models=len(models), n_deployment_changed=int(models.deployment_changed.sum()),
                   passed=len(mism) == 0)
    with open(a.dest + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "mismatches"}, default=str))


if __name__ == "__main__":
    main()
