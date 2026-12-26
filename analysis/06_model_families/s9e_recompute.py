# Supplementary Table 7d (earlier S9e; KRR admission check) recomputed from the family-panel exports in stored mode (must reproduce
# the published table) and in final
# mode (sources as in family_panel_final.py: ENET from the 2026-11-25 rerun in Rice210 G/T/GT and IPK G/T; STACK not used here).
import numpy as np, pandas as pd
EXP = "/r30p/stackfix_20261125/exports"
FAM6 = ["LIN", "ENET", "RF", "GBM", "KRR", "MLP"]
ENET_UNITS = {("Rice210", "G"), ("Rice210", "T"), ("Rice210", "GT"), ("IPK_canola", "G"), ("IPK_canola", "T")}
def r2(yt, yp):
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() < 3: return np.nan
    yt, yp = yt[m], yp[m]; ss = np.sum((yt - yt.mean()) ** 2)
    return np.nan if ss < 1e-12 else float(1 - np.sum((yt - yp) ** 2) / ss)
rows = []
for ds in ["HZAU_leaf", "HZAU_grain", "Rice210", "IPK_canola"]:
    z = np.load(f"{EXP}/{ds}_G.npz"); Y = z["Y"]; fo = z["fold_of"]; T = Y.shape[1]
    for mode in ["stored", "final"]:
        P = {f: z[("new_" if (mode == "final" and f == "ENET" and (ds, "G") in ENET_UNITS) else "old_") + f] for f in FAM6}
        R = {f: np.array([r2(Y[:, t], P[f][:, t]) for t in range(T)]) for f in FAM6}
        best = np.array([max(FAM6, key=lambda f: R[f][t] if np.isfinite(R[f][t]) else -np.inf) for t in range(T)])
        ks = sorted(set(fo.tolist()))
        RF = {f: np.array([[r2(Y[fo == k, t], P[f][fo == k, t]) for t in range(T)] for k in ks]) for f in FAM6}
        bf = np.array([[max(FAM6, key=lambda f: RF[f][i, t] if np.isfinite(RF[f][i, t]) else -np.inf) for t in range(T)] for i in range(len(ks))])
        rows.append(dict(unit=f"{ds}_G", mode=mode, folds_used=len(ks), n_targets=T, fold_level_units_per_family=len(ks) * T,
                         krr_best_of6_n=int((best == "KRR").sum()), krr_best_of6_share=float((best == "KRR").mean()),
                         krr_median_diff_vs_LIN_pooled=float(np.nanmedian(R["KRR"] - R["LIN"])),
                         krr_best_share_fold_level=float((bf == "KRR").mean()), krr_median_diff_fold_level=float(np.nanmedian(RF["KRR"] - RF["LIN"])),
                         enet_source=("new" if (mode == "final" and (ds, "G") in ENET_UNITS) else "old")))
D = pd.DataFrame(rows); D["admitted_by_rule"] = (D.krr_median_diff_vs_LIN_pooled >= 0.005) | (D.krr_best_of6_share >= 0.20)
D.to_csv("/work/out/s9e/S9e_recomputed.csv", index=False); print(D.round(4).to_string())
