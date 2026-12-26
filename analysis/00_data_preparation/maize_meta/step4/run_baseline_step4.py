"""step4 baseline: fixed kernel-ridge (full_T, enzyme_T) predictions + inner out-of-fold predictions.

Outer predictions come from cc.nested_cv exactly as in step3 (L1 via label_fn refitted per split).
Inner OOF predictions (for stacking) refit the selected alpha on each inner-training split using the
outer-training L1 labels (leaf_tuning_common convention)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"data/cubic/meta/step4")
import leaf_tuning_common as r4  # noqa: E402

r3c, cc = r4.r3c, r4.cc


def run_baseline(targets=r4.TARGETS, schemes=r4.SCHEMES, scales=("L1", "L0"), log=print):
    cu = r4.cubic()
    co = cu["co"]
    pol = r3c.t_policies(("enzyme", "full"))
    req = cc.KernelRequest(t_universes=("enzyme", "full"), need_G=False)
    out = []
    for target in targets:
        y = r4.labels(target)
        for scheme in schemes:
            for scale in scales:
                t0 = time.time()
                res = r3c.run(cu, scheme, y, policies=pol, label=r3c.label_fn(cu, y, scale), universes=("enzyme", "full"))
                sel = res.selections
                for u in ("full", "enzyme"):
                    polname = f"{u}_T"
                    inner_oof, sels = [], []
                    for k in range(5):
                        f = r4.fold_data(target, scheme, k, scale)
                        row = sel[(sel.outer == k) & (sel.policy == polname)].iloc[0]
                        alpha = float(row["alpha_fraction"])
                        oof = np.full(len(f["train"]), np.nan)
                        for itr, iva in f["inner"]:
                            blocks = cc.build_blocks(co, f["train"][itr], f["train"][iva], req)
                            kk, c = cc._combine(blocks, {f"T:{u}": 1.0})
                            oof[iva] = cc.masked_ridge(kk, c, f["y_train"][itr], [alpha])[0][0]
                        inner_oof.append(oof)
                        sels.append({"alpha": alpha, "kernel": str(row.get("kernel", polname))})
                    ev = r3c.eval_labels(res, y)
                    fn = r4.save_preds("baseline", f"ridge_{u}_T", target, scheme, scale, res.predictions[polname], inner_oof, sels)
                    df = r4.load_preds(fn)
                    yv, pv = r4.outer_vectors(df)
                    assert np.allclose(yv, ev, equal_nan=True), "standard eval labels differ from nested_cv eval labels"
                    out.append(dict(target=target, scheme=scheme, scale=scale, family=f"ridge_{u}_T", R2=r3c.pcm.r2(yv, pv)))
                log(f"{target} {scheme} {scale} done in {time.time() - t0:.0f}s")
    return out
