"""rice210_export_check.py -- compare a Rice210 LIN-G+T / genotype-only re-export with a reference export.

Every array of every LIN-G+T bundle (<dataset>__<target>.npz) and of the shared reference
(references/Rice210_LINGT_reference.npz) is compared with the reference file of the same name: same keys,
same dtypes and shapes, values identical (strings and integers exactly; floating-point arrays reported as
the maximum absolute difference). The genotype-only fallback parameters (JSON written by
rice210_lingt_export.py --fallback_json, the input of rice_production_cards.py --fallback_json) are
compared target by target in the same way.

Usage:
  python rice210_export_check.py --new-models NEW/models --reference-models REF/models \
      --new-fallback NEW/Rice210_Gonly_fallback.json --reference-fallback REF_fallback.json --dest PREFIX
Writes PREFIX_bundles.csv, PREFIX_fallback.csv and PREFIX.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def compare_npz(a_path, b_path):
    with np.load(a_path, allow_pickle=False) as a, np.load(b_path, allow_pickle=False) as b:
        ka, kb = set(a.files), set(b.files)
        out = dict(keys_equal=ka == kb, n_keys=len(ka), max_abs_diff=0.0, n_arrays_not_identical=0,
                   non_numeric_differences=0, dtype_or_shape_differences=0)
        for k in sorted(ka & kb):
            x, y = a[k], b[k]
            if x.dtype != y.dtype or x.shape != y.shape:
                out["dtype_or_shape_differences"] += 1
                continue
            if np.issubdtype(x.dtype, np.floating):
                same = np.array_equal(x, y, equal_nan=True)
                if x.size:
                    d = np.abs(x.astype(float) - y.astype(float))
                    out["max_abs_diff"] = max(out["max_abs_diff"], float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)
            else:
                same = np.array_equal(x, y)
                if not same:
                    out["non_numeric_differences"] += 1
            out["n_arrays_not_identical"] += int(not same)
    out["identical"] = (out["keys_equal"] and out["n_arrays_not_identical"] == 0
                        and out["dtype_or_shape_differences"] == 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--new-models", "--reference-models", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--new-fallback")
    ap.add_argument("--reference-fallback")
    a = ap.parse_args()
    rows = []
    new_files = sorted(glob.glob(os.path.join(a.new_models, "*.npz")))
    for p in new_files + sorted(glob.glob(os.path.join(a.new_models, "references", "*.npz"))):
        rel = os.path.relpath(p, a.new_models)
        ref = os.path.join(a.reference_models, rel)
        if not os.path.exists(ref):
            rows.append(dict(file=rel, reference_present=False))
            continue
        rows.append(dict(file=rel, reference_present=True, **compare_npz(p, ref)))
    bundles = pd.DataFrame(rows)
    bundles.to_csv(a.dest + "_bundles.csv", index=False)
    summary = dict(n_files=len(bundles), n_reference_missing=int((~bundles.reference_present).sum()),
                   n_identical=int(bundles.get("identical", pd.Series(dtype=bool)).fillna(False).sum()),
                   max_abs_diff=float(bundles.get("max_abs_diff", pd.Series([0.0])).max()))
    n_ref = len(glob.glob(os.path.join(a.reference_models, "*.npz")))
    summary["n_reference_bundles"] = n_ref
    if a.new_fallback and a.reference_fallback:
        new = json.load(open(a.new_fallback, encoding="utf-8"))
        ref = json.load(open(a.reference_fallback, encoding="utf-8"))
        frows = []
        for t in sorted(set(new) | set(ref)):
            if t not in new or t not in ref:
                frows.append(dict(target=t, in_new=t in new, in_reference=t in ref))
                continue
            p, q = new[t], ref[t]
            frows.append(dict(target=t, in_new=True, in_reference=True, same_keys=sorted(p) == sorted(q),
                              family_equal=p["family"] == q["family"], delta_equal=p["delta"] == q["delta"],
                              h2_equal=p["h2"] == q["h2"], rows_equal=p["final_train_rows"] == q["final_train_rows"],
                              beta0_abs_diff=abs(p["beta0"] - q["beta0"]),
                              alpha_max_abs_diff=float(np.max(np.abs(np.asarray(p["alpha"]) - np.asarray(q["alpha"])))),
                              alpha_identical=p["alpha"] == q["alpha"], beta0_identical=p["beta0"] == q["beta0"]))
        fb = pd.DataFrame(frows)
        fb.to_csv(a.dest + "_fallback.csv", index=False)
        both = fb[fb.in_new & fb.in_reference]
        summary["fallback"] = dict(n_targets=len(fb), n_missing=int((~(fb.in_new & fb.in_reference)).sum()),
                                   n_delta_equal=int(both.delta_equal.sum()), n_h2_equal=int(both.h2_equal.sum()),
                                   n_rows_equal=int(both.rows_equal.sum()),
                                   n_alpha_identical=int(both.alpha_identical.sum()),
                                   n_beta0_identical=int(both.beta0_identical.sum()),
                                   max_alpha_abs_diff=float(both.alpha_max_abs_diff.max()),
                                   max_beta0_abs_diff=float(both.beta0_abs_diff.max()))
    with open(a.dest + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
