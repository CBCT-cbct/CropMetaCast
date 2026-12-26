"""rice_production_krr.py -- follow-up: add KRR (RBF kernel ridge, G layer only) as an extra
per-target candidate, after an earlier Track P panel admitted it (Rice210 G 22%/-0.0028, HZAU_leaf
G 23%/-0.0038, HZAU_grain G 38%/+0.0031; admission rule: median delta-R2 vs LIN >= +0.005 OR best-of-6
for >=20% of targets). Deliberately does NOT re-fit the other 6 already-computed families (LIN-G,
LIN-T, LIN-GT, ENET, WK, BLEND) -- it loads their existing per-fold inner_mse from the prior
`{dataset}_{scheme}.json` worker output, computes KRR fresh for every target (there is no way to know
whether KRR wins without actually fitting it), and only PATCHES the oof array / selected family /
diagnostics / final-scheme serialisation for targets where KRR's inner_mse beats the previous best.
Writes a full drop-in replacement pair ({dataset}_{scheme}.json / .npz, same schema as rice_production_run.py's
output) under --out_dir, so the rest of the production pipeline (rice_production_aggregate.py, rice_production_cards.py)
needs no changes beyond KRR-specific serialise/extract-reference/predict support.

Exact same inner_seed formula as rice_production_run.py (BASE_SEED, scheme_code, ti, fi) so KRR's inner-CV split
for a given (target, outer fold) is reproducible from the same seed chain as the other candidates --
not literally shared computation with them (each candidate still gets its own fresh standardisation
and fold draw inside its own fit function), just the same deterministic seed recipe.
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rice_production_lib as rl

BASE_SEED = 20261133


def load_bundle(dataset, data_dir):
    z = np.load(os.path.join(data_dir, f"{dataset}.npz"), allow_pickle=True)
    with open(os.path.join(data_dir, f"{dataset}_folds.json"), encoding="utf-8") as f:
        folds = json.load(f)
    return z, folds


def folds_for_scheme(folds, scheme):
    if scheme == "random0":
        return [(np.asarray(a), np.asarray(b)) for a, b in folds["random_folds"][0]]
    if scheme == "random1":
        return [(np.asarray(a), np.asarray(b)) for a, b in folds["random_folds"][1]]
    if scheme == "genetic":
        return [(np.asarray(a), np.asarray(b)) for a, b in folds["genetic_folds"]]
    if scheme == "final":
        all_idx = np.arange(folds["n"])
        return [(all_idx, all_idx)]
    raise ValueError(scheme)


def serialize_krr(res):
    """KRR's final_cols/final_mean/final_scale/final_train_rows are dataset-level constants in the
    `final` scheme (training rows = all lines, always; verified no missing Y anywhere in production) --
    left inline here (stripped later by extract_shared_krr_reference, mirroring the ENET pattern,
    but this time by design from the first write rather than discovered as an afterthought)."""
    return dict(family="KRR", gamma_mult=res["gamma_mult"], alpha=res["alpha"], gamma=res["gamma"],
                y_train_mean=res["y_train_mean"], dual_coef=res["dual_coef"].tolist(),
                final_cols=res["final_cols"].tolist(),
                final_mean=res["final_state"]["mean"][res["final_cols"]].tolist(),
                final_scale=res["final_state"]["scale"][res["final_cols"]].tolist(),
                final_train_rows=res["final_train_rows"].tolist())


def patch_one_target(ti, target_name, y, G_raw, outer_folds, scheme_code, is_final,
                      old_diag_fold, old_oof_row, old_sel):
    """Returns (ti, new_oof_row, new_diag_fold [same shape as old, inner_mse now has 'KRR'], changed
    [bool, any fold flipped to KRR], new_sel [None or (name, params) if final-scheme selection flips
    to KRR])."""
    n = len(y)
    new_oof = np.array(old_oof_row, copy=True)
    new_diag = []
    changed = False
    new_sel = None
    for fi, (tr, te) in enumerate(outer_folds):
        levels = rl.build_levels(tr, te, inner_seed=[BASE_SEED, 3, int(scheme_code), int(ti), fi])
        krr_res = rl.krr_fit(G_raw, y, levels)
        old_fold = old_diag_fold[fi]
        old_best_name = old_fold["selected"]
        old_inner = dict(old_fold["inner_mse"])
        krr_inner = float(krr_res["inner_mse"]) if np.isfinite(krr_res["inner_mse"]) else None
        old_inner["KRR"] = krr_inner
        old_best_mse = old_fold["inner_mse"][old_best_name]
        flips = (krr_inner is not None) and (old_best_mse is None or krr_inner < old_best_mse)
        sel_name = "KRR" if flips else old_best_name
        new_diag.append(dict(fold=fi, selected=sel_name, inner_mse=old_inner))
        if flips:
            changed = True
            new_oof[te] = krr_res["pred"]
            if is_final:
                new_sel = ("KRR", serialize_krr(krr_res))
    return ti, new_oof, new_diag, changed, new_sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--prev_dir", required=True, help="dir with the existing {dataset}_{scheme}.json/.npz")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--target_start", type=int, default=0)
    ap.add_argument("--target_end", type=int, default=-1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_{args.target_start}_{args.target_end}" if args.target_end >= 0 else ""
    out_npz = os.path.join(args.out_dir, f"{args.dataset}_{args.scheme}{suffix}.npz")
    out_json = os.path.join(args.out_dir, f"{args.dataset}_{args.scheme}{suffix}.json")
    if os.path.exists(out_npz) and os.path.exists(out_json):
        print("already done:", out_npz)
        return

    z, folds = load_bundle(args.dataset, args.data_dir)
    Y = np.asarray(z["Y"], float)
    G_raw = np.asarray(z["G_raw"], np.float32)
    targets = [str(x) for x in z["targets"]]
    n_targets = len(targets)
    t_end = n_targets if args.target_end < 0 else min(args.target_end, n_targets)
    target_ids = list(range(args.target_start, t_end))

    prev_json = os.path.join(args.prev_dir, f"{args.dataset}_{args.scheme}.json")
    prev_npz = os.path.join(args.prev_dir, f"{args.dataset}_{args.scheme}.npz")
    with open(prev_json, encoding="utf-8") as f:
        prev = json.load(f)
    prev_npz_d = np.load(prev_npz, allow_pickle=True)
    prev_oof = prev_npz_d["oof"]
    prev_target_ids = list(prev_npz_d["target_ids"])
    id_to_row = {int(tid): i for i, tid in enumerate(prev_target_ids)}

    outer_folds = folds_for_scheme(folds, args.scheme)
    is_final = args.scheme == "final"
    scheme_code = {"random0": 1, "random1": 2, "genetic": 3, "final": 4}[args.scheme]

    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, backend="loky", batch_size=1)(
        delayed(patch_one_target)(
            ti, targets[ti], Y[:, ti], G_raw, outer_folds, scheme_code, is_final,
            prev["diagnostics"][targets[ti]], prev_oof[id_to_row[ti]],
            prev["selections"].get(targets[ti]))
        for ti in target_ids
    )
    print(f"{args.dataset} {args.scheme}: {len(target_ids)} targets patched in {time.time()-t0:.1f}s "
          f"(n_jobs={args.n_jobs})", flush=True)

    n = Y.shape[0]
    oof_all = np.full((len(target_ids), n), np.nan)
    diagnostics = {}
    selections = {}
    n_changed = 0
    for ti, new_oof, new_diag, changed, new_sel in results:
        row_i = target_ids.index(ti)
        oof_all[row_i] = new_oof
        diagnostics[targets[ti]] = new_diag
        if changed:
            n_changed += 1
        if is_final:
            if new_sel is not None:
                selections[targets[ti]] = dict(selected=new_sel[0], params=new_sel[1])
            elif targets[ti] in prev["selections"]:
                selections[targets[ti]] = prev["selections"][targets[ti]]
    print(f"{args.dataset} {args.scheme}: {n_changed}/{len(target_ids)} targets flipped to KRR on "
          f">=1 fold", flush=True)

    if is_final:
        # Strip + share KRR's standardisation state + training-G block BEFORE ever writing the json
        # (every KRR-selected target in `final` has byte-identical final_cols/mean/scale/train_rows,
        # same sharing rationale as ENET's reference -- done up front this time, not discovered as
        # an afterthought once a json file hit hundreds of MB).
        SHARED_KRR_FIELDS = ("final_cols", "final_mean", "final_scale", "final_train_rows")
        ref_saved = None
        references_dir = os.path.join(args.out_dir, "references")
        for name, sel in selections.items():
            p = sel.get("params", {})
            if p.get("family") != "KRR":
                continue
            if ref_saved is None:
                os.makedirs(references_dir, exist_ok=True)
                cols = np.asarray(p["final_cols"], int)
                mean = np.asarray(p["final_mean"], float)
                scale = np.asarray(p["final_scale"], float)
                rows = np.asarray(p["final_train_rows"], int)
                # BUGFIX (caught in local smoke test before the remote dispatch): HZAU's G_raw has
                # ~1.2% missing genotype calls (call>=0.9 QC keeps SNPs with <=10% missing, not 0%).
                # A naive (x-mean)/scale on the raw block propagates NaN into G_train_std, which
                # poisons the RBF kernel for every prediction that touches it. Must impute with the
                # training mean first, exactly like rice_production_lib.feature_matrix does during fitting.
                # Kept at float64 (not downcast to float32): the smoke test showed float32 storage
                # reconstructs to only ~1e-8, not machine precision -- npz compression already
                # shrinks this (G is 3-valued dosage data per column, highly repetitive) so the
                # float64 cost is small (~8-16MB/dataset compressed) and exactness is worth it.
                Graw_block = np.asarray(G_raw, float)[np.ix_(rows, cols)]
                Graw_block = np.where(np.isfinite(Graw_block), Graw_block, mean)
                Xtrain_std = (Graw_block - mean) / scale
                ref_path = os.path.join(references_dir, f"{args.dataset}_KRR_reference.npz")
                np.savez_compressed(ref_path, final_cols=cols, final_mean=mean, final_scale=scale,
                                    final_train_rows=rows, G_train_std=Xtrain_std)
                ref_saved = ref_path
                print(f"[{args.dataset}] wrote shared KRR reference: {ref_path} "
                      f"(G_train_std shape {Xtrain_std.shape})", flush=True)
            for k in SHARED_KRR_FIELDS:
                p.pop(k, None)

    np.savez_compressed(out_npz, oof=oof_all, target_ids=np.asarray(target_ids),
                         target_names=np.asarray([targets[i] for i in target_ids], dtype=object))
    payload = dict(dataset=args.dataset, scheme=args.scheme, n_targets=len(target_ids),
                   diagnostics=diagnostics, selections=selections, wall_s=time.time() - t0,
                   krr_patch=True, n_flipped=n_changed)
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, out_json)
    print("wrote", out_npz, out_json, flush=True)


if __name__ == "__main__":
    main()
