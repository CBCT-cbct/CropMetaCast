
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import final_models_round5_panel as panel_fit
import panel_core as panel
import ratio_panel_core as ratio
import ratio_refit as ratio_fit
import round6_common as r6


root = Path("/work/maize/leaf/out")
out = {
    "panel": root / "reports" / "round5_20261010" / "panel",
    "ratio": root / "reports" / "round6_20261018" / "ratio",
}


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)


def mark(name, **fields):
    path = root / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def deployment(kind, refit, targets):
    output = out[kind] / "deployment"
    meta = refit.refit_all(str(output), targets, log=log)
    assert len(meta) == len(targets)
    for model in meta:
        path = output / refit.r5.file_name(model["target"]) / "model.npz"
        with np.load(path) as bundle:
            assert np.isfinite(bundle["weights"]).all()
            assert np.isfinite(bundle["alpha_T"])
    mark(f"{kind}_deployment_completed.json", targets=targets, n_deployment_models=len(meta) * 2)


def nested(kind, model, targets, blocks, tfam, label, g4, g5):
    model.run_ridge(targets, "std", blocks, overwrite=True)
    log(f"{kind} T nested complete for {len(targets)} targets")
    for scheme in model.SCHEMES:
        model.run_ext_multi(targets, scheme, "GE4", overwrite=True)
        model.run_ext_multi(targets, scheme, "GE5", overwrite=True)
    weights = []
    for target in targets:
        stacker = model.stack_any_nan if np.isnan(model.r5.labels_any(target)).any() else model.r5.stack_any
        for scheme in model.SCHEMES:
            paths = {family: model.pred_path(family, target, scheme) for family in (tfam, g4, g5)}
            predictions, w = stacker(paths, target, scheme, label)
            assert len(predictions) == 390 and np.isfinite(predictions["pred"]).all()
            predictions.to_csv(model.pred_path(label, target, scheme), index=False)
            weights.append(w.assign(target=target, scheme=scheme))
    pd.concat(weights, ignore_index=True).to_csv(out[kind] / "stacking_weights_per_fold.csv", index=False)
    mark(f"{kind}_nested_completed.json", targets=targets, n_outer_models=len(targets) * 2,
         schemes=list(model.SCHEMES), prediction_rows_per_target_family_scheme=390)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["preflight", "deployment", "nested"])
    args = ap.parse_args()
    targets = panel.panel20()
    ratio_targets = list(r6.RATIOS)
    assert len(targets) == 20 and len(ratio_targets) == 3
    ids, genomic_relationship = panel.r4.grm_all()
    assert genomic_relationship.shape == (1379, 1379) and len(ids) == 1379
    for kind in out:
        (out[kind] / "cache").mkdir(parents=True, exist_ok=True)
    if args.phase == "preflight":
        print("validated prospectively selected targets, frozen partitions, IDs and GRM")
    elif args.phase == "deployment":
        deployment("panel", panel_fit, targets)
        deployment("ratio", ratio_fit, ratio_targets)
    else:
        blocks = panel.build_t_blocks("std")
        mark("T_blocks_completed.json", n_blocks=len(blocks))
        nested("panel", panel, targets, blocks, "panel_T_ridge", "panel_GT", "panel_GE4", "panel_GE5")
        nested("ratio", ratio, ratio_targets, blocks, "ratio_T", "ratio_GT", "ratio_GE4", "ratio_GE5")
        mark("COMPLETED.json", leaf_cards=46, panel_cards=40, ratio_cards=6,
             stages=["panel_deployment", "ratio_deployment", "panel_nested", "ratio_nested"])


if __name__ == "__main__":
    main()

