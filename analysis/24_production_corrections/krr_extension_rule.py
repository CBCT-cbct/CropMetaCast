"""krr_extension_rule.py -- per-dataset choice between the +2 and the +4 KRR grid extension.

Rule (second-round correction): the KRR grids are extended by two steps beyond each hit end (v1.2a) and,
nested in the same pass, by four steps (v1.2b). If any production selection of the dataset (final fit or
outer fold, KRR selected) sits at a +2 end of the gamma grid under v1.2a -- or, for the alpha lower end,
at the v1.2a end with a limit change above 1e-3 SD (that check is done separately with the edge-limit
tables) -- the dataset uses v1.2b for all targets, otherwise v1.2a. Selections still at a +4 end under v1.2b
are reported (the extension stops there).

Inputs: a canola run directory (<split>.pkl, nested configurations under result['verify']) or a rice run
directory (<dataset>_<scheme>.json of rice_krr_rerun.py / rice_grid_rerun_aggregate.py, nested
configurations under each diagnostics entry's 'verify').

Usage:
  python krr_extension_rule.py --kind canola --production-code ../11_production_models --runs RUN_DIR \\
      --dataset IPK --dest OUT.csv
  python krr_extension_rule.py --kind rice --production-code ../11_production_models --runs RUN_DIR \\
      --dataset Rice210 --dest OUT.csv
Writes OUT.csv (one row per KRR-selected target-split and configuration) and OUT.json (counts, decision).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("canola", "rice"))
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--primary", default="v1.2b")
    ap.add_argument("--nested", default="v1.2a")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    if a.kind == "canola":
        import canola_production_lib as L
        gk, ak = "krr_gamma_mult", "krr_alpha"
    else:
        import rice_production_lib as L
        gk, ak = "krr_gamma_mult", "krr_alpha"
    grids = {nm: (tuple(float(g) for g in L.GRID_CONFIGS[nm][gk]), tuple(float(x) for x in L.GRID_CONFIGS[nm][ak]))
             for nm in (a.nested, a.primary)}
    rows = []

    def add(split, target, cfg, sel, hp):
        if sel != "KRR":
            return
        g_grid, a_grid = grids[cfg]
        gm, al = float(hp["gamma_mult"]), float(hp["alpha"])
        rows.append(dict(dataset=a.dataset, split=split, split_type="final" if split.startswith("final") else "outer",
                         target=target, config=cfg, gamma_mult=gm, alpha=al,
                         gamma_at_lower=gm == g_grid[0], gamma_at_upper=gm == g_grid[-1],
                         alpha_at_lower=al == a_grid[0], alpha_at_upper=al == a_grid[-1]))

    if a.kind == "canola":
        for p in sorted(glob.glob(os.path.join(a.runs, "*.pkl"))):
            split = os.path.basename(p)[:-4]
            with open(p, "rb") as f:
                res = pickle.load(f)["results"]
            for t, r in res.items():
                if r.get("error"):
                    continue
                add(split, int(t), a.primary, r["best"], r["candidate_parameters"].get("KRR", {}))
                v = r["verify"][a.nested]
                add(split, int(t), a.nested, v["best"], v["candidate_parameters"].get("KRR", {}))
    else:
        for p in sorted(glob.glob(os.path.join(a.runs, f"{a.dataset}_*.json"))):
            if p.endswith(".verify.json"):
                continue
            with open(p, encoding="utf-8") as f:
                doc = json.load(f)
            scheme = doc["scheme"]
            for t, entries in doc["diagnostics"].items():
                for e in entries:
                    split = scheme if scheme == "final" else f"{scheme}_fold{int(e['fold'])}"
                    add(split, t, a.primary, e["selected"], e["hyperparameters"].get("KRR", {}))
                    v = e["verify"][a.nested]
                    add(split, t, a.nested, v["selected"], v["hyperparameters"].get("KRR", {}))
    df = pd.DataFrame(rows)
    df.to_csv(a.dest, index=False)
    summ = {}
    for cfg in (a.nested, a.primary):
        d = df[df.config == cfg] if len(df) else df
        summ[cfg] = {st: dict(n_krr_selected=int((d.split_type == st).sum()),
                              gamma_lower=int(((d.split_type == st) & d.gamma_at_lower).sum()),
                              gamma_upper=int(((d.split_type == st) & d.gamma_at_upper).sum()),
                              alpha_lower=int(((d.split_type == st) & d.alpha_at_lower).sum()),
                              alpha_upper=int(((d.split_type == st) & d.alpha_at_upper).sum()))
                     for st in ("final", "outer")} if len(d) else {}
    nd = summ.get(a.nested, {})
    hit2 = sum(v["gamma_lower"] + v["gamma_upper"] for v in nd.values()) if nd else 0
    out = dict(dataset=a.dataset, nested=a.nested, primary=a.primary, grids={k: dict(gamma_mult=v[0], alpha=v[1])
               for k, v in grids.items()}, counts=summ, gamma_hits_at_plus2_end=hit2,
               decision_by_gamma=a.primary if hit2 > 0 else a.nested)
    with open(os.path.splitext(a.dest)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
