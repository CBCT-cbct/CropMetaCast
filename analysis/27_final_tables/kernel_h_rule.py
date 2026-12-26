"""kernel_h_rule.py -- +2/+4 rule for the maize kernel RKHS bandwidth h (second-round correction).

The kernel v1.2 run fits v1.2b with v1.2a nested (v1.2a: h grid 2^[-6, 6]; v1.2b: 2^[-8, 8]). Rule: if any
production selection sits at a v1.2a end of h (0.015625 or 64) -- an outer-fold RKHS selection (rows of
kernel_edge_limits.py --config v1.2a with parameter h; counted whether or not its stack weight is > 0) or a
deployment model of the v1.2a configuration (<run>/v1.2a/release_models/<slug>/model.npz, rkhs_h) -- the final
grid is v1.2b, otherwise v1.2a. Selections at a v1.2b end are counted and reported (the extension stops there).

Usage: python kernel_h_rule.py --edges-v12a EDGES.csv --run-dir RUN --dest RULE.json
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ENDS = {"v1.2a": (2.0 ** -6, 2.0 ** 6), "v1.2b": (2.0 ** -8, 2.0 ** 8)}


def deploy_h(run, cfg):
    out = {}
    for p in sorted(glob.glob(os.path.join(run, cfg, "release_models", "*", "model.npz"))):
        with np.load(p, allow_pickle=False) as z:
            out[os.path.basename(os.path.dirname(p))] = float(np.asarray(z["rkhs_h"]).ravel()[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges-v12a", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    e = pd.read_csv(a.edges_v12a)
    h = e[e.parameter == "h"]
    lo, hi = ENDS["v1.2a"]
    r = dict(rule="any outer-fold RKHS selection or deployment model at a v1.2a end of h -> v1.2b, else v1.2a",
             v12a_ends=[lo, hi],
             outer_at_v12a_lower=int(np.isclose(h.h, lo).sum()), outer_at_v12a_upper=int(np.isclose(h.h, hi).sum()),
             outer_at_v12a_lower_used=int((np.isclose(h.h, lo) & h.used.astype(bool)).sum()),
             outer_at_v12a_upper_used=int((np.isclose(h.h, hi) & h.used.astype(bool)).sum()))
    dep = deploy_h(a.run_dir, "v1.2a")
    r["n_deployment_models_v12a"] = len(dep)
    r["deploy_at_v12a_lower"] = sorted(k for k, v in dep.items() if np.isclose(v, lo))
    r["deploy_at_v12a_upper"] = sorted(k for k, v in dep.items() if np.isclose(v, hi))
    extend = (r["outer_at_v12a_lower"] + r["outer_at_v12a_upper"] + len(r["deploy_at_v12a_lower"])
              + len(r["deploy_at_v12a_upper"])) > 0
    r["final"] = "v1.2b" if extend else "v1.2a"
    dep_b = deploy_h(a.run_dir, "v1.2b")
    lob, hib = ENDS["v1.2b"]
    r["deploy_at_v12b_ends"] = sorted(k for k, v in dep_b.items() if np.isclose(v, lob) or np.isclose(v, hib))
    if len(dep) == 0 or len(dep_b) == 0:
        r["warning"] = "deployment models not found"
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    json.dump(r, open(a.dest, "w", encoding="utf-8"), indent=1)
    print("KERNEL_RULE", json.dumps(r))


if __name__ == "__main__":
    main()
