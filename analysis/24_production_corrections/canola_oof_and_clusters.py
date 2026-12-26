"""canola_oof_and_clusters.py -- collect the outer out-of-fold predictions of a complete canola
production run (possibly split over several output folders) together with the kinship clusters
that define its relatedness partition.

The clusters are rebuilt with the production fold builder (average-linkage clustering of the
genomic distance 1 - K_ij / sqrt(K_ii K_jj), cut into 25 clusters); the script checks that the
relatedness folds rebuilt from them equal the outer test sets of the run.

Usage:
  python canola_oof_and_clusters.py --production-code ../11_production_models --runs DIR [DIR ...] \
      --data DATA.npz --meta META.json --dest OUT.npz
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def kinship_clusters(K, n_clusters=25):
    """Exactly the clustering step of canola_production_lib.genetic_folds."""
    n = K.shape[0]
    d = 1.0 - K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    d[d < 0] = 0.0
    Z = linkage(squareform(d, checks=False), method="average")
    return fcluster(Z, t=min(n_clusters, n // 2), criterion="maxclust")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import canola_production_lib as L
    from canola_production_run import SEED

    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(a.data)
    M = z["M"].astype(float)
    K_G = L.grm(z["G"].astype(float))
    n, nt = M.shape
    payloads = {}
    for run in a.runs:
        for fn in sorted(os.listdir(run)):
            if fn.endswith(".pkl"):
                with open(os.path.join(run, fn), "rb") as f:
                    payloads[fn[:-4]] = pickle.load(f)
    oof = {k: np.full((n, nt), np.nan) for k in ("random_rep0", "random_rep1", "relatedness")}
    fold = {k: np.full(n, -1, int) for k in oof}
    fam = {k: np.full((5, nt), "", dtype=object) for k in oof}
    for s, pay in payloads.items():
        if s == "final":
            continue
        key = "relatedness" if s.startswith("genetic") else s[:11]
        fi = int(s[-1])
        te = np.asarray(pay["test_idx"])
        fold[key][te] = fi
        for t, res in pay["results"].items():
            oof[key][te, int(t)] = res["pred"]
            fam[key][fi, int(t)] = res["best"]
    clusters = kinship_clusters(K_G)
    rebuilt = L.genetic_folds(K_G, k=5, seed=SEED)
    same = all(np.array_equal(np.sort(rebuilt[i][1]), np.sort(np.flatnonzero(fold["relatedness"] == i))) for i in range(5))
    pure = all(len(set(fold["relatedness"][clusters == u])) == 1 for u in np.unique(clusters))
    np.savez_compressed(a.dest, line_ids=np.asarray(meta.get("lines", [str(i) for i in range(n)])),
                        targets=np.asarray(meta["m_ids"]), observed=M, kinship_cluster=clusters,
                        random_rep0_fold=fold["random_rep0"], random_rep1_fold=fold["random_rep1"],
                        relatedness_fold=fold["relatedness"], **oof)
    print(json.dumps(dict(n=n, targets=nt, splits=sorted(payloads), relatedness_folds_rebuilt_identical=bool(same),
                          folds_are_unions_of_clusters=bool(pure), n_clusters=int(len(np.unique(clusters))),
                          missing_oof={k: int(np.isnan(v).sum()) for k, v in oof.items()})))


if __name__ == "__main__":
    main()
