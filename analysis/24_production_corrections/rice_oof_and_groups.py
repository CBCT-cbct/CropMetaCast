"""rice_oof_and_groups.py -- inputs of group_structure_decomposition.py for the rice datasets.

For each dataset: the outer out-of-fold predictions of the production models (merged scheme files
<dataset>_<scheme>.npz with oof [targets x lines] and target_names) are written as one file with the
observed labels and the fold of every line (line_ids, targets, observed, random_rep0, random_rep1,
relatedness [lines x targets], random_rep0_fold, random_rep1_fold, relatedness_fold), and the groupings
of the lines are written to <dataset>_groups.csv: the 30 kinship clusters behind the relatedness folds
(rice_production_lib.ward_kinship_folds, as used to build the production partitions) and, where an
accession annotation is given, subpopulation and subspecies group.

Usage:
  python rice_oof_and_groups.py --production-code CODE --data-dir DATA --oof-dir MERGED --datasets Rice210,HZAU_leaf,HZAU_grain
      [--annotation ACCESSIONS.csv --annotated HZAU_leaf,HZAU_grain] --dest-dir OUT
ACCESSIONS.csv: columns accession, Subpopulation, group_full.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--production-code", "--data-dir", "--oof-dir", "--dest-dir"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--datasets", default="Rice210,HZAU_leaf,HZAU_grain")
    ap.add_argument("--annotation")
    ap.add_argument("--annotated", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.production_code)
    import rice_production_lib as rl  # noqa: E402
    os.makedirs(a.dest_dir, exist_ok=True)
    ann = pd.read_csv(a.annotation).set_index("accession") if a.annotation else None
    for ds in [d for d in a.datasets.split(",") if d]:
        z = np.load(os.path.join(a.data_dir, f"{ds}.npz"), allow_pickle=True)
        folds = json.load(open(os.path.join(a.data_dir, f"{ds}_folds.json"), encoding="utf-8"))
        ids = [str(x) for x in z["ids"]]
        targets = [str(t) for t in z["targets"]]
        Y = np.asarray(z["Y"], float)
        n = len(ids)
        arrs = {}
        for sch in ("random0", "random1", "genetic"):
            o = np.load(os.path.join(a.oof_dir, f"{ds}_{sch}.npz"), allow_pickle=True)
            assert [str(x) for x in o["target_names"]] == targets, (ds, sch)
            arrs[sch] = np.asarray(o["oof"], float).T
        relf, r0f, r1f = np.full(n, -1), np.full(n, -1), np.full(n, -1)
        for j, (_, b) in enumerate(folds["genetic_folds"]):
            relf[np.asarray(b)] = j
        for j, (_, b) in enumerate(folds["random_folds"][0]):
            r0f[np.asarray(b)] = j
        for j, (_, b) in enumerate(folds["random_folds"][1]):
            r1f[np.asarray(b)] = j
        np.savez_compressed(os.path.join(a.dest_dir, f"{ds}_oof.npz"), line_ids=np.asarray(ids),
                            targets=np.asarray(targets), observed=Y, random_rep0=arrs["random0"],
                            random_rep1=arrs["random1"], relatedness=arrs["genetic"],
                            random_rep0_fold=r0f, random_rep1_fold=r1f, relatedness_fold=relf)
        _, cl30 = rl.ward_kinship_folds(np.asarray(z["K_G"], float), n, k=5, n_pcs=10, n_clusters=30, seed=0)
        g = pd.DataFrame(dict(line_id=ids, kinship_ward30=[f"W{c}" for c in cl30]))
        if ann is not None and ds in a.annotated.split(","):
            g["subpopulation"] = [ann["Subpopulation"].get(i, np.nan) for i in ids]
            g["subspecies_group"] = [ann["group_full"].get(i, np.nan) for i in ids]
        g.to_csv(os.path.join(a.dest_dir, f"{ds}_groups.csv"), index=False)
        print(ds, n, len(targets))


if __name__ == "__main__":
    main()
