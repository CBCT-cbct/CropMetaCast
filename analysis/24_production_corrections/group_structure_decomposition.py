"""group_structure_decomposition.py -- split out-of-fold prediction accuracy into a between-group and
a within-group part.

For every target, partition (random repeat 0, random repeat 1, both random repeats pooled,
relatedness partition) and grouping of the lines (crop type, subpopulation, or the kinship clusters
that define the relatedness folds):

  r_total        Pearson r of observed vs predicted over lines
  r_between      Pearson r of the group means of observed vs predicted, each group weighted by its
                 number of lines (equivalently: r over lines of the two group-mean vectors)
  r_within       Pearson r after removing the group means from observed and predicted, pooled
  eta2_obs       share of the observed variance that lies between group means
  part_between,  additive split of r_total: r_total = part_between + part_within, where
  part_within    part_between = cov(group means of y, group means of p) / (sd_y sd_p) and
                 part_within  = cov(within-group deviations) / (sd_y sd_p) (population moments)
  missing_group_folds   for the relatedness partition: number of folds whose training lines contain
                 no line of at least one group (the whole group is in the test fold)

Usage:
  python group_structure_decomposition.py --oof OOF.npz --groups GROUPS.csv --dataset NAME --dest DEST.csv
OOF.npz: line_ids, targets, observed (lines x targets), random_rep0 / random_rep1 / relatedness
(lines x targets out-of-fold predictions) and relatedness_fold (fold index per line).
GROUPS.csv: column line_id plus one column per grouping.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def decompose(y, p, g):
    m = np.isfinite(y) & np.isfinite(p) & pd.notna(g)
    y, p, g = y[m], p[m], np.asarray(g)[m]
    n = len(y)
    if n < 5 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return dict(n=n, r_total=np.nan, r_between=np.nan, r_within=np.nan, eta2_obs=np.nan,
                    part_between=np.nan, part_within=np.nan, n_groups=len(set(g)))
    codes, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv)
    ym = (np.bincount(inv, weights=y) / cnt)[inv]
    pm = (np.bincount(inv, weights=p) / cnt)[inv]
    yd, pd_ = y - ym, p - pm
    sy, sp = np.std(y), np.std(p)

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else np.nan

    cov_b = np.mean((ym - y.mean()) * (pm - p.mean()))
    cov_w = np.mean(yd * pd_)
    return dict(n=n, n_groups=len(codes), r_total=corr(y, p), r_between=corr(ym, pm), r_within=corr(yd, pd_),
                eta2_obs=float(np.sum((ym - y.mean()) ** 2) / np.sum((y - y.mean()) ** 2)),
                eta2_pred=float(np.sum((pm - p.mean()) ** 2) / np.sum((p - p.mean()) ** 2)),
                part_between=float(cov_b / (sy * sp)), part_within=float(cov_w / (sy * sp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    z = np.load(a.oof, allow_pickle=True)
    ids = [str(x) for x in z["line_ids"]]
    gr = pd.read_csv(a.groups, dtype={"line_id": str}).set_index("line_id").reindex(ids)
    Y = np.asarray(z["observed"], float)
    targets = [str(t) for t in z["targets"]]
    fold_rel = np.asarray(z["relatedness_fold"])
    rows = []
    for grouping in gr.columns:
        g = gr[grouping].to_numpy(object)
        # whole groups absent from the training lines of a relatedness fold
        miss = []
        for f in sorted(set(fold_rel[fold_rel >= 0])):
            train_groups = set(g[(fold_rel != f) & pd.notna(g)])
            test_groups = set(g[(fold_rel == f) & pd.notna(g)])
            miss.append(sorted(str(x) for x in test_groups - train_groups))
        n_fold_missing = sum(1 for x in miss if x)
        lines_missing = int(sum(np.sum((fold_rel == f) & np.isin(g, m)) for f, m in enumerate(miss) if m))
        for ti, t in enumerate(targets):
            y = Y[:, ti]
            parts = {"random_rep0": (y, z["random_rep0"][:, ti], g),
                     "random_rep1": (y, z["random_rep1"][:, ti], g),
                     "random_pooled": (np.r_[y, y], np.r_[z["random_rep0"][:, ti], z["random_rep1"][:, ti]], np.r_[g, g]),
                     "relatedness": (y, z["relatedness"][:, ti], g)}
            for part, (yy, pp, gg) in parts.items():
                rec = decompose(yy, pp, gg)
                rec.update(dataset=a.dataset, grouping=grouping, target=t, partition=part)
                if part == "relatedness":
                    rec.update(relatedness_folds=len(miss), folds_missing_whole_group=n_fold_missing,
                               share_folds_missing_whole_group=n_fold_missing / max(len(miss), 1),
                               lines_in_groups_absent_from_training=lines_missing,
                               groups_absent_by_fold="|".join(";".join(m) for m in miss))
                rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(a.dest, index=False)
    med = (out.groupby(["dataset", "grouping", "partition"])[["r_total", "r_between", "r_within", "eta2_obs",
                                                              "part_between", "part_within"]].median())
    print(med.round(3).to_string())


if __name__ == "__main__":
    main()
