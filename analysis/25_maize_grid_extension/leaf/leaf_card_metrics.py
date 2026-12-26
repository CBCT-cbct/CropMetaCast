"""leaf_card_metrics.py -- card accuracy of the maize leaf models (deployed G+T stack and T-only ridge) from
the out-of-fold prediction files of one or more pipeline output trees, with the metric code of the leaf
pipeline that produced the released cards (evaluate: point estimates and Ward-50 cluster-bootstrap 95%
intervals of R2 and r, frozen weights, B = 10,000).

Usage:
  python leaf_card_metrics.py --pipeline-code CODE_DIR --panel-module PANEL_HELPERS --ratio-module RATIO_HELPERS \
      --panel-preds PANEL_PREDS_SUBDIR --ratio-preds RATIO_PREDS_SUBDIR \
      --trees v1_0=OUT_V1_0 v1_1=OUT_V1_1 --dest OUT.csv
PANEL_HELPERS / RATIO_HELPERS: module names (in CODE_DIR) of the pipeline's panel and ratio helpers
(evaluate, file names, target lists); the *_PREDS_SUBDIR paths are relative to each output tree.
"""
import argparse
import importlib
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--pipeline-code", "--panel-module", "--ratio-module", "--panel-preds", "--ratio-preds", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--trees", nargs="+", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.pipeline_code)
    r5 = importlib.import_module(a.panel_module)
    r6 = importlib.import_module(a.ratio_module)
    tracks = {"panel": (a.panel_preds, ("panel_GT", "panel_T_ridge")),
              "ratio": (a.ratio_preds, ("ratio_GT", "ratio_T"))}
    rows = []
    for spec in a.trees:
        tag, root = spec.split("=", 1)
        for kind, (sub, families) in tracks.items():
            targets = list(r5.r4.cubic()["Y"].columns) if kind == "panel" else list(r6.RATIOS)  # panel20 order
            for target in targets:
                for fam in families:
                    for scheme in ("random", "genetic"):
                        fname = r6.file_name6(target) if kind == "ratio" else r5.file_name(target)
                        fn = os.path.join(root, sub, f"{fam}__{fname}__{scheme}__L1.csv")
                        res = r5.evaluate(pd.read_csv(fn))
                        rows.append(dict(tree=tag, kind=kind, target=target, family=fam, scheme=scheme,
                                         **{k: res[k] for k in res if k in ("n", "R2", "R2_lo", "R2_hi", "r", "r_lo", "r_hi")}))
    pd.DataFrame(rows).to_csv(a.dest, index=False)
    print(len(rows))


if __name__ == "__main__":
    main()
