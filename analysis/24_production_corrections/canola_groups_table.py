"""canola_groups_table.py -- groupings of the canola lines for group_structure_decomposition.py.

Writes one row per line (in the order of the out-of-fold file) with the kinship cluster used to build the
relatedness folds (from canola_oof_and_clusters.py) and, when a line-label table is given, the crop type.
Crop types follow Supplementary Methods 1 of the RIPR panel (six groups; the three exotic sub-groups of the
panel metadata are merged into 'Exotic' and 'Winter OSR' is reported as 'Other winter OSR').

Usage:
  python canola_groups_table.py --oof-clusters RIPR_oof_clusters.npz [--line-labels line_labels.csv] --dest GROUPS.csv
line_labels.csv: columns accession, group_description (RIPR panel metadata, Data in Brief Appendix 1).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

CROP_TYPES = {
    "Modern winter OSR": "Modern winter OSR",
    "Winter OSR": "Other winter OSR",
    "Winter fodder": "Winter fodder",
    "Spring OSR": "Spring OSR",
    "Swede": "Swede",
    "Exotics Semiwinter OSR": "Exotic",
    "Exotics Siberian kale": "Exotic",
    "Exotics rape kale": "Exotic",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-clusters", required=True)
    ap.add_argument("--line-labels")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    z = np.load(a.oof_clusters, allow_pickle=False)
    ids = [str(x) for x in z["line_ids"]]
    out = pd.DataFrame({"line_id": ids})
    if a.line_labels:
        ll = pd.read_csv(a.line_labels, dtype=str).set_index("accession").reindex(ids)
        missing = int(ll["group_description"].isna().sum())
        if missing:
            raise SystemExit(f"{missing} lines without a crop-type label")
        out["crop_type"] = ll["group_description"].map(CROP_TYPES).to_numpy()
        if out.crop_type.isna().any():
            raise SystemExit(f"unmapped group descriptions: {sorted(set(ll['group_description']) - set(CROP_TYPES))}")
    out["kinship_cluster"] = ["K%02d" % int(c) for c in z["kinship_cluster"]]
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    out.to_csv(a.dest, index=False)
    counts = {k: int(v) for k, v in out.crop_type.value_counts().items()} if "crop_type" in out else {}
    print(dict(lines=len(out), kinship_clusters=int(out.kinship_cluster.nunique()), crop_types=counts))


if __name__ == "__main__":
    main()
