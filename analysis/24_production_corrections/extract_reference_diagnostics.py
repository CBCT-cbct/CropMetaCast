"""extract_reference_diagnostics.py -- compact copy of stored rice production results for the
built-in regression check of rice_production_run.py.

For every <dataset>_<scheme>.json in --source (the stored v1.0 worker outputs), writes
<dataset>_<scheme>.diag.json with only the per-fold diagnostics (selected family and inner-CV MSE of
every family) and copies <dataset>_<scheme>.npz (out-of-fold predictions) unchanged; records the
SHA-256 of every source and output file in manifest.json.

Usage:
  python extract_reference_diagnostics.py --source STORED_DIR --dest DEST_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

DATASETS = ("Rice210", "HZAU_leaf", "HZAU_grain")
SCHEMES = ("random0", "random1", "genetic", "final")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    manifest = []
    for ds in DATASETS:
        for scheme in SCHEMES:
            stem = f"{ds}_{scheme}"
            src_json = os.path.join(a.source, stem + ".json")
            src_npz = os.path.join(a.source, stem + ".npz")
            with open(src_json, encoding="utf-8") as f:
                doc = json.load(f)
            diag = dict(dataset=doc["dataset"], scheme=doc["scheme"], n_targets=doc["n_targets"],
                        diagnostics=doc["diagnostics"],
                        selected_final={t: s.get("selected") for t, s in doc.get("selections", {}).items()})
            del doc
            out_json = os.path.join(a.dest, stem + ".diag.json")
            with open(out_json + ".tmp", "w", encoding="utf-8") as f:
                json.dump(diag, f)
            os.replace(out_json + ".tmp", out_json)
            out_npz = os.path.join(a.dest, stem + ".npz")
            shutil.copyfile(src_npz, out_npz)
            manifest.append(dict(dataset=ds, scheme=scheme, source_json=src_json, source_json_sha256=sha256(src_json),
                                 source_npz=src_npz, source_npz_sha256=sha256(src_npz),
                                 diag_json=os.path.basename(out_json), diag_json_sha256=sha256(out_json),
                                 npz=os.path.basename(out_npz), npz_sha256=sha256(out_npz)))
            print(stem, "done", flush=True)
    with open(os.path.join(a.dest, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
