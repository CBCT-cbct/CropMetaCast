"""compare_leaf_outputs.py -- file-by-file comparison of two maize leaf pipeline output trees (a re-run
with the v1.0 grids against the stored v1.0 outputs).

Every CSV, JSON and NPZ file of the reference tree is compared with the file at the same relative path
of the new tree: identical non-numeric content, numeric values within --tolerance (absolute or
relative). Run logs, timing fields and file paths are ignored.

Usage:
  python compare_leaf_outputs.py --new NEW_OUT --reference REF_OUT --dest PREFIX [--tolerance 1e-10]
Writes PREFIX.json (summary) and PREFIX.csv (one row per file).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

IGNORE_KEYS = {"elapsed", "elapsed_s", "seconds", "wall_s", "timestamp", "time", "started", "finished",
               "date", "host", "hostname", "path", "paths", "cwd", "python", "argv", "pid"}


def num_diff(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b))
    scale = np.maximum(np.abs(a), np.abs(b))
    rel = np.where(scale > 0, d / np.where(scale > 0, scale, 1.0), 0.0)
    m = np.minimum(d, rel)
    m = np.where(np.isnan(m), np.inf, m)
    return float(m.max()) if m.size else 0.0


def cmp_json(a, b, path=""):
    """Returns (max numeric difference, list of non-numeric differences)."""
    if isinstance(a, dict) and isinstance(b, dict):
        worst, diffs = 0.0, []
        for k in sorted(set(a) | set(b)):
            if k in IGNORE_KEYS or any(t in k.lower() for t in ("time", "elapsed", "path", "host")):
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: missing"); continue
            w, d = cmp_json(a[k], b[k], f"{path}/{k}")
            worst = max(worst, w); diffs += d
        return worst, diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 0.0, [f"{path}: length {len(a)} vs {len(b)}"]
        worst, diffs = 0.0, []
        for i, (x, y) in enumerate(zip(a, b)):
            w, d = cmp_json(x, y, f"{path}[{i}]")
            worst = max(worst, w); diffs += d
        return worst, diffs
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return 0.0, ([] if a == b else [f"{path}: {a!r} vs {b!r}"])
    return num_diff(a, b), []


def cmp_csv(pa, pb):
    a = pd.read_csv(pa); b = pd.read_csv(pb)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return np.inf, [f"shape/columns {a.shape} vs {b.shape}"]
    worst, diffs = 0.0, []
    for col in a.columns:
        if any(t in col.lower() for t in ("time", "elapsed", "seconds", "path", "host")):
            continue
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            worst = max(worst, num_diff(a[col].values, b[col].values))
        elif not (a[col].astype(str).values == b[col].astype(str).values).all():
            # JSON-encoded cells (e.g. the inner-CV MSE grid of every candidate) are compared numerically
            try:
                for x, y in zip(a[col].values, b[col].values):
                    if isinstance(x, str) and isinstance(y, str) and x[:1] in "[{" and y[:1] in "[{":
                        w, d = cmp_json(json.loads(x), json.loads(y), col)
                        worst = max(worst, w)
                        diffs += d
                    elif str(x) != str(y):
                        diffs.append(f"column {col} differs")
                        break
            except ValueError:
                diffs.append(f"column {col} differs")
    return worst, diffs


def cmp_npz(pa, pb):
    # both trees are outputs of the same pipeline (string arrays such as marker names are stored as objects)
    za = np.load(pa, allow_pickle=True); zb = np.load(pb, allow_pickle=True)
    if set(za.files) != set(zb.files):
        return np.inf, ["array names differ"]
    worst, diffs = 0.0, []
    for k in za.files:
        x, y = za[k], zb[k]
        if x.dtype.kind in "fiub" and y.dtype.kind in "fiub":
            worst = max(worst, num_diff(x, y))
        elif x.shape != y.shape or not (x == y).all():
            diffs.append(f"array {k} differs")
    return worst, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-10)
    a = ap.parse_args()
    rows = []
    for root, _, files in os.walk(a.reference):
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in (".csv", ".json", ".npz"):
                continue
            pb = os.path.join(root, fn)
            rel = os.path.relpath(pb, a.reference)
            pa = os.path.join(a.new, rel)
            if not os.path.exists(pa):
                rows.append(dict(file=rel, status="missing", max_diff=np.nan, notes="")); continue
            try:
                if ext == ".csv":
                    w, d = cmp_csv(pa, pb)
                elif ext == ".json":
                    with open(pa, encoding="utf-8") as f1, open(pb, encoding="utf-8") as f2:
                        w, d = cmp_json(json.load(f1), json.load(f2))
                else:
                    w, d = cmp_npz(pa, pb)
            except Exception as e:  # noqa: BLE001
                w, d = np.inf, [f"{type(e).__name__}: {e}"]
            ok = (w <= a.tolerance) and not d
            rows.append(dict(file=rel, status="ok" if ok else "differs", max_diff=w, notes="; ".join(d)[:500]))
    df = pd.DataFrame(rows)
    df.to_csv(a.dest + ".csv", index=False)
    summary = dict(new=a.new, reference=a.reference, tolerance=a.tolerance, files=len(df),
                   n_ok=int((df.status == "ok").sum()), n_differs=int((df.status == "differs").sum()),
                   n_missing=int((df.status == "missing").sum()),
                   max_numeric_diff=float(df.max_diff.replace(np.inf, np.nan).max()) if len(df) else 0.0,
                   passed=bool(len(df) and (df.status == "ok").all()))
    with open(a.dest + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
