"""Collect the out-of-fold predictions of the compared arms of the maize tuning tests.

Runs where the outputs of the two tuning experiments are stored (standard library only):

  step 12  collected/full/registry.json and the prediction CSVs it lists; the 50 primary tests
           are read from the step-12 protocol (key 'primary_tests');
  step 18  the evidence matrix of the 242 tests of class-specific sub-models and module ablations
           and the prediction CSVs of their arms (preds/<arm>__<target>__<scheme>.csv);
  units    units/full/<tissue>/<target>/<scheme>/<labels>/outer_<k>/<family>/completion.json
           (inner-loop loss and outer-fold R2 of each tuned model unit of step 12).

Usage:
  python collect_arm_predictions.py --collected <step12 run>/collected/full --protocol protocol_step12.json
         --step18-preds <step18>/preds --evidence <step18>/evidence_matrix_step18.csv
         --units <step12 run>/units/full --out <out_dir>

Writes <out_dir>/arms_step12.json.gz, arms_step18.json.gz and inner_outer_units.csv, the inputs of
tuning_tests_statistics.py.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import re


def slug(t):
    return re.sub(r"[^\w.-]+", "_", str(t)).strip("_") or "empty"


def resolve(t, side):
    """Map a test arm to its registry key (tissue, target, scheme, training labels, model)."""
    lt = t["train_labels"]
    label = dict(p.split(":") for p in lt.split(";"))[side] if ":" in lt else lt
    model = t["arm_" + side].replace("(with G11)", "").strip()
    w = model.rsplit(" ", 1)
    if len(w) == 2 and w[1] in ("L1", "L2"):
        model = w[0].strip()
    return (t["tissue"], t["target"], t["scheme"], label, model)


def collect_step12(R, protocol, out_dir):
    reg = json.load(open(os.path.join(R, "registry.json")))["records"]
    idx = {}
    for r in reg:
        if r["sensitivity"]:
            continue
        k = (r["tissue"], r["target"], r["scheme"], r["label"], r["model"])
        assert k not in idx, k
        idx[k] = r
    tests = [{k: t[k] for k in ("family", "tissue", "target", "scheme", "arm_A", "arm_B", "train_labels")}
             for t in json.load(open(protocol, encoding="utf-8"))["primary_tests"]]
    D = {}
    for t in tests:
        for side in "AB":
            k = resolve(t, side)
            ks = "|".join(k)
            if ks in D:
                continue
            rows, y, p = [], [], []
            for row in csv.DictReader(open(os.path.join(R, idx[k]["path"]))):
                rows.append(int(row["eval_row"])); y.append(float(row["y_eval"])); p.append(float(row["pred"]))
            o = sorted(range(len(rows)), key=lambda i: rows[i])
            D[ks] = {"rows": [rows[i] for i in o], "y": [y[i] for i in o], "p": ["%.10g" % p[i] for i in o]}
    with gzip.open(os.path.join(out_dir, "arms_step12.json.gz"), "wt") as f:
        json.dump({"tests": tests, "arms": D}, f)
    return len(tests), len(D)


def collect_step18(P, evidence, out_dir):
    def enc(a):
        return a.replace("^", "%5E").replace("+", "%2B")

    def arms(r):
        t, m = r["test_type"], r["module"]
        if t == "P1": return "A_pre", "R0"          # full sub-model vs reference model
        if t == "P2": return "A_cv", "R0"           # sub-model chosen by nested CV vs reference
        if t == "P3": return "A_pre", "R_S12"       # full sub-model vs earlier stacked ensemble
        if t == "P5": return "R0_L3", "R0"          # cleaned-label arm vs reference
        if m == "M_Gext": return "A_pre^G1ext", "A_pre^G1_390"
        return "A_pre", "A_pre-minus-" + m          # module ablation

    rows = list(csv.DictReader(open(evidence, encoding="utf-8-sig")))
    D, pairs = {}, []
    for r in rows:
        a, b = arms(r)
        fa = enc(a) + "__" + slug(r["target"]) + "__" + r["scheme"] + ".csv"
        fb = enc(b) + "__" + slug(r["target"]) + "__" + r["scheme"] + ".csv"
        for f in (fa, fb):
            if f not in D:
                d = list(csv.DictReader(open(os.path.join(P, f), encoding="utf-8-sig")))
                D[f] = {"line": [x["line"] for x in d], "y": [float(x["y_eval"]) for x in d],
                        "p": ["%.10g" % float(x["y_pred"]) for x in d]}
        pairs.append({"id": r["id"], "A": fa, "B": fb, "tissue": r["tissue"]})
    with gzip.open(os.path.join(out_dir, "arms_step18.json.gz"), "wt") as f:
        json.dump({"arms": D, "pairs": pairs, "evidence_matrix": rows}, f)
    return len(pairs), len(D)


def collect_units(R, out_dir):
    rows = []
    for f in glob.glob(R + "/*/*/*/*/outer_*/*/completion.json"):
        p = f[len(R) + 1:].replace("\\", "/").split("/")
        tissue, target, scheme, label, outer, fam = p[:6]
        if fam in ("Stack12", "old_baseline"):
            continue
        try:
            s = json.load(open(f)).get("selected", {})
            rows.append([tissue, target, scheme, label, outer, fam, s.get("mean_inner_loss"), s.get("outer_R2")])
        except Exception:
            rows.append([tissue, target, scheme, label, outer, fam, None, None])
    rows.sort()
    with open(os.path.join(out_dir, "inner_outer_units.csv"), "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["tissue", "target", "scheme", "label", "outer", "family", "mean_inner_loss", "outer_R2"])
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected"); ap.add_argument("--protocol")
    ap.add_argument("--step18-preds"); ap.add_argument("--evidence")
    ap.add_argument("--units"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.collected:
        print("step12 tests/arms", collect_step12(a.collected, a.protocol, a.out))
    if a.step18_preds:
        print("step18 tests/arms", collect_step18(a.step18_preds, a.evidence, a.out))
    if a.units:
        print("units", collect_units(a.units, a.out))
