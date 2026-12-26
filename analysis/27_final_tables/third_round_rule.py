"""third_round_rule.py -- +2/+4 rule of the third correction round (v1.3a / v1.3b).

Rice (--kind rice-delta): REML delta lower end of Rice210. A production selection uses delta when the selected
family is WK (its own REML delta), LIN-G, LIN-GT with wG > 0 or BLEND with w > 0 (the LIN-G delta). If any
production selection (final fit or outer fold) sits at the v1.3a lower end (log10 delta = -3.2) under the nested
v1.3a configuration, the dataset uses v1.3b, otherwise v1.3a; selections still at the v1.3b end (-3.3) are
reported (the extension stops there). Input: run JSONs of rice_production_run.py (primary v1.3b, v1.3a nested).

Canola (--kind canola-enet): ENET smallest-alpha end of IPK. A production selection uses the ENET alpha when the
selected family is ENET. v1.3a has 10 path points (index 9 = its smallest alpha), v1.3b 12 (index 11).
Input: <split>.pkl files of canola_production_run.py (primary v1.3b, v1.3a nested under result['verify']).

Usage: python third_round_rule.py --kind rice-delta|canola-enet --runs DIR [DIR ...] --dataset NAME --dest OUT.json
"""
import argparse
import glob
import json
import math
import os
import pickle


def delta_used(sel, hp):
    if sel == "WK":
        return hp.get("WK", {}).get("delta")
    if sel == "LIN-G" or (sel == "LIN-GT" and hp.get("LIN-GT", {}).get("wG", 0) > 0) \
            or (sel == "BLEND" and hp.get("BLEND", {}).get("w", 0) > 0):
        return hp.get("LIN-G", {}).get("delta")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("rice-delta", "canola-enet"))
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    rows = []
    if a.kind == "rice-delta":
        ends = {"v1.3a": -3.2, "v1.3b": -3.3}
        for d in a.runs:
            for p in sorted(glob.glob(os.path.join(d, f"{a.dataset}_*.json"))):
                if p.endswith(".verify.json"):
                    continue
                doc = json.load(open(p, encoding="utf-8"))
                for t, ents in doc["diagnostics"].items():
                    for e in ents:
                        for cfg, rec in (("v1.3b", e), ("v1.3a", e["verify"]["v1.3a"])):
                            dl = delta_used(rec["selected"], rec["hyperparameters"])
                            if dl is not None and abs(math.log10(float(dl)) - ends[cfg]) < 1e-9:
                                rows.append(dict(config=cfg, scheme=doc["scheme"], fold=int(e["fold"]), target=t,
                                                 selected=rec["selected"], log10_delta=math.log10(float(dl))))
    else:
        ends = {"v1.3a": 9, "v1.3b": 11}
        for d in a.runs:
            for p in sorted(glob.glob(os.path.join(d, "*.pkl"))):
                pay = pickle.load(open(p, "rb"))
                for t, r in pay["results"].items():
                    if r.get("error"):
                        continue
                    for cfg, rec in (("v1.3b", dict(best=r["best"], candidate_parameters=r["candidate_parameters"])),
                                     ("v1.3a", r["verify"]["v1.3a"])):
                        if rec["best"] == "ENET" and int(rec["candidate_parameters"]["ENET"]["alpha_index"]) == ends[cfg]:
                            rows.append(dict(config=cfg, split=pay["split"], target=int(t),
                                             alpha=float(rec["candidate_parameters"]["ENET"]["alpha"])))
    n_a = sum(1 for r in rows if r["config"] == "v1.3a")
    n_b = sum(1 for r in rows if r["config"] == "v1.3b")
    out = dict(kind=a.kind, dataset=a.dataset, runs=a.runs, ends=ends,
               production_selections_at_v13a_end=n_a, production_selections_at_v13b_end=n_b,
               decision="v1.3b" if n_a > 0 else "v1.3a", rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    json.dump(out, open(a.dest, "w", encoding="utf-8"), indent=1)
    print("RULE3", json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    main()
