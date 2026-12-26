"""Outputs of cropmetacast.train: Excel report, CSV tables, JSON record."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import expectation as E
from .bundle import _jsonable, _sha

R_THRESHOLD = 0.3
ED_THRESHOLD = 0.20

def readme(r_thr=R_THRESHOLD, ed_thr=ED_THRESHOLD, interval="rank", grid=None):
    """README sheet of the report, with the thresholds and settings of the run."""
    rows = []
    for item, text in README:
        if item == "Recommendation":
            text = (f"measure: no predictive ability, or cross-validated r < {r_thr}. predict: r >= {r_thr} and E_D >= "
                    f"{ed_thr}. predict, confirm on a subset: r >= {r_thr} but E_D < {ed_thr}, so cross-validation and "
                    "expectation disagree; measure a subset of the predicted lines first. The defaults (r >= 0.3, "
                    "E_D >= 0.20) are the two thresholds of the article; both can be changed (--r-threshold, "
                    "--ed-threshold). In the held-out tests of the article, 87-100% of the metabolites in the top "
                    "quarter by E_D reached r >= 0.3.")
        rows.append((item, text))
    rows.append(("Interval", "90% prediction interval: " + (
        "finite-sample CV+ half-width, the order statistic of rank ceil((n + 1) x 0.9) of the pooled outer "
        "out-of-fold absolute residuals (default)" if interval == "rank" else
        "interpolated 90th percentile of the pooled outer out-of-fold absolute residuals (as on the released rice "
        "model cards; --interval interpolated)")))
    rows.append(("hyperparameter_at_grid_end", "Column of the Predictability sheet: hyperparameters of the selected "
                 "final model that lie at an end of the grid searched" + (f" (grid {grid})" if grid else "") +
                 ". The grid is used as given and not extended automatically; a value at an end means that a wider "
                 "grid might fit better (rerun with --grid set to a wider configuration, or treat the model with care). "
                 "Empty: inside the grid."))
    return rows


README = [
    ("What this workbook is", "One model per metabolite, trained and evaluated with the procedure of the article "
     "(nested cross-validation, model selection among the candidate models, 90% CV+ intervals), and predictions for the "
     "genotyped lines without metabolite values."),
    ("Predictability", "One row per metabolite, sorted by E_D. h2: SNP heritability (REML, GBLUP model, training lines); "
     "N: training lines with the metabolite measured; M_e: effective number of chromosome segments of the training lines; "
     "E_D = h2 * N h2 / (N h2 + M_e), the expected cross-validated R2 of the genomic linear model, computed without fitting "
     "a prediction model; A1 = 0.574 E_D - 0.019: calibrated level from the eight training datasets of the article, a "
     "reference value only in a new population; rank by E_D. r and R2: cross-validated accuracy of the selected model "
     "type (outer folds enclose the model selection); random: mean of the random repeats (lo/hi: lower and higher repeat); "
     "genetic: relatedness-based split (whole clusters of related lines held out together), the harder reference."),
    ("Predictive ability", "No when the random-split cross-validated R2 is 0 or below; the tool then returns the training "
     "mean for that metabolite, and its predictions carry no information about differences among lines."),
    ("Recommendation", "measure: no predictive ability, or cross-validated r < 0.3. predict: r >= 0.3 and E_D >= 0.20 (the "
     "threshold at which the article counted metabolites as predicted rather than measured). predict, confirm on a subset: "
     "r >= 0.3 but E_D < 0.20, so cross-validation and expectation disagree; measure a subset of the predicted lines first. "
     "In the held-out tests of the article, 87-100% of the metabolites in the top quarter by E_D reached r >= 0.3."),
    ("Predictions, Lower_90, Upper_90", "Predicted values and 90% prediction intervals (CV+ half-width) for every line "
     "without a value: new lines (no metabolite measured) and training lines with a missing value for that metabolite."),
    ("Reliability", "Per line and metabolite: 1 - PEV/(sigma_g2 K_ii) of the genomic linear model (GBLUP) given the "
     "training lines, the squared correlation between predicted and true genetic value. Exact for LIN-G and WK models; for "
     "other model types it is the reliability of the GBLUP model of the same metabolite (column reliability_basis of the "
     "Predictability sheet). Lines far from the training population have low reliability. Use it to rank lines within "
     "the population, not as an estimate of the accuracy of a line; across genetic groups it understates the loss of "
     "accuracy (docs/reliability.md)."),
    ("Line_relatedness", "Model-independent relatedness of each line to the training lines: largest relationship "
     "(relationship-matrix value), largest and mean genomic correlation, mean over the five most related training lines. "
     "outside_training_population: largest relationship below the 5th percentile of the training lines' leave-one-out maxima."),
]


def recommendation(row, r_thr=R_THRESHOLD, ed_thr=ED_THRESHOLD):
    if row["no_predictive_signal"]:
        return "measure", "no predictive ability (random-split cross-validated R2 <= 0)"
    if not (row["r_random"] >= r_thr):
        return "measure", f"cross-validated r < {r_thr}"
    if row["E_D"] >= ed_thr:
        return "predict", f"cross-validated r >= {r_thr} and E_D >= {ed_thr}"
    return "predict, confirm on a subset", f"cross-validated r >= {r_thr} but E_D < {ed_thr}"


def predictability_frame(result, r_thr=R_THRESHOLD, ed_thr=ED_THRESHOLD):
    rows = []
    for r in result["table"]:
        rec, why = recommendation(r, r_thr, ed_thr)
        rows.append(dict(metabolite=r["metabolite"], N=r["N"], h2=r["h2"], h2_at_grid_edge=r["h2_at_grid_edge"], M_e=r["M_e"],
                         E_D=r["E_D"], A1_reference=r["A1"], r_random=r["r_random"], r_random_lo=r["r_random_lo"],
                         r_random_hi=r["r_random_hi"], R2_random=r["R2_random"], R2_random_lo=r["R2_random_lo"],
                         R2_random_hi=r["R2_random_hi"], r_genetic=r["r_genetic"], R2_genetic=r["R2_genetic"],
                         selected_model=r["selected_model"],
                         hyperparameter_at_grid_end=r.get("hyperparameter_at_grid_end", ""),
                         selection_votes=json.dumps(r["selection_votes"]),
                         interval_halfwidth_90=r["interval_halfwidth_90"], interval_coverage_90=r["interval_coverage_90"],
                         predictive_ability="no" if r["no_predictive_signal"] else "yes",
                         recommendation=rec, recommendation_reason=why,
                         reliability_basis=r["reliability_basis"], mean_reliability_new_lines=r["mean_reliability_new_lines"],
                         constant_prediction=r["constant_prediction"], training_mean=r["training_mean"]))
    df = pd.DataFrame(rows)
    df.insert(df.columns.get_loc("E_D") + 1, "E_D_rank", df["E_D"].rank(ascending=False, method="min").astype(int))
    q75 = df["E_D"].quantile(0.75)
    df.insert(df.columns.get_loc("E_D_rank") + 1, "E_D_top_quarter", df["E_D"] >= q75)
    return df.sort_values(["E_D_rank", "metabolite"]).reset_index(drop=True)


def line_frames(result, data):
    n_all = len(data.ids)
    pred = result["pred"]
    has_missing = np.isfinite(pred).any(axis=1)
    new = set(int(i) for i in data.new_pos)
    order = [i for i in data.new_pos] + [i for i in range(n_all) if has_missing[i] and i not in new]
    idx = pd.Index([data.ids[i] for i in order], name="line")
    kind = ["new line" if i in new else "training line, value missing" for i in order]
    frames = {}
    for key, name in (("pred", "Predictions"), ("lower", "Lower_90"), ("upper", "Upper_90"), ("reliability", "Reliability")):
        df = pd.DataFrame(result[key][order], index=idx, columns=result["names"])
        df.insert(0, "line_type", kind)
        frames[name] = df
    rel = pd.DataFrame(index=pd.Index([data.ids[i] for i in data.new_pos], name="line"))
    for k, v in (result["relatedness"] or {}).items():
        rel[k] = v
    if len(data.new_pos):
        ok = [j for j, r in enumerate(result["table"]) if not r["no_predictive_signal"]]
        rel["mean_reliability_predictable_metabolites"] = np.nanmean(result["reliability"][np.ix_(data.new_pos, ok)], axis=1) if ok else np.nan
    frames["Line_relatedness"] = rel
    return frames


def versions():
    import scipy
    import sklearn
    from .. import __version__
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                scikit_learn=sklearn.__version__, cropmetacast=__version__, platform=platform.platform())


def write_outputs(result, data, out_dir, cards=None, r_thr=R_THRESHOLD, ed_thr=ED_THRESHOLD):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pf = predictability_frame(result, r_thr, ed_thr)
    frames = line_frames(result, data)
    pf.to_csv(out / "predictability.csv", index=False)
    for name, fname in (("Predictions", "predictions.csv"), ("Lower_90", "lower_90.csv"), ("Upper_90", "upper_90.csv"),
                        ("Reliability", "reliability.csv"), ("Line_relatedness", "line_relatedness.csv")):
        frames[name].to_csv(out / fname)
    run = [("tool", "cropmetacast train"), ("created_utc", datetime.now(timezone.utc).isoformat(timespec="seconds")),
           ("dataset", data.info.get("dataset")), ("species", data.info.get("species")), ("tissue", data.info.get("tissue")),
           ("training lines", len(data.train_pos)), ("lines to predict (no metabolite values)", len(data.new_pos)),
           ("markers after QC", len(data.marker_ids)), ("transcript features", len(data.gene_ids) if data.gene_ids else 0),
           ("metabolites modelled", len(result["names"])), ("metabolites excluded", len(result["excluded"])),
           ("M_e", result["M_e"]), ("relatedness LOO 5th percentile", result["loo_q05"]),
           ("A1 note", E.A1_NOTE), ("recommendation thresholds", f"r >= {r_thr}; E_D >= {ed_thr}")]
    run += [(f"setting: {k}", json.dumps(v, default=_jsonable)) for k, v in result["settings"].items()]
    run += [(f"input: {k}", f"{v.get('file')} sha256={v.get('sha256')}") for k, v in data.info.items()
            if isinstance(v, dict) and "sha256" in v]
    run += [(f"version: {k}", v) for k, v in versions().items()]
    xlsx = out / "cropmetacast_train_report.xlsx"
    try:
        import openpyxl  # noqa: F401
    except ImportError:          # the package depends on openpyxl; minimal environments still get CSV and JSON
        xlsx = None
    if xlsx is not None:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            pd.DataFrame(readme(r_thr, ed_thr, result["settings"].get("interval", "rank"), result["settings"].get("grid")),
                         columns=["item", "explanation"]).to_excel(xw, sheet_name="README", index=False)
            pf.to_excel(xw, sheet_name="Predictability", index=False)
            for name in ("Predictions", "Lower_90", "Upper_90", "Reliability", "Line_relatedness"):
                frames[name].to_excel(xw, sheet_name=name)
            pd.DataFrame(result["excluded"] or [dict(metabolite=None, missing_fraction=None, reason=None)]).to_excel(
                xw, sheet_name="Excluded", index=False)
            pd.DataFrame(run, columns=["item", "value"]).to_excel(xw, sheet_name="Run", index=False)
    record = dict(tool="cropmetacast train", versions=versions(), settings=result["settings"], info=data.info,
                  n_training_lines=len(data.train_pos), n_new_lines=len(data.new_pos), training_lines=[data.ids[i] for i in data.train_pos],
                  new_lines=[data.ids[i] for i in data.new_pos], M_e=result["M_e"], loo_q05=result["loo_q05"],
                  excluded=result["excluded"],
                  metabolites=[{k: v for k, v in r.items()} for r in result["table"]],
                  folds={s: [dict(train=a, test=b) for a, b in f] for s, f in result["folds_positions"].items()},
                  diagnostics={result["names"][j]: d for j, d in result["diagnostics"].items()},
                  wall_s=result["wall_s"])
    files = {}
    for p in sorted(out.glob("*.csv")) + ([xlsx] if xlsx is not None else []):
        files[p.name] = _sha(p)
    record["output_files"] = files
    (out / "train_record.json").write_text(json.dumps(record, default=_jsonable, ensure_ascii=False), encoding="utf-8")
    return dict(report=str(xlsx) if xlsx is not None else None, record=str(out / "train_record.json"), predictability=pf)
