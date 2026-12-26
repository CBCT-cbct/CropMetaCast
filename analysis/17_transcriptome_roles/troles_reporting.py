"""Public-only A--G evidence tables, bilingual reports, and conservative gate.

Call build_reports(partial=True) after primary analyses, or build_reports() after
all computations. Importing this module never reads result files.
"""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

PUBLIC = ("CUBIC_leaf", "CUBIC_kernel", "WiDiv", "Rice210", "Canola_RIPR", "AMP_kernel")
WITH_T = tuple(ds for ds in PUBLIC if ds != "CUBIC_kernel")
PRIMARY_A = ("CUBIC_leaf", "Rice210", "Canola_RIPR")
PRIMARY_B = ("CUBIC_leaf", "Canola_RIPR")
ALL_ANALYSES = tuple("ABCDEFG")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _frame(path):
    try:
        return pd.read_csv(path, dtype={"dataset": str, "compound_id": str, "target": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _fmt(value, digits=4):
    if value is None:
        return "NE"
    try:
        number = float(value)
        if math.isnan(number):
            return "NE"
        if math.isinf(number):
            return "∞" if number > 0 else "−∞"
        return f"{number:.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def _markdown(frame, columns):
    columns = [(key, label) for key, label in columns if key in frame.columns]
    if frame.empty or not columns:
        return "No reportable results yet.\n"
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(label for _, label in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(escape(_fmt(row[key])) for key, _ in columns) + " |")
    return "\n".join(lines) + "\n"


def _normal(value):
    return str(value or "").upper().replace(" ", "_")


def _complete(path):
    return path.exists() and _normal(_read(path).get("status")) in {"COMPLETE", "PASS"}


def _stat_rows(out, analysis):
    from troles_dg import holm_full_family
    datasets = WITH_T if analysis == "A" else PRIMARY_B
    rows = []
    for ds in datasets:
        scheme = "random" if analysis == "A" else None
        path = out / f"checkpoints/{ds}/{'A_random' if analysis == 'A' else 'B'}.json"
        if not path.exists():
            continue
        checkpoint = _read(path)
        stat = checkpoint.get("stat", {})
        rows.append(dict(analysis=analysis, dataset=ds, partition=scheme or "random",
            status=stat.get("status", "NOT_EVALUABLE"), reason=stat.get("reason", ""),
            statistic="median R2(TR)-R2(TG)" if analysis == "A" else "D_B: median same-tissue gain minus median other-tissue gain",
            estimate=stat.get("theta"), ci_low=stat.get("lo"), ci_high=stat.get("hi"),
            p_value=stat.get("p"), p_holm=None, n_targets=stat.get("n_targets"),
            n_same=stat.get("n_same"), n_other=stat.get("n_other"),
            median_gain_same=stat.get("median_gain_same"), median_gain_other=stat.get("median_gain_other"),
            median_gain_same_ci_low=stat.get("median_gain_same_ci_low"), median_gain_same_ci_high=stat.get("median_gain_same_ci_high"),
            median_gain_other_ci_low=stat.get("median_gain_other_ci_low"), median_gain_other_ci_high=stat.get("median_gain_other_ci_high"),
            bootstrap_B=stat.get("B", 10000), bootstrap_seed=20261115,
            valid_bootstraps=stat.get("valid_bootstraps"), invalid_bootstraps=stat.get("invalid_bootstraps"),
            alternative="two-sided" if analysis == "A" else "greater", source_checkpoint=str(path.relative_to(out))))
    if analysis == "A":
        family = PRIMARY_A
    else:
        # A pre-specified unavailable root dataset is excluded from B's family;
        # a single evaluable dataset therefore receives no multiplicity penalty.
        family = tuple(row["dataset"] for row in rows if row["p_value"] is not None and _normal(row["status"]) in {"OK", "EVALUABLE"})
    by_ds = {row["dataset"]: row for row in rows}
    raw = [by_ds.get(ds, {}).get("p_value") for ds in family]
    adjusted = holm_full_family([np.nan if p is None else p for p in raw]) if len(family) else []
    for ds, p in zip(family, adjusted):
        if ds in by_ds:
            by_ds[ds]["p_holm"] = p
    for row in rows:
        row.update(primary_family_member=row["dataset"] in family, holm_family_size=len(family), holm_family=";".join(family),
            interval_method="percentile paired line bootstrap; fixed targets; E-AG1--3")
    return pd.DataFrame(rows)


def _coverage(out):
    """Require complete dataset coverage, including registered secondary work."""
    checks = []
    def add(analysis, path, description, result_ok=None):
        path = out / path
        ok = _complete(path) if result_ok is None else path.exists() and result_ok(_read(path))
        checks.append(dict(analysis=analysis, checkpoint=str(path.relative_to(out)), complete=bool(ok), description=description))
    for ds in WITH_T:
        for scheme in ("random", "genetic"):
            add("A", f"checkpoints/{ds}/A_{scheme}.json", f"{ds}: {scheme} decomposition and target intervals")
            add("A", f"checkpoints/A_h2_reporting/{ds}_{scheme}.json", f"{ds}: {scheme} per-gene expression-h2 distribution")
    for ds in PRIMARY_B:
        add("B", f"checkpoints/{ds}/B.json", f"{ds}: matched-cohort tissue swap")
    add("B", "checkpoints/AMP_kernel/B_secondary.json", "AMP amino acids: E1→E2 and E2→E1 secondary prediction")
    add("C", "results/C/complete.json", "Both leaf and kernel cost-matched learning curves")
    for tissue in ("leaf", "kernel"):
        add("C", f"results/C/{tissue}_complete.json", f"CUBIC {tissue}: curves and equal-budget summaries")
    for ds in WITH_T:
        add("D", f"checkpoints/D/{ds}.json", f"{ds}: stored-prediction complementarity map")
        add("E", f"results/E/{ds}.json", f"{ds}: shared and unique PC components")
    for ds in PRIMARY_B:
        add("F", f"results/F/{ds}_complete.json", f"{ds}: GWAS and mediation, with position mapping",
            result_ok=lambda record: _normal(record.get("status")) == "COMPLETE" and record.get("mapping_available") is True)
    for ds in PUBLIC:
        add("G", f"checkpoints/G/{ds}.json", f"{ds}: relatedness–error primary test")
        add("G", f"results/G/{ds}_descriptive.json", f"{ds}: fixed-h2 normalisation available",
            result_ok=lambda record: record.get("ratio_status") in {"DESCRIPTIVE", "NOT_EVALUABLE"})
    for ds in ("CUBIC_leaf", "WiDiv"):
        add("G", f"results/G/{ds}_matched_n.json", f"{ds}: n=300 and 20 subsamples",
            result_ok=lambda record: _normal(record.get("status")) == "DESCRIPTIVE" or
                (_normal(record.get("status")) == "NOT_EVALUABLE" and bool(record.get("reason"))))
    complete = {analysis: all(item["complete"] for item in checks if item["analysis"] == analysis) for analysis in ALL_ANALYSES}
    return checks, complete


def _table_paths(out):
    """Canonical tables only; omit duplicated aggregates and raw resample data."""
    selected = []
    patterns = ("A/*.csv", "B/*.csv", "A_primary_tests.csv", "A_secondary_summary.csv", "B_primary_tests.csv", "B_tissue_group_summaries.csv",
        "C_*_curves.csv", "C_*_equal_budget.csv", "D_primary_tests.csv", "D_targets.csv", "D_category_counts.csv",
        "E_*.csv", "F_*_selected_loci.csv", "F_*_mediation.csv", "G_primary_tests.csv",
        "G_cross_dataset_descriptive.csv", "G_matched_n_summary.csv", "G/*_target_scores.csv", "G/*_matched_n_target_summaries.csv")
    for pattern in patterns:
        selected.extend((out / "tables").glob(pattern))
    return sorted(set(selected))


def _secondary_tables(out):
    from troles_dg import write_csv
    rows = []
    for ds in WITH_T:
        for scheme in ("random", "genetic"):
            path = out / f"checkpoints/{ds}/A_{scheme}.json"
            if not path.exists():
                continue
            record = _read(path)
            share = record.get("secondary", {}).get("heritable_share", {})
            if share:
                rows.append(dict(analysis="A", dataset=ds, partition=scheme, statistic="median heritable share among R2(T)>=0.05",
                    estimate=share.get("median"), ci_low=share.get("ci_low"), ci_high=share.get("ci_high"),
                    n_targets=share.get("n_targets"), status=share.get("status"), bootstrap_B=share.get("bootstrap_B", 10000),
                    bootstrap_seed=20261115, interval_method="paired line bootstrap, percentile; eligibility fixed at observed R2(T)"))
            if scheme == "genetic":
                stat = record.get("stat", {})
                rows.append(dict(analysis="A", dataset=ds, partition=scheme, statistic="median R2(TR)-R2(TG), secondary genetic partition",
                    estimate=stat.get("theta"), ci_low=stat.get("lo"), ci_high=stat.get("hi"), n_targets=stat.get("n_targets"),
                    status=stat.get("status"), bootstrap_B=stat.get("B", 10000), bootstrap_seed=20261115,
                    interval_method="paired line bootstrap, percentile; descriptive secondary partition"))
    if rows:
        write_csv(out / "tables/A_secondary_summary.csv", pd.DataFrame(rows))
    rows = []
    for ds in PRIMARY_B:
        path = out / f"results/B/{ds}_descriptive.json"
        if not path.exists():
            continue
        for group in _read(path).get("groups", []):
            quantities = [("median_R2_"+arm, summary) for arm, summary in group.get("median_R2", {}).items()]
            quantities.extend((name, group[name]) for name in ("median_gain_T_G", "median_gain_GT_G") if name in group)
            for name, summary in quantities:
                rows.append(dict(analysis="B", dataset=ds, tissue_group=group["tissue_group"], statistic=name,
                    estimate=summary.get("median"), ci_low=summary.get("ci_low"), ci_high=summary.get("ci_high"),
                    status=summary.get("status"), n_targets=summary.get("n_targets"), bootstrap_B=summary.get("bootstrap_B", 10000),
                    bootstrap_seed=20261115, interval_method="paired line bootstrap, percentile; descriptive group summary"))
    if rows:
        write_csv(out / "tables/B_tissue_group_summaries.csv", pd.DataFrame(rows))
    rows = []
    for ds in ("CUBIC_leaf", "WiDiv"):
        path = out / f"results/G/{ds}_matched_n.json"
        if path.exists():
            record = _read(path)
            rows.append(dict(dataset=ds, status=record.get("status"), reason=record.get("reason", ""),
                estimate=record.get("mean_of_subsample_median_r2_G"), ci_low=record.get("ci_low"), ci_high=record.get("ci_high"),
                statistic="mean of subsample median target pooled R2(G), n=300", training_n=record.get("training_n", 300),
                subsamples=record.get("subsamples", 20), bootstrap_B=record.get("bootstrap_B", 10000),
                bootstrap_seed=20261115, interval_method=record.get("interval_method", "")))
    if rows:
        write_csv(out / "tables/G_matched_n_summary.csv", pd.DataFrame(rows))


def _expression_h2(out):
    """Outer-fold REML h2 distributions; no outcome arrays or new model fits."""
    from troles_dg import write_csv, write_json, bootstrap_location, interval
    for ds in WITH_T:
        metadata = out / f"setup/{ds}/metadata.json"
        names = _read(metadata).get("gene_names", []) if metadata.exists() else []
        for scheme in ("random", "genetic"):
            checkpoint = out / f"checkpoints/A_h2_reporting/{ds}_{scheme}.json"
            if _complete(checkpoint):
                continue
            paths = [out / f"checkpoints/A_features/{ds}/{scheme}/{fold}/level_3_h2.npz" for fold in range(5)]
            if not all(path.exists() for path in paths):
                continue
            observations = {}
            for fold, path in enumerate(paths):
                with np.load(path, allow_pickle=False) as data:
                    genes, h2 = np.asarray(data["gene"], int), np.asarray(data["h2"], float)
                    edge = np.asarray(data["edge"], bool) if "edge" in data else np.zeros(len(genes), bool)
                    if len(genes) != len(h2) or len(edge) != len(genes):
                        raise RuntimeError("Expression-h2 cache arrays have inconsistent lengths")
                    for gene, value, boundary in zip(genes, h2, edge):
                        if np.isfinite(value):
                            observations.setdefault(int(gene), []).append((fold, float(value), bool(boundary)))
            rows = []
            for gene, values in sorted(observations.items()):
                estimates = [value for _, value, _ in values]
                rows.append(dict(dataset=ds, partition=scheme, gene_index=gene,
                    gene_id=names[gene] if gene < len(names) else str(gene),
                    outer_fold_median_h2=float(np.median(estimates)), n_observed_outer_folds=len(values),
                    outer_fold_min_h2=float(np.min(estimates)), outer_fold_max_h2=float(np.max(estimates)),
                    n_outer_folds_at_REML_boundary=sum(boundary for _, _, boundary in values),
                    interpretation="Fold-level expression REML estimates; no imputation of filtered genes"))
            genes_table = pd.DataFrame(rows)
            values = genes_table.outer_fold_median_h2.to_numpy(float) if len(rows) else np.empty(0)
            boot = bootstrap_location(values, np.random.default_rng(20261115), 10000)
            low, high = interval(boot)
            summary = dict(dataset=ds, partition=scheme, statistic="median gene expression h2 after within-gene outer-fold medians",
                estimate=float(np.median(values)) if len(values) else None, ci_low=low, ci_high=high,
                n_genes=len(values), status="EVALUABLE" if len(values) else "NOT_EVALUABLE", bootstrap_B=10000,
                bootstrap_seed=20261115, interval_method="gene bootstrap, percentile; each gene first summarised by median of observed outer-fold REML h2",
                interpretation="Model/sample-size expression predictability; not all heritable expression")
            write_csv(out / f"tables/A/{ds}_{scheme}_expression_h2_genes.csv", genes_table)
            write_csv(out / f"tables/A/{ds}_{scheme}_expression_h2_summary.csv", pd.DataFrame([summary]))
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 3.5))
            if len(values):
                ax.hist(values, bins=np.linspace(0, 1, 31), color="#277da8", alpha=.8)
                ax.axvline(summary["estimate"], color="black", lw=1)
                ax.axvspan(low, high, color="black", alpha=.12)
            else:
                ax.text(.5, .5, "Not evaluable", transform=ax.transAxes, ha="center")
            ax.set(xlabel="Per-gene median outer-training REML h²", ylabel="Genes", title=ds+" / "+scheme)
            fig.tight_layout()
            (out / "figures").mkdir(exist_ok=True)
            fig.savefig(out / f"figures/A_{ds}_{scheme}_expression_h2.png", dpi=180)
            plt.close(fig)
            write_json(checkpoint, dict(status="COMPLETE", dataset=ds, partition=scheme, analysis="A", n_genes=len(values),
                source_caches=[str(path.relative_to(out)) for path in paths], summary=summary))


def _analysis(path, out):
    relative = path.relative_to(out / "tables")
    return relative.parts[0][0].upper()


def _ci_columns(columns, field):
    candidates = ((field+"_ci_low", field+"_ci_high"), (field+"_low", field+"_high"),
        (field+"_lo", field+"_hi"))
    if field == "estimate":
        candidates = (("ci_low", "ci_high"),) + candidates
    for low, high in candidates:
        if low in columns and high in columns:
            return low, high
    return None


def _evidence(out, tables):
    rows, notes = [], []
    ignored = {"dataset", "compound_id", "target", "status", "reason", "ci_low", "ci_high"}
    for path in tables:
        frame = _frame(path)
        if frame.empty:
            notes.append(dict(table=str(path.relative_to(out)), status="EMPTY_OR_NOT_EVALUABLE"))
            if path.name.startswith("F_") and path.name.endswith("_mediation.csv"):
                ds = path.name[len("F_"):-len("_mediation.csv")]
                done = out / f"results/F/{ds}_complete.json"
                record = _read(done) if done.exists() else {}
                reason = ("Position/reference-CDS mapping unavailable" if record.get("mapping_available") is False else
                    "No recurrent eligible locus or evaluable candidate mediation example; no zero effect imputed")
                rows.append(dict(analysis="F", dataset=ds, statistic="indirect effect a*b", estimate=None,
                    ci_low=None, ci_high=None, status="NOT_EVALUABLE", reason=reason,
                    source_table=str(path.relative_to(out)), source_row=None, public_only=True))
            continue
        if "dataset" in frame:
            # The report never pools or links internal rows into public tables.
            internal = frame.dataset.fillna("").str.contains("UNPUB", case=False)
            if internal.any():
                frame = frame[~internal].copy()
                public_path = out / "tables/public_report" / path.name
                from troles_dg import write_csv
                write_csv(public_path, frame)
                path = public_path
                notes.append(dict(table=str(path.relative_to(out)), status="PUBLIC_ROWS_ONLY_FILTERED_COPY"))
        columns = set(frame.columns)
        metrics = [(field, _ci_columns(columns, field)) for field in frame.columns if field not in ignored]
        metrics = [(field, ci) for field, ci in metrics if ci is not None]
        if not metrics and "count" in frame:
            metrics = [("count", None)]
        for index, row in frame.iterrows():
            base = dict(analysis=_analysis(path, out) if "public_report" not in path.parts else path.name[0],
                dataset=row.get("dataset", ""), partition=row.get("partition", row.get("scheme", "random")),
                compound_id=row.get("compound_id", row.get("target", "")), arm=row.get("arm", ""),
                tissue_group=row.get("tissue_group", row.get("tissue", "")), category=row.get("category", ""),
                status=row.get("status", "DESCRIPTIVE"), reason=row.get("reason", ""),
                n=row.get("n_test", row.get("n", row.get("n_targets", ""))),
                source_table=str(path.relative_to(out)), source_row=int(index)+2, public_only=True,
                bootstrap_B=row.get("bootstrap_B", ""), bootstrap_seed=row.get("bootstrap_seed", ""),
                interval_method=row.get("interval_method", row.get("interval_scope", "")))
            for metric, ci in metrics:
                estimate = row.get(metric)
                low, high = (row.get(ci[0]), row.get(ci[1])) if ci is not None else (None, None)
                evidence = dict(base, statistic=row.get("statistic", metric) if metric == "estimate" else metric, estimate=estimate, ci_low=low, ci_high=high,
                    p_value=row.get("p_value", row.get("p", None)), p_holm=row.get("p_holm", None),
                    holm_family_size=row.get("holm_family_size", None))
                if pd.isna(estimate):
                    evidence.update(status="NOT_EVALUABLE", reason=str(base["reason"] or "Statistic unavailable; never replaced with zero"))
                rows.append(evidence)
    return pd.DataFrame(rows), notes


def _links(out, paths):
    return "\n".join(f"- [{path.relative_to(out).as_posix()}]({path.relative_to(out).as_posix()})" for path in paths)


def _primary_figures(out, a, b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for analysis, table in (("A", a), ("B", b)):
        if table.empty:
            continue
        shown = table[table.primary_family_member.astype(bool)].copy()
        shown = shown[pd.to_numeric(shown.estimate, errors="coerce").notna()]
        if shown.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        y = shown.estimate.to_numpy(float)
        low, high = shown.ci_low.to_numpy(float), shown.ci_high.to_numpy(float)
        ax.errorbar(y, np.arange(len(shown)), xerr=[np.maximum(0, y-low), np.maximum(0, high-y)], fmt="o", capsize=3)
        ax.set_yticks(np.arange(len(shown)), shown.dataset)
        ax.axvline(0, color="grey", lw=.8)
        ax.set_xlabel("Median R²(TR) − R²(TG)" if analysis == "A" else "Same-tissue median gain − other-tissue median gain")
        ax.set_title(analysis+": primary statistic and percentile 95% CI")
        fig.tight_layout()
        (out / "figures").mkdir(exist_ok=True)
        fig.savefig(out / f"figures/{analysis}_primary_effects.png", dpi=180)
        plt.close(fig)


def _limits(chinese):
    if chinese:
        return ("A and E are model decompositions: T_G only represents the portion of expression predictable by GBLUP(K) at the current sample size, not all heritable expression."
            "B involves only two datasets, so tissue differences cannot be generalized as a universal rule. C relies on a preset cost ratio, not an actual cost measurement."
            "F uses the same data to select loci and estimate effects, so the results are optimistically biased and do not support a causal mediation conclusion."
            "G's populations differ simultaneously in species, trait set, and measurement platform, so the correlation cannot be attributed to population structure alone.")
    return ("A and E are model-based decompositions: T_G is expression predictable by GBLUP(K) at this sample size, not all heritable expression. "
        "B is limited to two datasets. C depends on assumed cost ratios rather than measured costs. "
        "F selects loci and estimates effects in the same data; effects are optimistic and do not establish causal mediation. "
        "G compares populations that also differ in species, trait set, and platform.")


def _report(out, chinese, partial, null, complete, missing, a, b, d, g, tables, figures, notes):
    zh = chinese
    fully_complete = all(complete.values()) and not missing and not partial and _normal(null.get("status")) == "PASS"
    status = "All complete" if fully_complete and zh else "COMPLETE" if fully_complete else "Interim report (not all of A–G complete)" if zh else "INTERIM: A–G are not all complete"
    lines = [("# Roles of G and T in metabolite prediction: A–G results" if zh else "# Roles of G and T in metabolite prediction: A–G"), "", status, "",
        ("Public data only; the optional analysis of the unpublished dataset was not run, and that dataset is excluded from all public summaries." if zh else "Public datasets only. The optional arm on the unpublished dataset was not run and that dataset is excluded from every public summary."), "",
        ("The report is automatically generated by a fixed script from completed checkpoints and result tables. Incomplete or not-evaluable results remain NE/missing; they are never treated as zero or interpreted as evidence of no effect." if zh else "This report is generated from completed checkpoints and result tables. Pending and not-evaluable results remain NE/missing; they are never replaced with zero or interpreted as evidence of no effect."), "",
        ("## Pre-specification, calibration, and inference" if zh else "## Registration, calibration, and inference"), "",
        ("The binding prespecification and lead analyst decisions were frozen before new fits. The decision corrects inner CV to the atlas's three frozen folds; outer CV retains five folds. Random folds are primary and A's genetic-fold results are secondary." if zh else "The binding prespecification and lead analyst decisions were frozen before new fits. The decision corrects inner CV to the atlas's three frozen folds; outer CV retains five folds. Random folds are primary and A's genetic-fold results are secondary."), "",
        (("A/B null-gate status: " if zh else "A/B null-gate status: ") + str(null.get("status", "PENDING")) + ". " +
         ("Per the amended protocol, 200 M-row permutations are rerun using the entire locked target list; A calibration covers five public T datasets, B shares each permutation across both tissues, and each permutation uses 1,000 paired-line bootstrap draws. Each dataset's false-rejection count must be ≤20/200 before real A/B are calculated. Evidence from the initial failure is retained separately." if zh else "The amended-protocol rerun uses 200 M-row permutations and all locked targets; A covers five public T datasets, B shares each permutation across tissues, and each replicate uses 1,000 paired-line bootstrap draws. Each dataset must have at most 20/200 false-rejection events before real A/B are calculated. Evidence from the initial failure is retained separately.")), "",
        ("Default 95% percentile bootstrap intervals use B=10,000 and seed 20261115; D and F mediation use B=2,000. A/B resample lines jointly across all targets and arms, and across B tissues; targets are fixed. At least 99% of bootstrap draws must be valid, with invalid counts reported. G resamples lines." if zh else "Default 95% percentile bootstrap intervals use B=10,000 and seed 20261115; D and F mediation use B=2,000. A/B resample lines jointly across all targets and arms, and across B tissues; targets are fixed. At least 99% of bootstrap draws must be valid, with invalid counts reported. G resamples lines."), "",
        ("A uses the centred two-sided bootstrap p-value and Holm over CUBIC_leaf, Rice210, and Canola_RIPR. B uses the centred one-sided bootstrap p-value and Holm over its two evaluable tissue-swap datasets (no adjustment if only one is evaluable). D uses two-sided Fisher tests and Holm over five public T datasets. G uses one-sided Spearman >0 and Holm over all six public G datasets; G-H1 is asserted only with at least 100 test lines. C/E/F add no hypothesis tests." if zh else "A uses the centred two-sided bootstrap p-value and Holm over CUBIC_leaf, Rice210, and Canola_RIPR. B uses the centred one-sided bootstrap p-value and Holm over its two evaluable tissue-swap datasets (no adjustment if only one is evaluable). D uses two-sided Fisher tests and Holm over five public T datasets. G uses one-sided Spearman >0 and Holm over all six public G datasets; G-H1 is asserted only with at least 100 test lines. C/E/F add no hypothesis tests."), "",
        ("Seen before pre-specification: previously computed dataset medians for G/T/GT, H1–H7, H3 calibration/overlap, H5 heritability adjustment; development-stage WiDiv decomposition (median R²: T_G −0.004, T_R 0.017, T 0.019, G −0.003); earlier CUBIC-leaf GReX analysis (20 tests, zero improvements); and AMP/canola atlas summaries. Not seen: other per-compound decompositions, leaf-T prediction of kernel/root M, learning curves, per-line error versus relatedness, or mediation estimates. Outer results had not been computed or viewed at the time of locking." if zh else "Seen before pre-specification: previously computed dataset medians for G/T/GT, H1–H7, H3 calibration/overlap, H5 heritability adjustment; development-stage WiDiv decomposition (median R²: T_G −0.004, T_R 0.017, T 0.019, G −0.003); earlier CUBIC-leaf GReX analysis (20 tests, zero improvements); and AMP/canola atlas summaries. Not seen: other per-compound decompositions, leaf-T prediction of kernel/root M, learning curves, per-line error versus relatedness, or mediation estimates. Outer results had not been computed or viewed at the time of locking."), "",
        ("## Primary analyses A, B, D, and G" if zh else "## Primary analyses A, B, D, and G"), "",
        ("A tests the median target-level R²(TR)−R²(TG). Positive values describe a residual-expression prediction advantage for these models and sample sizes, without establishing a stronger non-genetic mechanism." if zh else "A tests the median target-level R²(TR)−R²(TG). Positive values describe a residual-expression prediction advantage for these models and sample sizes, without establishing a stronger non-genetic mechanism."), "",
        _markdown(a, [("dataset", "Dataset"), ("estimate", "A statistic"), ("ci_low", "95% low"), ("ci_high", "95% high"), ("p_value", "p"), ("p_holm", "Holm p"), ("status", "Status")]),
        ("B compares same-tissue and other-tissue median GT−G gains using the same matched cohort, leaf T, and G. Bidirectional AMP E1↔E2 prediction for four amino acids is descriptive secondary evidence." if zh else "B compares same-tissue and other-tissue median GT−G gains using the same matched cohort, leaf T, and G. Bidirectional AMP E1↔E2 prediction for four amino acids is descriptive secondary evidence."), "",
        _markdown(b, [("dataset", "Dataset"), ("estimate", "D_B"), ("ci_low", "95% low"), ("ci_high", "95% high"), ("p_value", "p"), ("p_holm", "Holm p"), ("status", "Status")]),
        ("D applies the fixed order: neither when GT R²<0.05; otherwise T needed when the lower 95% limit of GT−G is >0; otherwise G sufficient when G R²≥0.05; otherwise unclear. Not-evaluable targets are listed separately. Fisher tests T needed versus the other three categories against central_carbon; odds-ratio intervals are exact conditional intervals and unbounded endpoints are shown as ∞." if zh else "D applies the fixed order: neither when GT R²<0.05; otherwise T needed when the lower 95% limit of GT−G is >0; otherwise G sufficient when G R²≥0.05; otherwise unclear. Not-evaluable targets are listed separately. Fisher tests T needed versus the other three categories against central_carbon; odds-ratio intervals are exact conditional intervals and unbounded endpoints are shown as ∞."), "",
        _markdown(d, [("dataset", "Dataset"), ("odds_ratio", "OR"), ("odds_ratio_ci_low", "95% low"), ("odds_ratio_ci_high", "95% high"), ("p_value", "p"), ("p_holm", "Holm p"), ("status", "Status")]),
        ("G uses maximum off-diagonal K from each test line to its fold's original training lines. Error is the mean evaluable-target squared G prediction error standardised by the observed cleaned training-label SD (ddof=0), without imputation. Positive rho means closer relatedness accompanies lower error; per-line contributing-target counts are retained." if zh else "G uses maximum off-diagonal K from each test line to its fold's original training lines. Error is the mean evaluable-target squared G prediction error standardised by the observed cleaned training-label SD (ddof=0), without imputation. Positive rho means closer relatedness accompanies lower error; per-line contributing-target counts are retained."), "",
        _markdown(g, [("dataset", "Dataset"), ("spearman_rho", "Spearman rho"), ("spearman_rho_ci_low", "95% low"), ("spearman_rho_ci_high", "95% high"), ("p_value", "p"), ("p_holm", "Holm p"), ("n_test", "Test lines"), ("status", "Status")]),
        ("## Descriptive C, E, F, and supplementary G" if zh else "## Descriptive C, E, F, and supplementary G"), "",
        ("C uses nested training subsets and five test draws × five subsamples. Cost ratios c_T/c_G=2,5,10 are assumptions; equal-budget comparisons use monotone isotonic interpolation without extrapolation. E compares S, U_T, and U_G as a model-based robustness check for A. F reports descriptive mediation examples for p<10⁻⁶ leads recurring in ≥3/5 folds, capped at ten loci; mapping, absent candidates, and not-evaluable reasons are explicit. Canola candidates use the same CDS/reference region; hemi-SNP homoeologue assignment remains uncertain. G also compares CUBIC_leaf/WiDiv at n=300 with 20 subsamples and plots median[r_G/√h²] against relatedness/training n. Locked atlas h² point estimates are held fixed for these descriptive intervals. Unsupported population-type labels remain unspecified." if zh else "C uses nested training subsets and five test draws × five subsamples. Cost ratios c_T/c_G=2,5,10 are assumptions; equal-budget comparisons use monotone isotonic interpolation without extrapolation. E compares S, U_T, and U_G as a model-based robustness check for A. F reports descriptive mediation examples for p<10⁻⁶ leads recurring in ≥3/5 folds, capped at ten loci; mapping, absent candidates, and not-evaluable reasons are explicit. Canola candidates use the same CDS/reference region; hemi-SNP homoeologue assignment remains uncertain. G also compares CUBIC_leaf/WiDiv at n=300 with 20 subsamples and plots median[r_G/√h²] against relatedness/training n. Locked atlas h² point estimates are held fixed for these descriptive intervals. Unsupported population-type labels remain unspecified."), "",
        ("Canola G is derived from the same leaf mRNA-seq reads as leaf T (reference-CDS hemi-SNPs), so G and T are not independent measurement sources; this limits interpretation of their complementarity." if zh else "Canola G is derived from the same leaf mRNA-seq reads as leaf T (reference-CDS hemi-SNPs), so G and T are not independent measurement sources; this limits interpretation of their complementarity."), "",
        ("## Prespecified limits" if zh else "## Prespecified limits"), "", _limits(zh), "",
        ("## Completeness and not-evaluable items" if zh else "## Completeness and not-evaluable items"), "",
        " | ".join(f"{analysis}: {'COMPLETE' if complete[analysis] else 'PENDING'}" for analysis in ALL_ANALYSES), ""]
    if missing:
        lines.extend(["\n".join("- "+item for item in missing), ""])
    for analysis in ("F", "G"):
        for path in sorted((out / "results" / analysis).glob("*.json")) if (out / "results" / analysis).exists() else []:
            record = _read(path)
            if not isinstance(record, dict):
                continue
            if _normal(record.get("status")).startswith("NOT_EVALUABLE"):
                lines.append(f"- {path.relative_to(out).as_posix()}: {record.get('reason', record.get('status'))}")
    if notes:
        lines.extend(["", ("Empty-table/filter details are retained in audit/AG_report_coverage.json." if zh else "Empty-table/filter details are retained in audit/AG_report_coverage.json.")])
    lines.extend(["", ("## Tables and inspectable evidence" if zh else "## Tables and inspectable evidence"), ""
        "[evidence_rows_AG.csv](evidence_rows_AG.csv)", "", _links(out, tables), "",
        ("## Figures" if zh else "## Figures"), "", _links(out, figures), "",
        "[freeze_record.json](freeze_record.json) · [step0.json](step0.json) · [AG_null.json](gates/AG_null.json) · [AG_complete.json](gates/AG_complete.json) · [deviations.json](deviations.json)", ""])
    return "\n".join(lines)


def build_reports(partial=False):
    import troles_runtime as rt
    from troles_dg import write_csv, write_json
    out = rt.OUT
    a, b = _stat_rows(out, "A"), _stat_rows(out, "B")
    if not a.empty:
        write_csv(out / "tables/A_primary_tests.csv", a)
    if not b.empty:
        write_csv(out / "tables/B_primary_tests.csv", b)
    _secondary_tables(out)
    _expression_h2(out)
    _primary_figures(out, a, b)
    tables = _table_paths(out)
    evidence, table_notes = _evidence(out, tables)
    if evidence.empty:
        evidence = pd.DataFrame(columns=["analysis", "dataset", "statistic", "estimate", "ci_low", "ci_high", "status", "reason", "source_table", "source_row", "public_only"])
    write_csv(out / "evidence_rows_AG.csv", evidence)
    checks, complete = _coverage(out)
    missing = [item["checkpoint"]+": "+item["description"] for item in checks if not item["complete"]]
    null = _read(out / "gates/AG_null.json") if (out / "gates/AG_null.json").exists() else {"status": "PENDING"}
    if _normal(null.get("status")) != "PASS":
        missing.append("A/B null gate is not PASS")
    if (out / "gates/AG_stop.json").exists():
        missing.append("Active gates/AG_stop.json exists")
    # A complete fit checkpoint alone is insufficient if its required tables
    # have not been written or its public primary-test family is incomplete.
    required = ("D_primary_tests.csv", "D_targets.csv", "D_category_counts.csv", "G_primary_tests.csv", "G_cross_dataset_descriptive.csv", "B/AMP_cross_environment.csv")
    for name in required:
        if not (out / "tables" / name).exists():
            missing.append("Missing required table tables/"+name)
    d = _frame(out / "tables/D_primary_tests.csv") if (out / "tables/D_primary_tests.csv").exists() else pd.DataFrame()
    g = _frame(out / "tables/G_primary_tests.csv") if (out / "tables/G_primary_tests.csv").exists() else pd.DataFrame()
    for name, frame, expected in (("D", d, WITH_T), ("G", g, PUBLIC)):
        if "dataset" not in frame or set(frame.dataset) != set(expected) or len(frame) != len(expected):
            missing.append(f"{name} primary table lacks complete pre-specified dataset family")
    figures = sorted(path for path in (out / "figures").glob("*.png") if not "UNPUB" in path.name.upper())
    write_json(out / "audit/AG_report_coverage.json", dict(created_at=datetime.now(timezone.utc).isoformat(),
        partial=bool(partial), checks=checks, analyses_complete=complete, missing=missing,
        table_notes=table_notes, public_only=True, optional_unpublished_included=False,
        unavailable_statistics="Retained as NE/missing; never replaced with zero"))
    gate_status = "PASS" if not partial and not missing and all(complete.values()) else "INCOMPLETE"
    write_json(out / "gates/AG_complete.json", dict(status=gate_status, generated_at=datetime.now(timezone.utc).isoformat(),
        partial_report=bool(partial), analyses_complete=complete, missing=missing, null_gate_status=null.get("status"),
        public_only=True, optional_unpublished_included=False, completion_requires="All A-G complete coverage, null PASS, no active AG_stop, required public tables"))
    for chinese, filename in ((True, "results_summary_transcriptome_roles_zh.md"), (False, "summary_en.md")):
        content = _report(out, chinese, bool(partial), null, complete, missing, a, b, d, g, tables, figures, table_notes)
        path = out / filename
        temporary = path.with_suffix(path.suffix+".partial")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    return dict(status=gate_status, partial=bool(partial), analyses_complete=complete, missing=missing,
        chinese_report="results_summary_transcriptome_roles_zh.md", english_report="summary_en.md", evidence="evidence_rows_AG.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    build_reports(partial=args.partial)
