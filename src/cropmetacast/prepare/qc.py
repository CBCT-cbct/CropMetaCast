"""One-page quality-control summary (HTML) of a prepare run."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

import pandas as pd

GENO_COLS = [("reads_used", "reads used"), ("mapped_pct", "mapped %"), ("site_coverage", "sites with reads"),
             ("call_rate", "call rate"), ("mean_depth_covered", "mean depth"), ("depth1_share", "depth-1 share"),
             ("expected_agreement", "expected agreement"), ("het_rate", "het rate"),
             ("hom_alt_rate", "hom ALT rate"), ("low_coverage_chromosomes", "chromosomes with low coverage"),
             ("qc_warnings", "warnings")]
EXPR_COLS = [("reads_processed", "reads"), ("pseudoaligned_pct", "pseudoaligned %"), ("nonzero", "features > 0"),
             ("reads_counted", "reads counted")]


def _table(df: pd.DataFrame, cols, flags=None) -> str:
    if df is None or df.empty:
        return "<p class='muted'>none</p>"
    use = [(c, l) for c, l in cols if c in df.columns]
    rows = []
    for name, r in df.iterrows():
        cells = []
        for c, _ in use:
            v = r[c]
            cls = ""
            if flags and c in flags and pd.notna(v):
                cls = flags[c](v)
            if isinstance(v, float):
                v = f"{v:.4g}"
            cells.append(f"<td class='{cls}'>{html.escape(str(v))}</td>")
        rows.append(f"<tr><th>{html.escape(str(name))}</th>{''.join(cells)}</tr>")
    head = "".join(f"<th>{html.escape(l)}</th>" for _, l in use)
    return f"<table><thead><tr><th>sample</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def write_summary(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    man = json.loads((out_dir / "prepare_manifest.json").read_text()) if (out_dir / "prepare_manifest.json").exists() else {}
    g = pd.read_csv(out_dir / "qc/genotype_qc.tsv", sep="\t", index_col=0) if (out_dir / "qc/genotype_qc.tsv").exists() else None
    e = pd.read_csv(out_dir / "qc/expression_qc.tsv", sep="\t", index_col=0) if (out_dir / "qc/expression_qc.tsv").exists() else None
    sites = json.loads((out_dir / "qc/genotype_sites.json").read_text()) if (out_dir / "qc/genotype_sites.json").exists() else {}
    flags = {"site_coverage": lambda v: "bad" if v < 0.5 else ("warn" if v < 0.9 else "ok"),
             "call_rate": lambda v: "bad" if v < 0.5 else ("warn" if v < 0.9 else "ok"),
             "het_rate": lambda v: "warn" if v > 0.02 else "",
             "depth1_share": lambda v: "warn" if v > 0.30 else "",
             "qc_warnings": lambda v: "warn" if str(v).strip() else "",
             "pseudoaligned_pct": lambda v: "bad" if v < 50 else ("warn" if v < 70 else "ok")}
    geno = man.get("genotype", {})
    expr = man.get("expression", {})
    items = []
    if geno.get("status") == "experimental" or expr.get("status") == "experimental":
        from .catalog import RIPR_EXPERIMENTAL
        items.append(f"<li class='bad'><b>{html.escape(RIPR_EXPERIMENTAL)}</b></li>")
    if geno:
        items.append(f"<li>Genotypes: <code>{html.escape(str(geno.get('vcf') or geno.get('passthrough')))}</code>"
                     + (f" (marker set {html.escape(str(geno.get('marker_set')))})" if geno.get("marker_set") else "") + "</li>")
    if expr:
        items.append(f"<li>Expression: <code>{html.escape(str(expr.get('matrix') or expr.get('passthrough')))}</code>"
                     + (f" ({html.escape(str(expr.get('value_type')))})" if expr.get("value_type") else "") + "</li>")
    site_txt = ""
    if sites:
        site_txt = ("<p>Model sites: {n_sites:,}; genotypable on the reference: {genotypable:,}; "
                    "chromosome not in reference: {chrom_unmapped:,}.</p>").format(**{k: sites.get(k, 0) for k in
                                                                                     ("n_sites", "genotypable", "chrom_unmapped")})
        extra = {k: v for k, v in sites.items() if k not in ("n_sites", "genotypable", "chrom_unmapped", "marker_set")}
        if extra:
            site_txt += "<p class='muted'>" + html.escape(", ".join(f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}"
                                                                     for k, v in extra.items())) + "</p>"
    cov = expr.get("coverage") or {}
    cov_txt = "".join(f"<li>{html.escape(k)}: {v['present']:,} of {v['model_features']:,} model features present "
                      f"({v['coverage']:.1%})</li>" for k, v in cov.items())
    tools = man.get("tools", {})
    tool_txt = ", ".join(f"{k} {html.escape(str(v.get('version', '')))}" for k, v in tools.items() if v.get("path"))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>CropMetaCast prepare QC</title>
<style>
body{{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1100px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:22px}} table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ddd;padding:3px 8px;text-align:right}} th:first-child{{text-align:left}}
thead th{{background:#f3f3f3}} .ok{{background:#e8f5e9}} .warn{{background:#fff8e1}} .bad{{background:#ffebee}}
.muted{{color:#666}} code{{font-size:12px}}
</style></head><body>
<h1>CropMetaCast prepare: quality control</h1>
<p class="muted">Written {time.strftime('%Y-%m-%d %H:%M')} by cropmetacast.prepare {html.escape(str(man.get('cropmetacast_prepare', '')))}.</p>
<ul>{''.join(items)}</ul>
<h2>Genotypes</h2>{site_txt}{_table(g, GENO_COLS, flags)}
<p class="muted">Sites with reads = share of model sites with at least one read passing the filters. Missing sites are
filled with the training mean by the models; predictions get less precise as coverage drops (the applicability check
refuses below 90% genotype match). Genotypes are called from a single read (minimum depth 1). Depth-1 share = share of
the called genotypes that rest on one read; expected agreement = expected agreement with training-quality genotypes
for this depth mix (measured on two HZAU rice accessions: 95.0% for calls from one read, 99.85% from two or more);
above 30% depth-1 calls the sequencing depth is flagged as low. Heterozygous calls are kept (dosage 1); in inbred
populations (HZAU, CUBIC) a heterozygous rate above 2% is flagged: it usually points to low depth, contamination or
paralogous reads.</p>
<h2>Expression</h2>{_table(e, EXPR_COLS, flags)}<ul>{cov_txt}</ul>
<p class="muted">Value type and model compatibility are stated in the JSON file next to the matrix.</p>
<h2>Software</h2><p class="muted">{tool_txt}</p>
</body></html>"""
    path = out_dir / "QC_summary.html"
    path.write_text(page, encoding="utf-8")
    return path
