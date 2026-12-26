"""Raw RNA-seq -> expression matrix (features x samples) with a statement of the value type.

kallisto quantifies reads against the species' transcript set (maize: the 39,756 B73 v5 representative transcripts of
the models record; rice and canola: Ensembl Plants cDNA/CDS). TPM is written by default; log2(RPKM+1) is available for
the canola RIPR models (from kallisto counts, or from an alignment to the RIPR pan-transcriptome).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import catalog
from ._util import PrepareError, Step, log, require, run, setup_logging, tool_path, tool_version
from .genotype import _reads_for_sample, _split_reads, _write_manifest
from .inputs import Parsed, parse_inputs
from .references import cache_root, ensure_transcripts, kallisto_index, transcript_gene_map

VALUE_LABEL = {"tpm": "log1p TPM", "rpkm": "log2(RPKM+1)", "counts": "estimated counts"}


class PreparedMatrix(NamedTuple):
    """Result of expression(): the matrix path and its value type. Usable as a path (os.fspath, open, Path) and as a
    (path, value_type) pair."""
    path: Path
    value_type: str | None
    sidecar: Path | None = None

    def __fspath__(self):
        return str(self.path)

    def __str__(self):
        return str(self.path)


def _downloaded_reads(unit):
    """Number of reads of a partial download (all files of the unit), else None."""
    counts = set()
    for f in unit:
        ok = Path(f).with_name(Path(f).name + ".ok")
        try:
            counts.add(json.loads(ok.read_text())["reads"])
        except (OSError, ValueError, KeyError):
            return None
    return counts.pop() if len(counts) == 1 else None


def kallisto_quant(sample, idx: Path, work: Path, opts: dict) -> Path:
    qdir = work / sample.name
    with Step(work / f"{sample.name}.kallisto.done", {"idx": str(idx), "units": [str(u) for u in sample.units],
                                                       "max_reads": opts.get("max_reads"),
                                                       "single": [opts["fragment_length"], opts["fragment_sd"]]},
              [qdir / "abundance.tsv"]) as st:
        if st.done:
            return qdir
        units = _reads_for_sample(sample, work, opts)
        files, single = [], None
        remaining = opts.get("max_reads")
        for ui, unit in enumerate(units):
            if remaining is not None and remaining <= 0:
                break
            if remaining:
                n = _downloaded_reads(unit)
                if n is None or n > remaining:  # local files, or more reads than wanted: take the first ones
                    chunks, n = _split_reads(unit, work / f"{sample.name}.u{ui}.first", 0, remaining)
                    unit = chunks[0]
                remaining -= n
            s = len(unit) == 1
            if single is not None and single != s:
                raise PrepareError(f"{sample.name} mixes single-end and paired-end runs; quantify them separately.")
            single = s
            files.extend(str(f) for f in unit)
        cmd = [tool_path("kallisto"), "quant", "-i", str(idx), "-o", str(qdir) + ".tmp", "-t", str(opts["threads"])]
        if single:
            cmd += ["--single", "-l", str(opts["fragment_length"]), "-s", str(opts["fragment_sd"])]
            log.warning("%s: single-end reads; fragment length %s +- %s assumed (set --fragment-length/--fragment-sd)",
                        sample.name, opts["fragment_length"], opts["fragment_sd"])
        shutil.rmtree(str(qdir) + ".tmp", ignore_errors=True)
        t0 = time.time()
        run(cmd + files, log_file=work / f"{sample.name}.kallisto.log")
        shutil.rmtree(qdir, ignore_errors=True)
        os.replace(str(qdir) + ".tmp", qdir)
        log.info("%s: kallisto done in %.0f s", sample.name, time.time() - t0)
        if not opts.get("keep_reads"):
            for ui in range(len(units)):
                shutil.rmtree(work / f"{sample.name}.u{ui}.first", ignore_errors=True)
            shutil.rmtree(work / "reads" / sample.name, ignore_errors=True)
    return qdir


def read_abundance(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    need = {"target_id", "length", "eff_length", "est_counts", "tpm"}
    if not need <= set(df.columns):
        raise PrepareError(f"{path} is not a kallisto abundance.tsv (columns {list(df.columns)}).")
    return df.set_index("target_id")


def rpkm_from_counts(counts: pd.Series, lengths: pd.Series) -> pd.Series:
    """RPKM = reads x 1e9 / (length x total reads assigned to the reference)."""
    total = float(counts.sum())
    if total <= 0:
        return counts * 0.0
    return counts * 1e9 / (lengths.astype(float) * total)


def counts_from_bam(bam: Path, min_mapq: int = 0) -> pd.Series:
    """Primary-alignment read counts per reference sequence (samtools view -F 0x904)."""
    proc = subprocess.Popen([tool_path("samtools"), "view", "-F", "2308", "-q", str(min_mapq), str(bam)],
                            stdout=subprocess.PIPE, text=True)
    c = Counter()
    for line in proc.stdout:
        c[line.split("\t", 3)[2]] += 1
    proc.wait()
    return pd.Series(c, dtype=float)


def _aggregate_genes(df: pd.DataFrame, gene_map: dict) -> pd.DataFrame:
    genes = df.index.map(lambda t: gene_map.get(t, t))
    return df.groupby(genes).sum()


def expression(inputs, species, tissue=None, out_dir="prepared", threads=4, *, dataset=None, value=None,
               transcripts=None, models_dir=None, cache_dir=None, max_reads=None, download="auto", connections=4,
               fragment_length=200, fragment_sd=20, gene_level=None, rpkm_method=None, bam_dir=None,
               chunk_reads=10_000_000,
               keep_reads=False, tmp_dir=None, name_by="sample_alias", verbose=False,
               _parsed: Parsed | None = None) -> PreparedMatrix:
    """Expression matrix (features x samples, TSV) of the input samples.

    Returns PreparedMatrix(path, value_type, sidecar): it can be used as the path itself. The sidecar JSON next to the
    matrix (same name, .json) states the value type, quantifier, reference and which released models the values suit.
    A processed matrix given as input is returned unchanged (value_type None: read from the file).
    """
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not any(getattr(h, "_cmc_prepare", False) for h in log.handlers):
        setup_logging(out_dir, verbose)
    info = catalog.species_info(species)
    # canola: the RIPR leaf models are the only ones that raw RNA-seq can serve; their values are log2(RPKM+1) of reads
    # aligned to the RIPR gene models (rebuilt from public sources unless --transcripts is given)
    ripr = info["key"] == "canola" and dataset in (None, "RIPR_leaf")
    if ripr:
        log.warning(catalog.RIPR_EXPERIMENTAL)
    value = str(value or ("rpkm" if ripr else "tpm")).lower()
    if rpkm_method is None:
        rpkm_method = "alignment" if (ripr and value == "rpkm") else "kallisto"
    if value not in VALUE_LABEL:
        raise PrepareError(f"--value must be one of {', '.join(VALUE_LABEL)}.")
    parsed = _parsed or parse_inputs(inputs, "expression", name_by=name_by, cache_dir=cache_root(cache_dir))
    compat = {k: v for k, v in catalog.EXPRESSION_COMPATIBILITY.items() if k in info["datasets"]}
    if parsed.passthrough is not None:
        log.info("expression input is a processed matrix; passed on unchanged: %s", parsed.passthrough)
        _write_manifest(out_dir, "expression", {"passthrough": str(parsed.passthrough), "compatibility": compat})
        return PreparedMatrix(Path(parsed.passthrough), None, None)
    if not parsed.samples:
        raise PrepareError("No RNA-seq samples found in the input.")
    threads = max(1, int(threads or 4))
    work = (Path(tmp_dir).expanduser().resolve() if tmp_dir else out_dir / "tmp") / "expression"
    work.mkdir(parents=True, exist_ok=True)
    opts = dict(threads=threads, max_reads=max_reads, download=download, connections=connections,
                fragment_length=fragment_length, fragment_sd=fragment_sd, keep_reads=keep_reads,
                cache_dir_root=cache_root(cache_dir))
    kinds = set().union(*(s.kinds for s in parsed.samples))
    tinfo, idx = None, None
    abund = {}
    qc = {}
    if rpkm_method == "alignment":
        if value != "rpkm":
            raise PrepareError("rpkm_method='alignment' gives log2(RPKM+1) only (value='rpkm').")
        from .references import build_ripr_pantranscriptome, ensure_genome, fasta_names, minimap2_index
        if not transcripts:
            if not ripr:
                raise PrepareError("rpkm_method='alignment' needs the transcript FASTA (--transcripts).")
            transcripts = str(build_ripr_pantranscriptome(cache_dir, models_dir, threads)["fasta"])
        require("minimap2", "samtools", "bgzip")
        tref = ensure_genome(info["key"], cache_dir, fasta=transcripts, threads=threads)
        lengths = pd.Series(fasta_names(Path(str(tref["fasta"]) + ".fai")), dtype=float)
        cols = {}
        for s in parsed.samples:
            bam = Path(bam_dir) / f"{s.name}.bam" if bam_dir else None
            if bam is None or not bam.exists():
                if s.kinds - {"fastq", "accession"}:
                    raise PrepareError(f"{s.name}: log2(RPKM+1) by alignment needs reads (FASTQ or accessions).")
                from .genotype import align_sample
                tref["mmi"] = minimap2_index(tref["fasta"], "sr", threads)
                aopts = dict(opts, aligner="minimap2", chunk_reads=chunk_reads)
                bam, _ = align_sample(s, tref, work, aopts)
            counts = counts_from_bam(bam).reindex(lengths.index, fill_value=0.0)
            cols[s.name] = np.log2(rpkm_from_counts(counts, lengths) + 1.0)
            qc[s.name] = {"reads_counted": int(counts.sum())}
        mat = pd.DataFrame(cols)
        tinfo = {"name": "RIPR gene models" if ripr else tref["assembly"], "check": tref.get("check")}
        quantifier = f"minimap2 -x sr alignment, primary reads per transcript ({tool_version('samtools')})"
    else:
        if kinds - {"abundance"}:
            require("kallisto", "bgzip")
            tinfo = ensure_transcripts(info["key"], cache_dir, fasta=transcripts, models_dir=models_dir)
            idx = kallisto_index(Path(tinfo["fasta"]), threads, cache_dir)
        for s in parsed.samples:
            if s.kinds == {"abundance"}:
                abund[s.name] = Path(s.units[0].files[0])
                continue
            qdir = kallisto_quant(s, idx, work, opts)
            abund[s.name] = qdir / "abundance.tsv"
            ri = qdir / "run_info.json"
            if ri.exists():
                r = json.loads(ri.read_text())
                qc[s.name] = {"reads_processed": r.get("n_processed"), "pseudoaligned": r.get("n_pseudoaligned"),
                              "pseudoaligned_pct": r.get("p_pseudoaligned"), "kallisto": r.get("kallisto_version")}
        tables = {n: read_abundance(p) for n, p in abund.items()}
        first = next(iter(tables.values()))
        if value == "tpm":
            mat = pd.DataFrame({n: t["tpm"] for n, t in tables.items()})
        elif value == "counts":
            mat = pd.DataFrame({n: t["est_counts"] for n, t in tables.items()})
        else:
            mat = pd.DataFrame({n: np.log2(rpkm_from_counts(t["est_counts"], t["length"]) + 1.0) for n, t in tables.items()})
        quantifier = f"kallisto {tool_version('kallisto').split()[-1] if tool_path('kallisto', required=False) else ''} quant (k=31)"
        lengths = first["length"]
    feature_level = "transcript"
    if tinfo and gene_level is not False and (gene_level or tinfo.get("gene_key")) and value in ("tpm", "counts"):
        gmap = transcript_gene_map(Path(tinfo["fasta"]), tinfo.get("gene_key"))
        if gmap:
            mat = _aggregate_genes(mat, gmap)
            feature_level = f"gene (sum over transcripts, {tinfo.get('gene_key')})"
    mat.index.name = "feature_id"
    # Files are lines x features (first column the sample / line ID), the layout read by predict and train.
    # TPM goes with log1p(TPM), the scale of the CUBIC leaf models; RPKM is written as log2(RPKM+1), the RIPR scale.
    if value == "tpm":
        outputs = [("expression_log1p_tpm.tsv", "log1p TPM", np.log1p(mat)), ("expression_tpm.tsv", "TPM", mat)]
    elif value == "rpkm":
        outputs = [("expression_log2_rpkm_plus1.tsv", "log2(RPKM+1)", mat)]
    else:
        outputs = [("expression_counts.tsv", "estimated counts", mat)]
    written = []
    for name, vt, frame in outputs:
        path = out_dir / name
        tmp = path.with_suffix(".tmp")
        frame.T.rename_axis("sample").to_csv(tmp, sep="\t", float_format="%.8g")
        os.replace(tmp, path)
        written.append((path, vt))
    out, main_type = written[0]
    # the same matrix as NPZ (fast to read for wide matrices): T lines x features, ids/samples, feature_ids/t_ids
    first = outputs[0][2]
    npz = out.with_suffix(".npz")
    lines_ids = np.array([str(x) for x in first.columns])
    feat_ids = np.array([str(x) for x in first.index])
    np.savez_compressed(str(npz) + ".tmp.npz", T=first.T.to_numpy(np.float32), ids=lines_ids, samples=lines_ids,
                        feature_ids=feat_ids, t_ids=feat_ids, value_type=np.array(main_type),
                        species=np.array(info["key"]), tissue=np.array(str(tissue or "")))
    os.replace(str(npz) + ".tmp.npz", npz)
    written.append((npz, main_type))
    # model feature coverage of the matrix
    coverage = {}
    try:
        from .sites import _models_dir
        base = _models_dir(models_dir)
        for ds, path in (("CUBIC_leaf", "feature_ids/maize/CUBIC_T_transcripts_B73v5.txt"),
                         ("RIPR_leaf", "feature_ids/canola/RIPR_T_ids.txt")):
            if ds in info["datasets"] and (base / path).exists():
                ids = [l.strip() for l in open(base / path) if l.strip()]
                present = mat.index.intersection(ids)
                coverage[ds] = {"model_features": len(ids), "present": int(len(present)),
                                "coverage": round(len(present) / len(ids), 4)}
    except Exception as exc:  # coverage is informative only
        log.debug("coverage check skipped: %s", exc)
    for n in mat.columns:
        col = mat[n]
        qc.setdefault(n, {}).update(features=int(col.size), nonzero=int((col > 0).sum()))
    sidecar = {"file": out.name, "value_type": main_type, "orientation": "samples x features (first column: sample)",
               "status": ("experimental: " + catalog.RIPR_EXPERIMENTAL) if ripr else "released",
               "files": {p.name: vt for p, vt in written},
               "feature_level": feature_level, "species": info["key"], "tissue": tissue,
               "quantifier": quantifier, "reference": (tinfo or {}).get("name"), "reference_check": (tinfo or {}).get("check"),
               "max_reads": max_reads, "samples": list(mat.columns), "model_feature_coverage": coverage,
               "compatibility": {k: {"status": v[0], "note": v[1]} for k, v in compat.items()},
               "note": ("TPM from kallisto abundance.tsv; log1p = natural log of (TPM + 1)" if value == "tpm" else
                        "log2(RPKM+1), RPKM = reads x 1e9 / (transcript length x reads assigned)" if value == "rpkm" else
                        "kallisto estimated counts")}
    if dataset and dataset in compat:
        status = compat[dataset][0]
        if status == "not compatible":
            log.warning("%s: %s", dataset, compat[dataset][1])
        if dataset == "CUBIC_leaf" and value != "tpm":
            log.warning("the CUBIC leaf models expect TPM (value=tpm)")
        if dataset == "RIPR_leaf" and value != "rpkm":
            log.warning("the RIPR models expect log2(RPKM+1) (value=rpkm)")
    for path, vt in written:
        if path.suffix == ".tsv":
            path.with_suffix(".json").write_text(json.dumps(dict(sidecar, file=path.name, value_type=vt), indent=1))
    qc_dir = out_dir / "qc"
    qc_dir.mkdir(exist_ok=True)
    pd.DataFrame.from_dict(qc, orient="index").rename_axis("sample").to_csv(qc_dir / "expression_qc.tsv", sep="\t")
    _write_manifest(out_dir, "expression", {"matrix": str(out), "value_type": main_type,
                                            "status": "experimental" if ripr else "released",
                                            "files": {str(p): vt for p, vt in written},
                                            "reference": (tinfo or {}).get("name"), "samples": list(mat.columns),
                                            "coverage": coverage})
    log.info("expression matrix written: %s (%d samples x %d features, %s)", out, mat.shape[1], mat.shape[0], main_type)
    return PreparedMatrix(out, main_type, out.with_suffix(".json"))
